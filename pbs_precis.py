import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, prepare_bootstrapping, print_header, print_noise, print_latency

from schemes.RLWE_jax import get_boostrapping_key_collapse, bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation, centered_mod
from schemes.BS_precis import prepare_recover_key, recover_key_from_bsk, recover_key_active, corrected_pbs_output
from schemes.noise_estimators import blind_rotate_noise
from jax import vmap
import numpy as np
from scipy.integrate import quad
import time
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
)


# f, f', f'' in units of x (x in [-t/4, t/4]).
FUNCTIONS = {
    "sigmoid": (lambda x: jax.nn.sigmoid(x),
                lambda x: jax.nn.sigmoid(x)*(1-jax.nn.sigmoid(x)),
                lambda x: jax.nn.sigmoid(x)*(1-jax.nn.sigmoid(x))*(1-2*jax.nn.sigmoid(x))),
    "tanh":    (lambda x: jax.nn.tanh(x),
                lambda x: 1 - jax.nn.tanh(x)**2,
                lambda x: -2*jax.nn.tanh(x)*(1 - jax.nn.tanh(x)**2)),
    "silu": (lambda x: jax.nn.silu(x),
                lambda x: jax.nn.sigmoid(x) * (1 + x * (1 - jax.nn.sigmoid(x))),
                lambda x: jax.nn.sigmoid(x) * (1 - jax.nn.sigmoid(x)) * (2 + x * (1 - 2 * jax.nn.sigmoid(x)))),
    "sinus":(lambda x: jnp.sin(x),
                lambda x: jnp.cos(x),
                lambda x: -jnp.sin(x)),
    "square":(lambda x: x**2,
                    lambda x: 2*x,
                    lambda x: 2),
}


def get_LUT(f,f_prime,degree_lut,beta_f,t,rho,f_second=None,var_e_ms=0.):
    # Many-LUT test polynomial (18): f/2 on even indices, f'/(2 N rho)
    # on odd indices.
    # L2 LUT (f_second given): the entries of f include the truncation
    # bias (20), mu_trunc(x0) = f''(x0) var_e_ms/2 (var_e_ms in units
    # of x). The output f(x0) + mu_trunc(x0) - e f'(x0) is unbiased to second
    # order; the entries of f' are unchanged.
    x_index = jnp.arange(-t/4,t/4,t/degree_lut)
    f_values = f(x_index)
    if f_second is not None:
        f_values = f_values + 0.5*var_e_ms*f_second(x_index)*jnp.ones_like(x_index)
    f_lut = jnp.round(
            beta_f*f_values/2
        )
    f_prime_lut = jnp.round(
            beta_f*f_prime(x_index)*t/(2*degree_lut*rho)
        )
    f_index = jnp.arange(degree_lut//2)*2
    f_prime_index = f_index + 1
    masked = np.zeros(degree_lut)
    masked[f_index] = f_lut
    masked[f_prime_index] = f_prime_lut
    masked = coef_rotation(masked,-degree_lut//2)
    mask = jnp.zeros(degree_lut)
    return mask, masked


def main(params, function, lut="L2"):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]
    assert collapse == 1, "the paper formulas assume collapse = 1"

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    dict_params_rgsw_clean = params["dict_params_rgsw_clean"]

    t = dict_params["t"]
    q = dict_params["q"]
    n = dict_params_ks_LWE["degree"]
    N = dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]
    l_rk, beta_rk = dict_params_rgsw_clean["l_bs"], dict_params_rgsw_clean["beta_bs"]
    sigma_rk = dict_params_rgsw_clean["sigma"]
    # Same decomposition (and same sigma) as the BSK: the recover key encrypts the
    # same RGSW(s_i) under sk_lut, so we directly reuse the BSK.
    share_bsk = (beta_rk, l_rk, sigma_rk) == (beta_bs, l_bs, sigma_bsk)

    f, f_prime, f_second = FUNCTIONS[function]
    key = params["key"]

    # x uniform in [-1/4+delta, 1/4-delta] on the torus, i.e. t times
    # larger in units of x.
    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta

    # ========================== Paper estimators ============================
    # The paper's formulas are on the torus [0,1). In units of x (and of f):
    # x = t*x_T and f = t*f_T, so f_T'(x_T) = f'(x), f_T''(x_T) = t*f''(x) and
    # a standard deviation on the torus is multiplied by t.
    # Cryptographic variances are expressed in units of q, then
    # brought back to the torus by /q^2.

    # Remark 2: f'(x) is replaced by its RMS value over the domain, which
    # gives the variance averaged over uniform x.
    M = (quad(lambda x: float(f_prime(x))**2, x_min, x_max)[0]/(x_max - x_min))**0.5
    var_bs = blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2
    # common term of (19), (27), (28)
    S = var_bs + N/(24*beta_rk**(2*l_rk)) + l_rk*N*beta_rk**2*sigma_rk**2/(3*q**2)
    # (27) optimal rho
    rho_opt = (M/(2*N))**0.5 * S**(-0.25)
    rho = int(round(rho_opt))
    # (19) at the rho actually used
    var_fhe_19 = 4*var_bs + n/2*(rho**2/12 + 1)*S + n/24*(M/(2*N*rho))**2
    # (28) at the optimal rho
    std_fhe_theorie = t*var_fhe_19**0.5


    # (20) mu_trunc = n f_T''(x_T)/(48 N^2), i.e. in units of f:
    var_e_ms = t**2*n/(24*N**2)
    # When considering the output noise std, one must add both:
    # the noise of the homomorphic operations
    # the noise due to the truncation of the Taylor series
    E_f2 = quad(lambda x: float(f_second(x))**2, x_min, x_max)[0]/(x_max - x_min)
    E_f1 = quad(lambda x: float(f_second(x)), x_min, x_max)[0]/(x_max - x_min)
    # Variance of the Taylor remainder e_trunc:
    #   classical LUT: f''(x) e^2/2,               var_e_ms^2 (3 E[f''^2] - E[f'']^2)/4
    #   L2 LUT       : f''(x) (e^2 - var_e_ms)/2,  var_e_ms^2 E[f''^2]/2 (zero mean in x)
    var_trunc_classique = var_e_ms**2*(3*E_f2 - E_f1**2)/4
    var_trunc_L2 = var_e_ms**2*E_f2/2
    var_trunc_theorie = var_trunc_L2 if lut == "L2" else var_trunc_classique
    # (22) forward finite difference of the many-LUT, e_fd = f''(x) e_ML/(4N^2) on the
    # torus, i.e. n f_T''^2/(64 N^4), in units of f: n t^4 E[f''^2]/(64 N^4).
    var_fd = n*t**4*E_f2/(64*N**4)
    std_tot = (std_fhe_theorie**2 + var_trunc_theorie + var_fd)**0.5

    # Table 5: breakdown of the output variance (averaged over x), in
    # units of f. (19) = 4 sigma_BS^2 + sigma_product^2 (26) + sigma_approx^2 (28).
    budget = {
        "4 sigma_BS^2": t**2*4*var_bs,
        "sigma_product^2": t**2*n/2*(rho**2/12 + 1)*S,
        "sigma_approx^2": t**2*n/24*(M/(2*N*rho))**2,
        "sigma_trunc^2": var_trunc_theorie,
        "sigma_fd^2": var_fd,
    }

    # ============================== PBS runs ================================

    n_test = 10000
    batch_size = 400
    n_run = n_test//batch_size

    if lut == "L2":
        encrypted_LUT = get_LUT(f,f_prime,N,beta_f,t,rho,f_second,var_e_ms)
    else:
        encrypted_LUT = get_LUT(f,f_prime,N,beta_f,t,rho)
    noise = []
    times_tot, times_br, times_corr = [], [], []
    for k in range(n_run):
        # One distinct PRNG key per use: with jax_threefry_partitionable,
        # split(key, shape) shares its first subkeys with split(key),
        # so passing the same key to two generations reuses masks and noises.
        key, key_bs, key_rk, key_enc = jax.random.split(key, 4)

        np.random.seed(k)
        sk_bsk = np.random.choice([0.,1.],size=(n))
        sk_lut = np.random.choice([0.,1.],(N,))

        # Free the keys of the previous batch before generating new ones.
        bsk = key_switching_key_bs = recover_key = None
        bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                          dict_params, dict_params_lut, dict_params_ks_LWE,
                                                          collapse)

        if share_bsk:
            recover_key = recover_key_from_bsk(bsk)
        else:
            recover_key = get_boostrapping_key_collapse(sk_lut,sk_bsk,dict_params_rgsw_clean,key_rk,collapse)
            recover_key = prepare_recover_key(recover_key, n, collapse, l_rk, N)
        # Slice v = 1 only (the diff of slice v = 0 is always zero)
        recover_key = recover_key_active(recover_key)

        m = np.random.uniform(x_min, x_max, (batch_size))
        c_lwe = vmap(encrypt_LWE,(0,None,None,0))(jnp.round(m*beta_x),sk_lut,dict_params,
                                                   jax.random.split(key_enc, batch_size))

        c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
        jax.block_until_ready((c_lwe_ks, recover_key, bsk))

        start = time.perf_counter()
        boot_poly = vmap(bootstrapping,(0,None,None,None,None,None,None,None,None))(
            c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse, 2)
        jax.block_until_ready(boot_poly)
        t_pbs = time.perf_counter()

        # Algorithm 1, lines 3 to 13: both corrections (global f' term
        # and many-LUT) in one GEMM and one external product (corrected_pbs_output).
        c_out = corrected_pbs_output(c_lwe_ks[0], c_lwe_ks[1], boot_poly, recover_key,
                                     n, N, q, beta_rk, l_rk, rho)
        jax.block_until_ready(c_out)
        t_corr = time.perf_counter()
        if k != 0:
            times_br.append(t_pbs - start)
            times_corr.append(t_corr - t_pbs)
            times_tot.append(t_corr - start)

        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        noise.append(np.asarray(f(m)).flatten() - np.asarray(f_m_estim).flatten())

    noise = np.concatenate(noise)

    # ============================ Results ===================================
    print_header("Corrected PBS (pbs_precis)", function, n=n, N=f"2^{int(np.log2(N))}",
                 rho=rho, LUT=lut,
                 recover_key="BSK" if share_bsk else f"dedicated (beta 2^{np.log2(beta_rk):g}, l {l_rk})")
    print_noise(float(np.std(noise)), std_tot)
    var_out = sum(budget.values())
    width = max(len(k) for k in budget)
    print("Error budget (Table 5, share of the output variance, averaged over x):")
    for name, v in budget.items():
        print(f"    {name:<{width}s}  {100*v/var_out:6.2f} %   (std {v**0.5:.2e})")
    print_latency([("corrected PBS", times_tot), ("blind rotate", times_br),
                   ("correction", times_corr)], batch_size)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="sigmoid")
    parser.add_argument("--lut", choices=["L2", "classique"], default="L2",
                        help="L2: debiased LUT f + mu_trunc (default); classique: plain LUT f")
    args = parser.parse_args()
    main(build_params(args), args.function, args.lut)
