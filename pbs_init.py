import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, prepare_bootstrapping, print_header, print_noise, print_latency

from schemes.RLWE_jax import bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation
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
}


def get_LUT_unique(f,degree_lut,beta_f,t):
    # Test polynomial of the classical PBS: f on the N points of [-t/4, t/4[.
    x_index = jnp.arange(-t/4,t/4,t/(2*degree_lut))
    f_lut = jnp.round(
            beta_f*f(x_index)
        )
    mask = jnp.zeros(degree_lut)
    masked = coef_rotation(f_lut,-degree_lut//2)
    return mask, masked


def main(params, function):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]

    t = dict_params["t"]
    q = dict_params["q"]
    n = dict_params_ks_LWE["degree"]
    N = dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]

    f, f_prime, f_second = FUNCTIONS[function]
    key = params["key"]

    # x uniform in [-1/4+delta, 1/4-delta] on the torus, i.e. t times
    # larger in units of x.
    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta

    # ========================= Classical PBS estimator ======================
    # noise = f(x0) - f(x) + e_BS, with x0 = x + e_MS:
    #   f(x0) - f(x) = f'(x) e_MS + f''(x) e_MS^2/2 + O(e_MS^3)
    # Var(e_MS) = n/(96 N^2) on the torus (rounding on the 2N grid, u = 0),
    # generalized to collapse, then multiplied by t^2 in units of x.
    var_e_ms = t**2*n*(1 - 0.5**collapse)/(48*collapse*N**2)
    E_fp2 = quad(lambda x: float(f_prime(x))**2, x_min, x_max)[0]/(x_max - x_min)
    E_f2 = quad(lambda x: float(f_second(x))**2, x_min, x_max)[0]/(x_max - x_min)
    E_f1 = quad(lambda x: float(f_second(x)), x_min, x_max)[0]/(x_max - x_min)
    # (11) blind rotate noise, in units of f
    var_bs = t**2*blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2
    # Uncorrelated terms (odd moments of e_MS are zero):
    #   Var(f' e_MS)         = E[f'^2] var_e_ms
    #   Var(f'' e_MS^2 / 2)  = var_e_ms^2 (3 E[f''^2] - E[f'']^2)/4
    var_lin = E_fp2*var_e_ms
    var_trunc = var_e_ms**2*(3*E_f2 - E_f1**2)/4
    std_theorie = (var_lin + var_trunc + var_bs)**0.5

    # ============================== PBS runs ================================

    n_test = 10000
    batch_size = 400
    n_run = n_test//batch_size

    encrypted_LUT = get_LUT_unique(f,N,beta_f,t)
    noise = []
    times = []
    for k in range(n_run):
        # One distinct PRNG key per use: with jax_threefry_partitionable,
        # split(key, shape) shares its first subkeys with split(key),
        # so passing the same key to two generations reuses masks and noises.
        key, key_bs, key_enc = jax.random.split(key, 3)

        np.random.seed(k)
        sk_bsk = np.random.choice([0.,1.],size=(n))
        sk_lut = np.random.choice([0.,1.],(N,))

        # Free the keys of the previous batch before generating new ones:
        # at N = 2^16 they weigh 32 GB (BSK 17.6 + KSK 14.7).
        bsk = key_switching_key_bs = None
        bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                          dict_params, dict_params_lut, dict_params_ks_LWE,
                                                          collapse)

        m = np.random.uniform(x_min, x_max, (batch_size))
        c_lwe = vmap(encrypt_LWE,(0,None,None,0))(jnp.round(m*beta_x),sk_lut,dict_params,
                                                   jax.random.split(key_enc, batch_size))

        c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
        jax.block_until_ready((c_lwe_ks, bsk))

        start = time.perf_counter()
        c_out = vmap(bootstrapping,(0,None,None,None,None,None,None,None))(
            c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse)
        jax.block_until_ready(c_out)
        if k != 0:
            times.append(time.perf_counter() - start)

        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        noise.append(np.asarray(f(m)).flatten() - np.asarray(f_m_estim).flatten())

    noise = np.concatenate(noise)

    # ============================ Results ===================================
    print_header("Classic PBS (pbs_init)", function, n=n, N=f"2^{int(np.log2(N))}", collapse=collapse)
    print_noise(float(np.std(noise)), std_theorie)
    print_latency([("PBS", times)], batch_size)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="tanh")
    args = parser.parse_args()
    main(build_params(args), args.function)
