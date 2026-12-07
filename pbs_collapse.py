"""PBS with collapse (bootstrap key unrolling, BKU) of order m.

The blind rotate processes the key bits in blocks of m: at each step, one
of the 2^m RGSW(prod_j [s_j == v_j]) selects the rotation X^{round(2N sum_{j in S} a_j/q)},
S being the subset of bits set to 1 in the block. The sum is rounded at once
("late rounding", de Ruijter et al., mean_comp.pdf, eq. (31)-(34), Table 1).

Modulus switch error, in units of the 2N grid: a non-zero block introduces
a single uniform rounding error (variance 1/12), the zero block none:

    E[e_MS^2] = (n/m) (1 - 2^-m)/12 + 1/12          (the 1/12: rounding of b)

i.e. a factor 2 (1 - 2^-m)/m compared to m = 1: 0.75 (m=2), 0.58 (m=3),
0.47 (m=4), 0.39 (m=5), 0.33 (m=6). In return, n/m blind rotate steps
that each combine 2^m RGSW: key noise x 2^m/m (blind_rotate_noise),
BSK of (n/m) 2^m RGSW, increasing cost per step.

Usage: python pbs_collapse.py --function tanh --collapse 3
"""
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
from schemes.polynomial_jax import coef_rotation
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


def ms_variance_grid(n, collapse):
    """E[e_MS^2] in units of the 2N grid (late rounding, uniform binary key)."""
    return (n//collapse)*(1 - 0.5**collapse)/12 + 1/12


def theory(f_moments, n, N, collapse, beta_bs, l_bs, q, sigma_bsk, t):
    """(total std, modulus switch std, blind rotate std) in units of f.

    Second-order expansion of f(x + e_MS) - f(x), e_MS ~ N(0, v):
      Var(f' e) = E[f'^2] v,  Var(f'' e^2/2) = v^2 (3 E[f''^2] - E[f'']^2)/4.
    """
    E_fp2, E_f2, E_f1 = f_moments
    v = (t/(2*N))**2*ms_variance_grid(n, collapse)
    var_ms = E_fp2*v + v**2*(3*E_f2 - E_f1**2)/4
    var_br = t**2*blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2
    return (var_ms + var_br)**0.5, var_ms**0.5, var_br**0.5


def run(params, f, collapse):
    """Empirical noise and latency of a PBS with collapse `collapse`."""
    beta_x, beta_f = params["beta_x"], params["beta_f"]
    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    t, q = dict_params["t"], dict_params["q"]
    n, N = dict_params_ks_LWE["degree"], dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta

    key = params["key"]
    encrypted_LUT = get_LUT_unique(f, N, beta_f, t)
    pbs = vmap(bootstrapping, (0, None, None, None, None, None, None, None))
    n_test = 10000
    batch_size = 400
    n_run = n_test//batch_size
    noise, times, bsk_gb = [], [], 0.
    bsk = key_switching_key_bs = None
    for k in range(n_run):
        key, key_bs, key_enc = jax.random.split(key, 3)
        np.random.seed(k)
        sk_bsk = np.random.choice([0.,1.],size=(n))
        sk_lut = np.random.choice([0.,1.],(N,))
        bsk = key_switching_key_bs = None
        bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                          dict_params, dict_params_lut, dict_params_ks_LWE,
                                                          collapse)
        bsk_gb = bsk.size*8/2**30
        m = np.random.uniform(x_min, x_max, (batch_size))
        c_lwe = vmap(encrypt_LWE,(0,None,None,0))(jnp.round(m*beta_x),sk_lut,dict_params,
                                                   jax.random.split(key_enc, batch_size))
        c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
        jax.block_until_ready((c_lwe_ks, bsk))

        start = time.perf_counter()
        c_out = pbs(c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse)
        jax.block_until_ready(c_out)
        if k != 0:
            times.append(time.perf_counter() - start)

        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        noise.append(np.asarray(f(m)).flatten() - np.asarray(f_m_estim).flatten())
    noise = np.concatenate(noise)
    return float(np.std(noise)), times, batch_size, bsk_gb


def main(params, function):
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    t, q = params["dict_params"]["t"], params["dict_params"]["q"]
    n, N = dict_params_ks_LWE["degree"], dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]
    f, f_prime, f_second = FUNCTIONS[function]

    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta
    mean = lambda g: quad(lambda x: float(g(x)), x_min, x_max)[0]/(x_max - x_min)
    f_moments = (mean(lambda x: f_prime(x)**2), mean(lambda x: f_second(x)**2), mean(f_second))

    m = params["collapse"]


    std_th, _, _ = theory(f_moments, n, N, m, beta_bs, l_bs, q, sigma_bsk, t)
    emp, times, batch_size, bsk_gb = run(params, f, m)
    print_header("PBS with collapse (pbs_collapse)", function, n=n, N=f"2^{int(np.log2(N))}",
                 collapse=m, BSK=f"{bsk_gb:.2f} GiB")
    print_noise(emp, std_th)
    print_latency([("PBS", times)], batch_size)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="tanh")
    args = parser.parse_args()
    main(build_params(args), args.function)
