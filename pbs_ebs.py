import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, prepare_bootstrapping, print_header, print_noise, print_latency

from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
from schemes.ebs import ebs_bootstrapping, ebs_degree
import jax.numpy as jnp
from schemes.polynomial_jax import coef_rotation
from schemes.noise_estimators import blind_rotate_noise
from jax import vmap
import numpy as np
from scipy.integrate import quad
import math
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


# f, f' in units of x
FUNCTIONS = {
    "sigmoid": (lambda x: jax.nn.sigmoid(x),
                lambda x: jax.nn.sigmoid(x)*(1-jax.nn.sigmoid(x))),
    "tanh":    (lambda x: jax.nn.tanh(x),
                lambda x: 1 - jax.nn.tanh(x)**2),
}


def get_LUT_unique(f,degree_lut,beta_f,t):
    # Test polynomial of the classical PBS: f on the degree_lut points of
    # [-t/4, t/4[. For EBS, degree_lut = N_ext = 2^nu N.
    x_index = jnp.arange(-t/4,t/4,t/(2*degree_lut))
    f_lut = jnp.round(
            beta_f*f(x_index)
        )
    mask = jnp.zeros(degree_lut)
    masked = coef_rotation(f_lut,-degree_lut//2)
    return mask, masked


def main(params, nu, function):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]
    # The ExtBlindRotate of schemes/ebs.py only supports the standard CMUX.
    assert collapse == 1, "EBS assumes collapse = 1 (CMUX)"

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]

    t = dict_params["t"]
    q = dict_params["q"]
    N = dict_params_lut["degree"]
    N_ext = ebs_degree(N, nu)
    n = dict_params_ks_LWE["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]

    f, f_prime = FUNCTIONS[function]
    key = params["key"]

    n_test = 10000
    batch_size = 400
    n_run = n_test//batch_size
    delta = 5e-2
    M = (quad(lambda x: float(f_prime(x))**2, -1+delta, 1-delta)[0]/(2-2*delta))**0.5

    # LUT in dimension N_ext; the BSK stays in dimension N.
    encrypted_LUT = get_LUT_unique(f,N_ext,beta_f,t)
    noise = []
    times = []
    for k in range(n_run):
        # One distinct PRNG key per use (see pbs_precis).
        key, key_bs, key_enc = jax.random.split(key, 3)

        sk_bsk = np.random.choice([0.,1.],size=(n))
        sk_lut = np.random.choice([0.,1.],(N,))

        bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                          dict_params, dict_params_lut, dict_params_ks_LWE,
                                                          collapse)
        np.random.seed(k)
        m = np.random.uniform(-1+delta,1-delta,(batch_size))
        f_m = f(m)

        c_lwe = vmap(encrypt_LWE,(0,None,None,0))(jnp.round(m*beta_x),sk_lut,dict_params,
                                                   jax.random.split(key_enc, batch_size))

        c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
        jax.block_until_ready((c_lwe_ks, bsk))
        start = time.perf_counter()
        c_out = vmap(ebs_bootstrapping,(0,None,None,None,None,None,None,None))(
            c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, nu)
        jax.block_until_ready(c_out)
        if k != 0:
            times.append(time.perf_counter() - start)

        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        noise.append(np.asarray(f_m).flatten() - np.asarray(f_m_estim).flatten())

    noise = np.concatenate(noise)
    # Modulus switch error on the torus, rounding in Z_{2 N_ext}:
    #   sigma_u^2 = 1/(12 (2 N_ext)^2), binary s -> sigma_u^2 (n/2 + 1),
    # i.e. 4^nu times less than at N (Proposition 2 of ebs.pdf), propagated by f'
    # (RMS M) and brought back to units of x by t.
    var_u = 1/(12*(2*N_ext)**2)
    var_ms = var_u*(n/2 + 1)
    std_ms = M*t*var_ms**0.5
    # Blind rotate noise unchanged: each external product is in dimension N.
    std_br = t*blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)**0.5/q
    std_tot = (std_ms**2 + std_br**2)**0.5

    print_header("Extended bootstrapping (pbs_ebs)", function, n=n, N=f"2^{int(np.log2(N))}",
                 nu=nu, N_ext=f"2^{int(np.log2(N_ext))}")
    print_noise(float(np.std(noise)), std_tot)
    print_latency([("PBS", times)], batch_size)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--nu", type=int, default=1,
                        help="extension factor: blind rotate in dimension 2^nu N")
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="sigmoid")
    args = parser.parse_args()
    main(build_params(args), args.nu, args.function)
