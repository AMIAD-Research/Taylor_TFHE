import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, get_differences, get_exact_solution, get_differences_many_lut, prepare_bootstrapping

from schemes.RLWE_jax import get_boostrapping_key_collapse, bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation, centered_mod
from schemes.text_jax import sample_extract
from schemes.noise_estimators import blind_rotate_noise
from schemes.BS_precis import get_LUT, correction, correction_many_lut, prepare_recover_key
from jax import vmap
import numpy as np
from scipy.integrate import quad

jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
)
os.environ["JAX_ENABLE_PGLE"] = 'True'


def main(params):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]
    assert collapse == 1, "the paper's formulas assume collapse = 1"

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
    h = params["h"]

    def g(x,t):
        return jnp.cos(t) - x**3

    # RK2 increment (midpoint): y_{n+1} = y_n + f(y_n, t_n)
    def f(x,t):
        k1 = h*g(x,t)
        k2 = h*g(x+k1/2,t+h/2)
        return k2

    f_prime = jax.grad(f, argnums=0)
    f_second = jax.grad(f_prime, argnums=0)
    # Var(e_MS) in units of x: e_MS = (e_R + e_ML)/(2N) on the torus, (20).
    var_e = t**2*n/(24*N**2)

    # Common term of (19), (27), (28) on the torus, independent of the time step.
    # (11): the code encrypts 2^collapse RGSW per key bit, hence blind_rotate_noise.
    var_bs = blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2
    S = var_bs + N/(24*beta_rk**(2*l_rk)) + l_rk*N*beta_rk**2*sigma_rk**2/(3*q**2)

    key = params["key"]

    ###Bootstrapping keys
    # One distinct PRNG key per use: with jax_threefry_partitionable,
    # split(key, shape) shares its first subkeys with split(key),
    # so passing the same key to two generations reuses masks and noises.
    key, key_bs, key_rk = jax.random.split(key, 3)
    sk_bsk = np.random.choice([0.,1.],size=(n))
    sk_lut = np.random.choice([0.,1.],(N,))

    bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                      dict_params, dict_params_lut, dict_params_ks_LWE,
                                                      collapse)

    recover_key = get_boostrapping_key_collapse(sk_lut,sk_bsk,dict_params_rgsw_clean,key_rk,collapse)
    recover_key = prepare_recover_key(recover_key, n, collapse, l_rk, N)

    ###Bootstrapping rotation

    n_test = 300
    batch_size = 300
    n_run = n_test//batch_size
    T = params["T"]
    t_max = int(T/h)

    x0 = params["x0"]
    exact_solution = get_exact_solution(T,h,x0)
    x = x0
    li_x_plain = [x0]
    cipher_x = np.zeros((t_max,n_run,batch_size))
    cipher_x[0] = x0

    for k in range(n_run):
        key, key_enc = jax.random.split(key)
        ## Encrypt the same initial coordinates several times to average the noise
        c_lwe = vmap(encrypt_LWE,(None,None,None,0))(jnp.round(x0*beta_x),sk_lut,dict_params,
                                                      jax.random.split(key_enc, batch_size))

        for i in range(t_max-1):
            if k==0:
                x += f(x,i*h)
                li_x_plain.append(x)

            # (27) optimal rho, with f'(x) replaced by its RMS value over
            # [-t/4, t/4] (Remark 2). rho >= 1: the LUT divides by rho.
            M = (quad(lambda y: float(f_prime(y,i*h))**2, -t/4, t/4)[0]/(t/2))**0.5
            rho = max(1, int(round((M/(2*N))**0.5 * S**(-0.25))))

            ##LUT definition
            encrypted_LUT = get_LUT(f,f_prime,i*h,N,beta_f,t,rho,f_second,var_e)
            c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
            boot_poly = vmap(bootstrapping,(0,None,None,None,None,None,None,None,None))(
                c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse, 2)

            # Algorithm 1, lines 3 to 13
            k2 = vmap(sample_extract,(0,None))(boot_poly,0)
            diff_a, diff_b = vmap(get_differences, (0,0,None,None,None,None,None))(c_lwe_ks[0], c_lwe_ks[1], n, N, q, collapse, rho)
            correction_global = vmap(correction,(0,0,0,None,None,None,None,None))(diff_a, diff_b, boot_poly, recover_key, N, q, beta_rk, l_rk)
            diff_a_ml, diff_b_ml = vmap(get_differences_many_lut, (0,0,None,None,None,None))(c_lwe_ks[0], c_lwe_ks[1], n, N, q, collapse)
            correction_ml = vmap(correction_many_lut,(0,0,0,None,None,None,None,None))(diff_a_ml, diff_b_ml, boot_poly, recover_key, N, q, beta_rk, l_rk)

            if rho > 1:
                c_lwe = [centered_mod(c_lwe[0] + 2*k2[0] + correction_global[0] + correction_ml[0],q),
                         centered_mod(c_lwe[1] + 2*k2[1] + correction_global[1] + correction_ml[1],q)]
            else:
                c_lwe = [centered_mod(c_lwe[0] + 2*k2[0] + correction_ml[0],q),
                         centered_mod(c_lwe[1] + 2*k2[1] + correction_ml[1],q)]

            new_x_cipher = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_lwe,sk_lut,dict_params,beta_f)
            error = np.abs(x - new_x_cipher).mean()
            print(f"Error {i} : {error}  (rho = {rho})")
            cipher_x[i+1,k] = np.asarray(new_x_cipher).flatten()

    plain_x = np.array(li_x_plain)
    cipher_x_all = np.copy(cipher_x)
    plain_error = np.abs(plain_x[:,None,None] - cipher_x_all).mean()

    print(f"Constant h : {h}")
    print(f"Mean error plain: {plain_error.mean()}")

    np.savez_compressed(
    'solutions/RK2_precis.npz',
    Exact=exact_solution,
    Plain=plain_x,
    Cipher=cipher_x_all
    )


if __name__ == "__main__":
    args = get_parser().parse_args()
    params = build_params(args)
    main(params)
