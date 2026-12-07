import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, get_exact_solution, prepare_bootstrapping

from schemes.RLWE_jax import bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation, centered_mod
from schemes.BS_precis import get_LUT_unique
from jax import vmap
import numpy as np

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

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]

    t = dict_params["t"]
    q = dict_params["q"]
    n = dict_params_ks_LWE["degree"]
    N = dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    h = params["h"]

    def g(x,t):
        return np.cos(t) - x**3

    # RK2 increment (midpoint): y_{n+1} = y_n + f(y_n, t_n)
    def f(x,t):
        k1 = h*g(x,t)
        k2 = h*g(x+k1/2,t+h/2)
        return k2

    key = params["key"]

    ###Bootstrapping keys
    # One distinct PRNG key per use: with jax_threefry_partitionable,
    # split(key, shape) shares its first subkeys with split(key),
    # so passing the same key to two generations reuses masks and noises.
    key, key_bs = jax.random.split(key)
    sk_bsk = np.random.choice([0.,1.],size=(n))
    sk_lut = np.random.choice([0.,1.],(N,))

    bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                      dict_params, dict_params_lut, dict_params_ks_LWE,
                                                      collapse)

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

            ##LUT definition
            encrypted_LUT = get_LUT_unique(f,i*h,N,beta_f,t)
            c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
            k2 = vmap(bootstrapping,(0,None,None,None,None,None,None,None))(
                c_lwe_ks, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse)

            c_lwe = [centered_mod(c_lwe[0] + k2[0],q),
                     centered_mod(c_lwe[1] + k2[1],q)]

            new_x_cipher = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_lwe,sk_lut,dict_params,beta_f)
            error = np.abs(x - new_x_cipher).mean()
            print(f"Error {i} : {error}")
            cipher_x[i+1,k] = np.asarray(new_x_cipher).flatten()

    plain_x = np.array(li_x_plain)
    cipher_x_all = np.copy(cipher_x)
    plain_error = np.abs(plain_x[:,None,None] - cipher_x_all).mean()

    print(f"Constant h : {h}")
    print(f"Mean error plain: {plain_error.mean()}")

    np.savez_compressed(
    'solutions/RK2_init.npz',
    Exact=exact_solution,
    Plain=plain_x,
    Cipher=cipher_x_all
    )


if __name__ == "__main__":
    args = get_parser().parse_args()
    params = build_params(args)
    main(params)
