import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '3')
import json
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import copy

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import get_best_rho, build_params, get_parser, get_differences, get_exact_solution, get_differences_many_lut, prepare_bootstrapping
import matplotlib.pyplot as plt

from schemes.RLWE_jax import get_boostrapping_key_collapse, bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE, get_keyswitch_sk_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation, centered_mod
from schemes.text_jax import sample_extract, multiply_ciphertext_RGSW, all_binary_vectors
from schemes.noise_estimators import blind_rotate_noise
from schemes.BS_precis import  correction, correction_many_lut
from jax import vmap
import numpy as np
from scipy.integrate import quad
import math

jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
    #'--xla_gpu_enable_latency_hiding_scheduler=true '
)
os.environ["JAX_ENABLE_PGLE"] = 'True'






def get_LUT_unique(f,degree_lut,beta_f,t):
    x_index = jnp.arange(-t/4,t/4,t/(2*degree_lut))
    f_lut = jnp.round(
            beta_f*f(x_index)
        )
    mask = jnp.zeros(degree_lut)
    masked = f_lut
    masked = coef_rotation(masked,-degree_lut//2)
    return mask, masked


    






def main(params):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    
    degree_lut = params["dict_params_lut"]["degree"]
    n_keyswitch_bootstrapping = dict_params_ks_LWE["degree"]
    

    t = dict_params["t"]


    def f(x):
        return x**2 
    def f_prime(x):
        return 2*x 

    key = params["key"]







    





    ###Bootstrapping rotation





    

    
    n_test = 3000
    batch_size = 300
    n_run = n_test//batch_size
    
    

    


    
    delta = 5e-2
    gamma = 2/t
    M = (gamma*quad(lambda x:f_prime(x)**2,-t/4,t/4)[0])**0.5 + 1e-6
    
    encrypted_LUT = get_LUT_unique(f,degree_lut,beta_f,t)
    error = 0
    noise = []
    for k in range(n_run):
        ##keys def
        ###Bootstrapping keys
        # One PRNG key per use (see pbs_precis.py): c_plus and c_minus used to be
        # encrypted with the same keys, i.e. the same masks and noises.
        key, key_bs, key_plus, key_minus = jax.random.split(key, 4)
        


        sk_bsk = np.random.choice([0.,1.],size=(n_keyswitch_bootstrapping))
        sk_lut = np.random.choice([0.,1.],(dict_params_lut["degree"],))

        bsk_nf, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                                    dict_params, dict_params_lut, dict_params_ks_LWE,
                                                                    collapse)
        
        bsk_ordered = bsk_nf
        np.random.seed(k)
        m1 = np.random.uniform(-1+delta,1-delta,(batch_size))
        m2 = np.random.uniform(-1+delta,1-delta,(batch_size))
        f_m = m1 * m2
        c_plus = vmap(encrypt_LWE,(0,None,None,0))(jnp.round((m1+m2)*beta_x/2),sk_lut,dict_params,jax.random.split(key_plus, batch_size)) ## Encrypt the same initial coordinates several times to average the noise
        c_minus = vmap(encrypt_LWE,(0,None,None,0))(jnp.round((m1-m2)*beta_x/2),sk_lut,dict_params,jax.random.split(key_minus, batch_size))
        c_plus_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_plus, dict_params_ks_LWE)
        c_minus_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_minus, dict_params_ks_LWE)

        c_plus_out = vmap(bootstrapping,(0,None,None,None,None,None,None,None))(c_plus_ks, encrypted_LUT , bsk_ordered, dict_params_lut["q"],dict_params_lut["beta_bs"],dict_params_lut["l_bs"],
                                                                                         dict_params_lut["degree"],collapse)
        
        c_minus_out = vmap(bootstrapping,(0,None,None,None,None,None,None,None))(c_minus_ks, encrypted_LUT , bsk_ordered, dict_params_lut["q"],dict_params_lut["beta_bs"],dict_params_lut["l_bs"],
                                                                                         dict_params_lut["degree"],collapse)
        
        c_out = [
            centered_mod(c_plus_out[0] - c_minus_out[0], dict_params["q"]),
            centered_mod(c_plus_out[1] - c_minus_out[1], dict_params["q"])
        ]
        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        
        error += np.abs(f_m.flatten() - f_m_estim.flatten()).sum()
        noise.append(f_m.flatten() - f_m_estim.flatten())
        
    
    noise = jnp.concat(noise)
    print(f"Empirical noise std : {jnp.std(noise)}")
    print(f"Log degree LUT : {math.log2(degree_lut)}") 



if __name__ == "__main__":
    args = get_parser().parse_args()
    params = build_params(args)
    main(params)


