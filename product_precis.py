import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '3')
import json
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import copy

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, get_differences, get_exact_solution, get_differences_many_lut, prepare_bootstrapping
import matplotlib.pyplot as plt

from schemes.RLWE_jax import get_boostrapping_key_collapse, bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE, get_keyswitch_sk_LWE
import jax.numpy as jnp
from schemes.polynomial_jax import jax_fourier, coef_rotation, centered_mod
from schemes.text_jax import sample_extract, multiply_ciphertext_RGSW, all_binary_vectors
from schemes.noise_estimators import blind_rotate_noise
from schemes.BS_precis import  correction, correction_many_lut, prepare_recover_key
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






def get_LUT(f,f_prime,degree_lut,beta_f,t,rho,f_second=None,var_e_ms=0.):
    # L2 LUT (f_second given): the entries of f include the truncation
    # bias mu_trunc(x0) = f''(x0) var_e_ms/2, as in pbs_precis.get_LUT.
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


    






def main(params, lut="L2"):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    dict_params_rgsw_clean = params["dict_params_rgsw_clean"]
    
    degree_lut = params["dict_params_lut"]["degree"]
    n_keyswitch_bootstrapping = dict_params_ks_LWE["degree"]
    l_rgsw = dict_params_rgsw_clean["l_bs"]
    beta_rgsw = dict_params_rgsw_clean["beta_bs"]
    l_bs = dict_params_lut["l_bs"]
    beta_bs = dict_params_lut["beta_bs"]

    sigma = dict_params["sigma"]
    sigma_lut = dict_params_lut["sigma"]

    t = dict_params["t"]
    q = dict_params["q"]


    def f(x):
        return x**2 
    def f_prime(x):
        return 2*x 
    def f_second(x):
        return 2.

    key = params["key"]







    





    ###Bootstrapping rotation





    

    
    n_test = 3000
    batch_size = 300
    n_run = n_test//batch_size
    
    

    
    epsilon_bs_theory = jnp.sqrt(blind_rotate_noise(n_keyswitch_bootstrapping, degree_lut, collapse, beta_bs, l_bs, q, sigma_lut**2))

    
    delta = 5e-2
    gamma = 2/t
    M = (gamma*quad(lambda x:f_prime(x)**2,-t/4,t/4)[0])**0.5 + 1e-6
    # (27) optimal rho, aligned with pbs_precis.py (variances brought back to the torus)
    sigma_rk = dict_params_rgsw_clean["sigma"]
    var_bs = epsilon_bs_theory**2/q**2
    S = var_bs + degree_lut/(24*beta_rgsw**(2*l_rgsw)) + l_rgsw*degree_lut*beta_rgsw**2*sigma_rk**2/(3*q**2)
    rho = int(round(float((M/(2*degree_lut))**0.5 * S**(-0.25))))
    print(f"Rho : {rho}")
    # (19) FHE noise of a corrected PBS, in units of f (see pbs_precis.py)
    var_fhe_19 = 4*var_bs + n_keyswitch_bootstrapping/2*(rho**2/12 + 1)*S + n_keyswitch_bootstrapping/24*(M/(2*degree_lut*rho))**2
    estimated_noise = t*var_fhe_19**0.5
    # (14) standard deviation of the modulus switch error, in units of x
    std_e_ms = t*(n_keyswitch_bootstrapping/24)**0.5/degree_lut
    if lut == "L2":
        encrypted_LUT = get_LUT(f,f_prime,degree_lut,beta_f,t,rho,f_second,std_e_ms**2)
    else:
        encrypted_LUT = get_LUT(f,f_prime,degree_lut,beta_f,t,rho)
    error = 0
    noise = []
    noise_dl = []
    for k in range(n_run):
        ##keys def
        ###Bootstrapping keys
        # One distinct PRNG key per use (see pbs_precis.py): with
        # jax_threefry_partitionable, reusing a key reuses masks and noises.
        key, key_bs, key_rk, key_plus, key_minus = jax.random.split(key, 5)

        np.random.seed(k)
        sk_bsk = np.random.choice([0.,1.],size=(n_keyswitch_bootstrapping))
        sk_lut = np.random.choice([0.,1.],(dict_params_lut["degree"],))

        bsk_nf, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                                    dict_params, dict_params_lut, dict_params_ks_LWE,
                                                                    collapse)
        
        bsk_ordered = bsk_nf
        
        recover_key = get_boostrapping_key_collapse(sk_lut,sk_bsk,dict_params_rgsw_clean,key_rk,collapse)
        recover_key = prepare_recover_key(recover_key, n_keyswitch_bootstrapping, collapse, l_rgsw, degree_lut)

        m1 = np.random.uniform(-1+delta,1-delta,(batch_size))
        m2 = np.random.uniform(-1+delta,1-delta,(batch_size))
        f_m = m1 * m2
        c_plus = vmap(encrypt_LWE,(0,None,None,0))(jnp.round((m1+m2)*beta_x/2),sk_lut,dict_params,
                                                    jax.random.split(key_plus, batch_size))
        c_minus = vmap(encrypt_LWE,(0,None,None,0))(jnp.round((m1-m2)*beta_x/2),sk_lut,dict_params,
                                                     jax.random.split(key_minus, batch_size))
        c_plus_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_plus, dict_params_ks_LWE)
        c_minus_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_minus, dict_params_ks_LWE)

        c_plus_poly = vmap(bootstrapping,(0,None,None,None,None,None,None,None,None))(c_plus_ks, encrypted_LUT , bsk_ordered, dict_params_lut["q"],dict_params_lut["beta_bs"],dict_params_lut["l_bs"],
                                                                                         dict_params_lut["degree"],collapse,2)
        c_plus_x0 = vmap(sample_extract,(0,None))(c_plus_poly,0)
        
        diff_a_plus, diff_b_plus = vmap(get_differences, (0,0,None,None,None,None,None))(c_plus_ks[0], c_plus_ks[1], n_keyswitch_bootstrapping, degree_lut, q, collapse, int(rho))
        correction_global = vmap(correction,(0,0,0,None,None,None,None,None))(diff_a_plus, diff_b_plus, c_plus_poly, recover_key, degree_lut, q, beta_rgsw, l_rgsw)
        diff_a_many_lut, diff_b_many_lut = vmap(get_differences_many_lut, (0,0,None,None,None,None))(c_plus_ks[0], c_plus_ks[1], n_keyswitch_bootstrapping, degree_lut, q, collapse)
        correction_ml = vmap(correction_many_lut,(0,0,0,None,None,None,None,None))(diff_a_many_lut, diff_b_many_lut, c_plus_poly, recover_key, degree_lut, q, beta_rgsw, l_rgsw)

            
        c_plus_out = [centered_mod(2*c_plus_x0[0] + correction_global[0] +  correction_ml[0] ,q),
                        centered_mod(2*c_plus_x0[1] + correction_global[1] +  correction_ml[1],q)]
        
        
        
        c_minus_poly = vmap(bootstrapping,(0,None,None,None,None,None,None,None,None))(c_minus_ks, encrypted_LUT , bsk_ordered, dict_params_lut["q"],dict_params_lut["beta_bs"],dict_params_lut["l_bs"],
                                                                                         dict_params_lut["degree"],collapse,2)
        c_minus_x0 = vmap(sample_extract,(0,None))(c_minus_poly,0)
        
        diff_a_minus, diff_b_minus = vmap(get_differences, (0,0,None,None,None,None,None))(c_minus_ks[0], c_minus_ks[1], n_keyswitch_bootstrapping, degree_lut, q, collapse, int(rho))
        correction_global = vmap(correction,(0,0,0,None,None,None,None,None))(diff_a_minus, diff_b_minus, c_minus_poly, recover_key, degree_lut, q, beta_rgsw, l_rgsw)
        diff_a_many_lut, diff_b_many_lut = vmap(get_differences_many_lut, (0,0,None,None,None,None))(c_minus_ks[0], c_minus_ks[1], n_keyswitch_bootstrapping, degree_lut, q, collapse)
        correction_ml = vmap(correction_many_lut,(0,0,0,None,None,None,None,None))(diff_a_many_lut, diff_b_many_lut, c_minus_poly, recover_key, degree_lut, q, beta_rgsw, l_rgsw)

            
        c_minus_out = [centered_mod(2*c_minus_x0[0] + correction_global[0] +  correction_ml[0] ,q),
                        centered_mod(2*c_minus_x0[1] + correction_global[1] +  correction_ml[1],q)]
        
        

        
        
        c_out = [
            centered_mod(c_plus_out[0] - c_minus_out[0], dict_params["q"]),
            centered_mod(c_plus_out[1] - c_minus_out[1], dict_params["q"])
        ]
        f_m_estim = vmap(decrypt_LWE_quantization,(0,None,None,None))(c_out,sk_lut,dict_params,beta_f)
        
        error += np.abs(f_m.flatten() - f_m_estim.flatten()).sum()
        noise.append(f_m.flatten() - f_m_estim.flatten())
        # Taylor remainder of the linear correction, simulated on the actual
        # inputs of the two PBS (x+ = (m1+m2)/2, x- = (m1-m2)/2), with
        # independent e_MS.
        def taylor_rest(x):
            e = np.random.normal(0,1,(batch_size))*std_e_ms
            return f(x) - f(x+e) + e*f_prime(x+e)
        noise_dl.append(taylor_rest((m1+m2)/2) - taylor_rest((m1-m2)/2))
    
    noise = jnp.concat(noise)
    noise_dl = jnp.concat(noise_dl)
    print(f"LUT : {lut}")
    print(f"Empirical noise mean : {jnp.mean(noise)}  (standard error {jnp.std(noise)/len(noise)**0.5})")
    print(f"Empirical MAE : {jnp.mean(jnp.abs(noise))}")
    print(f"Empirical noise std : {jnp.std(noise)}")
    print(f"Theoretical noise : {(2*estimated_noise**2 + jnp.var(noise_dl))**0.5}")
    print(f"Log degree LUT : {math.log2(degree_lut)}")



if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--lut", choices=["L2", "classical"], default="L2")
    args = parser.parse_args()
    params = build_params(args)
    main(params, args.lut)


