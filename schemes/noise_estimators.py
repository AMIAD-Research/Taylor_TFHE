import numpy as np
import jax.numpy as jnp
from schemes.polynomial_jax import  fft_polynomial_multiply_split, dot_split, centered_mod
from schemes.format import Ciphertext,Plaintext,RGSW


def key_switch_noise(var_input:float,dict_params:dict,mean_sk:float,var_sk:float,var_ksk:float):
    """This function compute the estimator of the variance of the noise for the key switch operation

    Args:
        var_input (float): Variance of the input of the key switch
        dict_params (dict): dictionary gathering all the relevants informations of the scheme
        mean_sk (float): expectation of the secret key
        var_sk (float): variance of the secret key
        var_ksk (float): variance of the key switching key

    Returns:
        float: Estimate of the variance of the output of the key switch
    """
    q = dict_params["q"]
    beta = dict_params["beta_ks"]
    l = dict_params["l_ks"]
    n = dict_params["degree"]
    var = var_input + n*(q**2)*(var_sk+mean_sk**2)/(12*(beta**(2*l))) + n*l*var_ksk*(beta**2+2)/12 + n**2*l*beta**2*(2**11*q/2**64)**2/12
    return var


def blind_rotate_noise(degree_lwe:float, degree_lut:float, m:float, beta:float, l:float, q:float, var_bsk:float):
    """This function computes the variance of the noise after the blind rotate

    Args:
        degree_lwe (float): degree of the lwe ciphertext
        degree_lut (float): degree of the LUT
        m (float): Collapse
        beta (float): beta
        l (float): l
        q (float): modulus of the ciphertext
        var_bsk (float): Variance of the noise of the bootstrapping key

    Returns:
        _type_: _description_
    """
    #breakpoint()
    decomp_noise = degree_lut*q**2*beta**(-2*l)/24
    bsk_noise = 2*degree_lut*l*(beta**2)*var_bsk/12
    if m == 1:
        # Standard CMUX: a single RGSW(s_i) per step; the decomposition error
        # only appears if s_i = 1 (E[s_i] = 1/2)
        return degree_lwe*(decomp_noise/2 + bsk_noise)
    # Collapse: n/m steps, sum of 2**m RGSW (each of variance var_bsk) per step
    return (degree_lwe/m)*(decomp_noise + 2**m*bsk_noise) #+ (degree_lwe/m)*degree_lut**2*l*beta**2*(2**11*q/2**64)**2/12


