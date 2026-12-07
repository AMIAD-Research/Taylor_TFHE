from schemes.polynomial_jax import centered_mod,  GLEV_polynomial, decomposition, dot_split, tensordot_split, split_hi_lo, recombine_split, SPLIT
from schemes.text_jax import gadget_product, sum_ciphertext_ciphertext, blind_rotate, sample_extract
from schemes.format import Ciphertext,Plaintext,RGSW
import jax.numpy as jnp
from functools import partial
import numpy as np
from typing import Tuple
import jax
from jax import vmap


def encrypt_LWE(m:Plaintext, sk:jnp.ndarray,dict_params:dict,key:jnp.ndarray)->Ciphertext:
    """Computes the LWE encryption of a plaintext m with the secret key sk

    Args:
        m (Plaintext): Message to encrypt
        sk (Plaintext): Secret key
        dict_params (dict): Dictionary gathering the encryption hyper-parameters

    Returns:
        Ciphertext: Encrypted message
    """
    # The mask has the dimension of the key (not dict_params["degree"]): otherwise
    # encrypting under sk_lut with degree != degree_lut crashes in dot_split.
    N = sk.shape[-1]
    q = dict_params["q"]
    sigma = dict_params["sigma"]
    # Separate keys for the mask and the noise: randint splits its key internally,
    # and normal(key) would draw from bits shared with those subkeys.
    key_a, key_e = jax.random.split(key)
    public_key = jax.random.randint(key_a,N,-q/2,q/2)*1.
    #public_key = jax.random.uniform(key,N,dtype=jnp.float32,minval=-.5,maxval=.5)*q
    # Rounded Gaussian of std sigma (rounding *after* scaling, as in RLWE_jax.encrypt).
    e = jnp.round(jax.random.normal(key_e,1)*sigma)
    #We compute the ciphertext B, but we don't want to get the gradient of this operation
    # public_key is of the order of q: the raw dot product reaches 2**68 and
    # its float64 rounding (~2**20) would exceed sigma. We split high/low.
    product = dot_split(public_key,sk,q)
    b = centered_mod(centered_mod(product + jax.lax.stop_gradient(m),q) + e,q)
    return public_key,b


def decrypt_LWE_quantization(ciphertext:Ciphertext, sk:Plaintext, dict_params:dict, scale:float=None) ->Plaintext:
    
    t = dict_params["t"]
    q = dict_params["q"]
    if scale is None:
        scale = q/t
    public_key, b  = ciphertext[0],ciphertext[1]
    #with jax.default_matmul_precision("highest"):
    product = dot_split(public_key,sk,q)
    decrypted_plaintext = centered_mod(b-product,q)/scale
    return decrypted_plaintext


@partial(jax.jit, static_argnames=['q'])
def gadget_product_LWE(glev:Ciphertext, decomp:Plaintext,q:int)->Ciphertext:
    """Applies the product associated with the gadget decomposition.

    Args:
        glev (Ciphertext): GLEV ciphertext
        decomp (Plaintext): Plaintext decomposed in base beta
        q (int): Modulus of the ciphertext space
        degree (int): Degree of the glev polynomials

    Returns:
        Ciphertext: Result of the product (close to a dot product)
    """
    glev_public_key, glev_b = glev[0],glev[1]
    # glev is of the order of q: tensordot splits high/low.
    public_key_sum = tensordot_split(decomp,glev_public_key,q)

    b_sum = tensordot_split(decomp,glev_b,q)
    return public_key_sum,b_sum


def get_keyswitch_sk_LWE(new_sk:Plaintext, old_sk:Plaintext, dict_params:dict,key:jnp.ndarray,
                         chunk:int=4096):
    """KSK : (a (l, N_old, n), b (l, N_old, 1)).

    Generated in chunks of `chunk` coefficients of old_sk, written in place
    into the final KSK (same PRNG keys, same values): at N_old = 2^16, n = 1500,
    l_ks = 20, the KSK weighs 15.7 GB and its intermediates on top saturated the GPU.
    """
    beta = dict_params["beta_ks"]
    l = dict_params["l_ks"]
    q = dict_params["q"]
    glev_old_sk = GLEV_polynomial(old_sk, beta,l,q)
    key_glev = jax.random.split(key,(l,old_sk.shape[-1]))
    enc = vmap(vmap(encrypt_LWE,in_axes=(0,None,None,0)),in_axes=(0,None,None,0))
    N_old = old_sk.shape[-1]
    if N_old <= chunk:
        return enc(-glev_old_sk,new_sk,dict_params,key_glev)
    from schemes.RLWE_jax import update_slice_inplace
    a_out = jnp.zeros((l, N_old, new_sk.shape[-1]))
    b_out = jnp.zeros((l, N_old, 1))
    for c0 in range(0, N_old, chunk):
        c1 = min(c0 + chunk, N_old)
        a_c, b_c = enc(-glev_old_sk[:, c0:c1], new_sk, dict_params, key_glev[:, c0:c1])
        a_out = update_slice_inplace(a_out, a_c, (0, c0, 0))
        b_out = update_slice_inplace(b_out, b_c.reshape(l, c1 - c0, 1), (0, c0, 0))
        del a_c, b_c
    return a_out, b_out


def key_switch_LWE(key_switching_key:Ciphertext, ciphertext:Ciphertext,dict_params:dict )->Ciphertext:
    """Switches the key of an encrypted message

    Args:
        new_sk (Plaintext): New secret key to use
        ciphertext (Ciphertext): Message encrypted under the old secret key
        old_sk (Plaintext): Old secret key
        dict_params (dict): Dictionary gathering the encryption hyper-parameters

    Returns:
        _type_: _description_
    """
    beta = dict_params["beta_ks"]
    l = dict_params["l_ks"]
    q = dict_params["q"]
    public_key = ciphertext[0]
    b = ciphertext[1]

    decomposition_public_key = decomposition(public_key,beta,l,q)
    N_old = public_key.shape[-1]
    if N_old <= KS_CHUNK:
        ciphertext2 = gadget_product_LWE(key_switching_key,decomposition_public_key,q)
    else:
        ciphertext2 = gadget_product_LWE_chunked(key_switching_key,decomposition_public_key,q,KS_CHUNK)
    return centered_mod(ciphertext2[0],q),centered_mod(b+ciphertext2[1],q)


KS_CHUNK = 4096


def gadget_product_LWE_chunked(glev:Ciphertext, decomp:Plaintext, q:int, chunk:int)->Ciphertext:
    """gadget_product_LWE in chunks of `chunk` coefficients of the old key.

    tensordot_split splits the whole KSK into (hi, lo): 2 x 15.7 GB of
    temporaries at N_old = 2^16. Here the split is done per chunk; the
    partial sums hi and lo (integers, < 2^53) are accumulated then
    recombined only once, as in tensordot_split.
    """
    glev_public_key, glev_b = glev[0], glev[1]
    N_old = decomp.shape[-1]
    acc = None
    for c0 in range(0, N_old, chunk):
        c1 = min(c0 + chunk, N_old)
        d = decomp[:, c0:c1]
        parts = []
        for g in (glev_public_key, glev_b):
            hi, lo = split_hi_lo(g[:, c0:c1], SPLIT)
            parts.append((jnp.tensordot(d, hi), jnp.tensordot(d, lo)))
        acc = parts if acc is None else [(ah + ph, al + pl) for (ah, al), (ph, pl) in zip(acc, parts)]
    return tuple(recombine_split(h, lo, q, SPLIT) for h, lo in acc)