from schemes.polynomial_jax import centered_mod, fft_polynomial_multiply_split, GLEV_polynomial, decomposition
from schemes.text_jax import gadget_product, sum_ciphertext_ciphertext, blind_rotate, sample_extract, all_binary_vectors, rotate_ciphertext
from schemes.format import Ciphertext,Plaintext,RGSW
import jax.numpy as jnp
from functools import partial
import numpy as np
from typing import Tuple
import jax
from jax import vmap
import math
import time
#jax.config.update('jax_enable_x64', True)


    

    


def encrypt(m:Plaintext, sk:Plaintext,dict_params:dict,key:jnp.ndarray)->Ciphertext:
    """Encrypts a plaintext message

    Args:
        m (plaintext): plaintext of shape (K,1) with K an arbitrary integer

    Returns:
        torch.tensor: tensor of size (K,n+1). The first feature is the public key, the second is b
    """
    
    degree = dict_params["degree"]
    q = dict_params["q"]
    sigma = dict_params["sigma"]
    # Separate keys for the mask and the noise (see LWE_jax.encrypt_LWE).
    key_a, key_e = jax.random.split(key)
    public_key = jax.random.randint(key_a,degree,-q/2,q/2)*1.
    e = jnp.round(jax.random.normal(key_e,(degree,))*sigma)
    #We compute the ciphertext B, but we don't want to get the gradient of this operation
    # public_key is of the order of q: high/low split product, otherwise the
    # FFT error (~2**16 for N=2048) adds to the encryption noise.
    product = fft_polynomial_multiply_split(public_key,sk,q)
    b = centered_mod(centered_mod(product + m,q) + e,q)
    return public_key,b
    


 


def get_boostrapping_key_collapse(sk_poly:jnp.ndarray, sk_lwe:jnp.ndarray, dict_params:dict,key:jnp.ndarray,collapse:int,
                                  chunk:int=256)->RGSW:
    """Computes the bootstrapping key with collapse
    Args:
        sk (jnp.ndarray): Secret key
        polynomial (Plaintext): Plaintext to turn into RGSW
        dict_params (dict): Dictionary gathering the encryption hyper-parameters

    Returns:
        RGSW: _description_
    """
    l = dict_params["l_bs"]
    all_eq, left_key, right_key = _bsk_setup(sk_lwe, l, key, collapse)
    n_rows = all_eq.shape[-1]
    # Generated in chunks of rows, assembled on the host: the GPU peak no longer
    # depends on 2n (see get_bootstrapping_key_ordered).
    parts = [[[], []], [[], []]]
    for r0 in range(0, n_rows, chunk):
        r1 = min(r0 + chunk, n_rows)
        rows = _rgsw_rows(all_eq[r0:r1], left_key[r0:r1], right_key[r0:r1], sk_poly, dict_params)
        for side in range(2):
            for ab in range(2):
                parts[side][ab].append(np.asarray(rows[side][ab]))
    return tuple(tuple(jnp.asarray(np.concatenate(parts[side][ab], axis=0)) for ab in range(2))
                 for side in range(2))


def _bsk_setup(sk_lwe, l, key, collapse):
    """Indicators of the key combinations and PRNG keys of the BSK (2n x l
    for the left part, then the right)."""
    kronecker_matrix = all_binary_vectors(collapse)
    sk_lwe_compare = jnp.reshape(sk_lwe,(-1,collapse))
    eq = (sk_lwe_compare[:, None, :] == kronecker_matrix[None, :, :])
    all_eq = (jnp.all(eq, axis=-1)*1).flatten()
    # Independent branches for the left and right parts: deriving right_key from
    # left_key[0,0] made it collide with the subkeys used to encrypt left row (0,0).
    key_left, key_right = jax.random.split(key)
    left_key = jax.random.split(key_left,(all_eq.shape[-1],l))
    right_key = jax.random.split(key_right,(all_eq.shape[-1],l))
    return all_eq, left_key, right_key


def _rgsw_rows(all_eq, left_key, right_key, sk_poly, dict_params):
    """BSK rows for a chunk of indicators: RGSW(all_eq_i), in the
    form ((a_left, b_left), (a_right, b_right)), each (c, l, N)."""
    q = dict_params["q"]
    beta = dict_params["beta_bs"]
    l = dict_params["l_bs"]
    enc = vmap(vmap(encrypt,in_axes=(0,None,None,0)),in_axes=(0,None,None,0))
    ##Left part of RGSW
    matrix = jnp.matmul(
                        jnp.expand_dims(all_eq,1),jnp.expand_dims(-sk_poly,0))
    left_part_rgsw_encrypted = centered_mod(
                    vmap(GLEV_polynomial,in_axes=(0,None,None,None))(matrix,beta,l,q),q
    )
    left_part_rgsw = enc(left_part_rgsw_encrypted,sk_poly,dict_params,left_key)
    ##Right part of RGSW
    poly = jnp.zeros((all_eq.shape[-1],sk_poly.shape[-1]))
    poly = poly.at[:,0].set(all_eq)
    right_part_rgsw_encrypted = centered_mod(
                    vmap(GLEV_polynomial,in_axes=(0,None,None,None))(poly,beta,l,q),q
    )
    right_part_rgsw = enc(right_part_rgsw_encrypted,sk_poly,dict_params,right_key)
    return left_part_rgsw,right_part_rgsw


def get_bootstrapping_key_ordered(sk_poly:jnp.ndarray, sk_lwe:jnp.ndarray, dict_params:dict,
                                  key:jnp.ndarray, collapse:int, chunk:int=256,
                                  layout:str="scan")->jnp.ndarray:
    """BSK generated in chunks and written in place in its final layout.

    layout = "scan" (default): (n/m, 2 [a/b], l, 2 [left/right], 2^m, N),
        the order traversed by the scan of multiply_seq_monomial: the blind rotate
        no longer needs to transpose the BSK (17.6 GB copy + autotuning at N = 2^16).
    layout = "legacy": (2 [a/b], 2 [left/right], l, 2n, N), i.e.
        jnp.permute_dims(jnp.array(get_boostrapping_key_collapse(...)), [1,0,3,2,4]).
    Bit-for-bit identical values to get_boostrapping_key_collapse.

    GPU peak ~ BSK + one chunk (17.6 GB + ~7 GB at N = 2^16, n = 1500,
    chunk = 256) instead of ~3 copies + intermediates.
    """
    l = dict_params["l_bs"]
    N = sk_poly.shape[-1]
    m = 2**collapse
    all_eq, left_key, right_key = _bsk_setup(sk_lwe, l, key, collapse)
    n_rows = all_eq.shape[-1]
    chunk = max(m, chunk - chunk % m)          # chunks aligned on the collapse blocks
    if layout == "scan":
        out = jnp.zeros((n_rows//m, 2, l, 2, m, N))
    elif layout == "legacy":
        out = jnp.zeros((2, 2, l, n_rows, N))
    else:
        raise ValueError(f"unknown layout: {layout}")
    for r0 in range(0, n_rows, chunk):
        r1 = min(r0 + chunk, n_rows)
        (la, lb), (ra, rb) = _rgsw_rows(all_eq[r0:r1], left_key[r0:r1], right_key[r0:r1],
                                        sk_poly, dict_params)
        if layout == "scan":
            # (c, l, N) -> (c/m, l, m, N), then (c/m, 2 [a/b], l, 2 [g/d], m, N)
            blk = lambda x: jnp.permute_dims(x.reshape((r1 - r0)//m, m, l, N), (0, 2, 1, 3))
            piece = jnp.stack([jnp.stack([blk(la), blk(ra)], axis=2),
                               jnp.stack([blk(lb), blk(rb)], axis=2)], axis=1)
            out = update_slice_inplace(out, piece, (r0//m, 0, 0, 0, 0, 0))
        else:
            # (c, l, N) -> (2 [a/b], 2 [g/d], l, c, N)
            piece = jnp.permute_dims(jnp.stack([jnp.stack([la, ra]), jnp.stack([lb, rb])]),
                                     (0, 1, 3, 2, 4))
            out = update_slice_inplace(out, piece, (0, 0, 0, r0, 0))
        del la, lb, ra, rb, piece
    return out


@partial(jax.jit, donate_argnums=0)
def update_slice_inplace(buf, piece, start):
    """buf[start:start+piece.shape] = piece, without copying buf (donation)."""
    return jax.lax.dynamic_update_slice(buf, piece, start)


@partial(jax.jit,static_argnames=['q','beta','l','degree','collapse','n_lut'])
def bootstrapping(lwe_ciphertext:Ciphertext,LUT:Ciphertext,BSK:RGSW,
                    q:int,beta:int,l:int,degree:int, collapse:int, n_lut:int=1):
    """Performs a functional bootstrapping on an LWE ciphertext

    Args:
        lwe_ciphertext (Ciphertext): LWE ciphertext
        LUT (Ciphertext): Look-Up Table. Encrypted polynomial of the look-up table function
        BSK (RGSW): Bootstrapping key
        q (int): input modulus of the encrypted LWE message
        degree (int): Degree of the LUT polynomial
        beta (int): Decomposition base
        l (int): Power, with beta**l=q for a perfect decomposition

    Returns:
        lwe_ciphertext(Ciphertext): Ciphertext encrypting the image of the input LWE message by the LUT function
    """

    ctMS = lwe_ciphertext
    rotation = blind_rotate(ctMS, LUT, BSK, q, beta, l, degree, collapse, n_lut)
    if n_lut== 1:
        return sample_extract(rotation,0)
    else:
        return rotation
        


