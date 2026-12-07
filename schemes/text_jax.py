import jax
from jax import vmap
import jax.numpy as jnp
from typing import Tuple
from schemes.format import Ciphertext,Plaintext,RGSW
from schemes.polynomial_jax import decomposition, GLEV_polynomial, centered_mod, coef_rotation, fft_product_twice, partial_fft_product, jax_inversefourier, jax_fourier, split_hi_lo, recombine_split, SPLIT
from functools import partial
import math
import os
import numpy as np


# TEST: blind rotate algorithm ("cmux" by default, "step" = old step)
# BLIND_ROTATE = os.environ.get("BLIND_ROTATE", "cmux")
#jax.config.update('jax_enable_x64', True)


@partial(jax.jit, static_argnames=['q','modulo'])
def sum_ciphertext_ciphertext(ciphertext1:Ciphertext, ciphertext2:Ciphertext,q:int,modulo=True)->Ciphertext:
    """Computes the sum of two ciphertexts.

    Args:
        ciphertext1 (Ciphertext): Ciphertext1
        ciphertext2 (Ciphertext): Ciphertext2
        q (int): Modulus of the ciphertext space

    Returns:
        Ciphertext: Ciphertext1+ciphertext2
    """
    if modulo:
        return centered_mod(ciphertext1[0]+ciphertext2[0],q),centered_mod(ciphertext1[1]+ciphertext2[1],q)
    else:
        return ciphertext1[0]+ciphertext2[0], ciphertext1[1]+ciphertext2[1]


@partial(jax.jit, static_argnames=['degree','stay_fft','ciphertext_fft'])
def multiply_plaintext_ciphertext(plaintext:Plaintext,ciphertext:Ciphertext,degree:int, stay_fft:bool=False, ciphertext_fft:bool=False)->Ciphertext:
    """Multiplication of a ciphertext by a plaintext.

    Args:
        plaintext (Plaintext): Plaintext message
        ciphertext (Ciphertext): Encrypted message
        degree (int): Polynomial degree

    Returns:
        Ciphertext: Encrypted message
    """
    public_key, b = ciphertext[0],ciphertext[1]
    if degree == 1:
        new_public_key = plaintext * public_key
        new_b = plaintext * b
    else:
        if ciphertext_fft:
            new_public_key, new_b = partial_fft_product(plaintext, public_key, b, stay_fft)
        else:
            new_public_key, new_b = fft_product_twice(plaintext, public_key, b, stay_fft)
    return new_public_key,new_b


@partial(jax.jit,static_argnames=['q','beta','l','degree','rgsw_fft'])
def multiply_ciphertext_RGSW(ciphertext:Ciphertext, RGSW:RGSW,
                                q:int,beta:int,l:int,degree:int, rgsw_fft:bool=False)->Ciphertext:
    """Multiplies a ciphertext by an RGSW and returns an RLWE ciphertext.

    Args:
        ciphertext (Ciphertext): RLWE ciphertext, RLWE(m1)
        RGSW (RGSW): RGSW ciphertext, RGSW(m2)
        q (int): Modulus of the ciphertext space
        beta (int): Decomposition base
        l (int): Maximum decomposition power
        degree (int): Polynomial degree

    Returns:
        Ciphertext: RLWE ciphertext RLWE(m1*m2)
    """
    cipher_stacked = jnp.stack(ciphertext)
    dec = vmap(decomposition,(0,None,None,None))(cipher_stacked, beta, l, q)
    
    decomp_public_key, decomp_b = dec
    encrypted_s_time_m_glev, encrypted_glev = RGSW
    public_key_times_GLEV_minus_square = gadget_product(encrypted_s_time_m_glev,decomp_public_key,degree,rgsw_fft)
    b_times_GLEV = gadget_product(encrypted_glev,decomp_b,degree,rgsw_fft)

    sum_ciphers = sum_ciphertext_ciphertext(b_times_GLEV,public_key_times_GLEV_minus_square,q)
    return sum_ciphers


@partial(jax.jit, static_argnames=['degree','glev_fft'])
def gadget_product(glev:Ciphertext, decomp:Plaintext,  degree:int, glev_fft:bool=False)->Ciphertext:
    """Applies the product associated with the gadget decomposition.

    Args:
        glev (Ciphertext): GLEV ciphertext
        decomp (Plaintext): Plaintext decomposed in base beta
        q (int): Modulus of the ciphertext space
        degree (int): Degree of the glev polynomials

    Returns:
        Ciphertext: Result of the product (close to a dot product)
    """
    product = jax.vmap(multiply_plaintext_ciphertext,in_axes=(0,0,None,None,None))(decomp, glev, degree, True, glev_fft)
    product = jnp.stack(product)
    product = jnp.sum(product,axis=1)
    public_key_sum, b_sum = vmap(jax_inversefourier,0)(product)
    return public_key_sum,b_sum


jax.jit
def sample_extract(ciphertext:Ciphertext,alpha):
    """Extracts a coefficient of an RLWE and returns the associated LWE

    Args:
        ciphertext (Ciphertext): Polynomial P encrypted as RLWE
        alpha (int): Index of the coefficient to extract from the polynomial

    Returns:
        Ciphertext: LWE corresponding to the encryption of P[index]
    """
    public_key,b = ciphertext[0],ciphertext[1]
    degree = public_key.shape[-1]
    j = jnp.arange(degree)
    src = jnp.where(j <= alpha, alpha - j, alpha - j + degree)
    sign = jnp.where(j <= alpha, 1, -1)
    extracted = jnp.take_along_axis(public_key,src,axis=-1)*sign
    return extracted,jnp.expand_dims(b[alpha],axis=-1)


@jax.jit
def rotate_ciphertext(ciphertext:Ciphertext,exponent:jnp.ndarray):
    """Applies a rotation to the ciphertext.

    Args:
        ciphertext (Ciphertext): RLWE ciphertext to which a phase shift is applied
        exponent (jnp.ndarray): Phase to apply to the ciphertext

    Returns:
        Ciphertext: RLWE ciphertext shifted by exponent
    """
    public_key, b = ciphertext[0],ciphertext[1]
    rotated_public_key = coef_rotation(public_key, exponent) ##Rotate the public key
    rotated_b = coef_rotation(b,exponent) ##Rotate polynomial B
    return rotated_public_key, rotated_b


@partial(jax.jit,static_argnames=['q','beta','l','degree','collapse','n_lut'])
def blind_rotate(ciphertext_lwe:Ciphertext, LUT:Ciphertext, BSK:Tuple[RGSW],
                 q:int,beta:int,l:int,degree:int,collapse:int, n_lut:int=1):
    """Performs a blind rotation, i.e. changes the phase of the polynomial without knowing the phase shift to apply.

    Args:
        ciphertext_lwe (Ciphertext): Encrypted message, corresponding to the LWE-encrypted phase
        LUT (Ciphertext): RLWE-encrypted Look-Up Table
        BSK (RGSW): Bootstrapping key
        q (int): Modulus of the ciphertext space
        beta (int): Decomposition base
        l (int): Maximum decomposition power
        degree (int): Degree of the Look-Up Table

    Returns:
        RLWE: Polynomial phase-shifted by the LWE ciphertext
    """
    public_key_lwe, b_lwe = ciphertext_lwe[0],ciphertext_lwe[1]

    b_lwe = (jnp.round(2*degree*b_lwe/(q*n_lut))*n_lut)%(2*degree)
    ct_out = rotate_ciphertext(LUT,-b_lwe)
    ct_out = multiply_seq_monomial(ct_out,public_key_lwe,BSK,q,beta,l,degree,collapse,n_lut) ## Shift by sum(a_i*s_i) without knowing the s_i
    return ct_out
    

@partial(jax.jit,static_argnames=['q','beta','l','degree','collapse','n_lut'])
def multiply_seq_monomial(ciphertext:Ciphertext,public_key:jnp.array,BSK:Tuple[RGSW],
                          q:int,beta:int,l:int,degree:int,collapse:int, n_lut:int=1)->Ciphertext:
    """Performs the sequential multiplication, in the encrypted domain, of M by X^{sum(a_i*s_i)}.

    Args:
        ciphertext (Ciphertext): RLWE ciphertext
        public_key (jnp.array): Public key corresponding to the a_i
        BSK (Tuple[RGSW]): Bootstrapping key corresponding to the RGSW-encrypted messages RGSW(s_i)
        q (int): Modulus of the ciphertext space
        beta (int): Decomposition base
        l (int): Maximum decomposition power
        degree (int): Degree of the ciphertext polynomials

    Returns:
        Ciphertext: Encrypted message phase-shifted by sum(a_i*s_i)
    """
    n = public_key.shape[-1]

    n_iter = n//collapse
    ct_init = jnp.stack(ciphertext) if isinstance(ciphertext, tuple) else ciphertext
    kronecker_matrix = all_binary_vectors(collapse)
    pk_reshaped = public_key.reshape(n_iter, collapse)
    all_rotations_val = jnp.dot(pk_reshaped, kronecker_matrix.T)
    all_rotations_indices = (jnp.round(2 * degree * all_rotations_val / (q*n_lut))*n_lut).astype(jnp.int32)%(2*degree)
    if BSK.ndim == 6:
        # BSK already in the scan order (get_bootstrapping_key_ordered, "scan"
        # layout): (n/m, 2, l, 2, 2^m, N), no transposition.
        bsk_reshaped = BSK
    else:
        bsk_array = BSK
        shape = list(bsk_array.shape)
        shape[3] = n_iter
        shape.insert(4, 2**collapse)
        bsk_reshaped = bsk_array.reshape(shape)
        bsk_reshaped = jnp.permute_dims(bsk_reshaped,(3,0,2,1,4,5))
    def step_cmux(ct_in, scan_input):
        # Standard CMUX (collapse == 1): ACC <- ACC + RGSW(s_i) x (X^{a_i}.ACC - ACC).
        # A single RGSW per step (the one for vector [1], i.e. RGSW(s_i)) instead of
        # the sum of the 2 rotated RGSW: the BSK noise is not doubled.
        bsk_chunk, rot_indices = scan_input
        rgsw_s = bsk_chunk[:, :, :, 1, :]
        rotated = jnp.stack(rotate_ciphertext(ct_in, rot_indices[1]))
        diff = centered_mod(rotated - ct_in, q)
        dec_fft = jax_fourier(decomposition(diff, beta, l, q))
        rgsw_hi, rgsw_lo = split_hi_lo(rgsw_s, SPLIT)
        prod_up = jnp.einsum('abcd, bcd -> ad', jax_fourier(rgsw_hi), dec_fft)
        prod_down = jnp.einsum('abcd, bcd -> ad', jax_fourier(rgsw_lo), dec_fft)
        ext = recombine_split(jax_inversefourier(prod_up),
                              jax_inversefourier(prod_down), q, SPLIT)
        return centered_mod(ct_in + ext, q), None


    def step(ct_in, scan_input):
    #     # carry is not used; set to None or any placeholder
        bsk_chunk, rot_indices = scan_input
        dec = decomposition(ct_in, beta, l, q)
        dec_fft = jax_fourier(dec)
        #breakpoint()

        # High/low split of the RGSW. The old version split at 2**25 then
        # recombined via `ifft(prod_up)*2**25 + ifft(prod_down)`: the sum was
        # done at a magnitude of ~2**79, which lost exactly the bits
        # the split was saving (measured error 2**28.4, i.e. the same
        # as without splitting). By reducing the high part modulo
        # q/SPLIT before rescaling it, the step becomes exact.
        # The split is done BEFORE summing the 2**collapse rotated RGSW:
        # summing first coefficients of ~2**63 reaches 2**64 in float64 (step
        # of 2**12), i.e. a rounding of std 2**8.6. On the A component, this
        # rounding is multiplied by S at decryption, which added ~2**30.5
        # of noise per step (+14 % on sigma_BS^2 for beta=2**12, sigma=2**15).
        # hi and lo stay below 2**32: their sum is exact. We then renormalize
        # (carry from lo to hi, hi reduced modulo q/SPLIT) to get back
        # to |hi|, |lo| <= 2**31: without this the FFT products double and, on
        # GPU, their rounding error exceeds 0.5 (measured sigma_BS^2 x2.66).
        rgsw_hi, rgsw_lo = split_hi_lo(bsk_chunk, SPLIT)
        rotate_all = vmap(vmap(vmap(rotate_ciphertext,in_axes=(1,0)),in_axes=(0,None)),in_axes=(0,None))
        rgsw_up = jnp.sum(jnp.stack(rotate_all(rgsw_hi,rot_indices),axis=2),axis=3)
        rgsw_down = jnp.sum(jnp.stack(rotate_all(rgsw_lo,rot_indices),axis=2),axis=3)
        carry, rgsw_down = split_hi_lo(rgsw_down, SPLIT)
        rgsw_up = centered_mod(rgsw_up + carry, q/SPLIT)
        fft_up = jax_fourier(rgsw_up)
        fft_down = jax_fourier(rgsw_down)

        prod_up = jnp.einsum('abcd, bcd -> ad', fft_up, dec_fft)
        prod_down = jnp.einsum('abcd, bcd -> ad', fft_down, dec_fft)

        ct_next = recombine_split(jax_inversefourier(prod_up),
                                  jax_inversefourier(prod_down), q, SPLIT)
       

        # # Apply the BSK
        # prod = jnp.einsum('abcd, bcd -> ad', jax_fourier(rotate_rgsw), dec_fft)
        # ct_next = centered_mod(jax_inversefourier(prod),q)
        return ct_next, None


    step_fn = step_cmux if collapse == 1 else step
    #step_fn = {"step": step, "cmux2": step_cmux2}.get(BLIND_ROTATE, step_cmux)
    ct_final, _ = jax.lax.scan(step_fn,ct_init,(bsk_reshaped, all_rotations_indices),n_iter)
    return ct_final
    


def all_binary_vectors(m: int):
    """
    Generates a (2^m, m) matrix containing all the combinations
    of {0, 1} for a vector of size m.
    """
    # Definition of the base space
    values = jnp.array([ 0, 1], dtype=jnp.int32)
    
    # Build the coordinate grids for each dimension
    # indexing='ij' ensures the correct Cartesian order
    grids = jnp.meshgrid(*[values] * m, indexing='ij')
    
    # Stack on the last axis and reshape
    # Turn the list of m grids (2, 2, ..., 2) into (2^m, m)
    return jnp.stack(grids, axis=-1).reshape(-1, m)
