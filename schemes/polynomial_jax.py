import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
import time
#jax.config.update('jax_enable_x64', True)

@partial(jax.jit, static_argnames=['q'])
def centered_mod(x, q):
    return x - q * jnp.rint(x/q)

# "Folded" negacyclic transform (FFT of size N/2).
#
# A real polynomial p of Z[X]/(X^N + 1) is determined by its values at the N
# roots of X^N + 1, which come in conjugate pairs: N/2 of them suffice.
# We take zeta_j = exp(-i pi (4j+1)/N), j < N/2. Since zeta_j^{N/2} = -i,
#     p(zeta_j) = sum_{k<N/2} (p_k - i p_{k+N/2}) e^{-i pi k/N} e^{-2 i pi jk/(N/2)},
# i.e. an FFT of size N/2 of the folded polynomial z_k = (p_k - i p_{k+N/2}) e^{-i pi k/N}.
# The pointwise product of the spectra is the spectrum of the negacyclic product.
# Inverse: z = e^{i pi k/N} IFFT(P), p_k = Re z_k, p_{k+N/2} = -Im z_k.
# The spectrum has the same shape (..., N/2) as the old version (FFT of size N
# of which half was kept), for half the computation.

@jax.jit
def jax_fourier(p):
    N = p.shape[-1]
    half = N//2
    twist = jnp.exp(-1j*jnp.pi*jnp.arange(half)/N)
    z = (p[..., :half] - 1j*p[..., half:])*twist
    return jnp.fft.fft(z)

@jax.jit
def jax_inversefourier(q):
    half = q.shape[-1]
    N = 2*half
    z = jnp.fft.ifft(q)*jnp.exp(1j*jnp.pi*jnp.arange(half)/N)
    return jnp.round(jnp.concatenate([jnp.real(z), -jnp.imag(z)], axis=-1))


# ---------------------------------------------------------------------------
# "High/low" products
#
# q is typically 2**64 whereas a float64 only carries 53 bits of mantissa.
# As soon as one of the operands is of the order of q, the polynomial product reaches
# 2**67 and more: the rounding of the computation becomes a parasitic noise of several
# thousand LSBs that adds to the encryption noise (measured: 2**15.9 on
# `encrypt` with N=2048, hence of the same order as sigma). We therefore split
# the large operand into x = hi*SPLIT + lo so that each partial product remains
# exactly representable, and recombine modulo q.
#
# Checked against an exact-integer reference (N=2048, q=2**64, binary key):
# the naive product drifts by 2**15.8, the split product gives the correctly
# rounded float64, i.e. the best achievable with this representation.
# ---------------------------------------------------------------------------

SPLIT = 2.0**32


@partial(jax.jit, static_argnames=['split'])
def split_hi_lo(x, split=SPLIT):
    """Splits x into (hi, lo) such that x == hi*split + lo, with |lo| <= split/2."""
    hi = jnp.round(x/split)
    return hi, x - hi*split


@partial(jax.jit, static_argnames=['q', 'split'])
def recombine_split(prod_hi, prod_lo, q, split=SPLIT):
    """Returns (prod_hi*split + prod_lo) mod q.

    prod_hi is reduced modulo q/split *before* being rescaled, otherwise
    prod_hi*split would largely overflow q and lose its low-order bits.
    """
    return centered_mod(centered_mod(prod_hi, q/split)*split
                        + centered_mod(prod_lo, q), q)


@partial(jax.jit, static_argnames=['q', 'split'])
def fft_polynomial_multiply_split(poly_big, poly_small, q, split=SPLIT):
    """Negacyclic product poly_big*poly_small mod q, poly_big of the order of q.

    Replaces fft_polynomial_multiply whenever poly_big has coefficients
    close to q (public key of a ciphertext, GLEV, ...).
    """
    hi, lo = split_hi_lo(poly_big, split)
    fft_small = jax_fourier(poly_small)
    prod_hi = jax_inversefourier(jax_fourier(hi)*fft_small)
    prod_lo = jax_inversefourier(jax_fourier(lo)*fft_small)
    return recombine_split(prod_hi, prod_lo, q, split)


@partial(jax.jit, static_argnames=['q', 'split'])
def dot_split(big, small, q, split=SPLIT):
    """Dot product big.small mod q, big of the order of q."""
    hi, lo = split_hi_lo(big, split)
    return recombine_split(jnp.dot(hi, small), jnp.dot(lo, small), q, split)


@partial(jax.jit, static_argnames=['q', 'split'])
def tensordot_split(small, big, q, split=SPLIT):
    """tensordot(small, big) mod q, big of the order of q."""
    hi, lo = split_hi_lo(big, split)
    return recombine_split(jnp.tensordot(small, hi), jnp.tensordot(small, lo),
                           q, split)


@partial(jax.jit, static_argnames=['stay_fft'])
def fft_product_twice(poly1, poly2, poly3, stay_fft = False):
    polys = jnp.stack([poly1,poly2,poly3])
    fft_poly1, fft_poly2, fft_poly3 = jax.vmap(jax_fourier,0)(polys)
    poly_prod_fft = [fft_poly1 * fft_poly2, fft_poly1 * fft_poly3]
    if stay_fft:
        return poly_prod_fft
    poly_prod_fft = jnp.stack(poly_prod_fft)
    result1, result2 = jax.vmap(jax_inversefourier,0)(poly_prod_fft)
    return result1, result2

@partial(jax.jit, static_argnames=['stay_fft'])
def partial_fft_product(poly1, fft_poly2, fft_poly3, stay_fft = False):
    fft_poly1 = jax_fourier(poly1)
    poly_prod_fft = [fft_poly1 * fft_poly2, fft_poly1 * fft_poly3]
    if stay_fft:
        return poly_prod_fft
    poly_prod_fft = jnp.stack(poly_prod_fft)
    result1, result2 = jax.vmap(jax_inversefourier,0)(poly_prod_fft)
    return result1, result2


@partial(jax.jit, static_argnames=['beta','l','q'])
def decomposition(gamma, beta, l,q):
    """
    gamma: JAX array or scalar
    q, beta: scalars
    levels: int, number of γ_i digits to extract
    """
    # Start with x = gamma/q (JAX array)
    x0 = gamma / q

    def step(x, _):
        # multiply by base
        x_beta = x * beta
        # digit = floor(x_beta)
        digit = jnp.round(x_beta)
        # update fractional part
        new_x = x_beta - digit
        return new_x, digit

    # Scan through 'levels' iterations
    _, digits = jax.lax.scan(step, x0, None, length=l,unroll=20)
    return digits

# @partial(jax.jit, static_argnames=['beta', 'l', 'q'])
# def decomposition(gamma, beta, l, q):
#     """
#     Centered decomposition optimized for float64.
#     Fully unrolled and parallelized for XLA.
#     """
#     # x0 is your initial float64
#     x0 = gamma / q
    
#     digits = []
#     # C_prev initializes level 0
#     C_prev = jnp.zeros_like(x0)
    
#     # Full loop unrolling by JAX (l is static)
#     for i in range(1, l + 1):
#         # XLA will precompute beta**i at compile time (constant folding)
#         beta_i = beta ** i
        
#         # Direct computation of the current cumulative level
#         C_i = jnp.round(x0 * beta_i)
        
#         # The digit is obtained by subtraction, without depending on the previous 'new_x'
#         digit = C_i - C_prev * beta
#         digits.append(digit)
        
#         # Update for the next Python iteration (purely symbolic for JAX)
#         C_prev = C_i
        
#     # XLA directly allocates the final tensor and fills it in parallel
#     return jnp.stack(digits)

@partial(jax.jit, static_argnames=['beta','l','q'])
def GLEV_polynomial(x:jnp.ndarray,beta:int,l:int,q:int):
    """Computes the polynomials for the GLWE before its encryption

    Args:
        x (jnp.ndarray): polynomial
        beta (int): decomposition base
        l (int): Maximum decomposition power
        q (int): Ciphertext modulus
        degree (int): Polynomial degree

    Returns:
        jnp.ndarray: l polynomials
    """
    #decomp_basis = jnp.round(jnp.expand_dims(q*jnp.power(1/beta,power),1))
    decomp_basis = jnp.array([q/(beta**i) for i in range(1,l+1)])
    decomp_basis = jnp.expand_dims(decomp_basis,1)
    #decomp_basis = jnp.expand_dims(q*jnp.power(scale,power),1)
    glev = x*decomp_basis
    return glev


@jax.jit
def coef_rotation(polynomial:jnp.array, alpha):
    """Rotates the coefficients of a polynomial by the integer alpha

    Args:
        polynomial (jnp.array): A polynomial
        alpha (_type_): Rotation exponent

    Returns:
        jnp.ndarray: Polynomial after rotation
    """
    n = polynomial.shape[-1]
    rotation = jnp.roll(polynomial,alpha)
    degree_shift_div = alpha//n
    degree_shift_mod = alpha % n
    rotation = rotation*((-1)**(degree_shift_div))
    mask = jnp.arange(n) < degree_shift_mod
    #rotation = jnp.where(mask, -rotation, rotation)
    rotation = mask*(-rotation) + (1-mask)*rotation
    return rotation


