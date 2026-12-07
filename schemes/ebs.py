"""Extended BootStrapping (EBS), Lee & Yoon, "Discretization Error Reduction for
High Precision Torus Fully Homomorphic Encryption" (papers/ebs.pdf).

Idea: the modulus switch targets Z_{2^{nu+1} N} instead of Z_{2N}, which
divides the variance of the rounding error by 4^nu. The blind rotate then takes place
in dimension N_ext = 2^nu N, with the dimension-N BSK extended by zeros
(iota: X -> X^{2^nu}). Since RGSW(s_i) encrypts a scalar, the external product
in dimension N_ext decomposes exactly into 2^nu independent external products
in dimension N (isomorphism tau, Algorithm 4):

    tau: p(X) = sum_k p_k X^k  ->  (p^(0), ..., p^(2^nu - 1)),
         p^(j)(Y) = sum_i p_{2^nu i + j} Y^i,     Y = X^{2^nu}, Y^N = -1.

Consequences for the code:
  * no new key: the existing BSK and keyswitch keys (dimension N)
    are reused;
  * the accumulator has dimension N_ext at the input and output of the blind
    rotate, shape (2, N_ext);
  * during the blind rotate, the accumulator is kept in split form
    tau(ACC): (2^nu, 2, N). The rotation by X^{a_i} becomes a shift
    of the sub-polynomial axis plus a negacyclic rotation of each
    (ebs_rotate_split), and the external product is done directly as 2^nu
    products of dimension N (batch axis j in the einsum);
  * coefficient alpha of the accumulator lives in sub-polynomial
    alpha mod 2^nu, at index alpha // 2^nu: its sample extract directly gives
    an LWE under the key K of dimension N;
  * the blind rotate noise is unchanged (each product is in dimension N),
    only the modulus switch error changes: Var(e_MS) / 4^nu;
  * the cost of the blind rotate and the memory of the accumulator are multiplied
    by 2^nu. The FFTs remain of size N.

The LUT (test polynomial) is built in dimension N_ext (see ebs_degree).

Limitation: collapse = 1 only. With collapse > 1, the old `step`
rotates the BSK itself; a rotation by an exponent that is not a multiple of
2^nu destroys the zero padding and no longer reduces to dimension N.
"""
import jax
import jax.numpy as jnp
from jax import vmap
from functools import partial
from typing import Tuple

from schemes.format import Ciphertext, RGSW
from schemes.polynomial_jax import (decomposition, centered_mod, jax_fourier,
                                    jax_inversefourier, split_hi_lo,
                                    recombine_split, SPLIT)
from schemes.text_jax import rotate_ciphertext, sample_extract


def ebs_degree(degree: int, nu: int) -> int:
    """Extended dimension N_ext = 2^nu N in which the blind rotate takes place."""
    return (2**nu)*degree


# ---------------------------------------------------------------------------
# Isomorphism tau and its inverse
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=['nu'])
def ebs_split(poly: jnp.ndarray, nu: int) -> jnp.ndarray:
    """tau: (..., 2^nu N) -> (2^nu, ..., N).

    Sub-polynomial j contains the coefficients of index 2^nu i + j.
    """
    n_sub = 2**nu
    N = poly.shape[-1]//n_sub
    split = poly.reshape(poly.shape[:-1] + (N, n_sub))
    return jnp.moveaxis(split, -1, 0)


@partial(jax.jit, static_argnames=['nu'])
def ebs_merge(subs: jnp.ndarray, nu: int) -> jnp.ndarray:
    """tau^{-1} : (2^nu, ..., N) -> (..., 2^nu N)."""
    merged = jnp.moveaxis(subs, 0, -1)
    return merged.reshape(merged.shape[:-2] + (-1,))


# ---------------------------------------------------------------------------
# Modulus switch to Z_{2 N_ext}
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=['q', 'degree', 'nu'])
def ebs_modulus_switch(a: jnp.ndarray, b: jnp.ndarray, q: float, degree: int,
                       nu: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Rounding of (a, b) in Z_{2^{nu+1} N} (Algorithm 5, line 1)."""
    two_n_ext = 2*ebs_degree(degree, nu)
    a_bar = jnp.round(two_n_ext*a/q).astype(jnp.int32) % two_n_ext
    b_bar = jnp.round(two_n_ext*b/q) % two_n_ext
    return a_bar, b_bar


# ---------------------------------------------------------------------------
# Extended external product and blind rotate
# ---------------------------------------------------------------------------

def _rgsw_fft_split(rgsw_s: jnp.ndarray):
    """FFT of the high and low parts of an RGSW (same split as step_cmux)."""
    return jax_fourier(jnp.stack(split_hi_lo(rgsw_s, SPLIT)))


def _negacyclic_rotate(poly: jnp.ndarray, e) -> jnp.ndarray:
    """poly (..., N) * Y^e in Z[Y]/(Y^N + 1), on the last axis."""
    N = poly.shape[-1]
    rolled = jnp.roll(poly, e, axis=-1)
    sign = 1. - 2.*((e//N) % 2)                     # (-1)^(e // N)
    wrapped = jnp.arange(N) < (e % N)               # coefficients wrapped through Y^N = -1
    return jnp.where(wrapped, -rolled, rolled)*sign


def ebs_rotate_split(subs: jnp.ndarray, a, nu: int) -> jnp.ndarray:
    """Multiplication by X^a, in dimension N_ext, of a polynomial stored in
    split form tau(p): (2^nu, ..., N).

    With a = 2^nu u + r (0 <= r < 2^nu), coefficient 2^nu i + j goes to
    2^nu (i + u) + (j + r): sub-polynomial j becomes sub-polynomial
    j' = (j + r) mod 2^nu, multiplied by Y^u, or by Y^(u+1) if it overflowed
    (j' < r). Equivalent to tau(X^a tau^{-1}(subs)) without the two transpositions.
    """
    n_sub = 2**nu
    u, r = a//n_sub, a % n_sub
    rolled = jnp.roll(subs, r, axis=0)              # rolled[j'] = subs[j' - r]
    e = u + (jnp.arange(n_sub) < r)
    return vmap(_negacyclic_rotate)(rolled, e)


def ebs_external_product_split(subs: jnp.ndarray, rgsw_hi: jnp.ndarray,
                               rgsw_lo: jnp.ndarray, q: float, beta: int, l: int
                               ) -> jnp.ndarray:
    """RGSW_N(z) [x] RLWE_{N_ext}(m) for an integer scalar z, the accumulator
    being in split form tau: (2^nu, 2, N) -> (2^nu, 2, N).

    rgsw_hi / rgsw_lo: RGSW in dimension N, in the Fourier domain, in the
    step_cmux format (a, b, c, N/2). The 2^nu products in dimension N are
    done at once (axis j).
    """
    dec_fft = jax_fourier(vmap(decomposition, (0, None, None, None))(subs, beta, l, q))
    prod_up = jnp.einsum('abcd, jbcd -> jad', rgsw_hi, dec_fft)
    prod_down = jnp.einsum('abcd, jbcd -> jad', rgsw_lo, dec_fft)
    return recombine_split(jax_inversefourier(prod_up),
                           jax_inversefourier(prod_down), q, SPLIT)


def _reshape_bsk(BSK: jnp.ndarray, n: int) -> jnp.ndarray:
    """Same shaping as multiply_seq_monomial for collapse = 1:
    (n, a, b, c, 2, N), the second-to-last axis indexing the value of s_i."""
    if BSK.ndim == 6:   # already in the scan order ("scan" layout)
        return BSK
    shape = list(BSK.shape)
    shape[3] = n
    shape.insert(4, 2)
    return jnp.permute_dims(BSK.reshape(shape), (3, 0, 2, 1, 4, 5))


@partial(jax.jit, static_argnames=['q', 'beta', 'l', 'degree', 'nu'])
def ebs_multiply_seq_monomial(ciphertext: Ciphertext, public_key: jnp.ndarray,
                              BSK: RGSW, q: float, beta: int, l: int,
                              degree: int, nu: int) -> jnp.ndarray:
    """CMUX loop of ExtBlindRotate (Algorithm 4, lines 3 to 8).

    ACC <- ACC + RGSW(s_i) [x] (X^{a_i} ACC - ACC). The accumulator is kept
    in split form tau(ACC): (2^nu, 2, N) throughout the loop; the
    rotation is done directly on it (ebs_rotate_split) and the external product
    as 2^nu products of dimension N. `degree` is the dimension N of the BSK.
    Input and output in dimension N_ext: (2, N_ext).
    """
    n = public_key.shape[-1]
    N_ext = ebs_degree(degree, nu)
    ct_init = jnp.stack(ciphertext) if isinstance(ciphertext, (tuple, list)) else ciphertext
    assert ct_init.shape[-1] == N_ext, \
        f"accumulator of dimension {ct_init.shape[-1]}, expected 2^nu N = {N_ext}"
    rot_indices, _ = ebs_modulus_switch(public_key, 0., q, degree, nu)
    bsk_reshaped = _reshape_bsk(BSK, n)

    def step(subs_in, scan_input):
        bsk_chunk, rot = scan_input
        rgsw_hi, rgsw_lo = _rgsw_fft_split(bsk_chunk[:, :, :, 1, :])
        diff = centered_mod(ebs_rotate_split(subs_in, rot, nu) - subs_in, q)
        ext = ebs_external_product_split(diff, rgsw_hi, rgsw_lo, q, beta, l)
        return centered_mod(subs_in + ext, q), None

    subs_final, _ = jax.lax.scan(step, ebs_split(ct_init, nu),
                                 (bsk_reshaped, rot_indices), n)
    return ebs_merge(subs_final, nu)


@partial(jax.jit, static_argnames=['q', 'beta', 'l', 'degree', 'nu'])
def ebs_blind_rotate(ciphertext_lwe: Ciphertext, LUT: Ciphertext, BSK: RGSW,
                     q: float, beta: int, l: int, degree: int,
                     nu: int) -> jnp.ndarray:
    """ExtBlindRotate (Algorithm 4).

    LUT: test polynomial (mask, masked) of dimension N_ext = 2^nu N.
    Returns the accumulator RLWE_{N_ext}(X^{-m_bar} tv), shape (2, N_ext).
    """
    public_key_lwe, b_lwe = ciphertext_lwe[0], ciphertext_lwe[1]
    _, b_bar = ebs_modulus_switch(0., b_lwe, q, degree, nu)
    ct_out = rotate_ciphertext(LUT, -b_bar)
    return ebs_multiply_seq_monomial(ct_out, public_key_lwe, BSK, q, beta, l,
                                     degree, nu)


def ebs_sample_extract(acc_ext: jnp.ndarray, alpha: int, nu: int) -> Ciphertext:
    """Extracts coefficient alpha of the extended accumulator, as an LWE under K.

    Coefficient alpha is coefficient alpha // 2^nu of sub-polynomial
    alpha mod 2^nu, whose phase decrypts with the key K of dimension N.
    """
    n_sub = 2**nu
    sub = ebs_split(jnp.stack(acc_ext) if isinstance(acc_ext, (tuple, list)) else acc_ext, nu)
    return sample_extract(sub[alpha % n_sub], alpha//n_sub)


@partial(jax.jit, static_argnames=['q', 'beta', 'l', 'degree', 'nu'])
def ebs_bootstrapping(lwe_ciphertext: Ciphertext, LUT: Ciphertext, BSK: RGSW,
                      q: float, beta: int, l: int, degree: int, nu: int):
    """EBS (Algorithm 5), counterpart of RLWE_jax.bootstrapping: returns the LWE
    of f(m_bar / 2N_ext) under K."""
    acc = ebs_blind_rotate(lwe_ciphertext, LUT, BSK, q, beta, l, degree, nu)
    return ebs_sample_extract(acc, 0, nu)
