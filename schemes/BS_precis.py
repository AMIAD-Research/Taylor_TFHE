import jax.numpy as jnp
import jax
import numpy as np
from schemes.polynomial_jax import coef_rotation, jax_fourier, centered_mod
from schemes.text_jax import multiply_ciphertext_RGSW, sample_extract
from functools import partial


def prepare_recover_key(recover_key, n, collapse, l_rgsw, degree_lut):
    """Recover key in the format expected by correction / correction_many_lut:
    integer coefficients (not in Fourier), split into two 32-bit limbs
    stored as float64, RK = hi 2^32 + lo, of shape (2, n/c, 2^c, 2, l, 2, N).

    RGSW(e) = sum_i diff_a_i RGSW(s_i) is then computed exactly mod 2^64
    (combine_recover_key) and stays below 2^63 before the FFT. Computed in Fourier,
    the sum is never reduced mod q: its coefficients grow to
    ~2^63 sqrt(n rho^2/12) (~2^72) and the float64 rounding error of the external
    product, proportional to ||RGSW(e)|| * beta, adds to the noise (variance
    x4 to x5.5 on GPU for l_rgsw = 2, beta_rgsw = 2^15..2^17).
    """
    rk = jnp.permute_dims(jnp.array(recover_key), (2, 0, 3, 1, 4))
    rk = rk.reshape(n//collapse, 2**collapse, 2, l_rgsw, 2, degree_lut)
    return _split_limbs(rk)


def recover_key_from_bsk(bsk):
    """Recover key built from the BSK (get_bootstrapping_key_ordered,
    "scan" layout: (n/m, 2 [a/b], l, 2 [g/d], 2^m, N)), when
    (beta_rgsw, l_rgsw) = (beta_bs, l_bs): the recover key encrypts the same
    RGSW(prod_j [s_j == v_j]) under sk_lut, so we reuse the BSK instead
    of generating a second one. Output in the prepare_recover_key format.
    """
    # -> (n/m, 2^m, 2 [g/d], l, 2 [a/b], N)
    rk = jnp.permute_dims(bsk, (0, 4, 3, 2, 1, 5))
    return _split_limbs(rk)


def _split_limbs(rk):
    # centered_mod returns [-2^63, 2^63]: 2^63 is not representable in
    # int64, so it is mapped to -2^63 (same class mod 2^64).
    rk = jnp.where(rk >= 2.**63, rk - 2.**64, rk).astype(jnp.int64)
    lo = rk & jnp.int64(0xFFFFFFFF)          # [0, 2^32)
    hi = (rk - lo) >> 32                     # [-2^31, 2^31), exact
    return jnp.stack([hi, lo]).astype(jnp.float64)


def combine_recover_key(diff_a_kron, recover_key, q):
    """RGSW(e) = sum_i diff_a_i RGSW(s_i), returned in Fourier.

    Real recover_key (prepare_recover_key): one float64 GEMM per limb. The
    sums are integers bounded by 2^32 max|diff_a| n (2^48 for
    n = 1500, rho = 75), hence exact as long as max|diff_a| n < 2^21; they
    are recombined in int64, whose overflow performs exactly the
    reduction mod 2^64, then moved to Fourier.
    Complex recover_key (old format, jax_fourier of the key): sum in
    Fourier, without reduction mod q.
    """
    if jnp.iscomplexobj(recover_key):
        return jnp.einsum('nc,ncklmd->klmd', diff_a_kron, recover_key)
    if q != 2.**64:
        raise ValueError("recover key in limbs: the reduction by int64 overflow assumes q = 2^64")
    s_hi = jnp.einsum('nc,ncklmd->klmd', diff_a_kron, recover_key[0])
    s_lo = jnp.einsum('nc,ncklmd->klmd', diff_a_kron, recover_key[1])
    comb = (s_hi.astype(jnp.int64) << 32) + s_lo.astype(jnp.int64)
    return jax_fourier(comb.astype(jnp.float64))

def get_LUT_unique(f,t_n,degree_lut,beta_f,t):
    x_index = jnp.arange(-t/4,t/4,t/(2*degree_lut))
    f_lut = jnp.round(
            beta_f*f(x_index,t_n)
        )
    mask = jnp.zeros(degree_lut)
    masked = f_lut
    masked = coef_rotation(masked,-degree_lut//2)
    return mask, masked



def get_LUT(f,f_prime,t_n,degree_lut,beta_f,t,rho,f_second=None,var_e_ms=0.):
    # L2 LUT (f_second given): the entries of f include the truncation
    # bias mu_trunc(x0) = f''(x0) var_e_ms/2 (var_e_ms = Var(e_MS) in
    # units of x), as in pbs_precis.get_LUT. Entries of f' unchanged.
    x_index = jnp.arange(-t/4,t/4,t/degree_lut)
    try:
        f_values = f(x_index,t_n)
    except Exception:
        f_values = jax.vmap(f,(0,None))(x_index,t_n)
    if f_second is not None:
        try:
            fs = f_second(x_index,t_n)
        except Exception:
            fs = jax.vmap(f_second,(0,None))(x_index,t_n)
        f_values = f_values + 0.5*var_e_ms*fs
    f_lut = jnp.round(
            beta_f*f_values/2
        )
    try:
        f_prime_lut = jnp.round(
                beta_f*f_prime(x_index,t_n)*t/(2*degree_lut*rho)
            )
    except:
        f_prime_lut = jnp.round(
                beta_f*jax.vmap(f_prime,(0,None))(x_index,t_n)*t/(2*degree_lut*rho)
            )
    f_index = jnp.arange(degree_lut//2)*2
    f_prime_index = f_index + 1 
    masked = np.zeros(degree_lut)
    masked[f_index] = f_lut
    masked[f_prime_index] = f_prime_lut
    masked = coef_rotation(masked,-degree_lut//2)
    mask = jnp.zeros(degree_lut)
    return mask, masked

@partial(jax.jit, static_argnames=['degree_lut', 'q', 'beta_rgsw', 'l_rgsw'])
def correction(diff_a_kron,diff_b,boot_poly,recover_key,degree_lut, q, beta_rgsw, l_rgsw):
    rgsw_correction = combine_recover_key(diff_a_kron, recover_key, q)
    correction_a_s = multiply_ciphertext_RGSW(boot_poly,rgsw_correction,q,beta_rgsw,l_rgsw,degree_lut,True)
    correction_tot = diff_b * boot_poly[0] - correction_a_s[0], diff_b * boot_poly[1] - correction_a_s[1]
    lwe_correction = sample_extract(correction_tot,1)

    return lwe_correction



@partial(jax.jit, static_argnames=['degree_lut', 'q', 'beta_rgsw', 'l_rgsw'])
def correction_many_lut(diff_a_kron,diff_b,boot_poly,recover_key,degree_lut, q, beta_rgsw, l_rgsw):
    rgsw_correction = combine_recover_key(diff_a_kron, recover_key, q)
    correction_a_s = multiply_ciphertext_RGSW(boot_poly,rgsw_correction,q,beta_rgsw,l_rgsw,degree_lut,True)
    correction_tot = diff_b * boot_poly[0] - correction_a_s[0], diff_b * boot_poly[1] - correction_a_s[1]
    #lwe_correction = sample_extract(correction_tot,1)
    f = sample_extract(correction_tot,0)
    f_epsilon = sample_extract(correction_tot,2)
    lwe_correction = [
        f_epsilon[0] - f[0],
        f_epsilon[1] - f[1]
    ]
    return lwe_correction

def get_closer(x, x_possible):
        return jax.vmap(lambda y : x_possible[jnp.argmin(jnp.abs(x_possible - y))], 0)(jnp.array(x.flatten()))

def _rot_neg_int(m, k):
    """m X^{-k} in Z[X]/(X^N + 1), exact in int64."""
    N = m.shape[-1]
    r = jnp.roll(m, -k, axis=-1)
    return jnp.where(jnp.arange(N) >= N - k, -r, r)


def recover_key_active(recover_key):
    """Slice v = 1 of the recover key (collapse = 1), of shape (2, n, 2, l, 2, N).

    Slice v = 0 encrypts [s_i == 0] but its diff is always 0
    (a_kron[:, 0] = 0): keeping it doubles the GEMM of combine_recover_key for
    nothing. To be extracted once per key, outside the ciphertext loop.
    """
    return recover_key[:, :, 1]


@partial(jax.jit, static_argnames=['n', 'degree_lut', 'q', 'beta_rgsw', 'l_rgsw', 'rho'])
def corrected_pbs_output(a, b, boot_poly, recover_key_1, n, degree_lut, q, beta_rgsw, l_rgsw, rho):
    """Corrected PBS output (Algorithm 1, lines 3 to 13) for a batch of ciphertexts.

    Equivalent to 2 f(x0) + correction + correction_many_lut, but:
      - both corrections share a single GEMM: the diffs of the global
        term (f') and of the many-LUT are stacked (2 rows per ciphertext) and
        combined with the recover key without its zero slice (recover_key_active);
      - a single external product: extracting coefficient k of an RLWE amounts
        to extracting coefficient 0 after multiplication by X^{-k}, and the
        external product is linear in the RGSW. We therefore combine
            RGSW(e1) X^{-1} + RGSW(e2) (X^{-2} - 1)
        (coef 1 for the global term, coef 2 - coef 0 for the many-LUT),
        rotations done exactly in int64;
      - the diff_b terms (public scalars) become combinations
        of the extracted LWEs: db ext1 + dbm (ext2 - ext0);
      - everything is in a single jit.
    Same result mod q as the separate version, up to FFT rounding.

    a: (B, n), b: (B, 1), boot_poly: (B, 2, N). Returns [a_out (B, N), b_out (B,)].
    """
    from experiments.utils import get_differences, get_differences_many_lut

    def per_ct(a, b):
        da, db = get_differences(a, b, n, degree_lut, q, 1, rho)
        dam, dbm = get_differences_many_lut(a, b, n, degree_lut, q, 1)
        return jnp.stack([da[:, 1], dam[:, 1]]), db.reshape(()), dbm.reshape(())
    D, db, dbm = jax.vmap(per_ct)(a, b)                         # D : (B, 2, n)

    # RGSW(e1), RGSW(e2) exact mod 2^64 (see combine_recover_key)
    s_hi = jnp.einsum('bjn,nklmd->bjklmd', D, recover_key_1[0])
    s_lo = jnp.einsum('bjn,nklmd->bjklmd', D, recover_key_1[1])
    comb = (s_hi.astype(jnp.int64) << 32) + s_lo.astype(jnp.int64)
    rgsw = _rot_neg_int(comb[:, 0], 1) + _rot_neg_int(comb[:, 1], 2) - comb[:, 1]
    rgsw = jax_fourier(rgsw.astype(jnp.float64))

    ext = jax.vmap(multiply_ciphertext_RGSW, (0, 0, None, None, None, None, None))(
        boot_poly, rgsw, q, beta_rgsw, l_rgsw, degree_lut, True)
    e = jax.vmap(sample_extract, (0, None))(ext, 0)
    s0, s1, s2 = (jax.vmap(sample_extract, (0, None))(boot_poly, k) for k in (0, 1, 2))
    out = []
    for i in (0, 1):
        shape = (-1,) + (1,)*(s0[i].ndim - 1)
        out.append(centered_mod(2*s0[i] + db.reshape(shape)*s1[i]
                                + dbm.reshape(shape)*(s2[i] - s0[i]) - e[i], q))
    return out
