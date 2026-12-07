"""Drift defense, Bernard, Joye, Smart & Walter, "Drifting Towards Better Error
Probabilities in Fully Homomorphic Encryption Schemes" (papers/drift.pdf).

Idea: the modulus switch error (q -> 2N) before the blind rotate is
entirely determined by the ciphertext (a, b) and the key s:

    e_drift = beta - sum_j alpha_j s_j,
    alpha_j = round(2N a_j / q) - 2N a_j / q,   beta = round(2N b / q) - 2N b / q,

here expressed in units of the 2N grid (1 unit = q/2N = 1/2N on the torus,
i.e. t/2N in units of x). The drift vector (alpha, beta) is PUBLIC: one
can, without the key, evaluate the distribution of e_drift over uniform binary keys
(Eq. 5.1, 5.2) :

    mu      = E_s[e_drift]   = beta - sum_j alpha_j / 2,
    sigma^2 = Var_s[e_drift] = sum_j alpha_j^2 / 4.

The ciphertext is re-randomized by adding encryptions of zero D_1..D_Z
(Transform, section 5.1, deterministic process c + D_cnt) until the
quality test passes:

  * "proba"  (Fig. 5.1): |mu| + r sigma <= T;
  * "exact"  (Fig. 5.2): max(|beta - sum_{alpha>0} alpha|,
                              |beta - sum_{alpha<0} alpha|) <= T
                          (worst-case bound over the key);
  * "l2"     (not in the paper): sqrt(mu^2 + sigma^2) <= T, i.e. the root mean
                          square of e_drift over the keys, which is
                          exactly what drives the PBS precision
                          (Var(f(x + e_MS)) ~ E[f'^2] E[e_MS^2]).

The re-randomized ciphertext encrypts the same message; only its input error
increases by the noise of an encryption of zero (sigma_lwe, negligible compared to q/2N).
The blind rotate is unchanged: RLWE_jax.bootstrapping is reused.

Collapse: with collapse = m, the rotation of block b is rounded on the sum
sum_{j in S} a_j, S being the subset selected by the key (one of the 2^m
combinations, the empty combination being 0). We compute alpha_{b,k} for the 2^m
combinations k; under a uniform key each combination has probability 2^-m:

    mu      = beta - sum_b mean_k alpha_{b,k},
    sigma^2 = sum_b var_k alpha_{b,k},

which gives back alpha/2 and alpha^2/4 for m = 1. The worst-case bound takes
min_k / max_k per block.

Vectorized implementation: the K = Z + 1 candidates c, c + D_1, ..., c + D_Z
are evaluated in parallel; select = "first" returns the first one that passes the
test (Fig. 5.1/5.2, number of trials = index + 1), select = "best" the
candidate with minimal score. If none passes, the best one is returned.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap
from functools import partial
from scipy.special import owens_t, erfc
from scipy.stats import norm, binom

from schemes.format import Ciphertext
from schemes.polynomial_jax import centered_mod
from schemes.text_jax import all_binary_vectors
from schemes.LWE_jax import encrypt_LWE

TESTS = ("proba", "exact", "l2")


# ---------------------------------------------------------------------------
# Encryptions of zero (public part of the evaluation key)
# ---------------------------------------------------------------------------

def encrypt_zeros(sk: jnp.ndarray, Z: int, dict_params: dict,
                  key: jnp.ndarray) -> Ciphertext:
    """Z LWE encryptions of 0 under sk: (a (Z, n), b (Z,))."""
    keys = jax.random.split(key, Z)
    return vmap(encrypt_LWE, (None, None, None, 0))(0., sk, dict_params, keys)


# ---------------------------------------------------------------------------
# Drift vector and statistics over the key
# ---------------------------------------------------------------------------

def _rounding_error(x: jnp.ndarray, q: float, degree: int) -> jnp.ndarray:
    """round(2N x/q) - 2N x/q, in units of the 2N grid (in [-1/2, 1/2]).
    2N/q is a power of 2: the scaling is exact."""
    y = 2*degree*x/q
    return jnp.round(y) - y


@partial(jax.jit, static_argnames=['q', 'degree', 'collapse'])
def drift_vector(ciphertext: Ciphertext, q: float, degree: int, collapse: int = 1):
    """Drift vector (alpha, beta) of the modulus switch q -> 2N.

    alpha: (n/m, 2^m), one column per key combination of the block (column 0,
    empty combination, is 0). beta: scalar. Same rounding as
    text_jax.blind_rotate / multiply_seq_monomial.
    """
    a, b = ciphertext[0], ciphertext[1]
    n = a.shape[-1]
    kron = all_binary_vectors(collapse)                                # (2^m, m)
    a_kron = centered_mod(a.reshape(n//collapse, collapse) @ kron.T, q)
    return _rounding_error(a_kron, q, degree), _rounding_error(b, q, degree)


@jax.jit
def drift_moments(alpha: jnp.ndarray, beta: jnp.ndarray):
    """(mu, sigma^2) of e_drift over uniform binary keys (Eq. 5.1, 5.2)."""
    mu = beta - jnp.sum(jnp.mean(alpha, axis=-1), axis=-1)
    var = jnp.sum(jnp.var(alpha, axis=-1), axis=-1)
    return mu, var


@jax.jit
def drift_worst_case(alpha: jnp.ndarray, beta: jnp.ndarray):
    """Bound M on |e_drift| for the worst key (section 5.3, Exact Defense)."""
    lo = beta - jnp.sum(jnp.max(alpha, axis=-1), axis=-1)
    hi = beta - jnp.sum(jnp.min(alpha, axis=-1), axis=-1)
    return jnp.maximum(jnp.abs(lo), jnp.abs(hi))


def drift_score(alpha: jnp.ndarray, beta: jnp.ndarray, test: str, r: float = 0.):
    """Measure compared to the threshold T by the quality test."""
    if test == "exact":
        return drift_worst_case(alpha, beta)
    mu, var = drift_moments(alpha, beta)
    if test == "proba":
        return jnp.abs(mu) + r*jnp.sqrt(var)
    if test == "l2":
        return jnp.sqrt(mu**2 + var)
    raise ValueError(f"unknown test: {test}, expected {TESTS}")


# ---------------------------------------------------------------------------
# Re-randomization (Fig. 5.1 / 5.2)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=['q', 'degree', 'collapse', 'test', 'select'])
def drift_rerandomize(ciphertext: Ciphertext, zeros: Ciphertext, q: float,
                      degree: int, T: float, r: float = 0., collapse: int = 1,
                      test: str = "proba", select: str = "first"):
    """Transform + quality test on the K = Z + 1 candidates c, c + D_1, ..., c + D_Z.

    Args:
        ciphertext: LWE (a (n,), b) right before the blind rotate (after keyswitch).
        zeros: encryptions of 0 under the same key, (a (Z, n), b (Z,)).
        degree: N, dimension of the LUT (2N grid of the modulus switch).
        T: test threshold, in units of the 2N grid.
        r: confidence factor of the "proba" test.

    Returns:
        (c', n_trials, passed, (mu, var)): chosen ciphertext, number of trials
        (index + 1, as in Fig. 5.1; K if none passes), success boolean
        and drift moments of the chosen ciphertext (grid units).
    """
    a, b = ciphertext[0], ciphertext[1]
    za, zb = zeros[0], zeros[1]
    cand_a = centered_mod(jnp.concatenate([a[None], a[None] + za], axis=0), q)
    # b has shape (1,) (encrypt_LWE) or is a scalar: we work with a scalar.
    b_shape = jnp.shape(b)
    b, zb = jnp.reshape(b, ()), jnp.reshape(zb, (za.shape[0],))
    cand_b = centered_mod(jnp.concatenate([b.reshape(1), b + zb], axis=0), q)

    alpha, beta = vmap(drift_vector, (0, None, None, None))(
        (cand_a, cand_b), q, degree, collapse)
    score = drift_score(alpha, beta, test, r)
    ok = score <= T
    passed = jnp.any(ok)
    if select == "first":
        idx = jnp.where(passed, jnp.argmax(ok), jnp.argmin(score))
        n_trials = jnp.where(passed, idx + 1, score.shape[0])
    elif select == "best":
        idx = jnp.argmin(score)
        n_trials = jnp.asarray(score.shape[0])
    else:
        raise ValueError(f"unknown select: {select}")
    mu, var = drift_moments(alpha[idx], beta[idx])
    return (cand_a[idx], cand_b[idx].reshape(b_shape)), n_trials, passed, (mu, var)


@partial(jax.jit, static_argnames=['q', 'degree', 'collapse'])
def drift_select_best(ciphertext: Ciphertext, zeros: Ciphertext, q: float,
                      degree: int, collapse: int = 1):
    """Variant without stopping test (mean_comp.pdf, Table 2; TFHE-rs): among the
    K = Z + 1 encodings c, c + D_1, ..., c + D_Z, keep the one whose expected
    modulus switch error over the keys, E_s[e_drift^2] = mu^2 + sigma^2,
    is minimal.

    Returns:
        (c', (mu, var)): chosen ciphertext and moments of its drift (2N grid).
    """
    a, b = ciphertext[0], ciphertext[1]
    za, zb = zeros[0], zeros[1]
    cand_a = centered_mod(jnp.concatenate([a[None], a[None] + za], axis=0), q)
    b_shape = jnp.shape(b)
    b, zb = jnp.reshape(b, ()), jnp.reshape(zb, (za.shape[0],))
    cand_b = centered_mod(jnp.concatenate([b.reshape(1), b + zb], axis=0), q)

    alpha, beta = vmap(drift_vector, (0, None, None, None))(
        (cand_a, cand_b), q, degree, collapse)
    mu, var = drift_moments(alpha, beta)
    idx = jnp.argmin(mu**2 + var)
    return (cand_a[idx], cand_b[idx].reshape(b_shape)), (mu[idx], var[idx])


# ---------------------------------------------------------------------------
# Threshold choice and analysis (section 6)
# ---------------------------------------------------------------------------

def calibrate_threshold(n: int, p: float, test: str, r: float = 0.,
                        collapse: int = 1, n_samples: int = 200000,
                        seed: int = 0, chunk: int = 5000) -> float:
    """Threshold T such that Pr[test passes] ~ p, i.e. ~1/p trials on average.

    Monte-Carlo over random drift vectors (alpha uniform on
    [-1/2, 1/2], Lemma 4.1, q/2N = 2^52 levels: continuous in practice). No
    heuristic, valid for all tests and any collapse; compare with the
    analytical formulas below for m = 1.
    """
    rng = np.random.default_rng(seed)
    n_blocks = n//collapse
    kron = np.asarray(all_binary_vectors(collapse), dtype=np.float64)
    scores = []
    for start in range(0, n_samples, chunk):
        size = min(chunk, n_samples - start)
        # The sum of m uniform elements of Z_q stays uniform: each
        # non-empty combination has a uniform rounding error, but the 2^m - 1
        # errors of a block are not independent -> they are simulated.
        x = rng.uniform(-0.5, 0.5, (size, n_blocks, collapse))
        y = x @ kron.T
        alpha = np.round(y) - y
        beta = rng.uniform(-0.5, 0.5, size)
        scores.append(np.asarray(drift_score(jnp.asarray(alpha), jnp.asarray(beta), test, r)))
    return float(np.quantile(np.concatenate(scores), p))


def pass_probability_proba(n: int, r: float, T: float) -> float:
    """Eq. (6.2): Pr[|mu| + r sigma <= T], skew-normal approximation
    (Prop. 6.7), binary key, collapse = 1, in units of the 2N grid.
    alpha ~ U[-1/2, 1/2]: E[a^2] = Var(a) = 1/12, Var(a^2) = 1/180."""
    Es, Vs = 0.5, 0.25
    Ea2, Va, Va2 = 1/12, 1/12, 1/180
    rho = Es/(r*Vs**0.5)*(n*Va/(Va2/(4*Ea2)))**0.5
    omega = Es*(n*Va)**0.5*(1 + 1/rho**2)**0.5
    xi = r*Vs**0.5*(n*Ea2 - Va2/(4*Ea2))**0.5
    z = (T - xi)/omega
    return float(norm.cdf(z) - 2*owens_t(z, rho))


def pass_probability_exact(n: int, T: float) -> float:
    """Eq. (6.3): Pr[M <= T] for the worst-case test, collapse = 1, units of
    the 2N grid. |alpha| ~ U[0, 1/2]: E = 1/4, Var = 1/48; #J+ ~ B(n, 1/2)."""
    E, V = 0.25, 1/48
    j = np.arange(1, n)
    p_plus = 0.5*erfc((j*E - T)/np.sqrt(2*j*V))
    p_minus = 0.5*erfc(((n - j)*E - T)/np.sqrt(2*(n - j)*V))
    return float(np.sum(binom.pmf(j, n, 0.5)*p_plus*p_minus))


def drift_variance_baseline(n: int, collapse: int = 1) -> float:
    """E[e_drift^2] without defense (2N grid): n (1 - 2^-m)/(12 m) + 1/12.
    For m = 1 this gives (n + 2)/24 (Eq. 4.3 brought back to the grid)."""
    return n*(1 - 0.5**collapse)/(12*collapse) + 1/12
