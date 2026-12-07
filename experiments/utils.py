import jax
import jax.numpy as jnp
from schemes.text_jax import all_binary_vectors
from schemes.polynomial_jax import centered_mod
from schemes.RLWE_jax import get_boostrapping_key_collapse, get_bootstrapping_key_ordered
from schemes.LWE_jax import get_keyswitch_sk_LWE
import argparse
import numpy as np
from scipy.integrate import solve_ivp
from functools import partial

def get_best_rho(N, epsilon_bs, M, t, beta_rgsw, l_rgsw, epsilon_rgsw,  q, collapse, beta_f):
    numerator = (M*t*beta_f/(2*N))**0.5
    denominator = (epsilon_bs**2 + N*float(q/beta_rgsw**l_rgsw)**2/24 + (l_rgsw*N*(beta_rgsw*epsilon_rgsw)**2 /3))**0.25
    #breakpoint()
    return numerator/denominator

@partial(jax.jit, static_argnames=['n', 'degree_lut', 'q', 'collapse', 'rho'])
def get_differences(a, b, n:int, degree_lut:int, q:int, collapse:int, rho:int):
    ### Diff b
    b_tilde = 2*b*degree_lut/q
    b_prime = jnp.round(2*b*degree_lut/q)
    diff_b = jnp.round(rho*(b_tilde - b_prime))


    ### Diff a
    kronecker_matrix = all_binary_vectors(collapse)
    a_ordered = a.reshape(n//collapse,collapse)
    a_kron = centered_mod(a_ordered @kronecker_matrix.T,q)
    diff_a = jnp.round(rho*(a_kron*2*degree_lut/q - jnp.round(2*a_kron*degree_lut/q)))
    return diff_a, diff_b


@partial(jax.jit, static_argnames=['n', 'degree_lut', 'q', 'collapse', ])
def get_differences_many_lut(a, b, n:int, degree_lut:int, q:int, collapse:int,):
    ### Diff b
    b_tilde = jnp.round(2*b*degree_lut/q)
    b_prime = 2*jnp.round(b*degree_lut/q)
    diff_b = b_tilde - b_prime


    ### Diff a
    kronecker_matrix = all_binary_vectors(collapse)
    a_ordered = a.reshape(n//collapse,collapse)
    a_kron = centered_mod(a_ordered @kronecker_matrix.T,q)
    diff_a = jnp.round(a_kron*2*degree_lut/q) - 2*jnp.round(a_kron*degree_lut/q)
    return diff_a, diff_b



def build_params(args):
    t = args.t
    degree = args.degree
    n_keyswitch_bootstrapping = args.n_keyswitch_bootstrapping
    beta = args.beta
    l = args.l
    q = float(beta**l)
    beta_ks = args.beta_ks
    l_ks = args.l_ks
    l_bs = args.l_bs
    beta_bs = args.beta_bs
    l_rgsw = args.l_rgsw
    beta_rgsw = args.beta_rgsw
    sigma = args.sigma
    sigma_lut = args.sigma_lut
    sigma_lwe = args.sigma_lwe
    seed = args.seed
    collapse = args.collapse
    degree_lut = args.degree_lut
    x0 = args.x0
    h = args.h
    T = args.T
    key = jax.random.PRNGKey(seed)
    key_LUT = jax.random.PRNGKey(seed + 1)

    dict_params = {
        "t": t, "degree": degree, "q": q,
        "beta_bs": beta_bs, "l_bs": l_bs,
        "beta_ks": beta_ks, "l_ks": l_ks,
        "sigma": sigma,
    }
    dict_params_ks_LWE = {
        "t": t, "degree": n_keyswitch_bootstrapping, "q": q,
        "beta_bs": beta_bs, "l_bs": l_bs,
        "beta_ks": beta_ks, "l_ks": l_ks,
        "sigma": sigma_lwe,
    }
    dict_params_packing = {
        "t": t, "degree": degree_lut, "q": q,
        "beta_bs": beta_bs, "l_bs": l_bs,
        "beta_ks": beta_ks, "l_ks": l_ks,
        "sigma": sigma_lut,
    }
    dict_params_lut = {
        "t": t, "degree": degree_lut, "q": q,
        "beta_bs": beta_bs, "l_bs": l_bs,
        "beta_ks": beta_ks, "l_ks": l_ks,
        "key": key, "sigma": sigma_lut,
    }
    dict_params_rgsw_clean = {
        "t": t, "degree": degree_lut, "q": q,
        "beta_bs": beta_rgsw, "l_bs": l_rgsw,
        "beta_ks": beta_ks, "l_ks": l_ks,
        "key": key, "sigma": sigma_lut,
    }
    beta_x = q / t
    beta_f = q / t

    return {
        "dict_params": dict_params,
        "dict_params_ks_LWE": dict_params_ks_LWE,
        "dict_params_packing": dict_params_packing,
        "dict_params_lut": dict_params_lut,
        "dict_params_rgsw_clean": dict_params_rgsw_clean,
        "key": key,
        "key_LUT": key_LUT,
        "beta_x": beta_x,
        "beta_f": beta_f,
        "collapse": collapse,
        "x0" : x0,
        "h" : h,
        "T" : T
    }



def get_parser():
    p = argparse.ArgumentParser()
    # Tip: eval allows passing "2**11", "2**22.6", etc. on the command line
    num = lambda s: eval(s, {"__builtins__": {}}, {})

    p.add_argument("--t", type=int, default=4)
    p.add_argument("--degree", type=num, default=2**11)
    p.add_argument("--degree_lut", type=num, default=2**11)
    p.add_argument("--n_keyswitch_bootstrapping", type=int, default=1500)
    p.add_argument("--beta", type=int, default=2)
    p.add_argument("--l", type=int, default=64)
    p.add_argument("--beta_ks", type=num, default=2**2)
    p.add_argument("--l_ks", type=int, default=20)
    p.add_argument("--l_bs", type=int, default=3)
    p.add_argument("--beta_bs", type=num, default=int(2**11))
    # p.add_argument("--l_rgsw", type=int, default=8)
    # p.add_argument("--beta_rgsw", type=num, default=2**8)
    p.add_argument("--l_rgsw", type=int, default=3)
    p.add_argument("--beta_rgsw", type=num, default=2**11)
    # p.add_argument("--l_rgsw", type=int, default=1)
    # p.add_argument("--beta_rgsw", type=num, default=2**23)
    p.add_argument("--sigma", type=num, default=2**17.0)
    p.add_argument("--sigma_lut", type=num, default=2**17.0)
    p.add_argument("--sigma_lwe", type=num, default=2**30.)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--collapse", type=int, default=1)
    p.add_argument("--x0", type=float, default=0.1)
    p.add_argument("--h", type=float, default=0.025)
    p.add_argument("--T", type=int, default=20)
    return p


def setup_keys(params):
    degree = params["dict_params"]["degree"]
    degree_lut = params["dict_params_lut"]["degree"]
    n_bs = params["dict_params_ks_LWE"]["degree"]
    np.random.seed(0)
    sk1 = np.random.choice([0.,1.],(degree))
    sk_bsk = np.random.choice([0.,1.],size=(n_bs))
    sk_lut = np.random.choice([0.,1.],(degree_lut))
    return sk1, sk_bsk, sk_lut


def solution_reference(x0, t_eval):
    """Computes a very accurate reference solution with RK45."""
    def systeme_pendule(t, y):
        
        #return np.cos(t*y)
        return np.cos(t) - y**3
    # Solve with very tight tolerances
    sol = solve_ivp(systeme_pendule, [0, t_eval[-1]], [x0], 
                    t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
    return sol.y


def get_exact_solution(T,h,x0):
    N = int(T/h)
    t = np.linspace(0, T, N, endpoint=False)
    return solution_reference(x0, t).T


def prepare_bootstrapping(key,
                        sk:jax.Array, sk_lut:jax.Array, sk_bsk:jax.Array,
                        dict_params:dict, dict_params_lut:dict, dict_params_ks_LWE:dict, 
                        collapse:int=None):
    """Computes the different keys needed for bootstrapping

    Args:
        key (jax.random): JAX RNG key used for the random draws of the encryption
        sk (jax.Array): Secret key of the message m
        sk_lut (jax.Array): Secret key of the LUT
        sk_bsk (jax.Array): Secret key for bootstrapping, smaller than sk to speed up bootstrapping
        dict_params (dict): Encryption parameters under sk
        dict_params_lut (dict): Encryption parameters of the LUT
        dict_params_ks_LWE (dict): Encryption parameters of the LWEs
        function_lut (Callable): Function returning the LUT polynomial
        factor (int): Factor by which the LUT is multiplied

    """
    
    t = dict_params["t"]
    q = dict_params["q"]
    degree_lut = dict_params_lut["degree"]
    # One key per use: split(key)[0] coincided with split(key, (l, N))[0, 0],
    # i.e. the key of KSK row (0, 0) was also the BSK master key.
    key_ks, key_bsk = jax.random.split(key)
    key_switching_key_bs = get_keyswitch_sk_LWE(sk_bsk,sk,dict_params_ks_LWE,key_ks)
    key = key_bsk

    ##Bootstrapping key
    # Generated in chunks, directly in the order of the blind rotate scan
    # (n/m, 2, l, 2, 2^m, N): no intermediate copy or transposition
    # in bootstrapping (OOM at N = 2^16 otherwise). Same content as the old
    # BSK (2, 2, l, 2n, N), just laid out differently.
    bsk_ordered = get_bootstrapping_key_ordered(sk_lut,sk_bsk,dict_params_lut,key,collapse)




    return bsk_ordered, key_switching_key_bs


def amortized_time(batch_times, batch_size):
    """Amortized time per ciphertext, in ms: mean and variance (ddof = 1) over the
    measured batches. Each batch gives an amortized time t_k / batch_size; the
    first batch (compilation) is excluded by the caller."""
    per = 1000*np.asarray(batch_times, dtype=float)/batch_size
    var = float(per.var(ddof=1)) if per.size > 1 else 0.
    return float(per.mean()), var


def format_time(batch_times, batch_size):
    """'mean ms (std ms, number of batches)', amortized per ciphertext."""
    mean, var = amortized_time(batch_times, batch_size)
    return f"{mean:.3f} ms (std {var**0.5:.3f} ms, {len(batch_times)} batches)"


def print_header(name, function, **info):
    """Common first line of the pbs_* scripts."""
    details = ", ".join(f"{k} = {v}" for k, v in info.items())
    print(f"== {name} | {function} | {details}")


def print_noise(emp, theory, label="Noise std"):
    """Empirical vs theoretical output noise std (in units of f)."""
    print(f"{label:<10s}: empirical {emp:.3e} | theory {theory:.3e}"
          f" | gap {100*(emp - theory)/theory:+.2f} %")


def print_latency(rows, batch_size):
    """rows : list of (label, batch_times), amortized per ciphertext."""
    width = max(len(label) for label, _ in rows)
    for i, (label, times) in enumerate(rows):
        head = "Latency   : " if i == 0 else " "*12
        print(f"{head}{label:<{width}s}  {format_time(times, batch_size)}")
