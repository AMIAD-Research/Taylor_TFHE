"""Statistics of the output error of the corrected PBS (corrected LUT g = f + mu_trunc).

Same configuration as pbs_precis.py (same parameters, same rho, same domain).
Error: err = f(x) - Dec(PBS(x)), signed.

Reports, for each function:
  1. Mean
       E[err]               global bias (theory 0).
       E[err . sign f''(x)] projected conditional bias (theory 0): for odd
                            f'', E[err] would cancel out between the two
                            halves of the domain, this one does not.
  2. Tail: 99 % quantile of |err|, compared to 2.576 sigma (Gaussian with the same
     standard deviation), and kurtosis (3 for a Gaussian).
  3. Data dependence: mean, standard deviation and q99 |err| per bin of x,
     with the theory (Proposition 1, unbiased)
       variance(x) = var_fhe(x) + f''(x)^2 var_e^2/2
     where var_fhe(x) is (19) with |f'(x)| in place of its RMS value M.

Figure: measured and theoretical standard deviation as a function of x, one PNG per function.
The +- column of the table is the standard error on the standard deviation of a
bin, sigma sqrt((kurt - 1)/(4 n_bin)).

Outputs: solutions/stats_<fn>.npz, figures/stats/<fn>.png

Usage: python stats.py [--functions sigmoid,tanh]
"""
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, prepare_bootstrapping
from schemes.RLWE_jax import get_boostrapping_key_collapse, bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
from schemes.BS_precis import (prepare_recover_key, recover_key_from_bsk,
                               recover_key_active, corrected_pbs_output)
from schemes.noise_estimators import blind_rotate_noise
from pbs_precis import FUNCTIONS, get_LUT
import jax.numpy as jnp
from jax import vmap
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_TEST = 100000
BATCH_SIZE = 400
N_BINS = 10
Z99 = 2.5758   # 99 % quantile of |Z|, Z ~ N(0, 1)

COLORS = {"measured": "#257de0", "theory": "#191919"}


def binned(x, e, x_min, x_max):
    """(centers, mean, standard deviation, standard error of the standard deviation, q99 |err|) per bin."""
    edges = np.linspace(x_min, x_max, N_BINS + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, N_BINS - 1)
    rows = []
    for b in range(N_BINS):
        eb = e[idx == b]
        std = eb.std()
        kurt = np.mean((eb - eb.mean())**4)/std**4
        rows.append((eb.mean(), std, std*np.sqrt((kurt - 1)/(4*len(eb))),
                     np.quantile(np.abs(eb), 0.99)))
    return 0.5*(edges[1:] + edges[:-1]), np.array(rows)


def run(params, function):
    beta_x, beta_f = params["beta_x"], params["beta_f"]
    collapse = params["collapse"]
    assert collapse == 1
    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]
    dict_params_rgsw_clean = params["dict_params_rgsw_clean"]
    t, q = dict_params["t"], dict_params["q"]
    n, N = dict_params_ks_LWE["degree"], dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]
    l_rk, beta_rk = dict_params_rgsw_clean["l_bs"], dict_params_rgsw_clean["beta_bs"]
    sigma_rk = dict_params_rgsw_clean["sigma"]
    share_bsk = (beta_rk, l_rk, sigma_rk) == (beta_bs, l_bs, sigma_bsk)

    f, f_prime, f_second = FUNCTIONS[function]
    key = params["key"]
    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta

    # ---------------- pbs_precis constants (rho, (19), var_e) ----------------
    M = (quad(lambda x: float(f_prime(x))**2, x_min, x_max)[0]/(x_max - x_min))**0.5
    var_bs = blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2
    S = var_bs + N/(24*beta_rk**(2*l_rk)) + l_rk*N*beta_rk**2*sigma_rk**2/(3*q**2)
    rho = int(round((M/(2*N))**0.5 * S**(-0.25)))
    var_e = t**2*n/(24*N**2)          # Var(e_MS), units of x

    def theory_std(x):
        # (19) in units of f, with |f'(x)|; + truncation variance (21)
        fp, fs = np.abs(np.asarray(f_prime(x))), np.asarray(f_second(x))
        var_fhe = t**2*(4*var_bs + n/2*(rho**2/12 + 1)*S + n/24*(fp/(2*N*rho))**2)
        return np.sqrt(var_fhe + fs**2*var_e**2/2)

    lut = get_LUT(f, f_prime, N, beta_f, t, rho, f_second, var_e)
    pbs = vmap(bootstrapping, (0, None, None, None, None, None, None, None, None))
    decrypt = vmap(decrypt_LWE_quantization, (0, None, None, None))

    xs, errs = [], []
    for k in range(N_TEST//BATCH_SIZE):
        key, key_bs, key_rk, key_enc = jax.random.split(key, 4)
        np.random.seed(k)
        sk_bsk = np.random.choice([0., 1.], size=(n))
        sk_lut = np.random.choice([0., 1.], (N,))
        bsk = ksk = recover_key = None
        bsk, ksk = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk, dict_params,
                                         dict_params_lut, dict_params_ks_LWE, collapse)
        if share_bsk:
            recover_key = recover_key_from_bsk(bsk)
        else:
            recover_key = get_boostrapping_key_collapse(sk_lut, sk_bsk, dict_params_rgsw_clean, key_rk, collapse)
            recover_key = prepare_recover_key(recover_key, n, collapse, l_rk, N)
        recover_key = recover_key_active(recover_key)

        m = np.random.uniform(x_min, x_max, (BATCH_SIZE))
        c_lwe = vmap(encrypt_LWE, (0, None, None, 0))(jnp.round(m*beta_x), sk_lut, dict_params,
                                                       jax.random.split(key_enc, BATCH_SIZE))
        c_ks = vmap(key_switch_LWE, (None, 0, None))(ksk, c_lwe, dict_params_ks_LWE)
        boot_poly = pbs(c_ks, lut, bsk, q, beta_bs, l_bs, N, collapse, 2)
        c_out = corrected_pbs_output(c_ks[0], c_ks[1], boot_poly, recover_key,
                                     n, N, q, beta_rk, l_rk, rho)
        f_est = decrypt(c_out, sk_lut, dict_params, beta_f)
        errs.append(np.asarray(f(m)).flatten() - np.asarray(f_est).flatten())
        xs.append(m)

    x, e = np.concatenate(xs), np.concatenate(errs)
    sgn = np.sign(np.asarray(f_second(x)))

    # ------------------------------- Global -----------------------------------
    std = e.std()
    th_std = np.sqrt(np.mean(theory_std(x)**2))
    q99 = np.quantile(np.abs(e), 0.99)
    kurt = np.mean((e - e.mean())**4)/std**4
    print(f"\n== {function} | n = {n}, N = 2^{int(np.log2(N))}, rho = {rho}, "
          f"{len(x)} ciphertexts, corrected LUT")
    print(f"  E[err] {e.mean():+.2e}   E[err.sgn f''] {np.mean(e*sgn):+.2e}   (theory 0, "
          f"standard error {std/np.sqrt(len(x)):.1e})")
    print(f"  std {std:.3e}   theory {th_std:.3e}   rel.dev {100*(std - th_std)/th_std:+.2f} %")
    print(f"  q99 |err| {q99:.3e}   2.576 std {Z99*std:.3e}   ratio {q99/(Z99*std):.3f}"
          f"   kurtosis {kurt:.2f}")

    # ------------------------- x dependence (table) ---------------------------
    centers, rows = binned(x, e, x_min, x_max)
    print(f"-- per bin of x ({len(x)//N_BINS} ciphertexts/bin) --")
    print(f"{'x':>6} | {'mean':>9} | {'std':>9} {'+-':>8} {'theory':>9} {'rel.dev':>7} | {'q99':>9}")
    for xc, (mu, s, se, qb) in zip(centers, rows):
        th = float(theory_std(xc))
        print(f"{xc:+6.2f} | {mu:+9.2e} | {s:9.3e} {se:8.1e} {th:9.3e} {100*(s - th)/th:+6.1f}% | {qb:9.3e}")

    os.makedirs("solutions", exist_ok=True)
    np.savez(f"solutions/stats_{function}.npz", x=x, err=e, var_e=var_e, rho=rho)
    return dict(function=function, centers=centers, rows=rows, theory_std=theory_std,
                x_min=x_min, x_max=x_max)


def plot(r):
    """Measured and theoretical standard deviation as a function of x: figures/stats/<fn>.png"""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    grid = np.linspace(r["x_min"], r["x_max"], 400)
    ax.plot(grid, r["theory_std"](grid), "--", color=COLORS["theory"], lw=1.2,
            label="Theory (Proposition 1)")
    ax.plot(r["centers"], r["rows"][:, 1], "o-", ms=3, lw=1.2, color=COLORS["measured"], label="Measured")
    ax.set_title(r["function"].capitalize())
    ax.set_xlabel("Input $x$")
    ax.set_ylabel("Output error standard deviation")
    ax.grid(alpha=0.25)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    os.makedirs("figures/stats", exist_ok=True)
    fig.savefig(f"figures/stats/{r['function']}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--functions", default="sigmoid,tanh",
                        help="comma-separated functions")
    args = parser.parse_args()
    params = build_params(args)
    for fn in args.functions.split(","):
        plot(run(params, fn))
