import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import jax
jax.config.update('jax_enable_x64', True)
from experiments.utils import build_params, get_parser, prepare_bootstrapping, print_header, print_noise, print_latency

from schemes.RLWE_jax import bootstrapping
from schemes.LWE_jax import key_switch_LWE, decrypt_LWE_quantization, encrypt_LWE
from schemes.drift import encrypt_zeros, drift_select_best
import jax.numpy as jnp
from schemes.polynomial_jax import coef_rotation
from schemes.noise_estimators import blind_rotate_noise
from jax import vmap
import numpy as np
from scipy.integrate import quad
import time
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update(
    "jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir"
)
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
)


# f, f', f'' en unites de x (x dans [-t/4, t/4]).
FUNCTIONS = {
    "sigmoid": (lambda x: jax.nn.sigmoid(x),
                lambda x: jax.nn.sigmoid(x)*(1-jax.nn.sigmoid(x)),
                lambda x: jax.nn.sigmoid(x)*(1-jax.nn.sigmoid(x))*(1-2*jax.nn.sigmoid(x))),
    "tanh":    (lambda x: jax.nn.tanh(x),
                lambda x: 1 - jax.nn.tanh(x)**2,
                lambda x: -2*jax.nn.tanh(x)*(1 - jax.nn.tanh(x)**2)),
    "silu": (lambda x: jax.nn.silu(x),
                    lambda x: jax.nn.sigmoid(x) * (1 + x * (1 - jax.nn.sigmoid(x))),
                    lambda x: jax.nn.sigmoid(x) * (1 - jax.nn.sigmoid(x)) * (2 + x * (1 - 2 * jax.nn.sigmoid(x)))),
    "sinus":(lambda x: jnp.sin(x),
            lambda x: jnp.cos(x),
            lambda x: -jnp.sin(x)),
}


def get_LUT_unique(f,degree_lut,beta_f,t):
    # Polynome de test du PBS classique : f sur les N points de [-t/4, t/4[.
    x_index = jnp.arange(-t/4,t/4,t/(2*degree_lut))
    f_lut = jnp.round(
            beta_f*f(x_index)
        )
    mask = jnp.zeros(degree_lut)
    masked = coef_rotation(f_lut,-degree_lut//2)
    return mask, masked


def std_theory(E2, E4, E_fp2, E_f2, E_f1, var_bs, var_in, unit):
    """Ecart-type du bruit f(x + e_MS) - f(x) + e_BS, en unites de f.

    E2, E4 : moments d'ordre 2 et 4 de e_MS en unites de la grille 2N,
    unit = t/(2N) convertit en unites de x. Developpement a l'ordre 2 :
      Var(f' e)       = E[f'^2] E[e^2]
      Var(f'' e^2/2)  = (E[f''^2] E[e^4] - E[f'']^2 E[e^2]^2)/4
    var_in : bruit d'entree additionnel (unites de x), propage par f'.
    """
    var_lin = E_fp2*(unit**2*E2 + var_in)
    var_trunc = (E_f2*unit**4*E4 - E_f1**2*unit**4*E2**2)/4
    return (var_lin + var_trunc + var_bs)**0.5


def main(params, function, K, rerand_batch):
    beta_x = params["beta_x"]
    beta_f = params["beta_f"]
    collapse = params["collapse"]

    dict_params = params["dict_params"]
    dict_params_ks_LWE = params["dict_params_ks_LWE"]
    dict_params_lut = params["dict_params_lut"]

    t = dict_params["t"]
    q = dict_params["q"]
    n = dict_params_ks_LWE["degree"]
    N = dict_params_lut["degree"]
    l_bs, beta_bs = dict_params_lut["l_bs"], dict_params_lut["beta_bs"]
    sigma_bsk = dict_params_lut["sigma"]
    sigma_lwe = dict_params_ks_LWE["sigma"]
    assert n % collapse == 0

    f, f_prime, f_second = FUNCTIONS[function]
    key = params["key"]

    delta = t*1.25e-2
    x_min, x_max = -t/4 + delta, t/4 - delta

    # K encodages alternatifs : le chiffre lui-meme + K - 1 chiffres de zero.
    Z = K - 1

    # ======================= Constantes de l'estimateur =====================
    unit = t/(2*N)
    E_fp2 = quad(lambda x: float(f_prime(x))**2, x_min, x_max)[0]/(x_max - x_min)
    E_f2 = quad(lambda x: float(f_second(x))**2, x_min, x_max)[0]/(x_max - x_min)
    E_f1 = quad(lambda x: float(f_second(x)), x_min, x_max)[0]/(x_max - x_min)
    var_bs = t**2*blind_rotate_noise(n, N, collapse, beta_bs, l_bs, q, sigma_bsk**2)/q**2

    # ============================ Runs de PBS ===============================

    n_test = 10000
    batch_size = 400
    n_run = n_test//batch_size

    # Memoire ~ 2 K n 8 octets par chiffre (candidats + vecteur de drift) :
    # K = 4096, n = 1500 -> ~100 Mo par chiffre, on traite le lot par paquets
    # de rerand_batch chiffres.
    def rerand(c, zeros):
        one = lambda ct: drift_select_best(ct, zeros, q, N, collapse)
        return jax.lax.map(one, c, batch_size=rerand_batch)
    pbs = vmap(bootstrapping, (0, None, None, None, None, None, None, None))
    decrypt = vmap(decrypt_LWE_quantization, (0, None, None, None))

    encrypted_LUT = get_LUT_unique(f,N,beta_f,t)
    noise = []
    mus, variances = [], []
    times_rerand, times_pbs, times_tot = [], [], []
    for k in range(n_run):
        key, key_bs, key_enc, key_zero = jax.random.split(key, 4)

        np.random.seed(k)
        sk_bsk = np.random.choice([0.,1.],size=(n))
        sk_lut = np.random.choice([0.,1.],(N,))

        bsk, key_switching_key_bs = prepare_bootstrapping(key_bs, sk_lut, sk_lut, sk_bsk,
                                                          dict_params, dict_params_lut, dict_params_ks_LWE,
                                                          collapse)
        # Chiffres de zero publics sous la cle de sortie du keyswitch (sk_bsk),
        # partie de la cle d'evaluation : partages par tout le lot.
        zeros = encrypt_zeros(jnp.asarray(sk_bsk), Z, dict_params_ks_LWE, key_zero)

        m = np.random.uniform(x_min, x_max, (batch_size))
        c_lwe = vmap(encrypt_LWE,(0,None,None,0))(jnp.round(m*beta_x),sk_lut,dict_params,
                                                   jax.random.split(key_enc, batch_size))
        c_lwe_ks = vmap(key_switch_LWE,(None,0,None))(key_switching_key_bs, c_lwe, dict_params_ks_LWE)
        jax.block_until_ready((c_lwe_ks, bsk, zeros))

        start = time.perf_counter()
        c_drift, (mu, var) = rerand(c_lwe_ks, zeros)
        jax.block_until_ready(c_drift)
        t_sel = time.perf_counter()
        c_out = pbs(c_drift, encrypted_LUT, bsk, q, beta_bs, l_bs, N, collapse)
        jax.block_until_ready(c_out)
        t_end = time.perf_counter()
        if k != 0:
            times_rerand.append(t_sel - start)
            times_pbs.append(t_end - t_sel)
            times_tot.append(t_end - start)
        f_m_estim = decrypt(c_out, sk_lut, dict_params, beta_f)
        noise.append(np.asarray(f(m)).flatten() - np.asarray(f_m_estim).flatten())
        mus.append(np.asarray(mu)); variances.append(np.asarray(var))

    noise = np.concatenate(noise)
    mus, variances = np.concatenate(mus), np.concatenate(variances)

    # ============================ Theorie ===================================
    # Avec defense : a chiffre fixe, e_drift ~ N(mu, sigma^2) sur les cles.
    # Le chiffre de zero ajoute sigma_lwe^2 au bruit d'entree.
    E2 = float(np.mean(mus**2 + variances))
    E4 = float(np.mean(mus**4 + 6*mus**2*variances + 3*variances**2))
    var_in = (t*sigma_lwe/q)**2
    std_drift = std_theory(E2, E4, E_fp2, E_f2, E_f1, var_bs, var_in, unit)

    # ============================ Results ===================================
    print_header("Drift-defended PBS (pbs_drift)", function, n=n, N=f"2^{int(np.log2(N))}",
                 K=K, collapse=collapse)
    print_noise(float(np.std(noise)), std_drift)
    print_latency([("total", times_tot), (f"selection ({K} alternatives)", times_rerand),
                   ("PBS", times_pbs)], batch_size)


if __name__ == "__main__":
    parser = get_parser()
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="tanh")
    parser.add_argument("--K", type=int, default=4096,
                        help="number of alternative encodings (ciphertext + K-1 encryptions of zero)")
    parser.add_argument("--rerand_batch", type=int, default=32,
                        help="ciphertexts processed in parallel during selection")
    args = parser.parse_args()
    main(build_params(args), args.function, args.K, args.rerand_batch)
