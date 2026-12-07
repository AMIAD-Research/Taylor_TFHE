# Correcting the modulus switch error in TFHE bootstrapping for real-valued computation

This repository contains the JAX (GPU) code of the paper
**"Correcting the modulus switch error in TFHE bootstrapping for real-valued computation"**.

It provides a TFHE implementation written entirely in JAX, the corrected
programmable bootstrapping (PBS) introduced in the paper, and the scripts used
to compare it against the classical PBS and other modulus switch error
reduction techniques.

## Setting up the environment

Requirements: Linux, an NVIDIA GPU with a CUDA 12 driver, and
[uv](https://docs.astral.sh/uv/). The virtual environment is called `jaxtfhe`
and lives at the root of the repository, where the bash scripts expect it:

```bash
UV_PROJECT_ENVIRONMENT=jaxtfhe uv sync
source jaxtfhe/bin/activate
python -c "import jax; print(jax.devices())"   # should list CudaDevice(...)
```

uv installs Python 3.12 (`.python-version`) and the dependencies of
`pyproject.toml` (`jax[cuda12]`, `numpy`, `scipy`, `matplotlib`).

## Running the experiments

Run the commands from the root of the repository, with the environment
activated. Each script uses one GPU, chosen with `CUDA_VISIBLE_DEVICES`. The
defaults are the parameters of Table 1 of the paper.

**PBS experiments.** Each script evaluates 10^4 bootstraps and prints the
measured and theoretical output noise standard deviation and the amortised
latency, for example
`CUDA_VISIBLE_DEVICES=0 python pbs_precis.py --function tanh`.

| Script | Method | Specific options |
|---|---|---|
| `pbs_precis.py` | **Corrected PBS (this paper)** | |
| `pbs_init.py` | Classical PBS | |
| `pbs_comp.py` | Mean-compensated modulus switch [dRDV26] | |
| `pbs_drift.py` | Drift correction [BJSW25] | `--K` number of alternative encodings (default 4096), `--rerand_batch` |
| `pbs_collapse.py` | Collapse / key unrolling [CKLM24, ZYL+18] | `--collapse m` |
| `pbs_ebs.py` | Extended bootstrapping [LY23] | `--nu` |

**Full comparison (`bash comparison.sh`).** Runs the 28 configurations of
Table 4 (6 methods, sigmoid and tanh, N from 2^11 to 2^16) through a job queue
on GPUs 0 and 1 (about 1 h on two H100). It writes one log per configuration in
`logs/comparison/` and a summary (exit status, GPU, duration) in
`logs/comparison/summary.txt`. To use other GPUs, edit the `worker` lines at the
end of the script. Latencies are only meaningful when no other process uses the
same GPU.

**ODE integration (`GPU_INIT=0 GPU_PRECIS=1 bash ode.sh`).** Integrates
y' = cos(t) - y^3 with RK2 (y0 = 0.1, h = 0.025, T = 20, 300 ciphertexts), with
the classical PBS (`integration/RK2_init.py`) and the corrected PBS
(`integration/RK2_precis.py`) in parallel (about 15 min). It then plots the
mean absolute error against an RK45 reference in
`figures/error_rk45/RK2.png` (Figure 2), and prints it. Logs are written in
`logs/ode/`.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{cryptoeprint:2026/1533,
      author = {Thomas Crasson and Florian Méhats},
      title = {Correcting the modulus switch error in {TFHE} bootstrapping for real-valued computation},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/1533},
      year = {2026},
      url = {https://eprint.iacr.org/2026/1533}
}
```
