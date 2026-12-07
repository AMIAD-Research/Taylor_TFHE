#!/usr/bin/env bash
# Encrypted RK2 integration of y' = cos(t) - y^3 (Section 4.3 of the paper):
# classical PBS (integration/RK2_init.py) and corrected PBS
# (integration/RK2_precis.py) in parallel, then the plot of the mean absolute
# error against the RK45 reference (evaluate_error_rk45.py, Figure 2).
#
# Defaults are those of the paper: y0 = 0.1, h = 0.025, T = 20, 300 ciphertexts.
# Extra arguments are passed to both integration scripts.
#
# GPUs: GPU_INIT (default 0) and GPU_PRECIS (default 1), can be the same.
# Outputs: solutions/RK2_{init,precis}.npz, figures/error_rk45/RK2.png
# Logs: logs/ode/RK2_{init,precis}.log
#
# Usage: GPU_INIT=2 GPU_PRECIS=2 bash ode.sh

set -u
cd "$(dirname "$0")"

PY=jaxtfhe/bin/python
LOGDIR=logs/ode
GPU_INIT=${GPU_INIT:-0}
GPU_PRECIS=${GPU_PRECIS:-1}
mkdir -p "$LOGDIR" solutions figures/error_rk45

run() {
    local name=$1 gpu=$2 start status
    shift 2
    start=$(date +%s)
    echo "[GPU $gpu] $(date '+%F %T') START $name"
    CUDA_VISIBLE_DEVICES=$gpu $PY "integration/$name.py" "$@" > "$LOGDIR/$name.log" 2>&1
    status=$?
    echo "[GPU $gpu] $(date '+%F %T') END   $name (exit $status, $(( $(date +%s) - start ))s)"
    return $status
}

run RK2_init "$GPU_INIT" "$@" &
pid_init=$!
run RK2_precis "$GPU_PRECIS" "$@" &
pid_precis=$!
wait $pid_init; status_init=$?
wait $pid_precis; status_precis=$?

if [ $status_init -ne 0 ] || [ $status_precis -ne 0 ]; then
    echo "Integration failed, see $LOGDIR/. No plot."
    exit 1
fi

$PY evaluate_error_rk45.py || exit 1

# Mean absolute error against RK45, averaged over time and ciphertexts.
$PY - <<'EOF'
import numpy as np
mae = {}
for name in ("init", "precis"):
    d = np.load(f"solutions/RK2_{name}.npz")
    exact = d["Exact"][:, :, None]          # (T/h, 1, 1)
    mae[name] = float(np.abs(exact - d["Cipher"]).mean())
plain = float(np.abs(d["Exact"].flatten() - d["Plain"].flatten()).mean())
print(f"MAE vs RK45 : plain {plain:.3e} | classical PBS {mae['init']:.3e} | "
      f"corrected PBS {mae['precis']:.3e} | ratio {mae['init']/mae['precis']:.1f}")
EOF
echo "Figure: figures/error_rk45/RK2.png"
