#!/usr/bin/env bash
# Master experiment runner — drop this into a tmux pane and walk away.
#
# Usage:
#   tmux new -s mamba
#   cd /root/mamba/mamba_project
#   bash scripts/run_all_experiments.sh                 # everything in order
#   bash scripts/run_all_experiments.sh exp00 exp05     # subset by prefix
#   bash scripts/run_all_experiments.sh --quick         # smoke + benchmarks only
#
# Each experiment writes to results/<name>/. After each one finishes,
# results/INDEX.md is regenerated so `cat results/INDEX.md` shows progress.

set -u
shopt -s nullglob

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p results

ALL_EXPERIMENTS=(
  exp00_smoke_mnist                    # ~5 min  pipeline smoke
  exp01_selective_copy_paper           # ~60-90 min  L=4096 paper headline
  exp02_lti_vs_s6_selectivity          # ~30 min  selectivity ablation
  exp03_induction_heads_extrap         # ~30 min  train L=256, eval to L=256K
  exp04_ablation_d_state               # ~25 min  state-width ablation
  exp05_bench_scan_kernels             # ~5 min   forward-only scan latency
  exp06_bench_inference_throughput     # ~15 min  Mamba vs Tx step time
  exp07_bench_inference_memory         # ~20 min  memory to L=128K
  exp08_lm_mamba_wikitext103           # ~60-90 min  ~30M Mamba LM training
  exp09_lm_mamba_vs_transformer        # ~75-100 min  head-to-head LM
)

# --quick selects only the fast ones (smoke + all benchmarks).
QUICK_PREFIXES=(exp00 exp05 exp06 exp07)

# Filter to user-supplied prefixes.
if [ "$#" -gt 0 ] && [ "$1" = "--quick" ]; then
  shift
  SELECTED=()
  for exp in "${ALL_EXPERIMENTS[@]}"; do
    for prefix in "${QUICK_PREFIXES[@]}"; do
      if [[ "$exp" == "$prefix"* ]]; then
        SELECTED+=("$exp"); break
      fi
    done
  done
elif [ "$#" -gt 0 ]; then
  SELECTED=()
  for prefix in "$@"; do
    for exp in "${ALL_EXPERIMENTS[@]}"; do
      if [[ "$exp" == "$prefix"* ]]; then
        SELECTED+=("$exp")
      fi
    done
  done
else
  SELECTED=("${ALL_EXPERIMENTS[@]}")
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
  echo "no experiments matched: $*"
  exit 1
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

START_TIME=$(date +%s)
echo "================================================================"
echo "Running ${#SELECTED[@]} experiment(s) at $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi')"
echo "Working dir: $(pwd)"
echo "Selected: ${SELECTED[*]}"
echo "================================================================"

PASSED=()
FAILED=()
for exp in "${SELECTED[@]}"; do
  echo ""
  echo "----------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] >>> $exp"
  echo "----------------------------------------------------------------"
  T0=$(date +%s)

  if python -m "experiments.$exp"; then
    DT=$(( $(date +%s) - T0 ))
    echo "[$(date +%H:%M:%S)] <<< $exp OK  (${DT}s)"
    PASSED+=("$exp")
  else
    DT=$(( $(date +%s) - T0 ))
    echo "[$(date +%H:%M:%S)] <<< $exp FAILED  (${DT}s)"
    FAILED+=("$exp")
  fi

  python scripts/build_index.py || true
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

TOTAL=$(( $(date +%s) - START_TIME ))
echo ""
echo "================================================================"
echo "Done at $(date)  (total: ${TOTAL}s)"
echo "Passed: ${#PASSED[@]}/${#SELECTED[@]}"
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "All experiments succeeded."
echo "See results/INDEX.md for the headline numbers."
echo "================================================================"
