#!/usr/bin/env bash
# Parallel experiment runner for a single 80 GB A100.
#
# Grouping:
#   A (heavy training):  exp01, exp08, exp09          ~3.5-4.5 h sequential
#   B (light training):  exp00, exp02, exp03, exp04   ~1.5 h sequential
#   D (benchmarks):      exp05, exp06, exp07          ~40 min sequential
#
# Schedule:
#   A and B run concurrently in the background (with output to log files).
#   D runs alone in the foreground once both A and B are done — its numbers
#   are meaningful only without other GPU work happening.
#
# Usage:
#   tmux new -s mamba
#   cd /root/mamba/mamba_project
#   bash scripts/run_parallel.sh
#
# Monitor (in another tmux pane):
#   tail -f results/_parallel_logs/groupA.log
#   tail -f results/_parallel_logs/groupB.log
#   watch -n 5 'cat results/INDEX.md | head -30'
#   watch -n 5 nvidia-smi

set -u

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p results/_parallel_logs

# Groups — edit these arrays to change membership.
GROUP_A=(exp01_selective_copy_paper exp08_lm_mamba_wikitext103 exp09_lm_mamba_vs_transformer)
GROUP_B=(exp00_smoke_mnist exp02_lti_vs_s6_selectivity exp03_induction_heads_extrap exp04_ablation_d_state)
GROUP_D=(exp05_bench_scan_kernels exp06_bench_inference_throughput exp07_bench_inference_memory)

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

if ! command -v python >/dev/null; then
  echo "python not on PATH" >&2; exit 1
fi
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "CUDA not available — refusing to launch parallel run on CPU." >&2; exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
echo "GPU: $GPU_NAME ($((GPU_MEM_MB/1024)) GB)"
if [ -n "${GPU_MEM_MB:-}" ] && [ "$GPU_MEM_MB" -lt 40000 ]; then
  echo "WARNING: this script is tuned for >= 40 GB. You have ${GPU_MEM_MB} MB."
  echo "         Consider 'bash scripts/run_all_experiments.sh' instead (sequential)."
fi

# ---------------------------------------------------------------------------
# Warm Triton kernel cache so concurrent JIT compiles in A and B don't race.
# ---------------------------------------------------------------------------

echo ""
echo "Warming Triton kernel cache..."
python - <<'PY'
import torch
try:
    from mamba.scan_triton import triton_available, triton_selective_scan
except Exception as e:
    print(f"  (triton import failed: {e!r}) — proceeding anyway")
else:
    if triton_available():
        # A couple of representative shapes so both common BLOCK_D values JIT now.
        for D, N in [(8, 16), (32, 16), (128, 16)]:
            x = torch.randn(2, 128, D, device="cuda")
            A = torch.rand(2, 128, D, N, device="cuda") * 0.9 + 0.05
            B = torch.randn(2, 128, D, N, device="cuda") * 0.1
            C = torch.randn(2, 128, N, device="cuda") * 0.1
            triton_selective_scan(x, A, B, C)
        torch.cuda.synchronize()
        print("  triton kernel cache warmed")
    else:
        print("  (triton not available — skipping warmup)")
PY

# ---------------------------------------------------------------------------
# Helper: run a list of experiments sequentially, log everything to one file.
# ---------------------------------------------------------------------------

run_group() {
  local label="$1"; shift
  local logfile="results/_parallel_logs/${label}.log"
  {
    echo "================================================================"
    echo "Group ${label} starting at $(date)"
    echo "  experiments: $*"
    echo "================================================================"
    for exp in "$@"; do
      echo ""
      echo "[$(date +%H:%M:%S)] >>> $exp"
      local t0; t0=$(date +%s)
      if python -m "experiments.$exp"; then
        echo "[$(date +%H:%M:%S)] <<< $exp OK ($(( $(date +%s) - t0 ))s)"
      else
        echo "[$(date +%H:%M:%S)] <<< $exp FAILED ($(( $(date +%s) - t0 ))s)"
      fi
    done
    echo ""
    echo "Group ${label} done at $(date)"
  } > "$logfile" 2>&1
}

# ---------------------------------------------------------------------------
# Cleanup on interrupt
# ---------------------------------------------------------------------------

PID_A=""; PID_B=""
cleanup() {
  echo ""
  echo "Caught interrupt — killing background experiment groups..."
  [ -n "$PID_A" ] && kill -- -$PID_A 2>/dev/null
  [ -n "$PID_B" ] && kill -- -$PID_B 2>/dev/null
  wait 2>/dev/null
  exit 130
}
trap cleanup INT TERM

# ---------------------------------------------------------------------------
# Phase 1: Groups A and B in parallel
# ---------------------------------------------------------------------------

START=$(date +%s)
echo ""
echo "================================================================"
echo "Phase 1: launching Group A and Group B in parallel at $(date)"
echo "================================================================"

# `setsid` puts each group in its own process group so the trap can kill the
# whole subtree (Python + DataLoader workers).
setsid bash -c "$(declare -f run_group); run_group groupA ${GROUP_A[*]}" &
PID_A=$!
echo "Group A (heavy training) — PID $PID_A — log: results/_parallel_logs/groupA.log"
echo "  ${GROUP_A[*]}"

setsid bash -c "$(declare -f run_group); run_group groupB ${GROUP_B[*]}" &
PID_B=$!
echo "Group B (light training) — PID $PID_B — log: results/_parallel_logs/groupB.log"
echo "  ${GROUP_B[*]}"

echo ""
echo "Both groups running. Useful watch commands in another pane:"
echo "  tail -f results/_parallel_logs/groupA.log"
echo "  tail -f results/_parallel_logs/groupB.log"
echo "  watch -n 5 nvidia-smi"
echo ""
echo "Waiting for both groups to finish..."

wait $PID_A; A_RC=$?
echo "[$(date +%H:%M:%S)] Group A finished (rc=$A_RC)"
wait $PID_B; B_RC=$?
echo "[$(date +%H:%M:%S)] Group B finished (rc=$B_RC)"
PHASE1_END=$(date +%s)

python scripts/build_index.py || true

echo ""
echo "Phase 1 wall time: $(( PHASE1_END - START ))s"

# ---------------------------------------------------------------------------
# Phase 2: benchmarks, sequential, ALONE (no other GPU work)
# ---------------------------------------------------------------------------

echo ""
echo "================================================================"
echo "Phase 2: benchmarks (alone for clean numbers) at $(date)"
echo "================================================================"

for exp in "${GROUP_D[@]}"; do
  echo ""
  echo "[$(date +%H:%M:%S)] >>> $exp"
  T0=$(date +%s)
  if python -m "experiments.$exp"; then
    echo "[$(date +%H:%M:%S)] <<< $exp OK ($(( $(date +%s) - T0 ))s)"
  else
    echo "[$(date +%H:%M:%S)] <<< $exp FAILED ($(( $(date +%s) - T0 ))s)"
  fi
  python scripts/build_index.py || true
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

TOTAL=$(( $(date +%s) - START ))
echo ""
echo "================================================================"
echo "All done at $(date)"
echo "Total wall time: ${TOTAL}s ($((TOTAL / 60)) min)"
echo "  Group A return code: $A_RC"
echo "  Group B return code: $B_RC"
echo ""
echo "Results:"
echo "  - per-experiment: results/<exp>/{log.txt, history.csv, metrics.json, summary.md, figures/}"
echo "  - aggregated:     results/INDEX.md"
echo "  - parallel logs:  results/_parallel_logs/group{A,B}.log"
echo "================================================================"
