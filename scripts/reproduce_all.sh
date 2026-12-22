#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/../src:${PYTHONPATH:-}"

echo "=== [1/4] Running Unit Tests ==="
pytest "${SCRIPT_DIR}/../tests" -v

echo "=== [2/4] Running Exp 1: Cross-Arch 2D In-Flight Stale-KV Physics & Layer Attribution ==="
python -m inflight_rl.cli exp1 --out-dir "${SCRIPT_DIR}/../results" --warmup-steps 12

echo "=== [3/4] Running Exp 3: Long-Context CUDA-Event Prefill vs. Stale-KV Roofline ==="
python -m inflight_rl.cli exp3 --out-dir "${SCRIPT_DIR}/../results"

echo "=== [4/4] Running Exp 2: 2-Seed Multi-Turn Coding RLVR (6 Regimes, Full MBPP+ & HumanEval+) ==="
python -m inflight_rl.cli exp2 --out-dir "${SCRIPT_DIR}/../results" --steps 16 --seeds 42 123

echo "=== All InFlight-RL experiments and figures complete! ==="
