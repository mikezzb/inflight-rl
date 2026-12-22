# Reproduce all InFlight-RL experiments and publication figures on Windows (RTX 4090)
$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONPATH = "$PSScriptRoot\..\src"

$PY = "$PSScriptRoot\..\.venv\Scripts\python.exe"
if (-not (Test-Path $PY)) {
    $PY = "python"
}

Write-Host "=== [1/4] Running Unit Tests ==="
& $PY -m pytest "$PSScriptRoot\..\tests" -v

Write-Host "=== [2/4] Running Exp 1: Cross-Arch 2D In-Flight Stale-KV Physics & Layer Attribution ==="
& $PY -m inflight_rl.cli exp1 --out-dir "$PSScriptRoot\..\results" --warmup-steps 12

Write-Host "=== [3/4] Running Exp 3: Long-Context CUDA-Event Prefill vs. Stale-KV Roofline ==="
& $PY -m inflight_rl.cli exp3 --out-dir "$PSScriptRoot\..\results"

Write-Host "=== [4/4] Running Exp 2: 2-Seed Multi-Turn Coding RLVR (6 Regimes, Full MBPP+ & HumanEval+) ==="
& $PY -m inflight_rl.cli exp2 --out-dir "$PSScriptRoot\..\results" --steps 16 --seeds 42 123

Write-Host "=== All InFlight-RL experiments and figures complete! ==="
