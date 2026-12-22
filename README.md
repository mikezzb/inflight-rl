# InFlight-RL

**In-Flight Weight Updates, Stale-KV Attention Drift, and Selective Prefix Refresh in Multi-Turn Agentic Coding RLVR**

[![CI](https://github.com/mikezzb/inflight-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/mikezzb/inflight-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Native%20FP8-orange.svg)](src/inflight_rl/quant.py)

Modern asynchronous RLVR engines (`PipelineRL`, `AReaL`, `prime-rl`, `SkyRL`) avoid stalling multi-turn coding rollouts by broadcasting **in-flight weight updates** ($\theta_{t-k} \rightarrow \theta_t$) to rollout workers *mid-trajectory* without recomputing Turn-1's KV cache. Reusing Turn-1's KV cache delivers up to **$30.01\times$ faster Turn-2 prefill** on long contexts—but silently creates a hybrid attention state where **fresh queries $Q(\theta_t)$ attend to stale keys and values $KV(\theta_{t-k})$**.

**InFlight-RL** is a self-contained, 100% reproducible PyTorch CUDA framework (with isolated 16-core Python subprocess execution, RoPE-exact left-padded batched KV reuse, strict assistant-only multi-turn loss masking, and full `MBPP+` / `HumanEval+` hidden stress-test evaluation) that empirically dissects and resolves **In-Flight Stale-KV Drift**:

1. **The "Half-the-Drift" Stale-KV Law (Cross-Architecture)**: Even in **pure BF16** (zero quantization) when Turn-2 weights are bit-identical to the trainer ($\theta_t = \theta_{\text{train}}$), reusing Turn-1's stale KV cache preserves **`45.2%–71.2%`** of total off-policy log-probability drift on **`Qwen3-1.7B`** and **`35.2%–65.2%`** on **`Qwen2.5-Coder-1.5B-Instruct`**—and even at lag $k=0$, **Native FP8** Turn-1 KV alone causes **`49.9%–60.4%`** of total FP8 drift.
2. **Sharp Cross-Model Sensitivity Gap (`10×–18.2×` across BF16/FP8)**: On `Qwen2.5-Coder-1.5B-Instruct`, `BF16 × k=8` In-Flight Stale-KV appears deceptively benign (`|Δ log π| = 0.00291`, `ESS = 98.9%`). On modern QK-Norm **`Qwen3-1.7B`**, the exact same regime amplifies drift by **`9.65×–14.61×`** (`inflight_stale_kv`) and up to **`18.23×`** (`full_stale`; `12.65×` even at `Native FP8 × k=0`), collapsing Turn-2 Sequence ESS to **`4.6%`** (`BF16 × k=8`) and **`5.0%`** (`Native FP8 × k=4`).
3. **Unconfounded Pure-BF16 Proof: Selective Refresh on Just `19.2%` of Trajectories Recovers `+9.1 pts` Over Naive & `+8.5 pts` Over TIS-Only**: Across **12 controlled multi-turn coding RLVR runs (6 regimes × 2 independent seeds `42, 123`)** evaluated on **all 378 `MBPP+`** and **all 164 zero-shot `HumanEval+`** hidden stress-test problems:
   * In **100% pure BF16 (`k=8`, zero quantization)**, naive In-Flight Stale-KV drops 2-seed `MBPP+` Turn-2 hidden Pass@1 by **`-10.6 pts`** (`58.9% → 48.3%`, both seeds `<50%`), drops zero-shot `HumanEval+` by **`-4.9 pts`** (`60.1% → 55.2%`), and spikes pre-clip gradient norm **`5.0×`** (`4.29 → 21.38`).
   * Zero-prefill `Logged-KV Token-TIS` alone cuts peak gradient norm **`12.4×`** (`21.38 → 1.73`), yet **still loses `-10.0 pts` on `MBPP+` (`48.9%`) and `-6.5 pts` on `HumanEval+` (`53.6%`)** because Turn-2 repairs remain sampled from a degraded stale-KV distribution (`|Δ_t2| = 0.0409`, `ESS = 37.4%`).
   * **Unconfounded Pure-BF16 Selective Prefix Refresh (`|Δ_t2| > 0.03`) + `Token-TIS`** refreshes **only `19.2%`** of Turn-2 trajectories (keeping zero-prefill stale KV on **`80.8%`**), cutting Turn-2 drift **`3.1×`** (`0.0504 → 0.0161`), cutting peak gradient norm **`8.1×`** (`21.38 → 2.64`), and recovering **`57.4%` on `MBPP+` (`+9.1 pts` vs Naive, `+8.5 pts` vs TIS-only)** and **`59.8%` on zero-shot `HumanEval+` (within `0.3 pt` of the `60.1%` Sync Ceiling)**.

---

## Headline Empirical Results (Single RTX 4090 + 16-Core CPU Sandbox, 100% Public Datasets)

### 1. Cross-Architecture 2D Stale-KV Physics Matrix (`Exp 1`)

Comparing Turn-2 log-probabilities against clean BF16 $\theta_t$ across real failing-then-repairing `MBPP+` coding trajectories (`N=24` for `Qwen3-1.7B`, `N=18` for `Qwen2.5-Coder-1.5B-Instruct`, after 12 real BF16 coding RLVR warmup steps; note `4.2% = 1/24` is the single-trajectory Kish ESS floor at `N=24`):

| Regime (Forward Probe $y_2 \sim \pi_{\text{clean}}$) | `Qwen3-1.7B` Full Stale `\|Δ\|` | **`Qwen3` Pure Stale-KV `\|Δ\|`** | `Qwen3` Pure KV Share | **`Qwen3` In-Flight Seq ESS** | `Qwen2.5-Coder` Full Stale `\|Δ\|` | **`Qwen2.5` Pure Stale-KV `\|Δ\|`** | `Qwen2.5` Pure KV Share | **`Qwen2.5` In-Flight Seq ESS** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16 × k=2` | 0.01186 | **0.00844** | **71.2%** | 74.2% | 0.00141 | **0.00080** | **56.7%** | 99.9% |
| `BF16 × k=4` | 0.02680 | **0.01505** | **56.2%** | **25.1%** | 0.00338 | **0.00119** | 35.2% | 99.8% |
| `BF16 × k=8` | 0.07942 | **0.03676** | **46.3%** | **4.6%** | 0.00446 | **0.00291** | **65.2%** | 98.9% |
| `BF16 × k=12` | 0.09870 | **0.04459** | **45.2%** | **4.2%** | 0.01059 | **0.00462** | **43.6%** | 97.5% |
| **Native FP8 × `k=0`** | 0.02808 | **0.01401** | **49.9%** | **23.5%** | 0.00222 | **0.00134** | **60.4%** | 99.4% |
| **Native FP8 × `k=4`** | 0.03668 | **0.01681** | **45.8%** | **5.0%** | 0.00345 | **0.00129** | 37.4% | 98.6% |
| **Native FP8 × `k=8`** | 0.08130 | **0.03127** | **38.5%** | **9.9%** | 0.00446 | **0.00278** | **62.3%** | 99.1% |
| `W4A16 × k=8` | 0.43464 | **0.16812** | **38.7%** | **4.2%** | 0.00927 | **0.00441** | **47.6%** | 74.7% |

![Cross-Architecture Stale-KV Physics Matrix](results/figures/fig1_stale_kv_physics.png)
![Layer-Wise Stale-KV Attribution and Greedy Stale-KV Rollout Drift](results/figures/fig2_layer_and_live_drift.png)

---

### 2. Controlled 2-Seed Multi-Turn Coding RLVR (`Exp 2`, Full `MBPP+ N=378` & Zero-Shot `HumanEval+ N=164`)

All 12 runs train `Qwen/Qwen3-1.7B` (LoRA `r=32`, `lr=2.5e-5`, `ppo_epochs=2`, `8 prompts × G=4`, symmetric assistant-only multi-turn GRPO masking, exact single-`<|im_end|>` boundary alignment) for 16 multi-turn steps on **1,200 3-way decontaminated `KodCode + MBPP-train` problems** (removing `54` function-name overlaps against all `542` EvalPlus test problems) and evaluate greedily at unified `eval_batch_size=24` on **hidden EvalPlus stress tests**:

| Multi-Turn RLVR Regime (`Qwen3-1.7B`, **2 Seeds `42, 123`**) | `MBPP+` T1 Hid *(seeds)* | **`MBPP+ (378)` T2 Hid Mean** *(seeds)* | **`HumanEval+ (164)` T2 Hid Mean** *(seeds)* | Live T2 `\|Δ log π\|` | Live T2 Seq ESS | Max Pre-Clip Grad Norm | Prefix Refresh Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-1.7B` (Step 0) | 42.9% *(162/378)* | 56.3% *(213/378)* | 59.1% *(97/164)* | — | — | — | — |
| **`Sync Clean-KV` (`BF16, k=0`)** | 48.8% *(39.4 / 58.2)* | **58.9%** *(57.1 / 60.6)* | **60.1%** *(61.6 / 58.5)* | 0.0101 | **68.0%** | 4.29 | 0.0% |
| `In-Flight BF16 k=8 Naive` *(zero quant)* | 16.3% *(8.2 / 24.3)* | **48.3%** *(49.7 / 46.8, **-10.6**)* | **55.2%** *(62.8 / 47.6, **-4.9**)* | 0.0504 | 32.9% | **21.38** *(5.0×)* | 0.0% |
| `In-Flight BF16 k=8 Logged TIS` *(no refresh)* | 31.5% *(55.3 / 7.7)* | **48.9%** *(58.5 / 39.4, **-10.0**)* | **53.6%** *(63.4 / 43.9, **-6.5**)* | 0.0409 | 37.4% | 1.73 | 0.0% |
| **`In-Flight BF16 k=8 Refresh + TIS`** *(pure BF16)* | 30.9% *(55.6 / 6.3)* | **57.4%** *(59.3 / 55.6, **+9.1**)* | **59.8%** *(63.4 / 56.1, **+6.2**)* | **0.0161** | **47.3%** | **2.64** *(8.1× cut)* | **19.2%** |
| `In-Flight W4 k=8 Logged TIS` *(no refresh)* | 40.7% *(48.4 / 33.1)* | 55.4% *(56.4 / 54.5)* | 61.3% *(60.4 / 62.2)* | **0.5274** | **4.5%** | 1.55 | 0.0% |
| **`In-Flight W4 k=8 BF16-Fallback + TIS`** | 19.1% *(32.8 / 5.3)* | 55.7% *(55.8 / 55.6)* | 60.4% *(60.4 / 60.4)* | **0.0123** | **57.4%** | **0.62** *(lowest)* | 99.2% |

![2-Seed Multi-Turn Coding RLVR Results](results/figures/fig3_multiturn_rlvr_2seed.png)

---

### 3. Long-Context Multi-Turn CUDA-Event Prefill Roofline (`Exp 3`, Zero WDDM Paging)

Measured strictly inside 24 GB RTX 4090 VRAM (`B ∈ {1, 4, 8}`, `L_prefix ∈ {256, 512, 1024, 1536, 2048}`, `obs_len = 128`, `decode_len = 128`, `logits_to_keep = 1`):

| Batch $B$ × Prefix $L_{\text{prefix}}$ | Sync Clean-KV Prefill | In-Flight Stale-KV Obs Prefill | **Prefill Speedup** | End-to-End Turn-2 Wall Speedup |
|---|---:|---:|---:|---:|
| `B=1` × `L=2048` | 177.0 ms | 29.8 ms | **5.95×** | 1.04× |
| `B=4` × `L=2048` | 721.4 ms | 38.2 ms | **18.86×** | 1.16× |
| `B=8` × `L=1024` | 538.4 ms | 38.7 ms | **13.91×** | 1.11× |
| `B=8` × `L=1536` | 946.5 ms | 43.8 ms | **21.59×** | 1.15× |
| **`B=8` × `L=2048`** | **1,463.7 ms** | **48.8 ms** | **30.01×** | **1.20×** |

![RTX 4090 Multi-Turn Prefill Roofline](results/figures/fig4_prefill_roofline.png)

---

## Repository Layout

```text
inflight_rl/
├── pyproject.toml                       # PEP 621 / uv package configuration (transformers>=5.0.0)
├── LICENSE                              # MIT License
├── README.md                            # This overview
├── TECHNICAL_REPORT.md                  # Full derivations, cross-arch physics & honest analysis
├── src/inflight_rl/
│   ├── sandbox.py                       # 16-core isolated Python subprocess sandbox & 3-way decontam
│   ├── quant.py                         # Native Ada/Hopper FP8 (_scaled_mm), W4A16 & lag snapshot manager
│   ├── kv_engine.py                     # Batched DynamicCache In-Flight Weight Update & RoPE-exact Turn-2 engine
│   ├── objectives.py                    # Assistant-only masked multi-turn RLVR losses & per-turn ESS diagnostics
│   ├── exp1_stale_kv_physics.py         # Exp 1: Cross-arch 2D Stale-KV matrix, greedy drift & layer attribution
│   ├── exp2_multiturn_rlvr.py           # Exp 2: 2-seed 6-regime multi-turn coding RLVR (MBPP+ 378 & HE+ 164)
│   ├── exp3_prefill_roofline.py         # Exp 3: CUDA-Event long-context prefill vs. stale-KV roofline
│   ├── plotting.py                      # Publication figure generator (Figs 1–4)
│   └── cli.py                           # Unified CLI (`python -m inflight_rl.cli ...`)
├── tests/                               # 12 unit tests (autograd obs-mask, Qwen2/Qwen3 RoPE KV, PEFT restore, FP8 CUDA)
├── scripts/
│   ├── reproduce_all.ps1                # Full Windows RTX 4090 reproduction
│   └── reproduce_all.sh                 # Full Linux reproduction
└── results/                             # All 3 raw JSON experiment logs + 4 publication PNG figures
```

## Quickstart & Reproduction

```bash
# 1. Install with uv (Python 3.11+, transformers>=5.0.0, CUDA GPU recommended)
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"

# 2. Run all 12 unit tests (CUDA FP8 smoke auto-skips cleanly on CPU CI)
pytest -v

# 3. Reproduce experiments (100% public ungated HuggingFace Hub models & datasets)
python -m inflight_rl.cli exp3 --out-dir results
python -m inflight_rl.cli exp1 --out-dir results --warmup-steps 12
python -m inflight_rl.cli exp2 --out-dir results --steps 16 --seeds 42 123

# 4. Regenerate all 4 figures from saved JSON logs
python -m inflight_rl.cli plot --out-dir results
```

For full mathematical derivations, per-layer drift curves, Turn-1 procrastination analysis, and honest limitations, see [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).
