"""Publication-grade figure generators for InFlight-RL (Figs 1–4)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)


def plot_exp1_stale_kv_physics(json_path: Path, out_fig1: Path, out_fig2: Path) -> None:
    """Fig 1: Half-the-Drift Law & Cross-Version Attention Shear (Qwen3 vs Qwen2.5-Coder).
    Fig 2: Live On-Trajectory Gibbs Sign Flip + 28-Layer Stale-KV Attribution."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    models = list(data["models"].keys())
    lags = [0, 2, 4, 8, 12]

    # ---- FIG 1: 3-panel Stale-KV Physics across both architectures ----
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.8), dpi=220)
    colors = {"Qwen/Qwen3-1.7B": "#1f77b4", "Qwen/Qwen2.5-Coder-1.5B-Instruct": "#ff7f0e"}
    short_names = {m: m.split("/")[-1] for m in models}

    # Panel A: BF16 Full Stale vs Pure Stale-KV Only (proving the ~50% Stale-KV Law!)
    for mid in models:
        g = data["models"][mid]["physics_grid"]
        full_y = [g[f"bf16_k{k}"]["full_stale"]["mean_abs_dlogp"] for k in lags]
        pure_y = [g[f"bf16_k{k}"]["pure_stale_kv_bf16_t2"]["mean_abs_dlogp"] for k in lags]
        c = colors.get(mid, "#2ca02c")
        axes[0].plot(lags, full_y, "-o", color=c, lw=2.2, label=f"{short_names[mid]} Full Stale")
        axes[0].plot(lags, pure_y, "--s", color=c, lw=2.0, alpha=0.85, label=f"{short_names[mid]} Pure Stale-KV Only")
    axes[0].set_title("BF16: Pure Stale-KV Causes ~50% of Total Drift", fontweight="bold")
    axes[0].set_xlabel("In-Flight Policy Lag k (RLVR Steps)")
    axes[0].set_ylabel("Turn-2 Mean |Δ log π|")
    axes[0].set_xticks(lags)
    axes[0].legend(fontsize=7.6)

    # Panel B: Residual In-Flight Stale-KV Max Importance Ratio (No exp(20) clamp saturation!)
    x_k = [2, 4, 8, 12]
    m0 = models[0]
    g0 = data["models"][m0]["physics_grid"]
    bf_inf_0 = [g0[f"bf16_k{k}"]["inflight_stale_kv"]["max_tok_ratio"] for k in x_k]
    fp_inf_0 = [g0[f"fp8_k{k}"]["inflight_stale_kv"]["max_tok_ratio"] for k in x_k]
    axes[1].plot(x_k, bf_inf_0, "-o", color="#d62728", lw=2.2, label=f"{short_names[m0]} BF16 In-Flight KV")
    axes[1].plot(x_k, fp_inf_0, "--D", color="#9467bd", lw=2.2, label=f"{short_names[m0]} FP8 In-Flight KV")
    if len(models) > 1:
        m1 = models[1]
        g1 = data["models"][m1]["physics_grid"]
        bf_inf_1 = [g1[f"bf16_k{k}"]["inflight_stale_kv"]["max_tok_ratio"] for k in x_k]
        w4_inf_1 = [g1[f"w4a16_k{k}"]["inflight_stale_kv"]["max_tok_ratio"] for k in x_k]
        axes[1].plot(x_k, bf_inf_1, "-s", color="#ff7f0e", lw=1.9, label=f"{short_names[m1]} BF16 In-Flight KV")
        axes[1].plot(x_k, w4_inf_1, ":^", color="#2ca02c", lw=1.9, label=f"{short_names[m1]} W4A16 In-Flight KV")
    axes[1].set_yscale("log")
    axes[1].set_title("Residual In-Flight Stale-KV Max Token Ratio", fontweight="bold")
    axes[1].set_xlabel("In-Flight Policy Lag k (Steps)")
    axes[1].set_ylabel("Turn-2 Max Importance Ratio (Log)")
    axes[1].set_xticks(x_k)
    axes[1].legend(fontsize=7.5)

    # Panel C: Sequence ESS Collapse Heatmap (Precision x Lag, In-Flight Stale-KV on primary model)
    precs = ["bf16", "fp8", "w4a16"]
    mat = np.array([[g0[f"{p}_k{k}"]["inflight_stale_kv"]["seq_ess_frac"] * 100.0 for k in lags] for p in precs])
    sns.heatmap(
        mat, annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100,
        xticklabels=[f"k={k}" for k in lags],
        yticklabels=["BF16", "Native FP8", "W4A16"],
        ax=axes[2], cbar_kws={"label": "Turn-2 Seq ESS (%)"},
    )
    axes[2].set_title(f"In-Flight Stale-KV Turn-2 Seq ESS% ({short_names[m0]})", fontweight="bold")
    axes[2].set_xlabel("In-Flight Policy Lag k")

    fig.suptitle("In-Flight Weight Updates Without KV Refresh Preserve ~50% of Off-Policy Drift & Induce Q–K Subspace Shear", fontsize=12.4, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_fig1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig1, bbox_inches="tight")
    plt.close(fig)

    # ---- FIG 2: Layer-Wise Attribution + Live On-Trajectory (y_2 ~ pi_stale_KV) ----
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.2, 4.6), dpi=220)
    la_list = data["models"][m0]["layer_attribution"]
    for item, col in zip(la_list, ["#1f77b4", "#d62728"]):
        layers = np.arange(item["n_layers"])
        axes2[0].plot(layers, item["per_layer_k_rel_l2"], "-o", markersize=3.5, lw=1.8, color=col, label=f"{item['regime']} Key ΔL2")
        axes2[0].plot(layers, item["per_layer_v_rel_l2"], "--", lw=1.5, color=col, alpha=0.7, label=f"{item['regime']} Val ΔL2")
    axes2[0].set_title("Per-Layer Stale-KV Relative L2 Drift (Compounds w/ Depth)", fontweight="bold")
    axes2[0].set_xlabel("Transformer Layer Index")
    axes2[0].set_ylabel("Relative L2 Drift ||KV_stale - KV_clean|| / ||KV_clean||")
    axes2[0].legend(fontsize=7.8)

    # Panel B: Live On-Trajectory Signed Drift & Max Ratio (y_2 ~ pi_stale_KV)
    live = data["models"][m0]["live_on_trajectory"]
    l_labels = [x["regime"] for x in live]
    l_signed = [x["live_y_sim_stale_diag"]["signed_dlogp_mean"] for x in live]
    l_abs = [x["live_y_sim_stale_diag"]["mean_abs_dlogp"] for x in live]
    x = np.arange(len(l_labels))
    axes2[1].bar(x - 0.18, l_abs, 0.35, color="#1f77b4", label="Live |Δ log π|")
    axes2[1].bar(x + 0.18, l_signed, 0.35, color="#d62728", label="Live Signed Δ log π (-KL)")
    axes2[1].axhline(0.0, color="black", lw=0.8)
    axes2[1].set_xticks(x)
    axes2[1].set_xticklabels(l_labels, rotation=20, fontsize=8.5)
    axes2[1].set_title("Greedy Stale-KV Rollout (y_2 = argmax pi_stale) Signed Drift", fontweight="bold")
    axes2[1].set_ylabel("Log-Probability Divergence")
    axes2[1].legend(fontsize=8.0)

    # Panel C: Bottom-Half vs Top-Half Layer Refresh Ablation (k=8)
    bar_labels, bar_dlp, bar_ess = [], [], []
    for item in la_list:
        reg = item["regime"]
        full_kv = g0[reg]["pure_stale_kv_bf16_t2"]
        bar_labels.extend([f"{reg}\nAll Stale", f"{reg}\nRef Bot14", f"{reg}\nRef Top14"])
        bar_dlp.extend([full_kv["mean_abs_dlogp"], item["refresh_bottom_half"]["mean_abs_dlogp"], item["refresh_top_half"]["mean_abs_dlogp"]])
        bar_ess.extend([full_kv["seq_ess_frac"] * 100, item["refresh_bottom_half"]["seq_ess_frac"] * 100, item["refresh_top_half"]["seq_ess_frac"] * 100])
    xb = np.arange(len(bar_labels))
    bars = axes2[2].bar(xb, bar_dlp, color=["#d62728", "#2ca02c", "#ff7f0e"] * len(la_list), edgecolor="black", lw=0.6)
    for b, e in zip(bars, bar_ess):
        axes2[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.003, f"ESS\n{e:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes2[2].set_ylim(0, max(bar_dlp) * 1.32)
    axes2[2].set_xticks(xb)
    axes2[2].set_xticklabels(bar_labels, fontsize=7.6)
    axes2[2].set_title("Partial Layer Refresh Cannot Eliminate Deep Drift", fontweight="bold")
    axes2[2].set_ylabel("Pure Stale-KV |Δ log π|")

    fig2.suptitle(f"Mechanistic Stale-KV Attribution & Live Rollout Verification ({short_names[m0]}, RTX 4090)", fontsize=12.4, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig2.savefig(out_fig2, bbox_inches="tight")
    plt.close(fig2)


def plot_exp2_multiturn_rlvr(json_path: Path, out_png: Path) -> None:
    """Fig 3: 2-Seed Multi-Turn Coding RLVR Results on Full MBPP+ (N=378) & HumanEval+ (N=164)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    if not summary:
        return
    b_mbpp = data["base_eval"]["mbpp_plus"]
    b_he = data["base_eval"]["humaneval_plus"]
    base_mbpp = b_mbpp["t2_hid_correct"] / b_mbpp["n_eval"] * 100.0
    base_he = b_he["t2_hid_correct"] / b_he["n_eval"] * 100.0

    names = list(summary.keys())
    short = {
        "sync_clean_kv_bf16": "Sync Clean\n(BF16 k=0)",
        "inflight_bf16_k8_naive": "BF16 k=8\nNaive",
        "inflight_bf16_k8_logged_tis": "BF16 k=8\nLogged TIS",
        "inflight_bf16_k8_refresh_tis": "BF16 k=8\nRefresh+TIS",
        "inflight_w4_k8_naive": "W4 k=8\nNaive",
        "inflight_w4_k8_logged_tis": "W4 k=8\nLogged TIS",
        "inflight_w4_k8_bf16_fallback_tis": "W4 k=8 BF16\nFallback+TIS",
    }
    labels = [short.get(n, n) for n in names]
    mbpp_means = [summary[n]["mbpp_t2_hid_mean"] * 100.0 for n in names]
    he_means = [summary[n]["he_t2_hid_mean"] * 100.0 for n in names]
    peak_gns = [summary[n]["peak_grad_norm_max"] for n in names]
    t2_dlps = [summary[n]["mean_t2_abs_dlogp"] for n in names]
    cols = ["#1f77b4", "#d62728", "#17becf", "#ff7f0e", "#2ca02c", "#9467bd"][: len(names)]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), dpi=220)
    x = np.arange(len(names))

    # Panel A: Full MBPP+ (N=378) 2-Seed Hidden Pass@1 (with individual seed dots!)
    bars = axes[0].bar(x, mbpp_means, color=cols, edgecolor="black", lw=0.6, alpha=0.88)
    axes[0].axhline(base_mbpp, color="#444444", linestyle="--", lw=1.3, label=f"Base Step-0 T2 ({base_mbpp:.1f}%)")
    for xi, n in enumerate(names):
        pts = [v * 100.0 for v in summary[n]["mbpp_t2_hid_per_seed"]]
        axes[0].scatter([xi] * len(pts), pts, color="black", s=26, zorder=6)
        y_txt = max(mbpp_means[xi], max(pts)) + 1.4
        axes[0].text(xi, y_txt, f"{mbpp_means[xi]:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.6)
    axes[0].set_ylabel("2-Turn Hidden Stress-Test Pass@1 (%)")
    axes[0].set_ylim(0, max(mbpp_means + [base_mbpp]) + 13)
    axes[0].set_title("Full MBPP+ (N=378, 2-Seed Mean + Dots)", fontweight="bold")
    axes[0].legend(fontsize=8.0, loc="lower right")

    # Panel B: Zero-Shot Full HumanEval+ (N=164) 2-Seed Hidden Pass@1
    axes[1].bar(x, he_means, color=cols, edgecolor="black", lw=0.6, alpha=0.88)
    axes[1].axhline(base_he, color="#444444", linestyle="--", lw=1.3, label=f"Base Step-0 T2 ({base_he:.1f}%)")
    for xi, n in enumerate(names):
        pts = [v * 100.0 for v in summary[n]["he_t2_hid_per_seed"]]
        axes[1].scatter([xi] * len(pts), pts, color="black", s=26, zorder=6)
        y_txt = max(he_means[xi], max(pts)) + 1.4
        axes[1].text(xi, y_txt, f"{he_means[xi]:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.6)
    axes[1].set_ylabel("2-Turn Hidden Stress-Test Pass@1 (%)")
    axes[1].set_ylim(0, max(he_means + [base_he]) + 13)
    axes[1].set_title("Zero-Shot Full HumanEval+ (N=164, 2-Seed)", fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower right")

    # Panel C: Stability Telemetry (Log-Scale Peak Grad Norm & Mean Turn-2 |Δ log π|)
    b3 = axes[2].bar(x, peak_gns, color=cols, edgecolor="black", lw=0.6, alpha=0.88)
    axes[2].set_yscale("log")
    for b, gn, dlp in zip(b3, peak_gns, t2_dlps):
        axes[2].text(b.get_x() + b.get_width()/2, gn * 1.18, f"gn={gn:.2f}\n|Δ|={dlp:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.6)
    axes[2].set_ylabel("Max Pre-Clip Gradient Norm (Log, 2 Seeds)")
    axes[2].set_ylim(max(0.1, min(peak_gns) * 0.4), max(peak_gns) * 3.0)
    axes[2].set_title("Training Stability & Live Turn-2 Stale-KV Drift", fontweight="bold")

    fig.suptitle("Multi-Turn Coding RLVR Under In-Flight Stale-KV (Qwen3-1.7B, 2 Seeds, Full MBPP+ & HumanEval+)", fontsize=12.2, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_exp3_prefill_roofline(json_path: Path, out_png: Path) -> None:
    """Fig 4: Long-Context CUDA-Event Prefill Speedup & Turn-2 Wall-Clock Pareto Roofline."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    b_vals = sorted({r["batch_size"] for r in rows})
    l_vals = sorted({r["prefix_len"] for r in rows})

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.6), dpi=220)
    cols = {1: "#1f77b4", 4: "#ff7f0e", 8: "#2ca02c", 16: "#9467bd"}

    # Panel A: Prefill Latency (Clean Full Recompute vs Stale Incremental Obs Prefill at B=8)
    b_focus = 8 if 8 in b_vals else b_vals[-1]
    r_f = [r for r in rows if r["batch_size"] == b_focus]
    xs = [r["prefix_len"] for r in r_f]
    axes[0].plot(xs, [r["clean_prefill_ms"] for r in r_f], "-o", color="#d62728", lw=2.2, label="Sync Clean-KV Full Prefill")
    axes[0].plot(xs, [r["stale_obs_prefill_ms"] for r in r_f], "-s", color="#2ca02c", lw=2.2, label="In-Flight Stale-KV Obs-Only Prefill")
    axes[0].set_title(f"Turn-2 Prefill Latency vs. Prefix Length (B={b_focus})", fontweight="bold")
    axes[0].set_xlabel("Turn-1 Cached Prefix Length (Tokens)")
    axes[0].set_ylabel("CUDA-Event Prefill Time (ms)")
    axes[0].set_xticks(l_vals)
    axes[0].legend(fontsize=8.2)

    # Panel B: Prefill Speedup Factor across Batch Sizes
    for b in b_vals:
        rb = [r for r in rows if r["batch_size"] == b]
        axes[1].plot([r["prefix_len"] for r in rb], [r["prefill_speedup"] for r in rb], "-o", lw=2.1, color=cols.get(b, "#333"), label=f"Batch B={b}")
    axes[1].set_title("Prefill Speedup From In-Flight Stale-KV Reuse", fontweight="bold")
    axes[1].set_xlabel("Turn-1 Cached Prefix Length (Tokens)")
    axes[1].set_ylabel("Prefill Speedup (×)")
    axes[1].set_xticks(l_vals)
    axes[1].legend(fontsize=8.5)

    # Panel C: End-to-End Turn-2 Wall-Clock Breakdown at max B
    b_max = max(b_vals)
    rm = [r for r in rows if r["batch_size"] == b_max]
    xi = np.arange(len(rm))
    w = 0.26
    axes[2].bar(xi - w, [r["sync_turn2_total_ms"] for r in rm], w, color="#d62728", label="Sync Clean-KV")
    axes[2].bar(xi, [r["selective25_turn2_total_ms"] for r in rm], w, color="#9467bd", label="Selective 25% Refresh")
    axes[2].bar(xi + w, [r["inflight_turn2_total_ms"] for r in rm], w, color="#2ca02c", label="In-Flight Stale-KV")
    max_y = max(r["sync_turn2_total_ms"] for r in rm)
    for idx_i, r in enumerate(rm):
        axes[2].text(idx_i + w + 0.04, r["inflight_turn2_total_ms"] + max_y * 0.02, f"{r['turn2_wall_speedup']:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a7f37")
    axes[2].set_ylim(0, max_y * 1.15)
    axes[2].set_xticks(xi)
    axes[2].set_xticklabels([str(r["prefix_len"]) for r in rm])
    axes[2].set_title(f"End-to-End Turn-2 Wall-Clock (B={b_max}, Decode=128)", fontweight="bold")
    axes[2].set_xlabel("Turn-1 Prefix Length (Tokens)")
    axes[2].set_ylabel("Total Turn-2 Latency (ms)")
    axes[2].legend(fontsize=7.8)

    fig.suptitle(f"RTX 4090 CUDA-Event Multi-Turn Roofline: Why Async Engines Refuse to Recompute Prefix KV ({data['model_id']})", fontsize=12.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
