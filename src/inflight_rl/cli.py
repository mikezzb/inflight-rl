"""Command-line interface for reproducing all InFlight-RL experiments and publication figures."""
from __future__ import annotations

import argparse
from pathlib import Path

from inflight_rl.exp1_stale_kv_physics import run_exp1_stale_kv_physics
from inflight_rl.exp2_multiturn_rlvr import run_exp2_multiturn_rlvr
from inflight_rl.exp3_prefill_roofline import run_exp3_prefill_roofline
from inflight_rl.plotting import (
    plot_exp1_stale_kv_physics,
    plot_exp2_multiturn_rlvr,
    plot_exp3_prefill_roofline,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="inflight-rl", description="InFlight-RL experiment runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("exp1", help="Run Cross-Arch 2D In-Flight Stale-KV Physics, Dual-Direction & Layer Attribution")
    p1.add_argument("--out-dir", type=Path, default=Path("results"))
    p1.add_argument("--warmup-steps", type=int, default=12)

    p2 = sub.add_parser("exp2", help="Run 2-Seed Multi-Turn Coding RLVR (6 In-Flight regimes) on Full MBPP+ & HumanEval+")
    p2.add_argument("--out-dir", type=Path, default=Path("results"))
    p2.add_argument("--steps", type=int, default=16)
    p2.add_argument("--seeds", type=int, nargs="+", default=[42, 123])

    p3 = sub.add_parser("exp3", help="Run Long-Context Multi-Turn CUDA-Event Prefill vs. Stale-KV Roofline")
    p3.add_argument("--out-dir", type=Path, default=Path("results"))

    pp = sub.add_parser("plot", help="Regenerate all 4 publication figures from saved JSON logs")
    pp.add_argument("--out-dir", type=Path, default=Path("results"))

    args = parser.parse_args()
    out_dir: Path = args.out_dir
    fig_dir = out_dir / "figures"

    if args.cmd == "exp1":
        p = out_dir / "exp1_stale_kv_physics.json"
        run_exp1_stale_kv_physics(p, warmup_steps=args.warmup_steps)
        plot_exp1_stale_kv_physics(p, fig_dir / "fig1_stale_kv_physics.png", fig_dir / "fig2_layer_and_live_drift.png")
    elif args.cmd == "exp2":
        p = out_dir / "exp2_multiturn_rlvr.json"
        run_exp2_multiturn_rlvr(p, steps=args.steps, seeds=tuple(args.seeds))
        plot_exp2_multiturn_rlvr(p, fig_dir / "fig3_multiturn_rlvr_2seed.png")
    elif args.cmd == "exp3":
        p = out_dir / "exp3_prefill_roofline.json"
        run_exp3_prefill_roofline(p)
        plot_exp3_prefill_roofline(p, fig_dir / "fig4_prefill_roofline.png")
    elif args.cmd == "plot":
        if (out_dir / "exp1_stale_kv_physics.json").exists():
            plot_exp1_stale_kv_physics(
                out_dir / "exp1_stale_kv_physics.json",
                fig_dir / "fig1_stale_kv_physics.png",
                fig_dir / "fig2_layer_and_live_drift.png",
            )
        if (out_dir / "exp2_multiturn_rlvr.json").exists():
            plot_exp2_multiturn_rlvr(out_dir / "exp2_multiturn_rlvr.json", fig_dir / "fig3_multiturn_rlvr_2seed.png")
        if (out_dir / "exp3_prefill_roofline.json").exists():
            plot_exp3_prefill_roofline(out_dir / "exp3_prefill_roofline.json", fig_dir / "fig4_prefill_roofline.png")


if __name__ == "__main__":
    main()
