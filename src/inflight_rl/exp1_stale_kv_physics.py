"""Exp 1: Cross-Architecture 2D In-Flight Stale-KV Physics Matrix, Dual-Direction & Layer Attribution.

Measures the exact decomposition of Turn-2 off-policy mismatch under In-Flight Weight Updates across
both `Qwen/Qwen3-1.7B` (QK-Norm) and `Qwen/Qwen2.5-Coder-1.5B-Instruct` (no QK-Norm):
  1. Forward probe (`y_2 ~ pi_clean`): Full Stale vs. In-Flight Stale-KV vs. Pure Stale-KV Only
     across `{bf16, fp8, w4a16} x lag k in {0, 2, 4, 8, 12}`.
  2. Live on-trajectory sampling (`y_2 ~ pi_stale_KV`): verifies Gibbs sign flip, realistic live
     tail ratios, and direct Turn-2 hidden-test Pass@1 impact of stale-KV inference.
  3. Layer-wise K/V L2 drift & bottom-half vs. top-half selective layer refresh attribution.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from inflight_rl.kv_engine import (
    compute_prefix_kv,
    generate_batched_boltzmann,
    generate_turn2_from_prefix_kv,
    score_suffix_with_prefix_kv,
    splice_layer_kv,
)
from inflight_rl.objectives import (
    compute_mismatch_diagnostics,
    compute_multiturn_rlvr_loss,
    compute_sequence_logprobs,
)
from inflight_rl.quant import RolloutPrecision, RolloutPrecisionManager
from inflight_rl.sandbox import (
    CodingTask,
    extract_python_code,
    format_turn1_prompt,
    format_turn2_observation,
    grade_batch_parallel,
    load_coding_benchmarks,
)


def _run_model_physics(
    model_id: str,
    train_tasks: list[CodingTask],
    mbpp_plus: list[CodingTask],
    *,
    warmup_steps: int = 12,
    n_eval_probe: int = 64,
    max_trajs: int = 24,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    is_qwen3 = "qwen3" in model_id.lower()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = list({x for x in (tok.eos_token_id, im_end) if isinstance(x, int) and x >= 0})

    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, use_kernels=False).to(device)
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    prec_bf16 = RolloutPrecisionManager(model, precision="bf16", fast_merge_lora=True)
    snaps: dict[int, dict[str, torch.Tensor]] = {0: prec_bf16.snapshot_lora()}

    # 1. Run `warmup_steps` genuine BF16 RLVR steps on decontaminated training tasks
    print(f"\n[EXP1 {model_id}] Running {warmup_steps} real BF16 coding RLVR steps...", flush=True)
    for step in range(1, warmup_steps + 1):
        idxs = rng.choice(len(train_tasks), size=8, replace=False)
        btasks = [train_tasks[int(i)] for i in idxs]
        rep_prompts = [format_turn1_prompt(tok, t, is_qwen3=is_qwen3) for t in btasks for _ in range(4)]
        with prec_bf16.rollout_mode():
            model.eval()
            model.config.use_cache = True
            enc = tok(rep_prompts, return_tensors="pt", padding=True).to(device)
            p_len = enc["input_ids"].shape[1]
            seq_ids, comp_mask, _ = generate_batched_boltzmann(
                model, enc["input_ids"], enc["attention_mask"],
                stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                max_new_tokens=320, temperature=0.7, do_sample=True,
            )
            model.config.use_cache = False

        full_attn = torch.cat([enc["attention_mask"], comp_mask], dim=1)
        decoded = tok.batch_decode(seq_ids[:, p_len:], skip_special_tokens=True)
        codes = [extract_python_code(x) for x in decoded]
        rep_tasks = [t for t in btasks for _ in range(4)]
        grades = grade_batch_parallel(codes, rep_tasks, hidden=True, max_workers=12)
        r_mat = np.array([1.0 if ok else 0.0 for ok, _ in grades], dtype=np.float64).reshape(8, 4)
        stds = r_mat.std(axis=1, keepdims=True)
        adv_flat = torch.tensor(
            np.where(stds > 1e-8, (r_mat - r_mat.mean(axis=1, keepdims=True)) / (stds + 1e-8), 0.0).ravel(),
            dtype=torch.float32, device=device,
        )
        active_idx = torch.where(adv_flat.abs() > 1e-8)[0]

        # Build assistant-only mask aligned with sequence logprobs `[1 .. L-1]`
        assist_mask = torch.zeros((seq_ids.shape[0], seq_ids.shape[1] - 1), dtype=torch.long, device=device)
        assist_mask[:, p_len - 1 :] = comp_mask

        gn_val = 0.0
        if len(active_idx) > 0:
            with torch.no_grad():
                old_chunks = []
                for s0 in range(0, seq_ids.shape[0], 8):
                    lp, _ = compute_sequence_logprobs(model, seq_ids[s0:s0+8], full_attn[s0:s0+8], temperature=0.7)
                    old_chunks.append(lp)
                old_lp = torch.cat(old_chunks, dim=0)
            model.train()
            tot_tok = float(assist_mask[active_idx].sum().clamp(min=1.0).item())
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, len(active_idx), 4):
                sub = active_idx[s0 : s0 + 4]
                cur_lp, _ = compute_sequence_logprobs(model, seq_ids[sub], full_attn[sub], temperature=0.7)
                loss_sum, _ = compute_multiturn_rlvr_loss("naive_recompute", cur_lp, old_lp[sub], old_lp[sub], adv_flat[sub], assist_mask[sub])
                (loss_sum / tot_tok).backward()
            gn_val = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()

        snaps[step] = prec_bf16.snapshot_lora()
        if step % 4 == 0:
            print(f"  [{model_id} warmup s={step:2d}/{warmup_steps}] rew={r_mat.mean():.3f} act={len(active_idx):2d}/32 gn={gn_val:.3f}", flush=True)
        del enc, seq_ids, comp_mask, full_attn, assist_mask, adv_flat
        torch.cuda.empty_cache()

    # 2. Collect real failing Turn-1 -> Turn-2 repair trajectories on MBPP+ under theta_12 (clean BF16)
    probe_tasks = mbpp_plus[:n_eval_probe]
    t1_prompts = [format_turn1_prompt(tok, t, is_qwen3=is_qwen3) for t in probe_tasks]
    t1_texts: list[str] = []
    with prec_bf16.rollout_mode(snaps[warmup_steps]):
        model.eval()
        model.config.use_cache = True
        for i in range(0, len(t1_prompts), 16):
            enc = tok(t1_prompts[i : i + 16], return_tensors="pt", padding=True).to(device)
            seq_ids, _, _ = generate_batched_boltzmann(
                model, enc["input_ids"], enc["attention_mask"],
                stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                max_new_tokens=320, temperature=0.7, do_sample=False,
            )
            t1_texts.extend(tok.batch_decode(seq_ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))

    t1_codes = [extract_python_code(x) for x in t1_texts]
    t1_pub = grade_batch_parallel(t1_codes, probe_tasks, hidden=False, max_workers=12)
    fail_indices = [i for i, (ok, _) in enumerate(t1_pub) if not ok]
    # If fewer than 16 failed greedy T1, also sample T1 at temp=0.7 on remaining tasks so we have rich repair traces
    selected_fails = fail_indices[:max_trajs]

    trajs: list[dict] = []
    with prec_bf16.rollout_mode(snaps[warmup_steps]):
        model.eval()
        model.config.use_cache = True
        for orig_i in selected_fails:
            prefix_str = t1_prompts[orig_i] + t1_texts[orig_i]
            obs_str = format_turn2_observation(t1_pub[orig_i][1], is_qwen3=is_qwen3)
            p_ids = tok(prefix_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            o_ids = tok(obs_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            ckv = compute_prefix_kv(model, p_ids)
            t2_res = generate_turn2_from_prefix_kv(
                model, p_ids.shape[1], o_ids, ckv,
                stop_ids=stop_ids, max_new_tokens=320, temperature=0.7, do_sample=False,
            )
            if t2_res.turn2_ids.shape[1] < 10:
                continue
            suf_ids = torch.cat([o_ids, t2_res.turn2_ids], dim=1)
            t2_text = tok.decode(t2_res.turn2_ids[0], skip_special_tokens=True)
            trajs.append({
                "task": probe_tasks[orig_i],
                "task_id": probe_tasks[orig_i].task_id,
                "prefix_ids": p_ids,
                "obs_ids": o_ids,
                "suffix_ids": suf_ids,
                "t2_start": int(o_ids.shape[1]),
                "prefix_len": int(p_ids.shape[1]),
                "t2_len": int(t2_res.turn2_ids.shape[1]),
                "clean_t2_code": extract_python_code(t2_text),
                "clean_kv": ckv,
                "clean_lp": score_suffix_with_prefix_kv(model, p_ids, suf_ids, ckv, int(o_ids.shape[1]), temperature=0.7),
            })

    clean_t2_grades = grade_batch_parallel(
        [tr["clean_t2_code"] for tr in trajs], [tr["task"] for tr in trajs], hidden=True, max_workers=12
    )
    clean_repair_acc = sum(1 for ok, _ in clean_t2_grades if ok) / max(1, len(trajs))
    print(
        f"[EXP1 {model_id}] Collected {len(trajs)} real 2-turn repair trajectories | "
        f"mean_prefix={np.mean([t['prefix_len'] for t in trajs]):.1f} tok | "
        f"Clean-KV T2 Hidden Repair Acc={clean_repair_acc*100:.1f}%",
        flush=True,
    )

    def _agg(ref_lps: list[torch.Tensor], oth_lps: list[torch.Tensor]) -> dict:
        max_l = max(x.shape[1] for x in ref_lps)
        tr_p = torch.zeros((len(ref_lps), max_l), device=device)
        in_p = torch.zeros((len(ref_lps), max_l), device=device)
        m = torch.zeros((len(ref_lps), max_l), dtype=torch.long, device=device)
        for idx, (a, b) in enumerate(zip(ref_lps, oth_lps)):
            L = a.shape[1]
            tr_p[idx, :L] = a[0]
            in_p[idx, :L] = b[0]
            m[idx, :L] = 1
        d, _ = compute_mismatch_diagnostics(tr_p, in_p, m)
        return d.to_dict()

    clean_lps = [tr["clean_lp"] for tr in trajs]
    physics_grid: dict[str, dict] = {}
    layer_attr: list[dict] = []
    live_stale_results: list[dict] = []

    for prec_name in ("bf16", "fp8", "w4a16"):
        pmgr = RolloutPrecisionManager(model, precision=prec_name, fast_merge_lora=True)
        for k in (0, 2, 4, 8, 12):
            snap_old = snaps[max(0, warmup_steps - k)]
            snap_cur = snaps[warmup_steps]
            key = f"{prec_name}_k{k}"

            # 1) Stale prefix KV under (prec_name, theta_{t-k}) + Full Stale Turn-2 scoring
            stale_kvs: list[DynamicCache] = []
            full_stale_lps: list[torch.Tensor] = []
            with pmgr.rollout_mode(snap_old):
                for tr in trajs:
                    skv = compute_prefix_kv(model, tr["prefix_ids"])
                    stale_kvs.append(skv)
                    full_stale_lps.append(score_suffix_with_prefix_kv(model, tr["prefix_ids"], tr["suffix_ids"], skv, tr["t2_start"], temperature=0.7))

            # 2) In-Flight Weight Update: fresh Turn-2 weights (prec_name, theta_t) attending to stale KV(prec_name, theta_{t-k})
            inflight_lps: list[torch.Tensor] = []
            with pmgr.rollout_mode(snap_cur):
                for tr, skv in zip(trajs, stale_kvs):
                    inflight_lps.append(score_suffix_with_prefix_kv(model, tr["prefix_ids"], tr["suffix_ids"], skv, tr["t2_start"], temperature=0.7))

            # 3) Pure Stale-KV Only: EXACT BF16 trainer weights theta_t on Turn 2, ONLY prefix KV is stale!
            pure_kv_lps: list[torch.Tensor] = []
            with prec_bf16.rollout_mode(snap_cur):
                for tr, skv in zip(trajs, stale_kvs):
                    pure_kv_lps.append(score_suffix_with_prefix_kv(model, tr["prefix_ids"], tr["suffix_ids"], skv, tr["t2_start"], temperature=0.7))

            d_full = _agg(clean_lps, full_stale_lps)
            d_inf = _agg(clean_lps, inflight_lps)
            d_pure = _agg(clean_lps, pure_kv_lps)
            frac_pure = round(d_pure["mean_abs_dlogp"] / max(1e-8, d_full["mean_abs_dlogp"]), 3) if d_full["mean_abs_dlogp"] > 0 else 0.0
            physics_grid[key] = {
                "precision": prec_name,
                "lag_k": k,
                "full_stale": d_full,
                "inflight_stale_kv": d_inf,
                "pure_stale_kv_bf16_t2": d_pure,
                "pure_kv_share_of_full": frac_pure,
            }
            print(
                f"  [{model_id.split('/')[-1]:22s} {key:9s}] "
                f"FULL={d_full['mean_abs_dlogp']:.5f} (r={d_full['max_tok_ratio']:7.1f}) | "
                f"INFLIGHT={d_inf['mean_abs_dlogp']:.5f} (r={d_inf['max_tok_ratio']:7.1f} ess={d_inf['seq_ess_frac']*100:4.1f}%) | "
                f"PURE_KV={d_pure['mean_abs_dlogp']:.5f} ({frac_pure*100:4.1f}% of full)",
                flush=True,
            )

            # Layer-wise K/V drift & bottom-vs-top refresh at bf16_k8 and fp8_k8
            if key in ("bf16_k8", "fp8_k8"):
                n_layers = len(trajs[0]["clean_kv"].layers)
                k_rel, v_rel = [], []
                for li in range(n_layers):
                    kr, vr = [], []
                    for tr, skv in zip(trajs, stale_kvs):
                        kc, vc = tr["clean_kv"].layers[li].keys.float(), tr["clean_kv"].layers[li].values.float()
                        ks, vs = skv.layers[li].keys.float(), skv.layers[li].values.float()
                        kr.append(float((ks - kc).norm().item() / max(1e-6, kc.norm().item())))
                        vr.append(float((vs - vc).norm().item() / max(1e-6, vc.norm().item())))
                    k_rel.append(round(float(np.mean(kr)), 5))
                    v_rel.append(round(float(np.mean(vr)), 5))
                half = n_layers // 2
                with prec_bf16.rollout_mode(snap_cur):
                    bot_lps = [
                        score_suffix_with_prefix_kv(model, tr["prefix_ids"], tr["suffix_ids"], splice_layer_kv(skv, tr["clean_kv"], set(range(0, half))), tr["t2_start"], temperature=0.7)
                        for tr, skv in zip(trajs, stale_kvs)
                    ]
                    top_lps = [
                        score_suffix_with_prefix_kv(model, tr["prefix_ids"], tr["suffix_ids"], splice_layer_kv(skv, tr["clean_kv"], set(range(half, n_layers))), tr["t2_start"], temperature=0.7)
                        for tr, skv in zip(trajs, stale_kvs)
                    ]
                layer_attr.append({
                    "regime": key,
                    "n_layers": n_layers,
                    "per_layer_k_rel_l2": k_rel,
                    "per_layer_v_rel_l2": v_rel,
                    "refresh_bottom_half": _agg(clean_lps, bot_lps),
                    "refresh_top_half": _agg(clean_lps, top_lps),
                })

            # Live On-Trajectory Sampling (y_2 ~ pi_stale_KV!) on key production regimes
            if key in ("bf16_k4", "bf16_k8", "bf16_k12", "fp8_k0", "fp8_k4", "fp8_k8"):
                live_inf_lps: list[torch.Tensor] = []
                live_clean_lps: list[torch.Tensor] = []
                live_codes: list[str] = []
                live_slice = list(zip(trajs[:12], stale_kvs[:12]))
                for tr, skv in live_slice:
                    # Generate LIVE Turn-2 repair under In-Flight (prec_name, theta_t, stale_kv)
                    with pmgr.rollout_mode(snap_cur):
                        gen_res = generate_turn2_from_prefix_kv(
                            model, tr["prefix_len"], tr["obs_ids"], skv,
                            stop_ids=stop_ids, max_new_tokens=288, temperature=0.7, do_sample=False,
                        )
                    live_suf = torch.cat([tr["obs_ids"], gen_res.turn2_ids], dim=1)
                    live_inf_lps.append(gen_res.turn2_logprobs)
                    live_codes.append(extract_python_code(tok.decode(gen_res.turn2_ids[0], skip_special_tokens=True)))
                    # Score the EXACT live-sampled Turn-2 tokens on the clean BF16 trainer!
                    with prec_bf16.rollout_mode(snap_cur):
                        live_clean_lps.append(
                            score_suffix_with_prefix_kv(model, tr["prefix_ids"], live_suf, tr["clean_kv"], tr["t2_start"], temperature=0.7)
                        )
                d_live = _agg(live_clean_lps, live_inf_lps)
                live_grades = grade_batch_parallel(live_codes, [tr["task"] for tr, _ in live_slice], hidden=True, max_workers=12)
                live_acc = sum(1 for ok, _ in live_grades if ok) / max(1, len(live_slice))
                clean_slice_acc = sum(1 for ok, _ in clean_t2_grades[: len(live_slice)] if ok) / max(1, len(live_slice))
                live_stale_results.append({
                    "regime": key,
                    "precision": prec_name,
                    "lag_k": k,
                    "n_live": len(live_slice),
                    "live_y_sim_stale_diag": d_live,
                    "live_t2_hidden_repair_acc": round(live_acc, 4),
                    "clean_t2_hidden_repair_acc": round(clean_slice_acc, 4),
                })
                print(
                    f"    [LIVE y~pi_stale {key:8s}] signed={d_live['signed_dlogp_mean']:+.5f} "
                    f"|dlp|={d_live['mean_abs_dlogp']:.5f} max_r={d_live['max_tok_ratio']:6.1f} "
                    f"ess={d_live['seq_ess_frac']*100:4.1f}% | live_repair={live_acc*100:.1f}% (clean={clean_slice_acc*100:.1f}%)",
                    flush=True,
                )

            del stale_kvs
            torch.cuda.empty_cache()
        del pmgr
        gc.collect()
        torch.cuda.empty_cache()

    del model, base, opt, prec_bf16, trajs
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "warmup_steps": warmup_steps,
        "n_trajs": len(clean_lps),
        "clean_t2_hidden_repair_acc": round(clean_repair_acc, 4),
        "physics_grid": physics_grid,
        "layer_attribution": layer_attr,
        "live_on_trajectory": live_stale_results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run_exp1_stale_kv_physics(
    out_path: Path,
    *,
    models: tuple[str, ...] = ("Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    warmup_steps: int = 12,
    device: str = "cuda",
) -> dict:
    train_tasks, mbpp_plus, he_plus, decontam = load_coding_benchmarks(max_train=1200)
    print(f"[EXP1 DATA] {decontam.to_dict()}", flush=True)
    results_by_model = {}
    for mid in models:
        results_by_model[mid] = _run_model_physics(
            mid, train_tasks, mbpp_plus, warmup_steps=warmup_steps, device=device
        )
    payload = {
        "decontamination": decontam.to_dict(),
        "models": results_by_model,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[EXP1 SAVED] {out_path}", flush=True)
    return payload
