"""Exp 2: Controlled 2-Seed Multi-Turn Coding RLVR Under In-Flight Weight Updates (6 Regimes).

Evaluates 6 production In-Flight RLVR regimes on `Qwen/Qwen3-1.7B` trained on strictly decontaminated
KodCode + MBPP-train with real 16-core isolated Python execution and strict assistant-only loss masking:
  1. `sync_clean_kv_bf16`: On-policy BF16 ceiling (k=0, clean KV recompute).
  2. `inflight_bf16_k8_naive`: Pure BF16 + In-Flight lag k=8 stale KV; naive trainer recomputes clean
     logprobs assuming fresh Turn-2 weights are "on-policy" (drops hidden Stale-KV IS weight).
  3. `inflight_bf16_k8_logged_tis`: Pure BF16 + In-Flight lag k=8 stale KV, logged `infer_lp` + Token-TIS (C=2.0).
  4. `inflight_bf16_k8_refresh_tis`: Unconfounded Pure BF16 selective prefix-KV refresh (`|Delta_t2| > 0.03`) + Token-TIS.
  5. `inflight_w4_k8_logged_tis`: Super-critical W4A16 x lag k=8 stale KV, logged `infer_lp` + Token-TIS (no KV refresh).
  6. `inflight_w4_k8_bf16_fallback_tis`: Super-critical W4A16 x lag k=8 with drift-gated BF16-fallback prefix refresh (`|Delta_t2| > 0.12`) + Token-TIS.

All final checkpoints are evaluated deterministically at unified `eval_batch_size=24` on:
  - FULL `evalplus/mbppplus` (`N=378`, reporting Turn-1 Public/Hidden, Turn-2 Public/Hidden, Repair Gain, & Reward-Hacking Gap)
  - FULL `evalplus/humanevalplus` (`N=164`, zero-shot out-of-distribution generalization).
"""
from __future__ import annotations

import gc
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from inflight_rl.kv_engine import (
    CUDATimer,
    compute_prefix_kv,
    generate_batched_boltzmann,
    generate_turn2_batched_from_prefix_kv,
)
from inflight_rl.objectives import (
    ObjectiveName,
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


@dataclass(frozen=True)
class MultiTurnRegime:
    name: str
    precision: RolloutPrecision
    lag_k: int
    stale_kv_turn2: bool
    objective: ObjectiveName
    selective_refresh_thresh: float | None = None  # If set, refresh prefix KV when |dlogp_t2| > thresh


def evaluate_multiturn_benchmark(
    model,
    tok,
    tasks: list[CodingTask],
    stop_ids: list[int],
    *,
    is_qwen3: bool = True,
    eval_batch_size: int = 24,
    max_new_tokens: int = 320,
    device: str = "cuda",
) -> dict:
    """Deterministic greedy 2-turn evaluation reporting Public vs. Hidden Pass@1 (catching reward hacking)."""
    t0 = time.perf_counter()
    model.eval()
    model.config.use_cache = True

    t1_prompts = [format_turn1_prompt(tok, t, is_qwen3=is_qwen3) for t in tasks]
    t1_texts: list[str] = []
    for i in range(0, len(t1_prompts), eval_batch_size):
        enc = tok(t1_prompts[i : i + eval_batch_size], return_tensors="pt", padding=True).to(device)
        seq_ids, _, _ = generate_batched_boltzmann(
            model, enc["input_ids"], enc["attention_mask"],
            stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
            max_new_tokens=max_new_tokens, temperature=1.0, do_sample=False,
        )
        t1_texts.extend(tok.batch_decode(seq_ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))

    t1_codes = [extract_python_code(x) for x in t1_texts]
    t1_pub = grade_batch_parallel(t1_codes, tasks, hidden=False, max_workers=12)
    t1_hid = grade_batch_parallel(t1_codes, tasks, hidden=True, max_workers=12)

    fail_idx = [i for i, (ok, _) in enumerate(t1_pub) if not ok]
    t2_prompts = [
        t1_prompts[i] + t1_texts[i] + format_turn2_observation(t1_pub[i][1], is_qwen3=is_qwen3)
        for i in fail_idx
    ]
    t2_texts: list[str] = []
    for i in range(0, len(t2_prompts), eval_batch_size):
        enc = tok(t2_prompts[i : i + eval_batch_size], return_tensors="pt", padding=True).to(device)
        seq_ids, _, _ = generate_batched_boltzmann(
            model, enc["input_ids"], enc["attention_mask"],
            stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
            max_new_tokens=max_new_tokens, temperature=1.0, do_sample=False,
        )
        t2_texts.extend(tok.batch_decode(seq_ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))

    t2_codes = [extract_python_code(x) for x in t2_texts]
    t2_pub_res = grade_batch_parallel(t2_codes, [tasks[i] for i in fail_idx], hidden=False, max_workers=12) if fail_idx else []
    t2_hid_res = grade_batch_parallel(t2_codes, [tasks[i] for i in fail_idx], hidden=True, max_workers=12) if fail_idx else []

    final_pub = [ok for ok, _ in t1_pub]
    final_hid = [ok for ok, _ in t1_hid]
    for pos, orig_i in enumerate(fail_idx):
        final_pub[orig_i] = t2_pub_res[pos][0]
        final_hid[orig_i] = t2_hid_res[pos][0]

    n = len(tasks)
    t1_pub_acc = sum(1 for ok, _ in t1_pub if ok) / n
    t1_hid_acc = sum(1 for ok, _ in t1_hid if ok) / n
    t2_pub_acc = sum(1 for ok in final_pub if ok) / n
    t2_hid_acc = sum(1 for ok in final_hid if ok) / n
    n_repaired = sum(1 for pos, oi in enumerate(fail_idx) if t2_hid_res[pos][0] and not t1_hid[oi][0])

    model.config.use_cache = False
    return {
        "n_eval": n,
        "t1_pub_acc": round(t1_pub_acc, 4),
        "t1_hid_acc": round(t1_hid_acc, 4),
        "t1_hid_correct": sum(1 for ok, _ in t1_hid if ok),
        "t2_pub_acc": round(t2_pub_acc, 4),
        "t2_hid_acc": round(t2_hid_acc, 4),
        "t2_hid_correct": sum(1 for ok in final_hid if ok),
        "repair_gain_hid": round(t2_hid_acc - t1_hid_acc, 4),
        "n_failed_t1_pub": len(fail_idx),
        "n_repaired_hid": n_repaired,
        "pub_minus_hid_gap": round(t2_pub_acc - t2_hid_acc, 4),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }


def run_single_multiturn_training(
    regime: MultiTurnRegime,
    train_tasks: list[CodingTask],
    mbpp_plus: list[CodingTask],
    he_plus: list[CodingTask],
    *,
    model_id: str = "Qwen/Qwen3-1.7B",
    steps: int = 16,
    prompts_per_step: int = 8,
    group_size: int = 4,
    ppo_epochs: int = 2,
    lr: float = 2.5e-5,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Train one multi-turn coding RLVR run under exact In-Flight Weight Updates & Stale-KV semantics."""
    t_run0 = time.perf_counter()
    is_qwen3 = "qwen3" in model_id.lower()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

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
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    prec_mgr = RolloutPrecisionManager(model, precision=regime.precision, fast_merge_lora=True)
    prec_bf16 = RolloutPrecisionManager(model, precision="bf16", fast_merge_lora=True)
    lora_history: deque[dict[str, torch.Tensor]] = deque(maxlen=max(1, regime.lag_k + 1))
    lora_history.append(prec_mgr.snapshot_lora())

    temperature = 0.7
    step_logs: list[dict] = []
    cum_train_sec = 0.0
    total_t2_trajs = 0
    total_refreshed = 0

    for step in range(1, steps + 1):
        t_s0 = time.perf_counter()
        lag_snap = lora_history[0] if regime.lag_k > 0 else None
        cur_snap = prec_mgr.snapshot_lora()

        idxs = rng.choice(len(train_tasks), size=prompts_per_step, replace=False)
        btasks = [train_tasks[int(i)] for i in idxs]
        rep_prompts = [format_turn1_prompt(tok, t, is_qwen3=is_qwen3) for t in btasks for _ in range(group_size)]
        rep_tasks = [t for t in btasks for _ in range(group_size)]
        B = len(rep_prompts)

        # ---- TURN 1: Rollout under (regime.precision, theta_{t-k}) ----
        with CUDATimer() as t_t1:
            with prec_mgr.rollout_mode(lag_snap):
                model.eval()
                model.config.use_cache = True
                enc1 = tok(rep_prompts, return_tensors="pt", padding=True).to(device)
                p1_len = enc1["input_ids"].shape[1]
                seq1_ids, mask1, lp1_infer = generate_batched_boltzmann(
                    model, enc1["input_ids"], enc1["attention_mask"],
                    stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                    max_new_tokens=288, temperature=temperature, do_sample=True,
                )
        t1_ms = t_t1.elapsed_ms

        t1_texts = tok.batch_decode(seq1_ids[:, p1_len:], skip_special_tokens=True)
        t1_codes = [extract_python_code(x) for x in t1_texts]
        with CUDATimer(use_cuda=False) as t_ex1:
            t1_pub = grade_batch_parallel(t1_codes, rep_tasks, hidden=False, max_workers=12)
        exec1_ms = t_ex1.elapsed_ms

        # ---- TURN 2: ALL trajectories that failed Turn-1 public tests enter BATCHED Turn-2 repair! ----
        # Under In-Flight Weight Updates (`stale_kv_turn2=True`):
        #   - Turn-1 prefix KV cache was built by `(precision, theta_{t-k})` (already in engine memory!).
        #   - While sandbox executed Turn 1, trainer broadcast fresh `theta_t` IN-FLIGHT!
        #   - Turn 2 decodes in ONE batched GPU pass under `(precision, theta_t)` attending to STALE `KV(theta_{t-k})`!
        fail_t1 = [i for i, (ok, _) in enumerate(t1_pub) if not ok]
        t2_records: dict[int, dict] = {}
        t2_prefill_ms = 0.0
        t2_decode_ms = 0.0
        step_refreshed = 0

        if fail_t1:
            kv_snap_for_t1 = lag_snap if regime.stale_kv_turn2 else cur_snap
            p_list: list[torch.Tensor] = []
            o_list: list[torch.Tensor] = []
            for bi in fail_t1:
                nonpad_p = enc1["input_ids"][bi][enc1["attention_mask"][bi].bool()]
                valid_c1 = seq1_ids[bi, p1_len:][mask1[bi].bool()]
                p_list.append(torch.cat([nonpad_p, valid_c1], dim=0))
                # Prevent double <|im_end|> when Turn-1 stopped cleanly on im_end!
                ends_with_im_end = bool(valid_c1.numel() > 0 and isinstance(im_end, int) and int(valid_c1[-1].item()) == im_end)
                obs_str = format_turn2_observation(t1_pub[bi][1], is_qwen3=is_qwen3, include_im_end=not ends_with_im_end)
                o_list.append(tok(obs_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device))

            M = len(fail_t1)
            max_p = max(x.shape[0] for x in p_list)
            max_o = max(x.shape[0] for x in o_list)
            pre_ids = torch.full((M, max_p), tok.pad_token_id, dtype=torch.long, device=device)
            pre_attn = torch.zeros((M, max_p), dtype=torch.long, device=device)
            obs_ids = torch.full((M, max_o), tok.pad_token_id, dtype=torch.long, device=device)
            obs_attn = torch.zeros((M, max_o), dtype=torch.long, device=device)
            for j in range(M):
                lp = p_list[j].shape[0]
                lo = o_list[j].shape[0]
                pre_ids[j, max_p - lp :] = p_list[j]
                pre_attn[j, max_p - lp :] = 1
                obs_ids[j, max_o - lo :] = o_list[j]
                obs_attn[j, max_o - lo :] = 1

            # Build batched Turn-1 prefix KV cache under stale `(precision, kv_snap_for_t1)`
            with prec_mgr.rollout_mode(kv_snap_for_t1):
                model.eval()
                model.config.use_cache = True
                t1_kv_batch = compute_prefix_kv(model, pre_ids, pre_attn)

            # Adaptive drift-gated prefix refresh: if selective_refresh_thresh is set and lag is active,
            # refresh prefix KV cleanly under BF16 `cur_snap` on trajectories exceeding the lag/precision drift gate!
            if regime.selective_refresh_thresh is not None and regime.stale_kv_turn2 and regime.lag_k > 0:
                # Probe quick 1-step Turn-2 batched stale decode, check per-trajectory drift, refresh exceeding subset
                with prec_mgr.rollout_mode(cur_snap):
                    res2 = generate_turn2_batched_from_prefix_kv(
                        model, pre_attn, obs_ids, obs_attn, t1_kv_batch,
                        stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                        max_new_tokens=256, temperature=temperature, do_sample=True,
                    )
                t2_prefill_ms += res2.prefill_ms
                t2_decode_ms += res2.decode_ms

                # Check live per-trajectory Turn-2 drift against clean BF16 trainer in ONE batched forward!
                full_check_seqs = []
                t2_starts_chk = []
                for j in range(M):
                    m2j = res2.turn2_mask[j].bool()
                    t2j = res2.turn2_ids[j][m2j]
                    full_check_seqs.append(torch.cat([p_list[j], o_list[j], t2j], dim=0))
                    t2_starts_chk.append(p_list[j].shape[0] + o_list[j].shape[0] - 1)
                max_c = max(x.shape[0] for x in full_check_seqs)
                chk_ids = torch.full((M, max_c), tok.pad_token_id, dtype=torch.long, device=device)
                chk_attn = torch.zeros((M, max_c), dtype=torch.long, device=device)
                for j in range(M):
                    Lc = full_check_seqs[j].shape[0]
                    chk_ids[j, :Lc] = full_check_seqs[j]
                    chk_attn[j, :Lc] = 1
                model.eval()
                model.config.use_cache = False
                with torch.no_grad():
                    chk_lps_list = []
                    for s0 in range(0, M, 4):
                        lp_c, _ = compute_sequence_logprobs(model, chk_ids[s0:s0+4], chk_attn[s0:s0+4], temperature=temperature)
                        chk_lps_list.append(lp_c)
                    chk_lps = torch.cat(chk_lps_list, dim=0)
                refresh_j = []
                for j in range(M):
                    m2j = res2.turn2_mask[j].bool()
                    L2 = int(m2j.sum().item())
                    if L2 == 0:
                        continue
                    st = t2_starts_chk[j]
                    d_j = float((chk_lps[j, st : st + L2] - res2.turn2_logprobs[j][m2j]).abs().mean().item())
                    if d_j > regime.selective_refresh_thresh:
                        refresh_j.append(j)
                del chk_ids, chk_attn, chk_lps

                # Selectively refresh ONLY the high-drift subset with clean BF16 prefix KV in ONE sub-batch!
                ref_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                if refresh_j:
                    step_refreshed = len(refresh_j)
                    r_idx = torch.tensor(refresh_j, dtype=torch.long, device=device)
                    with prec_bf16.rollout_mode(cur_snap):
                        model.eval()
                        model.config.use_cache = True
                        clean_sub_kv = compute_prefix_kv(model, pre_ids[r_idx], pre_attn[r_idx])
                        res2_ref = generate_turn2_batched_from_prefix_kv(
                            model, pre_attn[r_idx], obs_ids[r_idx], obs_attn[r_idx], clean_sub_kv,
                            stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                            max_new_tokens=256, temperature=temperature, do_sample=True,
                        )
                        t2_prefill_ms += res2_ref.prefill_ms
                        t2_decode_ms += res2_ref.decode_ms
                        for pos_r, orig_j in enumerate(refresh_j):
                            mr = res2_ref.turn2_mask[pos_r].bool()
                            ref_map[orig_j] = (res2_ref.turn2_ids[pos_r][mr], res2_ref.turn2_logprobs[pos_r][mr])
                        del clean_sub_kv

                for j, bi in enumerate(fail_t1):
                    if j in ref_map:
                        t2_toks, t2_lps = ref_map[j]
                        was_ref = True
                    else:
                        mj = res2.turn2_mask[j].bool()
                        t2_toks, t2_lps = res2.turn2_ids[j][mj], res2.turn2_logprobs[j][mj]
                        was_ref = False
                    t2_records[bi] = {
                        "o_ids": o_list[j].unsqueeze(0),
                        "t2_ids": t2_toks.unsqueeze(0),
                        "t2_infer_lp": t2_lps.unsqueeze(0),
                        "t2_text": tok.decode(t2_toks, skip_special_tokens=True),
                        "was_refreshed": was_ref,
                    }
            else:
                with prec_mgr.rollout_mode(cur_snap):
                    model.eval()
                    model.config.use_cache = True
                    res2 = generate_turn2_batched_from_prefix_kv(
                        model, pre_attn, obs_ids, obs_attn, t1_kv_batch,
                        stop_ids=stop_ids, pad_token_id=tok.pad_token_id,
                        max_new_tokens=256, temperature=temperature, do_sample=True,
                    )
                t2_prefill_ms += res2.prefill_ms
                t2_decode_ms += res2.decode_ms
                for j, bi in enumerate(fail_t1):
                    mj = res2.turn2_mask[j].bool()
                    t2_toks = res2.turn2_ids[j][mj]
                    t2_lps = res2.turn2_logprobs[j][mj]
                    t2_records[bi] = {
                        "o_ids": o_list[j].unsqueeze(0),
                        "t2_ids": t2_toks.unsqueeze(0),
                        "t2_infer_lp": t2_lps.unsqueeze(0),
                        "t2_text": tok.decode(t2_toks, skip_special_tokens=True),
                        "was_refreshed": False,
                    }
            del t1_kv_batch, pre_ids, pre_attn, obs_ids, obs_attn
            torch.cuda.empty_cache()

        total_t2_trajs += len(t2_records)
        total_refreshed += step_refreshed

        # ---- FINAL HIDDEN GRADING (True Verifiable Reward on Full Hidden Tests!) ----
        final_codes = [
            extract_python_code(t2_records[i]["t2_text"]) if i in t2_records else t1_codes[i]
            for i in range(B)
        ]
        with CUDATimer(use_cuda=False) as t_ex2:
            final_grades = grade_batch_parallel(final_codes, rep_tasks, hidden=True, max_workers=12)
        exec2_ms = t_ex2.elapsed_ms

        r_mat = np.array([1.0 if ok else 0.0 for ok, _ in final_grades], dtype=np.float64).reshape(prompts_per_step, group_size)
        stds = r_mat.std(axis=1, keepdims=True)
        active_groups = int((stds > 1e-8).sum())
        adv_arr = np.where(stds > 1e-8, (r_mat - r_mat.mean(axis=1, keepdims=True)) / (stds + 1e-8), 0.0).ravel()
        adv_flat = torch.tensor(adv_arr, dtype=torch.float32, device=device)

        # ---- ASSEMBLE FULL MULTI-TURN TRAJECTORIES WITH STRICT ASSISTANT-ONLY MASKING ----
        # Each trajectory i has:
        #   - `seq_i`: `[prompt_i, t1_tokens_i]` (if passed T1 or not selected for T2)
        #              OR `[prompt_i, t1_tokens_i, obs_tokens_i, t2_tokens_i]` (if T2 ran!)
        #   - `assist_mask_i`: 1 ONLY on `t1_tokens_i` and `t2_tokens_i`; STRICTLY 0 on prompt & traceback obs!
        #   - `t2_only_mask_i`: 1 ONLY on `t2_tokens_i` (for exact per-turn Stale-KV diagnostics!)
        #   - `infer_lp_i`: exact logged rollout logprobs (T1 from `lp1_infer`, T2 from `t2_infer_lp`!)
        full_seqs: list[torch.Tensor] = []
        full_amasks: list[torch.Tensor] = []
        full_t2masks: list[torch.Tensor] = []
        full_inf_lps: list[torch.Tensor] = []

        for bi in range(B):
            nonpad_p = enc1["input_ids"][bi][enc1["attention_mask"][bi].bool()]
            m1_bool = mask1[bi].bool()
            valid_c1 = seq1_ids[bi, p1_len:][m1_bool]
            valid_lp1 = lp1_infer[bi][m1_bool]

            if bi in t2_records:
                rec = t2_records[bi]
                o_1d = rec["o_ids"][0]
                t2_1d = rec["t2_ids"][0]
                lp2_1d = rec["t2_infer_lp"][0]
                s = torch.cat([nonpad_p, valid_c1, o_1d, t2_1d], dim=0)
                am = torch.zeros(s.shape[0] - 1, dtype=torch.long, device=device)
                t2m = torch.zeros(s.shape[0] - 1, dtype=torch.long, device=device)
                ilp = torch.zeros(s.shape[0] - 1, dtype=torch.float32, device=device)

                c1_start = nonpad_p.shape[0] - 1
                c1_end = c1_start + valid_c1.shape[0]
                # Symmetric GRPO assistant-only masking: ALL assistant tokens across Turn 1 & Turn 2
                # share the unbiased zero-mean group advantage (zero gradient on prompt/observation tokens).
                am[c1_start:c1_end] = 1
                ilp[c1_start:c1_end] = valid_lp1

                t2_start = c1_end + o_1d.shape[0]
                t2_end = t2_start + t2_1d.shape[0]
                am[t2_start:t2_end] = 1
                t2m[t2_start:t2_end] = 1
                ilp[t2_start:t2_end] = lp2_1d
            else:
                s = torch.cat([nonpad_p, valid_c1], dim=0)
                am = torch.zeros(s.shape[0] - 1, dtype=torch.long, device=device)
                t2m = torch.zeros(s.shape[0] - 1, dtype=torch.long, device=device)
                ilp = torch.zeros(s.shape[0] - 1, dtype=torch.float32, device=device)
                c1_start = nonpad_p.shape[0] - 1
                c1_end = c1_start + valid_c1.shape[0]
                am[c1_start:c1_end] = 1
                ilp[c1_start:c1_end] = valid_lp1

            full_seqs.append(s)
            full_amasks.append(am)
            full_t2masks.append(t2m)
            full_inf_lps.append(ilp)

        # Right-pad variable-length multi-turn sequences cleanly
        max_L = max(s.shape[0] for s in full_seqs)
        seq_pad = torch.full((B, max_L), tok.pad_token_id, dtype=torch.long, device=device)
        attn_pad = torch.zeros((B, max_L), dtype=torch.long, device=device)
        amask_pad = torch.zeros((B, max_L - 1), dtype=torch.long, device=device)
        t2mask_pad = torch.zeros((B, max_L - 1), dtype=torch.long, device=device)
        inflp_pad = torch.zeros((B, max_L - 1), dtype=torch.float32, device=device)
        for bi in range(B):
            L = full_seqs[bi].shape[0]
            seq_pad[bi, :L] = full_seqs[bi]
            attn_pad[bi, :L] = 1
            amask_pad[bi, : L - 1] = full_amasks[bi]
            t2mask_pad[bi, : L - 1] = full_t2masks[bi]
            inflp_pad[bi, : L - 1] = full_inf_lps[bi]

        # ---- CLEAN-KV BF16 TRAINER LOGPROBS & PER-TURN MISMATCH DIAGNOSTICS ----
        model.eval()
        model.config.use_cache = False
        with torch.no_grad():
            old_chunks, ent_chunks = [], []
            for s0 in range(0, B, 4):
                lp, ent = compute_sequence_logprobs(model, seq_pad[s0:s0+4], attn_pad[s0:s0+4], temperature=temperature, need_entropy=True)
                old_chunks.append(lp)
                ent_chunks.append(ent)
            old_train_lp = torch.cat(old_chunks, dim=0)
            ent_all = torch.cat(ent_chunks, dim=0)

        diag_all, _ = compute_mismatch_diagnostics(old_train_lp, inflp_pad, amask_pad, entropy=ent_all)
        diag_t2, _ = compute_mismatch_diagnostics(old_train_lp, inflp_pad, t2mask_pad, entropy=ent_all)

        # ---- POLICY UPDATE (STRICTLY ASSISTANT-ONLY TOKENS!) ----
        active_idx = torch.where(adv_flat.abs() > 1e-8)[0]
        gn_val = 0.0
        bwd_ms = 0.0
        if len(active_idx) > 0:
            model.train()
            tot_tok = float(amask_pad[active_idx].sum().clamp(min=1.0).item())
            with CUDATimer() as t_bwd:
                for _ep in range(ppo_epochs):
                    opt.zero_grad(set_to_none=True)
                    for s0 in range(0, len(active_idx), 2):
                        sub = active_idx[s0 : s0 + 2]
                        cur_lp, _ = compute_sequence_logprobs(model, seq_pad[sub], attn_pad[sub], temperature=temperature)
                        loss_sum, _ = compute_multiturn_rlvr_loss(
                            regime.objective, cur_lp, old_train_lp[sub], inflp_pad[sub], adv_flat[sub], amask_pad[sub],
                        )
                        (loss_sum / tot_tok).backward()
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    cur_gn = float(gn.item()) if torch.isfinite(gn) else 9999.0
                    gn_val = max(gn_val, cur_gn)
                    opt.step()
            bwd_ms = t_bwd.elapsed_ms

        lora_history.append(prec_mgr.snapshot_lora())
        step_sec = time.perf_counter() - t_s0
        cum_train_sec += step_sec

        step_logs.append({
            "step": step,
            "cum_train_sec": round(cum_train_sec, 1),
            "reward_hid": round(float(r_mat.mean()), 4),
            "active_groups": active_groups,
            "n_t2_trajs": len(t2_records),
            "n_t2_refreshed": step_refreshed,
            "grad_norm": round(gn_val, 4),
            "diag_all_assistant": diag_all.to_dict(),
            "diag_turn2_only": diag_t2.to_dict(),
            "timing_ms": {
                "t1_rollout": round(t1_ms, 1),
                "t1_exec": round(exec1_ms, 1),
                "t2_prefill": round(t2_prefill_ms, 1),
                "t2_decode": round(t2_decode_ms, 1),
                "t2_exec": round(exec2_ms, 1),
                "backward": round(bwd_ms, 1),
            },
        })

        if step % 4 == 0 or step == steps:
            print(
                f"  [EXP2 {regime.name:31s} s={step:2d}/{steps} seed={seed}] "
                f"rew={r_mat.mean():.3f} act={active_groups}/8 t2={len(t2_records):2d}(ref={step_refreshed}) "
                f"|dlp_all|={diag_all.mean_abs_dlogp:.4f} |dlp_t2|={diag_t2.mean_abs_dlogp:.4f} "
                f"ess_t2={diag_t2.seq_ess_frac*100:4.1f}% gn={gn_val:.3f} ent={diag_all.mean_entropy:.3f}",
                flush=True,
            )

        del enc1, seq1_ids, mask1, lp1_infer, t2_records, seq_pad, attn_pad, amask_pad, t2mask_pad, inflp_pad, old_train_lp, ent_all
        torch.cuda.empty_cache()

    # ---- FULL DETERMINISTIC EVALUATION ON MBPP+ (N=378) & HUMANEVAL+ (N=164) ----
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with prec_bf16.rollout_mode():
        ev_mbpp = evaluate_multiturn_benchmark(model, tok, mbpp_plus, stop_ids, is_qwen3=is_qwen3, eval_batch_size=24, device=device)
        ev_he = evaluate_multiturn_benchmark(model, tok, he_plus, stop_ids, is_qwen3=is_qwen3, eval_batch_size=24, device=device)

    print(
        f">>> [EXP2 DONE {regime.name} seed={seed}] "
        f"MBPP+(378): T1={ev_mbpp['t1_hid_acc']*100:.1f}% -> T2={ev_mbpp['t2_hid_acc']*100:.1f}% "
        f"(pub={ev_mbpp['t2_pub_acc']*100:.1f}%, gap={ev_mbpp['pub_minus_hid_gap']*100:+.1f}) | "
        f"HE+(164): T1={ev_he['t1_hid_acc']*100:.1f}% -> T2={ev_he['t2_hid_acc']*100:.1f}% | "
        f"train={cum_train_sec:.0f}s peak_gn={max(s['grad_norm'] for s in step_logs):.3f}",
        flush=True,
    )

    del model, base, opt, prec_mgr, prec_bf16
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "regime": asdict(regime),
        "seed": seed,
        "steps": steps,
        "train_wall_sec": round(cum_train_sec, 1),
        "total_wall_sec": round(time.perf_counter() - t_run0, 1),
        "peak_grad_norm": round(max(s["grad_norm"] for s in step_logs), 4),
        "mean_t2_abs_dlogp": round(float(np.mean([s["diag_turn2_only"]["mean_abs_dlogp"] for s in step_logs])), 5),
        "mean_t2_seq_ess": round(float(np.mean([s["diag_turn2_only"]["seq_ess_frac"] for s in step_logs])), 4),
        "final_entropy": step_logs[-1]["diag_all_assistant"]["mean_entropy"],
        "refresh_rate": round(total_refreshed / max(1, total_t2_trajs), 4),
        "eval_mbpp_plus": ev_mbpp,
        "eval_humaneval_plus": ev_he,
        "step_logs": step_logs,
    }


def default_exp2_regimes() -> list[MultiTurnRegime]:
    return [
        MultiTurnRegime("sync_clean_kv_bf16", "bf16", 0, False, "naive_recompute"),
        MultiTurnRegime("inflight_bf16_k8_naive", "bf16", 8, True, "naive_recompute"),
        MultiTurnRegime("inflight_bf16_k8_logged_tis", "bf16", 8, True, "token_tis"),
        MultiTurnRegime("inflight_bf16_k8_refresh_tis", "bf16", 8, True, "token_tis", selective_refresh_thresh=0.03),
        MultiTurnRegime("inflight_w4_k8_logged_tis", "w4a16", 8, True, "token_tis"),
        MultiTurnRegime("inflight_w4_k8_bf16_fallback_tis", "w4a16", 8, True, "token_tis", selective_refresh_thresh=0.12),
    ]


def run_exp2_multiturn_rlvr(
    out_path: Path,
    *,
    model_id: str = "Qwen/Qwen3-1.7B",
    steps: int = 16,
    seeds: tuple[int, ...] = (42, 123),
    device: str = "cuda",
) -> dict:
    train_tasks, mbpp_plus, he_plus, decontam = load_coding_benchmarks(max_train=1200)
    print(f"[EXP2 DATA] {decontam.to_dict()}", flush=True)

    # Check if partial results already exist (resumable!)
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        # Evaluate Base (Step 0) once deterministically
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        stop_ids = list({x for x in (tok.eos_token_id, im_end) if isinstance(x, int) and x >= 0})
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, use_kernels=False).to(device)
        is_qwen3 = "qwen3" in model_id.lower()
        base_mbpp = evaluate_multiturn_benchmark(base, tok, mbpp_plus, stop_ids, is_qwen3=is_qwen3, eval_batch_size=24, device=device)
        base_he = evaluate_multiturn_benchmark(base, tok, he_plus, stop_ids, is_qwen3=is_qwen3, eval_batch_size=24, device=device)
        print(
            f"[EXP2 BASE Step 0] MBPP+(378): T1={base_mbpp['t1_hid_acc']*100:.1f}% -> T2={base_mbpp['t2_hid_acc']*100:.1f}% | "
            f"HE+(164): T1={base_he['t1_hid_acc']*100:.1f}% -> T2={base_he['t2_hid_acc']*100:.1f}%",
            flush=True,
        )
        del base
        gc.collect()
        torch.cuda.empty_cache()
        data = {
            "model_id": model_id,
            "steps": steps,
            "seeds": list(seeds),
            "decontamination": decontam.to_dict(),
            "base_eval": {"mbpp_plus": base_mbpp, "humaneval_plus": base_he},
            "runs": {},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    for reg in default_exp2_regimes():
        for seed in seeds:
            run_key = f"{reg.name}_seed{seed}"
            if run_key in data["runs"]:
                print(f"[EXP2 SKIP] {run_key} already saved.", flush=True)
                continue
            print(f"\n================ [EXP2 {run_key}] ================", flush=True)
            res = run_single_multiturn_training(
                reg, train_tasks, mbpp_plus, he_plus,
                model_id=model_id, steps=steps, seed=seed, device=device,
            )
            data["runs"][run_key] = res
            # Recompute aggregate summary table after every run
            summary = {}
            for r_obj in default_exp2_regimes():
                r_runs = [data["runs"][f"{r_obj.name}_seed{s}"] for s in seeds if f"{r_obj.name}_seed{s}" in data["runs"]]
                if not r_runs:
                    continue
                summary[r_obj.name] = {
                    "n_seeds": len(r_runs),
                    "mbpp_t1_hid_mean": round(float(np.mean([x["eval_mbpp_plus"]["t1_hid_acc"] for x in r_runs])), 4),
                    "mbpp_t2_hid_mean": round(float(np.mean([x["eval_mbpp_plus"]["t2_hid_acc"] for x in r_runs])), 4),
                    "mbpp_t2_hid_per_seed": [x["eval_mbpp_plus"]["t2_hid_acc"] for x in r_runs],
                    "mbpp_pub_hid_gap_mean": round(float(np.mean([x["eval_mbpp_plus"]["pub_minus_hid_gap"] for x in r_runs])), 4),
                    "he_t1_hid_mean": round(float(np.mean([x["eval_humaneval_plus"]["t1_hid_acc"] for x in r_runs])), 4),
                    "he_t2_hid_mean": round(float(np.mean([x["eval_humaneval_plus"]["t2_hid_acc"] for x in r_runs])), 4),
                    "he_t2_hid_per_seed": [x["eval_humaneval_plus"]["t2_hid_acc"] for x in r_runs],
                    "peak_grad_norm_max": round(max(x["peak_grad_norm"] for x in r_runs), 4),
                    "mean_t2_abs_dlogp": round(float(np.mean([x["mean_t2_abs_dlogp"] for x in r_runs])), 5),
                    "mean_t2_seq_ess": round(float(np.mean([x["mean_t2_seq_ess"] for x in r_runs])), 4),
                    "mean_refresh_rate": round(float(np.mean([x["refresh_rate"] for x in r_runs])), 4),
                    "mean_train_sec": round(float(np.mean([x["train_wall_sec"] for x in r_runs])), 1),
                }
            data["summary"] = summary
            out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"\n[EXP2 ALL DONE] Saved {out_path}", flush=True)
    return data
