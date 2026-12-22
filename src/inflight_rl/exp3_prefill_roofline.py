"""Exp 3: Long-Context Multi-Turn CUDA-Event Prefill vs. In-Flight Stale-KV Systems Roofline.

Profiles exact RTX 4090 CUDA-Event latency strictly inside 24 GB VRAM (zero host-RAM paging)
across multi-turn coding prefix lengths L_prefix in {256, 512, 1024, 1536, 2048} tokens and
batch sizes B in {1, 4, 8} with observation_len=128 and Turn-2 decode=128 tokens, comparing:
  1. Sync Clean-KV Recompute (full prefill of L_prefix + 128 + decode 128)
  2. In-Flight Stale-KV Reuse (zero Turn-1 prefill: prefill only 128 obs + decode 128)
  3. Selective ESS-Gated Refresh (25% trajectories refreshed, 75% zero-prefill stale KV)
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from inflight_rl.kv_engine import CUDATimer, clone_dynamic_cache, compute_prefix_kv


def run_exp3_prefill_roofline(
    out_path: Path,
    *,
    model_id: str = "Qwen/Qwen3-1.7B",
    prefix_lengths: tuple[int, ...] = (256, 512, 1024, 1536, 2048),
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    obs_len: int = 128,
    decode_len: int = 128,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, use_kernels=False).to(device)
    model.eval()
    model.config.use_cache = True
    vocab_size = int(model.config.vocab_size)

    rows: list[dict] = []
    # Warm up CUDA kernels
    warm_ids = torch.randint(10, min(5000, vocab_size), (4, 256), device=device)
    with torch.no_grad():
        _ = model(input_ids=warm_ids, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()

    for B in batch_sizes:
        for L_pre in prefix_lengths:
            torch.manual_seed(42)
            pre_ids = torch.randint(10, min(5000, vocab_size), (B, L_pre), device=device)
            obs_ids = torch.randint(10, min(5000, vocab_size), (B, obs_len), device=device)
            full_pre_ids = torch.cat([pre_ids, obs_ids], dim=1)

            # Build existing Turn-1 prefix KV cache (already sitting in inference engine memory!)
            prefix_kv = compute_prefix_kv(model, pre_ids)
            torch.cuda.synchronize()

            # 1. Measure Sync Clean-KV Full Prefix Recompute (L_pre + obs_len)
            clean_pre_ms_runs = []
            for _ in range(3):
                with CUDATimer() as t_c:
                    with torch.no_grad():
                        out_c = model(input_ids=full_pre_ids, use_cache=True, logits_to_keep=1)
                clean_pre_ms_runs.append(t_c.elapsed_ms)
                del out_c
            clean_prefill_ms = float(sorted(clean_pre_ms_runs)[1])

            # 2. Measure In-Flight Stale-KV Incremental Observation Prefill (ONLY obs_len!)
            stale_pre_ms_runs = []
            for _ in range(3):
                kv_run = clone_dynamic_cache(prefix_kv)
                pos_obs = torch.arange(L_pre, L_pre + obs_len, device=device).unsqueeze(0).expand(B, -1)
                attn_obs = torch.ones((B, L_pre + obs_len), dtype=torch.long, device=device)
                with CUDATimer() as t_s:
                    with torch.no_grad():
                        out_s = model(
                            input_ids=obs_ids,
                            attention_mask=attn_obs,
                            position_ids=pos_obs,
                            past_key_values=kv_run,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                stale_pre_ms_runs.append(t_s.elapsed_ms)
                kv_for_decode = out_s.past_key_values
                del out_s
            stale_prefill_ms = float(sorted(stale_pre_ms_runs)[1])

            # 3. Measure Turn-2 Autoregressive Decode (decode_len tokens)
            cur_len = L_pre + obs_len
            tok_step = torch.randint(10, min(5000, vocab_size), (B, 1), device=device)
            with CUDATimer() as t_dec:
                with torch.no_grad():
                    for _ in range(decode_len):
                        pos_s = torch.full((B, 1), cur_len, dtype=torch.long, device=device)
                        cur_len += 1
                        attn_s = torch.ones((B, cur_len), dtype=torch.long, device=device)
                        out_d = model(
                            input_ids=tok_step,
                            attention_mask=attn_s,
                            position_ids=pos_s,
                            past_key_values=kv_for_decode,
                            use_cache=True,
                        )
                        kv_for_decode = out_d.past_key_values
                        tok_step = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            decode_ms = t_dec.elapsed_ms

            sync_total_ms = clean_prefill_ms + decode_ms
            inflight_total_ms = stale_prefill_ms + decode_ms
            sel25_total_ms = 0.25 * clean_prefill_ms + 0.75 * stale_prefill_ms + decode_ms

            row = {
                "batch_size": B,
                "prefix_len": L_pre,
                "obs_len": obs_len,
                "decode_len": decode_len,
                "clean_prefill_ms": round(clean_prefill_ms, 2),
                "stale_obs_prefill_ms": round(stale_prefill_ms, 2),
                "prefill_speedup": round(clean_prefill_ms / max(0.01, stale_prefill_ms), 2),
                "decode_ms": round(decode_ms, 2),
                "sync_turn2_total_ms": round(sync_total_ms, 2),
                "inflight_turn2_total_ms": round(inflight_total_ms, 2),
                "selective25_turn2_total_ms": round(sel25_total_ms, 2),
                "turn2_wall_speedup": round(sync_total_ms / max(0.01, inflight_total_ms), 2),
                "selective25_wall_speedup": round(sync_total_ms / max(0.01, sel25_total_ms), 2),
                "prefill_share_of_sync": round(clean_prefill_ms / max(0.01, sync_total_ms), 3),
            }
            rows.append(row)
            print(
                f"[ROOFLINE B={B:2d} L={L_pre:4d}] "
                f"clean_pre={clean_prefill_ms:6.1f}ms vs stale_pre={stale_prefill_ms:5.1f}ms ({row['prefill_speedup']:5.2f}x) | "
                f"decode={decode_ms:6.1f}ms | T2_total: {sync_total_ms:6.1f} -> {inflight_total_ms:6.1f}ms ({row['turn2_wall_speedup']:.2f}x)",
                flush=True,
            )
            del prefix_kv, kv_for_decode, pre_ids, obs_ids, full_pre_ids
            torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "model_id": model_id,
        "obs_len": obs_len,
        "decode_len": decode_len,
        "rows": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[EXP3 SAVED] {out_path}", flush=True)
    return payload
