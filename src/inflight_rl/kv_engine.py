"""In-Flight Weight Update & Stale-KV Cache Rollout Engine (transformers 5.x DynamicCache).

Supports:
  - Batched Turn-1 generation + Turn-1 prefix KV-cache capture under stale/quantized weights.
  - Exact In-Flight Weight Update: swaps model weights to fresh `theta_t` WITHOUT recomputing
    Turn-1 KV cache, then prefills ONLY the short execution-traceback observation and decodes
    Turn-2 repair tokens while recording exact token-level `infer_lp` (sampled under stale KV).
  - Clean-KV prefix recompute and layer-selective KV splicing for drift attribution.
  - CUDA-Event hardware profiling for prefill vs. decode latency isolation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


class CUDATimer:
    def __init__(self, use_cuda: bool = True):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.elapsed_ms = 0.0

    def __enter__(self) -> CUDATimer:
        if self.use_cuda:
            self._s = torch.cuda.Event(enable_timing=True)
            self._e = torch.cuda.Event(enable_timing=True)
            self._s.record()
        else:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        if self.use_cuda:
            self._e.record()
            torch.cuda.synchronize()
            self.elapsed_ms = float(self._s.elapsed_time(self._e))
        else:
            self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0


def clone_dynamic_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-clone a transformers 5.x DynamicCache so subsequent forwards do not mutate it."""
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), layer_idx)
    return out


def splice_layer_kv(
    stale_kv: DynamicCache,
    clean_kv: DynamicCache,
    refresh_layers: set[int],
) -> DynamicCache:
    """Build hybrid KV cache where `refresh_layers` use `clean_kv` and all others remain stale."""
    out = DynamicCache()
    for l_idx in range(len(stale_kv.layers)):
        src = clean_kv.layers[l_idx] if l_idx in refresh_layers else stale_kv.layers[l_idx]
        out.update(src.keys.clone(), src.values.clone(), l_idx)
    return out


def compute_prefix_kv(
    model,
    prefix_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> DynamicCache:
    """Prefill prefix tokens (with exact left-pad RoPE position_ids) and return DynamicCache."""
    if attention_mask is None:
        attention_mask = torch.ones_like(prefix_ids)
    pos_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    pos_ids = torch.where(attention_mask.bool(), pos_ids, torch.zeros_like(pos_ids))
    with torch.no_grad():
        out = model(
            input_ids=prefix_ids,
            attention_mask=attention_mask,
            position_ids=pos_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        return out.past_key_values


def score_suffix_with_prefix_kv(
    model,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    prefix_kv: DynamicCache,
    turn2_start_in_suffix: int,
    temperature: float = 0.7,
) -> torch.Tensor:
    """Score Turn-2 tokens inside `suffix_ids` conditioned on a supplied `prefix_kv`.

    `suffix_ids` has shape `(1, S)` containing `[observation_tokens, turn2_assistant_tokens]`.
    `turn2_start_in_suffix >= 1` is the index of the first Turn-2 assistant token inside `suffix_ids`.
    Returns `(1, S - turn2_start_in_suffix)` FP32 log-probabilities at `temperature`.
    """
    assert turn2_start_in_suffix >= 1
    kv = clone_dynamic_cache(prefix_kv)
    p_len = prefix_ids.shape[1]
    s_len = suffix_ids.shape[1]
    pos_ids = torch.arange(p_len, p_len + s_len, device=suffix_ids.device).unsqueeze(0)
    attn_mask = torch.ones((1, p_len + s_len), dtype=torch.long, device=suffix_ids.device)
    with torch.no_grad():
        out = model(
            input_ids=suffix_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=kv,
            use_cache=False,
        )
        logits = out.logits[:, turn2_start_in_suffix - 1 : -1, :].float() / float(temperature)
        targets = suffix_ids[:, turn2_start_in_suffix:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        return (-nll).view(1, -1)


@dataclass
class Turn2DecodeResult:
    turn2_ids: torch.Tensor       # (1, L_t2) generated token IDs
    turn2_logprobs: torch.Tensor  # (1, L_t2) exact rollout logprobs under active KV cache!
    prefill_ms: float
    decode_ms: float


def generate_turn2_from_prefix_kv(
    model,
    prefix_len: int,
    obs_ids: torch.Tensor,
    prefix_kv: DynamicCache,
    *,
    stop_ids: list[int],
    max_new_tokens: int = 320,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> Turn2DecodeResult:
    """Decode Turn-2 repair tokens attending directly to `prefix_kv` (Clean OR Stale!),
    recording exact token-level rollout log-probabilities `infer_lp` at generation time.

    This mirrors production In-Flight Weight Update engines (`PipelineRL`, `prime-rl`):
    only the short observation `obs_ids` is prefilled; Turn-1's prefix KV cache is reused directly.
    """
    device = obs_ids.device
    kv = clone_dynamic_cache(prefix_kv)
    o_len = obs_ids.shape[1]
    cur_len = prefix_len + o_len
    stop_set = set(stop_ids)

    # 1. Prefill ONLY the short observation suffix against existing prefix_kv
    with CUDATimer() as t_pre:
        with torch.no_grad():
            pos_obs = torch.arange(prefix_len, cur_len, device=device).unsqueeze(0)
            attn_obs = torch.ones((1, cur_len), dtype=torch.long, device=device)
            out = model(
                input_ids=obs_ids,
                attention_mask=attn_obs,
                position_ids=pos_obs,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

    # 2. Autoregressive Boltzmann / greedy decode recording exact rollout logprobs
    gen_tokens: list[int] = []
    gen_lps: list[float] = []
    with CUDATimer() as t_dec:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                scaled = next_logits / float(temperature)
                log_probs = F.log_softmax(scaled, dim=-1)
                if do_sample:
                    probs = torch.exp(log_probs)
                    tok_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    tok_id = int(torch.argmax(next_logits, dim=-1).item())
                tok_lp = float(log_probs[0, tok_id].item())
                gen_tokens.append(tok_id)
                gen_lps.append(tok_lp)
                if tok_id in stop_set:
                    break

                tok_tensor = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                pos_step = torch.tensor([[cur_len]], dtype=torch.long, device=device)
                cur_len += 1
                attn_step = torch.ones((1, cur_len), dtype=torch.long, device=device)
                out = model(
                    input_ids=tok_tensor,
                    attention_mask=attn_step,
                    position_ids=pos_step,
                    past_key_values=kv,
                    use_cache=True,
                )
                kv = out.past_key_values
                next_logits = out.logits[:, -1, :].float()

    return Turn2DecodeResult(
        turn2_ids=torch.tensor([gen_tokens], dtype=torch.long, device=device),
        turn2_logprobs=torch.tensor([gen_lps], dtype=torch.float32, device=device),
        prefill_ms=t_pre.elapsed_ms,
        decode_ms=t_dec.elapsed_ms,
    )


@dataclass
class BatchedTurn2DecodeResult:
    turn2_ids: torch.Tensor       # (M, T2) padded with pad_token_id
    turn2_mask: torch.Tensor      # (M, T2) 1 on generated assistant tokens, 0 on pad
    turn2_logprobs: torch.Tensor  # (M, T2) exact rollout logprobs under active KV cache!
    prefill_ms: float
    decode_ms: float


def generate_turn2_batched_from_prefix_kv(
    model,
    pre_attn: torch.Tensor,
    obs_ids: torch.Tensor,
    obs_attn: torch.Tensor,
    prefix_kv: DynamicCache,
    *,
    stop_ids: list[int],
    pad_token_id: int,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> BatchedTurn2DecodeResult:
    """Batched In-Flight Turn-2 decode attending directly to a batched `prefix_kv` (Clean OR Stale).

    Both `pre_ids` (used to create `prefix_kv`) and `obs_ids` are LEFT-padded so column `-1` of
    `obs_ids` is the exact final observation prompt token for every sequence in the batch.
    Explicit `position_ids` ensure exact RoPE alignment across variable-length prefixes and observations.
    """
    device = obs_ids.device
    M = obs_ids.shape[0]
    kv = clone_dynamic_cache(prefix_kv)
    stop_t = torch.tensor(stop_ids, dtype=torch.long, device=device)
    finished = torch.zeros(M, dtype=torch.bool, device=device)

    pre_real_lens = pre_attn.sum(dim=1, keepdim=True)  # (M, 1)
    obs_real_lens = obs_attn.sum(dim=1, keepdim=True)  # (M, 1)

    # Exact RoPE position_ids for left-padded obs_ids continuing directly after pre_real_lens
    obs_offsets = (obs_attn.cumsum(dim=1) - 1).clamp(min=0)
    pos_obs = pre_real_lens + obs_offsets
    pos_obs = torch.where(obs_attn.bool(), pos_obs, torch.zeros_like(pos_obs))
    cur_attn = torch.cat([pre_attn, obs_attn], dim=1)

    # 1. Prefill ONLY the observation tokens against existing (clean or stale) prefix_kv
    with CUDATimer() as t_pre:
        with torch.no_grad():
            out = model(
                input_ids=obs_ids,
                attention_mask=cur_attn,
                position_ids=pos_obs,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

    # 2. Batched autoregressive Boltzmann decode recording exact rollout logprobs
    gen_ids_list: list[torch.Tensor] = []
    gen_mask_list: list[torch.Tensor] = []
    gen_lp_list: list[torch.Tensor] = []
    next_pos = pre_real_lens + obs_real_lens  # (M, 1)

    with CUDATimer() as t_dec:
        with torch.no_grad():
            for step in range(max_new_tokens):
                scaled = next_logits / float(temperature)
                log_probs = F.log_softmax(scaled, dim=-1)
                if do_sample:
                    probs = torch.exp(log_probs)
                    tok_next = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    tok_next = torch.argmax(next_logits, dim=-1)

                step_lp = log_probs.gather(-1, tok_next.unsqueeze(-1)).squeeze(-1)
                active_now = ~finished
                tok_emit = torch.where(active_now, tok_next, torch.full_like(tok_next, pad_token_id))
                lp_emit = torch.where(active_now, step_lp, torch.zeros_like(step_lp))

                gen_ids_list.append(tok_emit)
                gen_mask_list.append(active_now.long())
                gen_lp_list.append(lp_emit)

                finished = finished | torch.isin(tok_next, stop_t)
                if (step + 1) % 8 == 0 and bool(finished.all().item()):
                    break
                if step == max_new_tokens - 1:
                    break

                cur_attn = torch.cat([cur_attn, active_now.long().unsqueeze(1)], dim=1)
                out = model(
                    input_ids=tok_emit.unsqueeze(1),
                    attention_mask=cur_attn,
                    position_ids=next_pos,
                    past_key_values=kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                kv = out.past_key_values
                next_logits = out.logits[:, -1, :].float()
                next_pos = next_pos + active_now.long().unsqueeze(1)

    return BatchedTurn2DecodeResult(
        turn2_ids=torch.stack(gen_ids_list, dim=1),
        turn2_mask=torch.stack(gen_mask_list, dim=1),
        turn2_logprobs=torch.stack(gen_lp_list, dim=1),
        prefill_ms=t_pre.elapsed_ms,
        decode_ms=t_dec.elapsed_ms,
    )


def generate_batched_boltzmann(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    stop_ids: list[int],
    pad_token_id: int,
    max_new_tokens: int = 320,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast batched decode returning `(full_seq_ids, completion_mask, completion_rollout_lps)`.

    Uses exact Boltzmann sampling (no top_p vocab sort) and records exact rollout logprobs
    directly during decoding.
    """
    device = input_ids.device
    B = input_ids.shape[0]
    stop_t = torch.tensor(stop_ids, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, logits_to_keep=1)
        kv = out.past_key_values
        next_logits = out.logits[:, -1, :].float()

        cur_attn = attention_mask
        gen_ids_list: list[torch.Tensor] = []
        gen_mask_list: list[torch.Tensor] = []
        gen_lp_list: list[torch.Tensor] = []

        for step in range(max_new_tokens):
            scaled = next_logits / float(temperature)
            log_probs = F.log_softmax(scaled, dim=-1)
            if do_sample:
                probs = torch.exp(log_probs)
                tok_next = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                tok_next = torch.argmax(next_logits, dim=-1)

            step_lp = log_probs.gather(-1, tok_next.unsqueeze(-1)).squeeze(-1)
            active_now = ~finished
            tok_emit = torch.where(active_now, tok_next, torch.full_like(tok_next, pad_token_id))
            lp_emit = torch.where(active_now, step_lp, torch.zeros_like(step_lp))

            gen_ids_list.append(tok_emit)
            gen_mask_list.append(active_now.long())
            gen_lp_list.append(lp_emit)

            is_stop = torch.isin(tok_next, stop_t)
            finished = finished | is_stop
            if (step + 1) % 8 == 0 and bool(finished.all().item()):
                break
            if step == max_new_tokens - 1:
                break

            cur_attn = torch.cat([cur_attn, active_now.long().unsqueeze(1)], dim=1)
            out = model(
                input_ids=tok_emit.unsqueeze(1),
                attention_mask=cur_attn,
                past_key_values=kv,
                use_cache=True,
            )
            kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

    comp_ids = torch.stack(gen_ids_list, dim=1)
    comp_mask = torch.stack(gen_mask_list, dim=1)
    comp_lps = torch.stack(gen_lp_list, dim=1)
    full_ids = torch.cat([input_ids, comp_ids], dim=1)
    return full_ids, comp_mask, comp_lps
