"""Multi-turn assistant-only masked RLVR objectives, chunked logprob kernel, and drift diagnostics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

ObjectiveName = Literal["naive_recompute", "naive_rollout_is", "token_tis", "seq_gspo"]


@dataclass
class MismatchDiagnostics:
    mean_abs_dlogp: float
    p99_abs_dlogp: float
    max_abs_dlogp: float
    max_tok_ratio: float
    min_tok_ratio: float
    icepop_reject_pct: float
    signed_dlogp_mean: float
    mean_abs_seq_log_ratio: float
    seq_ess_frac: float
    mean_entropy: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_sequence_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    temperature: float = 0.7,
    chunk_tokens: int = 128,
    need_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-token log-probs for positions `[1 .. L-1]` predicting `input_ids[:, 1:]`.

    Uses fused chunked `F.cross_entropy` to avoid materializing full `(B, L, 151936)` FP32 tensors.
    Returns `(log_probs, entropy_or_None)` of shape `(B, L - 1)`.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :]  # (B, L-1, V)
    targets = input_ids[:, 1:]      # (B, L-1)
    B, T, V = logits.shape
    inv_t = 1.0 / float(temperature)

    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for s0 in range(0, T, chunk_tokens):
        s1 = min(T, s0 + chunk_tokens)
        sub_logits = logits[:, s0:s1, :].float() * inv_t
        sub_tgt = targets[:, s0:s1]
        nll = F.cross_entropy(sub_logits.reshape(-1, V), sub_tgt.reshape(-1), reduction="none").view(B, s1 - s0)
        lp_chunks.append(-nll)
        if need_entropy:
            lse = torch.logsumexp(sub_logits, dim=-1, keepdim=True)
            probs = torch.exp(sub_logits - lse)
            ent = -(probs * (sub_logits - lse)).sum(dim=-1)
            ent_chunks.append(ent)

    lps = torch.cat(lp_chunks, dim=1)
    ents = torch.cat(ent_chunks, dim=1) if need_entropy else None
    return lps, ents


def compute_mismatch_diagnostics(
    train_lp: torch.Tensor,
    infer_lp: torch.Tensor,
    mask: torch.Tensor,
    *,
    entropy: torch.Tensor | None = None,
) -> tuple[MismatchDiagnostics, np.ndarray]:
    """Exact token-level and Kish sequence-level ESS diagnostics over masked assistant tokens."""
    with torch.no_grad():
        m_bool = mask.bool()
        diff = (train_lp - infer_lp).float()
        abs_diff = diff.abs()
        valid = abs_diff[m_bool]
        valid_signed = diff[m_bool]

        if valid.numel() == 0:
            zero = MismatchDiagnostics(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            return zero, np.ones(train_lp.shape[0], dtype=np.float64)

        ratios = torch.exp(torch.clamp(valid_signed, -20.0, 20.0))
        icepop_rej = float(((ratios < 0.5) | (ratios > 2.0)).float().mean().item() * 100.0)

        m_f = mask.float()
        seq_log_r = (diff * m_f).sum(dim=1)
        has_toks = m_f.sum(dim=1) > 0
        active_seq_lr = seq_log_r[has_toks]
        if active_seq_lr.numel() == 0:
            seq_ess = 1.0
            mean_abs_seq = 0.0
        else:
            # Numerically stable Kish ESS = (sum w_i)^2 / (N * sum w_i^2)
            shifted = active_seq_lr - active_seq_lr.max()
            w = torch.exp(torch.clamp(shifted, -40.0, 0.0))
            seq_ess = float(((w.sum() ** 2) / (len(w) * (w ** 2).sum().clamp(min=1e-12))).item())
            mean_abs_seq = float(active_seq_lr.abs().mean().item())

        # Per-sequence trust score: exp(-mean_abs_dlogp_i)
        tok_lens = m_f.sum(dim=1).clamp(min=1.0)
        per_seq_trust = torch.exp(-(abs_diff * m_f).sum(dim=1) / tok_lens).cpu().numpy()
        mean_ent = float(entropy.float()[m_bool].mean().item()) if entropy is not None else 0.0

        diag = MismatchDiagnostics(
            mean_abs_dlogp=round(float(valid.mean().item()), 5),
            p99_abs_dlogp=round(float(torch.quantile(valid, 0.99).item()), 4),
            max_abs_dlogp=round(float(valid.max().item()), 3),
            max_tok_ratio=round(float(ratios.max().item()), 2),
            min_tok_ratio=round(float(ratios.min().item()), 5),
            icepop_reject_pct=round(icepop_rej, 3),
            signed_dlogp_mean=round(float(valid_signed.mean().item()), 5),
            mean_abs_seq_log_ratio=round(mean_abs_seq, 3),
            seq_ess_frac=round(seq_ess, 4),
            mean_entropy=round(mean_ent, 4),
        )
        return diag, per_seq_trust


def compute_multiturn_rlvr_loss(
    objective: ObjectiveName,
    cur_lp: torch.Tensor,
    old_train_lp: torch.Tensor,
    infer_lp: torch.Tensor,
    advantages: torch.Tensor,
    assistant_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    tis_cap: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute strictly assistant-only masked multi-turn RLVR loss.

    `assistant_mask` is 1 ONLY on Turn-1 and Turn-2 assistant tokens, and strictly 0 on
    system prompt, user prompt, execution traceback observations, and padding.
    Returns `(loss_sum_over_assistant_tokens, stats)`.
    """
    adv = advantages.view(-1, 1).float()
    mask = assistant_mask.float()
    mask_bool = assistant_mask.bool()
    prox_ratio = torch.exp(torch.clamp(cur_lp - old_train_lp.detach(), -10.0, 10.0))

    def _masked_max(t: torch.Tensor) -> float:
        vals = t.detach()[mask_bool]
        return float(vals.max().item()) if vals.numel() > 0 else 0.0

    if objective == "naive_recompute":
        # Drops IS weight (train - infer), assuming fresh weights on Turn 2 are "on-policy"
        surr = torch.minimum(
            prox_ratio * adv,
            torch.clamp(prox_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
        )
        return (-(surr) * mask).sum(), {"max_eff_weight": 1.0, "clipped_is_frac": 0.0}

    if objective == "naive_rollout_is":
        # Plugs raw rollout ratio directly into PPO clip -> vulnerable to A<0 clip escape!
        raw_ratio = torch.exp(torch.clamp(cur_lp - infer_lp.detach(), -15.0, 15.0))
        surr = torch.minimum(
            raw_ratio * adv,
            torch.clamp(raw_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
        )
        return (-(surr) * mask).sum(), {"max_eff_weight": _masked_max(raw_ratio), "clipped_is_frac": 0.0}

    if objective == "token_tis":
        # Decoupled Token-Level Truncated Importance Sampling (Yao et al., 2025)
        is_ratio = torch.exp(torch.clamp((old_train_lp - infer_lp).detach(), -15.0, 15.0))
        w_is = torch.clamp(is_ratio, max=tis_cap)
        surr = torch.minimum(
            prox_ratio * adv,
            torch.clamp(prox_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
        )
        clipped = float(((is_ratio > tis_cap) & mask_bool).float().sum().item() / max(1.0, mask.sum().item()))
        return (-(w_is * surr) * mask).sum(), {"max_eff_weight": _masked_max(w_is), "clipped_is_frac": clipped}

    if objective == "seq_gspo":
        # Length-normalized geometric sequence ratio + dual-clip floor for A<0
        tok_lens = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        seq_log_r = ((cur_lp - infer_lp.detach()) * mask).sum(dim=1, keepdim=True) / tok_lens
        s_ratio = torch.exp(torch.clamp(seq_log_r, -10.0, 10.0))
        s_clip = torch.clamp(s_ratio, 1.0 - 0.05, 1.0 + 0.05)
        surr = torch.minimum(s_ratio * adv, s_clip * adv)
        surr = torch.where(adv < 0, torch.maximum(surr, 3.0 * adv), surr)
        return (-(surr) * mask).sum(), {"max_eff_weight": _masked_max(s_ratio.expand_as(cur_lp)), "clipped_is_frac": 0.0}

    raise ValueError(f"Unknown objective: {objective}")
