"""Unit tests proving strict assistant-only multi-turn masking, A<0 clip escape, and KV-cache identity."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from inflight_rl.kv_engine import compute_prefix_kv, score_suffix_with_prefix_kv, splice_layer_kv
from inflight_rl.objectives import compute_mismatch_diagnostics, compute_multiturn_rlvr_loss
from inflight_rl.quant import RolloutPrecisionManager


def test_assistant_only_mask_zeroes_observation_and_prompt_gradients():
    """Autograd proof: prompt + traceback observation tokens receive STRICTLY ZERO gradient."""
    B, T = 2, 20
    # Positions 0..4: prompt (0), 5..9: Turn-1 assistant (1), 10..14: traceback obs (0), 15..19: Turn-2 assistant (1)
    mask = torch.zeros((B, T), dtype=torch.long)
    mask[:, 5:10] = 1
    mask[:, 15:20] = 1

    cur_lp = torch.full((B, T), -1.2, requires_grad=True)
    old_lp = cur_lp.detach().clone()
    inf_lp = cur_lp.detach().clone() - 0.3
    adv = torch.tensor([1.0, -1.0])

    for obj in ("naive_recompute", "naive_rollout_is", "token_tis", "seq_gspo"):
        loss, _ = compute_multiturn_rlvr_loss(obj, cur_lp, old_lp, inf_lp, adv, mask)
        g = torch.autograd.grad(loss, cur_lp, retain_graph=True)[0]
        assert torch.all(g[:, 0:5] == 0.0), f"{obj} leaked grad into prompt!"
        assert torch.all(g[:, 10:15] == 0.0), f"{obj} leaked grad into traceback observation!"
        assert torch.any(g[:, 5:10] != 0.0), f"{obj} missing Turn-1 assistant grad!"
        assert torch.any(g[:, 15:20] != 0.0), f"{obj} missing Turn-2 assistant grad!"


def test_negative_advantage_clip_escape_vs_token_tis():
    """Autograd proof: cross-version shear spike (ratio=1000x) on A<0 explodes naive_rollout_is but is capped by token_tis."""
    cur_lp = torch.tensor([[-0.5, -0.5]], requires_grad=True)
    old_lp = cur_lp.detach().clone()
    inf_lp = torch.tensor([[-0.5, -7.4]])  # exp(6.9) ~= 992x shear spike on token 1!
    adv = torch.tensor([-1.0])
    mask = torch.ones((1, 2), dtype=torch.long)

    l_naive, _ = compute_multiturn_rlvr_loss("naive_rollout_is", cur_lp, old_lp, inf_lp, adv, mask)
    g_naive = torch.autograd.grad(l_naive, cur_lp, retain_graph=True)[0]
    assert abs(float(g_naive[0, 1].item())) > 500.0

    l_tis, st_tis = compute_multiturn_rlvr_loss("token_tis", cur_lp, old_lp, inf_lp, adv, mask, tis_cap=2.0)
    g_tis = torch.autograd.grad(l_tis, cur_lp)[0]
    assert abs(float(g_tis[0, 1].item())) <= 2.01
    assert st_tis["max_eff_weight"] <= 2.01


def test_dynamic_cache_prefix_kv_matches_full_forward_and_layer_splice():
    """Prove exact bit/fp32 equivalence between full-sequence forward and prefix-KV suffix scoring at k=0."""
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    prefix_ids = torch.randint(0, 128, (1, 12))
    obs_ids = torch.randint(0, 128, (1, 5))
    t2_ids = torch.randint(0, 128, (1, 8))
    suffix_ids = torch.cat([obs_ids, t2_ids], dim=1)
    full_ids = torch.cat([prefix_ids, suffix_ids], dim=1)

    # Full forward reference
    with torch.no_grad():
        logits_full = model(input_ids=full_ids, use_cache=False).logits
        t2_abs_start = prefix_ids.shape[1] + obs_ids.shape[1]
        ref_logits = logits_full[:, t2_abs_start - 1 : -1, :].float() / 0.7
        ref_lp = -torch.nn.functional.cross_entropy(
            ref_logits.reshape(-1, 128), t2_ids.reshape(-1), reduction="none"
        ).view(1, -1)

    # Prefix KV + suffix forward
    kv_clean = compute_prefix_kv(model, prefix_ids)
    kv_lp = score_suffix_with_prefix_kv(model, prefix_ids, suffix_ids, kv_clean, turn2_start_in_suffix=obs_ids.shape[1], temperature=0.7)
    assert torch.allclose(ref_lp, kv_lp, atol=1e-4), f"Max diff: {(ref_lp - kv_lp).abs().max().item()}"

    # Perturb weights -> stale KV must diverge from clean KV, and splicing all layers back restores 0 drift!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.03 * torch.randn_like(p))
    kv_new = compute_prefix_kv(model, prefix_ids)
    lp_clean_new = score_suffix_with_prefix_kv(model, prefix_ids, suffix_ids, kv_new, obs_ids.shape[1], temperature=0.7)
    lp_stale = score_suffix_with_prefix_kv(model, prefix_ids, suffix_ids, kv_clean, obs_ids.shape[1], temperature=0.7)
    diag, _ = compute_mismatch_diagnostics(lp_clean_new, lp_stale, torch.ones_like(lp_stale, dtype=torch.long))
    assert diag.mean_abs_dlogp > 1e-3

    kv_all_refreshed = splice_layer_kv(kv_clean, kv_new, set(range(4)))
    lp_refreshed = score_suffix_with_prefix_kv(model, prefix_ids, suffix_ids, kv_all_refreshed, obs_ids.shape[1], temperature=0.7)
    assert torch.allclose(lp_clean_new, lp_refreshed, atol=1e-5)


def test_rollout_precision_manager_restores_exact_bf16():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32)).to(torch.bfloat16)
    orig = m[0].weight.detach().clone()
    mgr = RolloutPrecisionManager(m, precision="w4a16")
    with mgr.rollout_mode():
        assert not torch.equal(m[0].weight.detach(), orig)
    assert torch.equal(m[0].weight.detach(), orig)


def test_native_fp8_linear_cuda_smoke():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for hardware FP8 _scaled_mm smoke test")
    from inflight_rl.quant import NativeFP8Linear
    torch.manual_seed(1)
    w = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16)
    fp8 = NativeFP8Linear(w).to("cuda")
    y_fp8 = fp8(x)
    y_ref = torch.nn.functional.linear(x, w)
    assert y_fp8.shape == y_ref.shape
    rel_err = (y_fp8.float() - y_ref.float()).norm().item() / y_ref.float().norm().item()
    assert rel_err < 0.08, f"FP8 relative error too high: {rel_err}"


def test_qwen3_qknorm_batched_kv_and_turn2_single_im_end_boundary():
    """Verify Qwen3 (QK-Norm) batched KV identity + zero double <|im_end|> in Turn-2 observation."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from inflight_rl.kv_engine import generate_turn2_batched_from_prefix_kv, generate_turn2_from_prefix_kv
    from inflight_rl.sandbox import format_turn2_observation

    obs_with = format_turn2_observation("AssertionError", is_qwen3=True, include_im_end=True)
    obs_without = format_turn2_observation("AssertionError", is_qwen3=True, include_im_end=False)
    assert obs_with.startswith("<|im_end|>\n<|im_start|>user\n")
    assert obs_without.startswith("\n<|im_start|>user\n")
    assert "<|im_end|><|im_end|>" not in ("def f(): pass<|im_end|>" + obs_without)

    torch.manual_seed(21)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    p0 = torch.tensor([[5, 6, 7, 8]])
    o0 = torch.tensor([[20, 21, 22]])
    kv0 = compute_prefix_kv(model, p0)
    r0 = generate_turn2_from_prefix_kv(model, 4, o0, kv0, stop_ids=[1], max_new_tokens=5, temperature=0.7, do_sample=False)

    pre_ids = torch.tensor([[0, 0, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15]])
    pre_attn = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    obs_ids = torch.tensor([[0, 20, 21, 22], [23, 24, 25, 26]])
    obs_attn = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    kv_b = compute_prefix_kv(model, pre_ids, pre_attn)
    rb = generate_turn2_batched_from_prefix_kv(
        model, pre_attn, obs_ids, obs_attn, kv_b,
        stop_ids=[1], pad_token_id=0, max_new_tokens=5, temperature=0.7, do_sample=False,
    )
    L0 = r0.turn2_ids.shape[1]
    assert torch.equal(rb.turn2_ids[0, :L0], r0.turn2_ids[0])
    assert torch.allclose(rb.turn2_logprobs[0, :L0], r0.turn2_logprobs[0], atol=1e-4)


def test_peft_rollout_precision_manager_lagged_snapshot_and_bit_exact_restore():
    """Verify PEFT LoRA merged rollout, lagged snapshot replay, and bit-exact BF16 weight restore."""
    from peft import LoraConfig, get_peft_model

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj1 = nn.Linear(64, 64)
            self.proj2 = nn.Linear(64, 32)
        def forward(self, x):
            return self.proj2(torch.relu(self.proj1(x)))

    torch.manual_seed(9)
    base = TinyBlock().to(torch.bfloat16)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["proj1", "proj2"], bias="none"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)

    orig_w = model.base_model.model.proj1.base_layer.weight.detach().clone()
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        y_unmerged = model(x)

    mgr = RolloutPrecisionManager(model, precision="bf16", fast_merge_lora=True)
    snap0 = mgr.snapshot_lora()
    with torch.no_grad(), mgr.rollout_mode():
        y_merged = model(x)
    assert (y_unmerged.float() - y_merged.float()).abs().max().item() < 5e-2
    assert torch.equal(model.base_model.model.proj1.base_layer.weight.detach(), orig_w)

    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.add_(0.5)
        with mgr.rollout_mode(lagged_lora=snap0):
            y_lagged = model(x)
    assert (y_lagged.float() - y_merged.float()).abs().max().item() < 1e-3
    assert torch.equal(model.base_model.model.proj1.base_layer.weight.detach(), orig_w)


def test_batched_turn2_prefix_kv_matches_single_decode():
    """Verify left-padded batched Turn-2 KV-reuse decode matches single-sequence RoPE & logprobs."""
    from inflight_rl.kv_engine import generate_turn2_batched_from_prefix_kv, generate_turn2_from_prefix_kv

    torch.manual_seed(13)
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    pad = 0
    # Two sequences with DIFFERENT prefix lengths (5 vs 8) and DIFFERENT obs lengths (3 vs 5)
    p0 = torch.tensor([[5, 6, 7, 8, 9]])
    p1 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    o0 = torch.tensor([[20, 21, 22]])
    o1 = torch.tensor([[23, 24, 25, 26, 27]])

    # Single-sequence references (greedy)
    kv0 = compute_prefix_kv(model, p0)
    kv1 = compute_prefix_kv(model, p1)
    r0 = generate_turn2_from_prefix_kv(model, 5, o0, kv0, stop_ids=[1], max_new_tokens=6, temperature=0.7, do_sample=False)
    r1 = generate_turn2_from_prefix_kv(model, 8, o1, kv1, stop_ids=[1], max_new_tokens=6, temperature=0.7, do_sample=False)

    # Batched left-padded prefix + left-padded obs
    pre_ids = torch.tensor([[0, 0, 0, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15, 16, 17]])
    pre_attn = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]])
    obs_ids = torch.tensor([[0, 0, 20, 21, 22], [23, 24, 25, 26, 27]])
    obs_attn = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    kv_b = compute_prefix_kv(model, pre_ids, pre_attn)
    rb = generate_turn2_batched_from_prefix_kv(
        model, pre_attn, obs_ids, obs_attn, kv_b,
        stop_ids=[1], pad_token_id=pad, max_new_tokens=6, temperature=0.7, do_sample=False,
    )
    L0 = r0.turn2_ids.shape[1]
    L1 = r1.turn2_ids.shape[1]
    assert torch.equal(rb.turn2_ids[0, :L0], r0.turn2_ids[0])
    assert torch.equal(rb.turn2_ids[1, :L1], r1.turn2_ids[0])
    assert torch.allclose(rb.turn2_logprobs[0, :L0], r0.turn2_logprobs[0], atol=1e-4)
    assert torch.allclose(rb.turn2_logprobs[1, :L1], r1.turn2_logprobs[0], atol=1e-4)
