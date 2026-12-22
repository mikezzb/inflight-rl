"""Native CUDA FP8 E4M3 (`torch._scaled_mm`), W4A16, and bit-exact merged-adapter precision manager."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

RolloutPrecision = Literal["bf16", "fp8", "w4a16"]
_FP8_E4M3_MAX = 448.0


def quantize_dequantize_groupwise(
    weight: torch.Tensor,
    bits: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Symmetric group-wise INT4/INT3 weight quantization matching AWQ/GPTQ W4A16 numerics."""
    orig_dtype = weight.dtype
    orig_shape = weight.shape
    w = weight.float().reshape(-1)
    pad = (group_size - (w.numel() % group_size)) % group_size
    if pad > 0:
        w = torch.cat([w, torch.zeros(pad, device=w.device, dtype=torch.float32)])
    wg = w.view(-1, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    scale = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(wg / scale), -qmax, qmax)
    dq = (q * scale).view(-1)
    if pad > 0:
        dq = dq[:-pad]
    return dq.view(orig_shape).to(orig_dtype)


class NativeFP8Linear(nn.Module):
    """Hardware Ada/Hopper FP8 E4M3 Linear executing via `torch._scaled_mm` Tensor Cores."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        w_f = weight.detach().float()
        w_scale = (w_f.abs().amax().clamp(min=1e-8) / _FP8_E4M3_MAX).to(torch.float32)
        w_fp8 = (w_f / w_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        self.register_buffer("w_fp8", w_fp8.contiguous())
        self.register_buffer("w_scale", w_scale.view(1))
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x_scale = (x2d.detach().float().abs().amax().clamp(min=1e-8) / _FP8_E4M3_MAX).to(torch.float32)
        x_fp8 = (x2d.float() / x_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        m = x_fp8.shape[0]
        pad_m = (16 - (m % 16)) % 16
        if pad_m > 0:
            x_fp8 = F.pad(x_fp8, (0, 0, 0, pad_m))
        out = torch._scaled_mm(
            x_fp8,
            self.w_fp8.t(),
            scale_a=x_scale.view(1),
            scale_b=self.w_scale,
            out_dtype=torch.bfloat16,
        )
        if pad_m > 0:
            out = out[:m]
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape[:-1], out.shape[-1])


class RolloutPrecisionManager:
    """Bit-exact merged-adapter rollout manager supporting BF16, Native FP8, W4A16, and async lag snapshots."""

    def __init__(
        self,
        model: nn.Module,
        precision: RolloutPrecision = "bf16",
        fast_merge_lora: bool = True,
        group_size: int = 128,
        cpu_backup: bool = True,
    ):
        self.model = model
        self.precision = precision
        self.fast_merge_lora = fast_merge_lora
        self.group_size = group_size
        self.cpu_backup = cpu_backup

        self._lora_wrappers: list[tuple[str, nn.Module]] = []
        self._base_linears: list[tuple[str, nn.Linear]] = []
        self._orig_weights: dict[str, torch.Tensor] = {}

        for name, mod in model.named_modules():
            if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                if isinstance(mod.base_layer, nn.Linear) and "lm_head" not in name:
                    self._lora_wrappers.append((name, mod))
            elif isinstance(mod, nn.Linear) and "lm_head" not in name and "lora_" not in name:
                if not name.endswith(".base_layer"):
                    self._base_linears.append((name, mod))

        self._ensure_backups()

    def _ensure_backups(self) -> None:
        dev = torch.device("cpu") if self.cpu_backup else None
        for name, mod in self._lora_wrappers:
            if name not in self._orig_weights:
                w = mod.base_layer.weight.detach()
                self._orig_weights[name] = w.to(dev, copy=True) if dev is not None else w.clone()
        for name, lin in self._base_linears:
            if name not in self._orig_weights:
                w = lin.weight.detach()
                self._orig_weights[name] = w.to(dev, copy=True) if dev is not None else w.clone()

    def snapshot_lora(self) -> dict[str, torch.Tensor]:
        """CPU snapshot of active LoRA weights for exact async lag `k` replay."""
        snap: dict[str, torch.Tensor] = {}
        for name, p in self.model.named_parameters():
            if "lora_" in name and p.requires_grad:
                snap[name] = p.detach().cpu().clone()
        return snap

    def _compute_lora_delta(
        self,
        mod: nn.Module,
        wrapper_name: str,
        lagged_lora: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        adapter = mod.active_adapter[0] if isinstance(mod.active_adapter, list) else mod.active_adapter
        scaling = float(mod.scaling[adapter])
        w_a = mod.lora_A[adapter].weight
        w_b = mod.lora_B[adapter].weight
        if lagged_lora is not None:
            for k, v in lagged_lora.items():
                if k.startswith(wrapper_name + ".") and "lora_A" in k:
                    w_a = v.to(w_a.device, dtype=w_a.dtype)
                elif k.startswith(wrapper_name + ".") and "lora_B" in k:
                    w_b = v.to(w_b.device, dtype=w_b.dtype)
        return (w_b.float() @ w_a.float()) * scaling

    def _apply_precision(self, w_eff: torch.Tensor, prec: RolloutPrecision, bias: torch.Tensor | None) -> tuple[torch.Tensor | None, nn.Module | None]:
        if prec == "bf16":
            return w_eff.to(torch.bfloat16), None
        if prec == "w4a16":
            return quantize_dequantize_groupwise(w_eff, bits=4, group_size=self.group_size).to(torch.bfloat16), None
        if prec == "fp8":
            return None, NativeFP8Linear(w_eff, bias=bias)
        raise ValueError(f"Unknown precision: {prec}")

    @contextmanager
    def rollout_mode(
        self,
        lagged_lora: dict[str, torch.Tensor] | None = None,
        precision_override: RolloutPrecision | None = None,
    ):
        """Enter merged/quantized/lagged rollout weights and restore exact BF16 trainer weights on exit."""
        prec = precision_override if precision_override is not None else self.precision
        self._ensure_backups()

        saved_forwards: list[tuple[nn.Module, object]] = []
        saved_disable_flags: list[tuple[nn.Module, bool]] = []
        modified_linears: list[tuple[nn.Linear, str]] = []

        try:
            with torch.no_grad():
                for name, mod in self._lora_wrappers:
                    base_lin: nn.Linear = mod.base_layer
                    w_base = self._orig_weights[name].to(base_lin.weight.device, dtype=torch.float32)
                    delta = self._compute_lora_delta(mod, name, lagged_lora)
                    w_eff = w_base + delta

                    saved_disable_flags.append((mod, getattr(mod, "_disable_adapters", False)))
                    mod.enable_adapters(False)

                    w_new, fp8_mod = self._apply_precision(w_eff, prec, base_lin.bias)
                    if fp8_mod is not None:
                        saved_forwards.append((base_lin, base_lin.forward))
                        base_lin.forward = fp8_mod.forward  # type: ignore[method-assign]
                    else:
                        base_lin.weight.data.copy_(w_new)
                        modified_linears.append((base_lin, name))

                if prec != "bf16":
                    for name, lin in self._base_linears:
                        w_base = self._orig_weights[name].to(lin.weight.device, dtype=torch.float32)
                        w_new, fp8_mod = self._apply_precision(w_base, prec, lin.bias)
                        if fp8_mod is not None:
                            saved_forwards.append((lin, lin.forward))
                            lin.forward = fp8_mod.forward  # type: ignore[method-assign]
                        else:
                            lin.weight.data.copy_(w_new)
                            modified_linears.append((lin, name))
            yield
        finally:
            with torch.no_grad():
                for mod_obj, orig_fwd in reversed(saved_forwards):
                    mod_obj.forward = orig_fwd  # type: ignore[method-assign]
                for lin, name in modified_linears:
                    lin.weight.data.copy_(self._orig_weights[name].to(lin.weight.device, dtype=lin.weight.dtype))
                for mod, prev_dis in reversed(saved_disable_flags):
                    mod.enable_adapters(not prev_dis)
