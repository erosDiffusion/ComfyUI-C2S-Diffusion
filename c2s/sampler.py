"""
Coarse-to-Sparse (C2S) Diffusion — Progressive-Resolution ComfyUI Sampler.

Supports:
  - Standard 4D image latents [B, C, H, W] (FLUX, Ideogram, SD3)
  - Standard 5D video latents [B, C, T, H, W] (WAN 2.2)
  - ComfyUI NestedTensor((video, audio)) AV latents (MiniMax H3 / FastVideo FastH3)
  - ODE solvers: `euler`, `heun`, and `res_multistep` (FastH3's official 8-step solver,
    with automatic multistep history reset on resolution transitions).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from tqdm.auto import trange

from .schedule import C2SConfig, build_resolution_schedule
from .spectral_ops import (
    find_visual_part,
    is_nested_latent,
    pack_nested_like,
    spectral_downsample,
    spectral_noise_expansion,
    spectral_upsample_preview,
)


def _get_c2s_state(model: Any) -> Dict[str, Any]:
    for attr_chain in (
        ("model_options",),
        ("inner_model", "model_options"),
        ("model_patcher", "model_options"),
    ):
        obj = model
        for a in attr_chain:
            obj = getattr(obj, a, None)
            if obj is None:
                break
        if isinstance(obj, dict):
            topts = obj.setdefault("transformer_options", {})
            return topts.setdefault("c2s_state", {})
    return {}


def _get_primary_tensor(x: Any) -> torch.Tensor:
    """Return the 5D video or 4D image tensor from a regular Tensor or NestedTensor."""
    _, t = find_visual_part(x)
    return t


def _apply_unary(x: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if is_nested_latent(x):
        return pack_nested_like(x, [fn(t) for t in x.unbind()])
    return fn(x)


def _apply_binary(a: Any, b: Any, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> Any:
    if is_nested_latent(a):
        ua = a.unbind()
        ub = b.unbind() if is_nested_latent(b) else [b] * len(ua)
        return pack_nested_like(a, [fn(ta, tb) for ta, tb in zip(ua, ub)])
    return fn(a, b)


def _phi1(neg_h: float) -> float:
    """Exponential integrator phi_1(-h) = (exp(-h) - 1) / (-h) with stable small-h expansion."""
    if abs(neg_h) < 1e-5:
        return 1.0 + 0.5 * neg_h + (neg_h * neg_h) / 6.0
    return math.expm1(neg_h) / neg_h


def _phi2(neg_h: float) -> float:
    """Exponential integrator phi_2(-h) = (phi_1(-h) - 1) / (-h) with stable small-h expansion."""
    if abs(neg_h) < 1e-4:
        return 0.5 + neg_h / 6.0 + (neg_h * neg_h) / 24.0
    return (_phi1(neg_h) - 1.0) / neg_h


def _res_multistep_step(
    x: Any,
    denoised: Any,
    sigma_cur: float,
    sigma_next: float,
    old_denoised: Optional[Any],
    old_sigma: Optional[float],
) -> Any:
    """
    2nd-order RES-Multistep (refined exponential solver) update matching ComfyUI's
    `sample_res_multistep` used by FastVideo FastH3 8-Step V2.
    Automatically falls back to 1st-order exponential Euler on step 0 or right after
    a C2S spatial resolution transition (when `old_denoised` is reset to None).
    """
    if sigma_next <= 1e-6 or sigma_cur <= 1e-6:
        return denoised

    t_cur = -math.log(sigma_cur)
    t_next = -math.log(sigma_next)
    h = t_next - t_cur  # > 0 since sigma decreases
    exp_neg_h = sigma_next / sigma_cur  # exp(-h)

    if old_denoised is None or old_sigma is None or abs(h) < 1e-7:
        # 1st-order exponential Euler: exact for flow matching
        # x_next = (sigma_next / sigma_cur) * x + (1 - sigma_next / sigma_cur) * denoised
        c_x = exp_neg_h
        c_d = 1.0 - exp_neg_h
        return _apply_binary(x, denoised, lambda tx, td: c_x * tx + c_d * td)

    t_old = -math.log(old_sigma)
    h_old = t_cur - t_old
    if abs(h_old) < 1e-7:
        c_x = exp_neg_h
        c_d = 1.0 - exp_neg_h
        return _apply_binary(x, denoised, lambda tx, td: c_x * tx + c_d * td)

    # 2nd-order RES-Multistep with c2 = -h_old / h
    r = h_old / h
    p1 = _phi1(-h)
    p2 = _phi2(-h)
    b2 = h * p2 / (-r)  # negative weight on (denoised - old_denoised)
    # x_next = exp(-h)*x + h*phi1(-h)*denoised + (h*phi2(-h)/r)*(denoised - old_denoised)
    w_d = h * p1 + (h * p2) / r
    w_old = -(h * p2) / r

    if is_nested_latent(x):
        ux = x.unbind()
        ud = denoised.unbind()
        uo = old_denoised.unbind()
        return pack_nested_like(
            x,
            [exp_neg_h * tx + w_d * td + w_old * to for tx, td, to in zip(ux, ud, uo)],
        )
    return exp_neg_h * x + w_d * denoised + w_old * old_denoised


@torch.no_grad()
def sample_c2s(
    model: Callable,
    x: Any,
    sigmas: torch.Tensor,
    extra_args: Optional[Dict[str, Any]] = None,
    callback: Optional[Callable] = None,
    disable: Optional[bool] = None,
    c2s_config: Optional[C2SConfig] = None,
    ode_solver: str = "res_multistep",
) -> Any:
    """
    ComfyUI-compatible C2S progressive-resolution flow-matching sampler.

    Supports standard 4D/5D latents AND MiniMax H3 / FastH3 `NestedTensor((video, audio))`.
    """
    extra_args = {} if extra_args is None else dict(extra_args)
    config = c2s_config if c2s_config is not None else C2SConfig()

    nested = is_nested_latent(x)
    primary = _get_primary_tensor(x)
    is_video = primary.ndim == 5
    is_image = primary.ndim == 4
    if is_video:
        B, C, target_t, target_h, target_w = primary.shape
    elif is_image:
        B, C, target_h, target_w = primary.shape
        target_t = 1
    else:
        # 3D packed / audio-only latent: skip spatial coarse resizing, run solver cleanly
        B = primary.shape[0]
        C = primary.shape[1] if primary.ndim >= 2 else 1
        target_t, target_h, target_w = 1, 1, 1

    # Auto-detect MiniMax H3 AV NestedTensor (24ch video + 32ch stereo audio)
    is_h3 = config.is_minimax_h3 or (nested and is_video and C == 24)
    if is_h3 and not config.is_minimax_h3:
        # Enforce temporal lock automatically for AV NestedTensor safety
        config = C2SConfig(**{**config.__dict__, "is_minimax_h3": True, "min_temporal_scale": 1.0})

    full_primary_shape = tuple(primary.shape)
    c2s_state = _get_c2s_state(model)
    c2s_state["full_latent_shape"] = full_primary_shape
    c2s_state["is_minimax_h3"] = is_h3

    sigmas_list = [float(s.item()) for s in sigmas]
    max_sigma = max(sigmas_list[0], 1e-6) if sigmas_list else 1.0
    norm_sigmas = [s / max_sigma if max_sigma > 1.05 else s for s in sigmas_list]

    if is_video or is_image:
        res_schedule = build_resolution_schedule(
            sigmas=norm_sigmas,
            target_h=target_h,
            target_w=target_w,
            target_t=target_t,
            config=config,
        )
    else:
        res_schedule = [(1, 1, 1)] * max(0, len(sigmas) - 1)

    num_steps = len(sigmas) - 1
    if num_steps <= 0:
        return x

    # Check if KSamplerX0Inpaint / denoise_mask is active (e.g. I2V pixel-locked mask).
    # NOTE: comfy.samplers.KSAMPLER.sample always injects the "denoise_mask" key
    # (comfy/samplers.py:995), even when the value is None — so test the VALUE,
    # not the key presence, or coarse would be disabled on every run.
    has_denoise_mask = (
        getattr(model, "denoise_mask", None) is not None
        or extra_args.get("denoise_mask") is not None
    )
    allow_coarse = config.enable_coarse and (is_video or is_image) and not has_denoise_mask

    # Initialize coarse latent at step 0's resolution
    t0, h0, w0 = res_schedule[0]
    x_cur = spectral_downsample(x, t0, h0, w0) if allow_coarse else x
    s_in = primary.new_ones([B])

    old_denoised: Optional[Any] = None
    old_sigma: Optional[float] = None

    for i in trange(num_steps, disable=disable):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]
        t_cur = norm_sigmas[i]

        cur_primary = _get_primary_tensor(x_cur)
        step_t, step_h, step_w = res_schedule[i]
        cur_t = cur_primary.shape[2] if is_video else 1
        cur_h = cur_primary.shape[-2] if (is_video or is_image) else 1
        cur_w = cur_primary.shape[-1] if (is_video or is_image) else 1

        # Spectral noise expansion + timestep alignment if resolution increases
        sigma_model = sigma_cur
        did_expand = False
        if allow_coarse and (step_t > cur_t or step_h > cur_h or step_w > cur_w):
            x_cur, t_aligned = spectral_noise_expansion(
                x_cur,
                target_t=step_t,
                target_h=step_h,
                target_w=step_w,
                t=t_cur,
                use_timestep_alignment=config.use_timestep_alignment,
            )
            did_expand = True
            # Reset multistep history across resolution transitions
            old_denoised = None
            old_sigma = None
            if config.use_timestep_alignment:
                scale_back = max_sigma if max_sigma > 1.05 else 1.0
                sigma_model = sigma_cur.new_tensor(t_aligned * scale_back)
                t_cur = t_aligned

        cur_primary = _get_primary_tensor(x_cur)
        c2s_state["sigma"] = t_cur
        c2s_state["step_idx"] = i
        c2s_state["latent_shape"] = tuple(cur_primary.shape)

        denoised = model(x_cur, sigma_model * s_in, **extra_args)

        if callback is not None:
            preview = denoised
            if allow_coarse and tuple(_get_primary_tensor(denoised).shape) != full_primary_shape:
                preview = spectral_upsample_preview(denoised, target_t, target_h, target_w)
            callback({
                "x": x_cur,
                "i": i,
                "sigma": sigma_model,
                "sigma_hat": sigma_model,
                "denoised": preview,
            })

        sigma_val = float(sigma_model.item())
        sigma_next_val = float(sigma_next.item())

        if sigma_val <= 1e-6 or sigma_next_val <= 1e-6:
            x_cur = denoised
        elif ode_solver == "res_multistep":
            x_cur = _res_multistep_step(
                x_cur, denoised, sigma_val, sigma_next_val, old_denoised, old_sigma
            )
            old_denoised = denoised
            old_sigma = sigma_val
        else:
            # Euler or 2nd-order Heun (NestedTensor-safe)
            dt = sigma_next - sigma_model
            d = _apply_binary(x_cur, denoised, lambda tx, td: (tx - td) / sigma_model)
            if ode_solver == "heun":
                x_euler = _apply_binary(x_cur, d, lambda tx, td: tx + td * dt)
                c2s_state["sigma"] = norm_sigmas[i + 1]
                denoised_2 = model(x_euler, sigma_next * s_in, **extra_args)
                d_2 = _apply_binary(x_euler, denoised_2, lambda tx, td: (tx - td) / sigma_next)
                x_cur = _apply_binary(
                    x_cur,
                    _apply_binary(d, d_2, lambda a, b: 0.5 * (a + b) * dt),
                    lambda tx, step: tx + step,
                )
            else:
                x_cur = _apply_binary(x_cur, d, lambda tx, td: tx + td * dt)

    if (is_video or is_image) and tuple(_get_primary_tensor(x_cur).shape) != full_primary_shape:
        x_cur = spectral_upsample_preview(x_cur, target_t, target_h, target_w)

    return x_cur
