"""
Coarse-to-Sparse (C2S) Diffusion — Progressive-Resolution ComfyUI Sampler.

Supports:
  - Standard 4D image latents [B, C, H, W] (FLUX, Ideogram, SD3)
  - Standard 5D video latents [B, C, T, H, W] (WAN 2.2)
  - ComfyUI NestedTensor((video, audio)) AV latents (MiniMax H3 / FastVideo FastH3)
  - ODE solvers: `euler`, `heun`, and `res_multistep` (with automatic history reset
    across spatial resolution transitions).
  - Live per-step telemetry & evaluation report when `config.debug_log = True`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional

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
    _, t = find_visual_part(x)
    return t


def _apply_binary(a: Any, b: Any, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> Any:
    if is_nested_latent(a):
        ua = a.unbind()
        ub = b.unbind() if is_nested_latent(b) else [b] * len(ua)
        return pack_nested_like(a, [fn(ta, tb) for ta, tb in zip(ua, ub)])
    return fn(a, b)


def _phi1(neg_h: float) -> float:
    if abs(neg_h) < 1e-5:
        return 1.0 + 0.5 * neg_h + (neg_h * neg_h) / 6.0
    return math.expm1(neg_h) / neg_h


def _phi2(neg_h: float) -> float:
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
    2nd-order RES-Multistep update matching ComfyUI's `sample_res_multistep`.
    Automatically falls back to 1st-order exponential Euler on step 0 or right after
    a C2S spatial resolution transition (when `old_denoised` is reset to None).
    """
    if sigma_next <= 1e-6 or sigma_cur <= 1e-6:
        return denoised

    t_cur = -math.log(sigma_cur)
    t_next = -math.log(sigma_next)
    h = t_next - t_cur
    exp_neg_h = sigma_next / sigma_cur

    if old_denoised is None or old_sigma is None or abs(h) < 1e-7:
        c_x = exp_neg_h
        c_d = 1.0 - exp_neg_h
        return _apply_binary(x, denoised, lambda tx, td: c_x * tx + c_d * td)

    t_old = -math.log(old_sigma)
    h_old = t_cur - t_old
    if abs(h_old) < 1e-7:
        c_x = exp_neg_h
        c_d = 1.0 - exp_neg_h
        return _apply_binary(x, denoised, lambda tx, td: c_x * tx + c_d * td)

    r = h_old / h
    p1 = _phi1(-h)
    p2 = _phi2(-h)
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
    ode_solver: str = "euler",
) -> Any:
    """
    ComfyUI-compatible C2S progressive-resolution flow-matching sampler.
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
        B = primary.shape[0]
        C = primary.shape[1] if primary.ndim >= 2 else 1
        target_t, target_h, target_w = 1, 1, 1

    is_h3 = config.is_minimax_h3 or (nested and is_video and C == 24)
    if is_h3 and not config.is_minimax_h3:
        config = C2SConfig(**{**config.__dict__, "is_minimax_h3": True, "min_temporal_scale": 1.0})

    full_primary_shape = tuple(primary.shape)
    c2s_state = _get_c2s_state(model)
    c2s_state["full_latent_shape"] = full_primary_shape
    c2s_state["is_minimax_h3"] = is_h3

    # B6 note: Flow-matching models (FLUX, WAN 2.2, MiniMax H3) use sigma in [0, 1],
    # so max_sigma <= 1.05 and norm_sigmas == sigmas_list identically. For non-unit
    # Karras/EDM schedules (sigma_max > 1.05), we normalize by max_sigma strictly for
    # computing the C2S schedule while still passing raw sigmas to the denoiser.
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

    # B1 fix: ComfyUI's KSAMPLER.sample unconditionally sets extra_args["denoise_mask"] = None.
    # Always check value is not None, never key presence.
    has_denoise_mask = (
        getattr(model, "denoise_mask", None) is not None
        or extra_args.get("denoise_mask") is not None
    )
    allow_coarse = config.enable_coarse and (is_video or is_image) and not has_denoise_mask

    t0, h0, w0 = res_schedule[0]
    x_cur = spectral_downsample(x, t0, h0, w0) if allow_coarse else x
    s_in = primary.new_ones([B])

    old_denoised: Optional[Any] = None
    old_sigma: Optional[float] = None

    step_logs: List[Dict[str, Any]] = []
    full_vox = max(1, target_t * target_h * target_w)
    use_cuda_sync = primary.is_cuda and config.debug_log
    t_total_start = time.perf_counter()

    for i in trange(num_steps, disable=disable):
        if use_cuda_sync:
            torch.cuda.synchronize()
        t_step_start = time.perf_counter()

        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]
        t_cur = norm_sigmas[i]

        cur_primary = _get_primary_tensor(x_cur)
        step_t, step_h, step_w = res_schedule[i]
        cur_t = cur_primary.shape[2] if is_video else 1
        cur_h = cur_primary.shape[-2] if (is_video or is_image) else 1
        cur_w = cur_primary.shape[-1] if (is_video or is_image) else 1

        sigma_model = sigma_cur
        expanded = False
        if allow_coarse and (step_t > cur_t or step_h > cur_h or step_w > cur_w):
            x_cur, t_aligned = spectral_noise_expansion(
                x_cur,
                target_t=step_t,
                target_h=step_h,
                target_w=step_w,
                t=t_cur,
                use_timestep_alignment=config.use_timestep_alignment,
            )
            expanded = True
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
        c2s_state["last_backend"] = "vsa_or_native"
        c2s_state["last_window"] = None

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

        if config.debug_log:
            if use_cuda_sync:
                torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step_start) * 1000.0
            st_t = cur_primary.shape[2] if is_video else 1
            st_h = cur_primary.shape[-2] if (is_video or is_image) else 1
            st_w = cur_primary.shape[-1] if (is_video or is_image) else 1
            step_logs.append({
                "step": i,
                "sigma_in": float(sigma_cur.item()),
                "sigma_model": sigma_val,
                "shape": f"{st_t}x{st_h}x{st_w}",
                "tok_ratio": (st_t * st_h * st_w) / full_vox,
                "expanded": expanded,
                "step_ms": step_ms,
                "backend": c2s_state.get("last_backend", "vsa_or_native"),
                "win": c2s_state.get("last_window", None),
            })

    if (is_video or is_image) and tuple(_get_primary_tensor(x_cur).shape) != full_primary_shape:
        x_cur = spectral_upsample_preview(x_cur, target_t, target_h, target_w)

    if config.debug_log:
        if use_cuda_sync:
            torch.cuda.synchronize()
        total_s = time.perf_counter() - t_total_start
        avg_tok = sum(r["tok_ratio"] for r in step_logs) / max(1, len(step_logs))
        print("\n=== C2S EVAL REPORT (v5) ===")
        print(
            f"allow_coarse={allow_coarse} | has_denoise_mask={has_denoise_mask} | "
            f"is_h3={is_h3} | nested={nested} | solver={ode_solver} | vsa_mode={config.vsa_mode}"
        )
        print(
            f"target={target_t}x{target_h}x{target_w} | A_sp={config.A_sp} beta_sp={config.beta_sp} | "
            f"delta={config.delta} eta={config.eta} | min_sp={config.min_spatial_scale} min_tm={config.min_temporal_scale}"
        )
        print("Step | sig_in | sig_al | Latent (TxHxW) | Tok%  | Exp | Time(ms) | AttnBackend       | Win")
        print("-----+--------+--------+----------------+-------+-----+----------+-------------------+-------")
        for r in step_logs:
            w_str = f"{r['win'][0]}x{r['win'][1]}" if r["win"] is not None else "n/a"
            exp_s = "YES" if r["expanded"] else " - "
            print(
                f"{r['step']:4d} | {r['sigma_in']:6.4f} | {r['sigma_model']:6.4f} | "
                f"{r['shape']:<14} | {r['tok_ratio']*100:4.0f}% | {exp_s} | "
                f"{r['step_ms']:8.1f} | {r['backend']:<17} | {w_str}"
            )
        print(
            f"TOTAL: {total_s:.2f}s | avg_tokens={avg_tok*100:.1f}% (theoretical token speedup {1.0/max(avg_tok, 1e-6):.2f}x)"
        )
        print("============================\n")

    return x_cur
