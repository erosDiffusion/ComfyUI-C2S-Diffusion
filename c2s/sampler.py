"""
Coarse-to-Sparse (C2S) Diffusion — Progressive-Resolution ComfyUI Sampler (v7).

Supports:
  - Standard 4D image latents [B, C, H, W] (FLUX, Ideogram, SD3)
  - Standard 5D video latents [B, C, T, H, W] (WAN 2.2)
  - ComfyUI NestedTensor((video, audio)) AV latents
  - ComfyUI 0.49+ flat-packed 3D latents [B, 1, N] with `latent_shapes`
    (MiniMax H3 / FastH3, including PDD head banks and audio stream sync)
  - ODE solvers: `euler`, `heun`, and `res_multistep` (with automatic history reset
    across spatial resolution transitions).
  - Live per-step telemetry & evaluation report when `config.debug_log = True`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from tqdm.auto import trange

from .schedule import C2SConfig, build_resolution_schedule
from .spectral_ops import (
    align_flow_stream_timestep,
    find_visual_part,
    find_visual_shape_index,
    is_nested_latent,
    pack_flat_latent,
    pack_nested_like,
    spectral_downsample,
    spectral_noise_expansion,
    spectral_upsample_preview,
    unpack_flat_latent,
)
from .state import C2SRuntimeState


def _walk_model_chain(model: Any) -> List[Any]:
    """
    Walk ComfyUI's sampler model wrapper chain:
      KSamplerX0Inpaint -> CFGGuider/Guider_Basic -> MiniMaxH3/BaseModel
    plus any attached `model_patcher`.
    """
    objs: List[Any] = []
    seen = set()

    def _push(o: Any):
        if o is not None and id(o) not in seen:
            seen.add(id(o))
            objs.append(o)

    cur = model
    for _ in range(8):
        if cur is None:
            break
        _push(cur)
        _push(getattr(cur, "model_patcher", None))
        cur = getattr(cur, "inner_model", None)
    return objs


def _get_model_options_dicts(model: Any, extra_args: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect all accessible `model_options` dicts on the model/guider/patcher/extra_args."""
    dicts: List[Dict[str, Any]] = []
    seen = set()

    def _add(d: Any):
        if isinstance(d, dict) and id(d) not in seen:
            seen.add(id(d))
            dicts.append(d)

    _add(extra_args.get("model_options"))
    for obj in _walk_model_chain(model):
        _add(getattr(obj, "model_options", None))
    return dicts


def _get_c2s_state(model: Any, extra_args: Dict[str, Any]) -> Any:
    """
    Retrieve the shared `C2SRuntimeState` (preferred) or legacy dict attached to
    `model_options["transformer_options"]["c2s_state"]`.
    """
    dicts = _get_model_options_dicts(model, extra_args)
    # First pass: prefer a C2SRuntimeState instance (shared across ComfyUI clones)
    for d in dicts:
        topts = d.get("transformer_options")
        if isinstance(topts, dict) and isinstance(topts.get("c2s_state"), C2SRuntimeState):
            return topts["c2s_state"]
    # Second pass: accept any existing dict-like c2s_state
    for d in dicts:
        topts = d.get("transformer_options")
        if isinstance(topts, dict) and "c2s_state" in topts:
            return topts["c2s_state"]
    state = C2SRuntimeState()
    if dicts:
        dicts[0].setdefault("transformer_options", {})["c2s_state"] = state
    return state


def _is_valid_shapes(cand: Any, expected_elems: int) -> Optional[List[Tuple[int, ...]]]:
    if isinstance(cand, (list, tuple)) and len(cand) >= 1 and isinstance(cand[0], (list, tuple, torch.Size)):
        try:
            shapes = [tuple(int(v) for v in s) for s in cand]
        except Exception:
            return None
        if all(len(s) >= 2 for s in shapes) and sum(math.prod(s[1:]) for s in shapes) == expected_elems:
            return shapes
    return None


def _find_packed_latent_shapes(
    model: Any,
    extra_args: Dict[str, Any],
    c2s_state: Any,
    x: torch.Tensor,
) -> Optional[List[Tuple[int, ...]]]:
    """
    Locate ComfyUI's `latent_shapes` for a flat-packed 3D latent [B, 1, N].
    Checks `c2s_state`, `extra_args`, `model_options`, every object along the
    `KSamplerX0Inpaint -> Guider -> BaseModel` chain (e.g. `MiniMaxH3.latent_shapes`),
    and `guider.conds[*][*]['model_conds']['latent_shapes']`.
    """
    if x.ndim != 3:
        return None
    B = x.shape[0]
    expected_elems = x.numel() // max(1, B)

    candidates: List[Any] = [
        c2s_state.get("packed_latent_shapes"),
        extra_args.get("latent_shapes"),
    ]
    for d in _get_model_options_dicts(model, extra_args):
        candidates.append(d.get("latent_shapes"))
        topts = d.get("transformer_options")
        if isinstance(topts, dict):
            candidates.append(topts.get("latent_shapes"))

    for obj in _walk_model_chain(model):
        candidates.append(getattr(obj, "latent_shapes", None))
        conds = getattr(obj, "conds", None)
        if isinstance(conds, dict):
            for cond_list in conds.values():
                if not isinstance(cond_list, list):
                    continue
                for entry in cond_list:
                    mc = entry.get("model_conds") if isinstance(entry, dict) else None
                    if isinstance(mc, dict) and "latent_shapes" in mc:
                        ls_cond = mc["latent_shapes"]
                        candidates.append(getattr(ls_cond, "cond", ls_cond))

    for cand in candidates:
        valid = _is_valid_shapes(cand, expected_elems)
        if valid is not None:
            return valid
    return None


def _update_packed_latent_shapes(
    model: Any,
    extra_args: Dict[str, Any],
    c2s_state: Any,
    new_shapes: List[Tuple[int, ...]],
) -> List[Tuple[str, Any, Any, Any]]:
    """
    Temporarily update `latent_shapes` everywhere ComfyUI 0.49 reads it:
      - `c2s_state["cur_packed_shapes"]` (consumed by `c2s_unet_wrapper`)
      - `guider.conds[*][*]["model_conds"]["latent_shapes"]` (consumed by `BaseModel._apply_model`)
      - `inner_model.latent_shapes` (consumed by `MiniMaxH3`)
      - `extra_args` / `model_options` / `transformer_options` (for custom/test models)
    Returns restoration tokens for `_restore_packed_latent_shapes`.
    """
    saved: List[Tuple[str, Any, Any, Any]] = []
    shapes_list = [tuple(int(v) for v in s) for s in new_shapes]

    old_cur = c2s_state.get("cur_packed_shapes", None)
    saved.append(("state", c2s_state, "cur_packed_shapes", old_cur))
    c2s_state["cur_packed_shapes"] = shapes_list

    if "latent_shapes" in extra_args and extra_args["latent_shapes"] is not None:
        saved.append(("dict", extra_args, "latent_shapes", extra_args["latent_shapes"]))
        extra_args["latent_shapes"] = shapes_list

    for d in _get_model_options_dicts(model, extra_args):
        if "latent_shapes" in d and d["latent_shapes"] is not None:
            saved.append(("dict", d, "latent_shapes", d["latent_shapes"]))
            d["latent_shapes"] = shapes_list
        topts = d.get("transformer_options")
        if isinstance(topts, dict) and "latent_shapes" in topts and topts["latent_shapes"] is not None:
            saved.append(("dict", topts, "latent_shapes", topts["latent_shapes"]))
            topts["latent_shapes"] = shapes_list

    for obj in _walk_model_chain(model):
        if hasattr(obj, "latent_shapes") and getattr(obj, "latent_shapes") is not None:
            saved.append(("attr", obj, "latent_shapes", getattr(obj, "latent_shapes")))
            setattr(obj, "latent_shapes", shapes_list)

        conds = getattr(obj, "conds", None)
        if isinstance(conds, dict):
            for cond_list in conds.values():
                if not isinstance(cond_list, list):
                    continue
                for entry in cond_list:
                    mc = entry.get("model_conds") if isinstance(entry, dict) else None
                    if isinstance(mc, dict) and "latent_shapes" in mc:
                        old_val = mc["latent_shapes"]
                        saved.append(("dict", mc, "latent_shapes", old_val))
                        if hasattr(old_val, "_copy_with"):
                            mc["latent_shapes"] = old_val._copy_with(shapes_list)
                        elif hasattr(old_val, "cond"):
                            mc["latent_shapes"] = type(old_val)(shapes_list)
                        else:
                            mc["latent_shapes"] = shapes_list

    return saved


def _restore_packed_latent_shapes(saved: List[Tuple[str, Any, Any, Any]]) -> None:
    for kind, container, key, old_val in reversed(saved):
        if kind == "attr":
            setattr(container, key, old_val)
        elif kind == "state":
            if old_val is None:
                container.pop(key, None)
            else:
                container[key] = old_val
        else:
            container[key] = old_val


def _update_step_sample_sigmas(
    extra_args: Dict[str, Any],
    c2s_state: Any,
    sigma_model: torch.Tensor,
    sigma_next: torch.Tensor,
) -> List[Tuple[str, Any, Any, Any]]:
    """
    Temporarily override `sample_sigmas` to `[sigma_model, sigma_next]` on
    timestep-aligned steps so MiniMax H3's PDD head bank (`pdd_steps > 1`)
    integrates the exact interval `[sigma_model -> sigma_next]` instead of
    snapping `argmin` to a previous step's sigma.
    """
    saved: List[Tuple[str, Any, Any, Any]] = []
    pair = (float(sigma_model.item()), float(sigma_next.item()))
    old_pair = c2s_state.get("step_sample_sigmas", None)
    saved.append(("state", c2s_state, "step_sample_sigmas", old_pair))
    c2s_state["step_sample_sigmas"] = pair

    mopts = extra_args.get("model_options")
    if isinstance(mopts, dict):
        topts = mopts.get("transformer_options")
        if isinstance(topts, dict) and "sample_sigmas" in topts and isinstance(topts["sample_sigmas"], torch.Tensor):
            orig_ss = topts["sample_sigmas"]
            saved.append(("dict", topts, "sample_sigmas", orig_ss))
            topts["sample_sigmas"] = torch.tensor(
                [pair[0], pair[1]], dtype=orig_ss.dtype, device=orig_ss.device
            )
    return saved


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


def _upsample_packed_for_preview(
    x_flat: torch.Tensor,
    cur_packed_shapes: List[Tuple[int, ...]],
    vis_idx: int,
    target_t: int,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    streams = unpack_flat_latent(x_flat, cur_packed_shapes)
    streams[vis_idx] = spectral_upsample_preview(streams[vis_idx], target_t, target_h, target_w)
    out, _ = pack_flat_latent(streams)
    return out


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

    c2s_state = _get_c2s_state(model, extra_args)
    if isinstance(c2s_state, C2SRuntimeState):
        c2s_state.reset_for_run()

    nested = is_nested_latent(x)

    # Detect ComfyUI 0.49+ flat-packed 3D latents [B, 1, N] via `latent_shapes`
    packed_shapes: Optional[List[Tuple[int, ...]]] = None
    packed_vis_idx = 0
    is_flat_packed = False

    if not nested and isinstance(x, torch.Tensor) and x.ndim == 3:
        packed_shapes = _find_packed_latent_shapes(model, extra_args, c2s_state, x)
        if packed_shapes is not None:
            packed_vis_idx = find_visual_shape_index(packed_shapes)
            vis_shape = packed_shapes[packed_vis_idx]
            if len(vis_shape) in (4, 5):
                is_flat_packed = True

    if is_flat_packed:
        full_primary_shape = packed_shapes[packed_vis_idx]
        is_video = len(full_primary_shape) == 5
        is_image = len(full_primary_shape) == 4
        if is_video:
            B, C, target_t, target_h, target_w = full_primary_shape
        else:
            B, C, target_h, target_w = full_primary_shape
            target_t = 1
        ref_tensor = x
    else:
        primary = _get_primary_tensor(x)
        full_primary_shape = tuple(primary.shape)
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
        ref_tensor = primary

    is_h3 = config.is_minimax_h3 or ((nested or is_flat_packed) and is_video and C == 24)
    if is_h3 and not config.is_minimax_h3:
        config = C2SConfig(**{**config.__dict__, "is_minimax_h3": True, "min_temporal_scale": 1.0})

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

    has_denoise_mask = (
        getattr(model, "denoise_mask", None) is not None
        or extra_args.get("denoise_mask") is not None
    )
    allow_coarse = config.enable_coarse and (is_video or is_image) and not has_denoise_mask

    # Initialize coarse latent at step 0's resolution
    t0, h0, w0 = res_schedule[0]
    cur_packed_shapes = list(packed_shapes) if is_flat_packed else None

    if allow_coarse:
        if is_flat_packed:
            streams = unpack_flat_latent(x, cur_packed_shapes)
            streams[packed_vis_idx] = spectral_downsample(streams[packed_vis_idx], t0, h0, w0)
            x_cur, cur_packed_shapes = pack_flat_latent(streams)
        else:
            x_cur = spectral_downsample(x, t0, h0, w0)
    else:
        x_cur = x

    s_in = ref_tensor.new_ones([B])
    old_denoised: Optional[Any] = None
    old_sigma: Optional[float] = None

    step_logs: List[Dict[str, Any]] = []
    full_vox = max(1, target_t * target_h * target_w)
    use_cuda_sync = ref_tensor.is_cuda and config.debug_log
    t_total_start = time.perf_counter()
    default_backend_label = (
        c2s_state.get("upstream_sparse_label")
        or ("upstream_vsa" if c2s_state.get("has_upstream_vsa") else "dense_native")
    )

    try:
        for i in trange(num_steps, disable=disable):
            if use_cuda_sync:
                torch.cuda.synchronize()
            t_step_start = time.perf_counter()

            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]
            t_cur = norm_sigmas[i]

            step_t, step_h, step_w = res_schedule[i]
            if is_flat_packed:
                cur_vis_shape = cur_packed_shapes[packed_vis_idx]
                cur_t = cur_vis_shape[2] if is_video else 1
                cur_h = cur_vis_shape[-2]
                cur_w = cur_vis_shape[-1]
            else:
                cur_primary = _get_primary_tensor(x_cur)
                cur_t = cur_primary.shape[2] if is_video else 1
                cur_h = cur_primary.shape[-2] if (is_video or is_image) else 1
                cur_w = cur_primary.shape[-1] if (is_video or is_image) else 1

            sigma_model = sigma_cur
            expanded = False
            if allow_coarse and (step_t > cur_t or step_h > cur_h or step_w > cur_w):
                t_before = t_cur
                if is_flat_packed:
                    streams = unpack_flat_latent(x_cur, cur_packed_shapes)
                    streams[packed_vis_idx], t_aligned = spectral_noise_expansion(
                        streams[packed_vis_idx],
                        target_t=step_t,
                        target_h=step_h,
                        target_w=step_w,
                        t=t_cur,
                        use_timestep_alignment=config.use_timestep_alignment,
                    )
                    if config.use_timestep_alignment and t_aligned > t_before + 1e-6:
                        for s_idx in range(len(streams)):
                            if s_idx != packed_vis_idx:
                                streams[s_idx] = align_flow_stream_timestep(
                                    streams[s_idx], t_old=t_before, t_new=t_aligned
                                )
                    x_cur, cur_packed_shapes = pack_flat_latent(streams)
                else:
                    if nested:
                        vis_idx_n, _ = find_visual_part(x_cur)
                        parts = list(x_cur.unbind())
                        parts[vis_idx_n], t_aligned = spectral_noise_expansion(
                            parts[vis_idx_n],
                            target_t=step_t,
                            target_h=step_h,
                            target_w=step_w,
                            t=t_cur,
                            use_timestep_alignment=config.use_timestep_alignment,
                        )
                        if config.use_timestep_alignment and t_aligned > t_before + 1e-6:
                            for s_idx in range(len(parts)):
                                if s_idx != vis_idx_n:
                                    parts[s_idx] = align_flow_stream_timestep(
                                        parts[s_idx], t_old=t_before, t_new=t_aligned
                                    )
                        x_cur = pack_nested_like(x_cur, parts)
                    else:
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

            cur_vis_shape = cur_packed_shapes[packed_vis_idx] if is_flat_packed else tuple(_get_primary_tensor(x_cur).shape)
            c2s_state["sigma"] = t_cur
            c2s_state["step_idx"] = i
            c2s_state["latent_shape"] = cur_vis_shape
            c2s_state["last_backend"] = default_backend_label
            c2s_state["last_window"] = None

            saved_shapes = (
                _update_packed_latent_shapes(model, extra_args, c2s_state, cur_packed_shapes)
                if is_flat_packed
                else []
            )
            saved_sigmas = (
                _update_step_sample_sigmas(extra_args, c2s_state, sigma_model, sigma_next)
                if (expanded and config.use_timestep_alignment)
                else []
            )
            try:
                denoised = model(x_cur, sigma_model * s_in, **extra_args)
            finally:
                if saved_sigmas:
                    _restore_packed_latent_shapes(saved_sigmas)
                if saved_shapes:
                    _restore_packed_latent_shapes(saved_shapes)

            if callback is not None:
                preview = denoised
                x_preview = x_cur
                if allow_coarse and cur_vis_shape != full_primary_shape:
                    if is_flat_packed:
                        preview = _upsample_packed_for_preview(
                            denoised, cur_packed_shapes, packed_vis_idx, target_t, target_h, target_w
                        )
                        x_preview = _upsample_packed_for_preview(
                            x_cur, cur_packed_shapes, packed_vis_idx, target_t, target_h, target_w
                        )
                    else:
                        preview = spectral_upsample_preview(denoised, target_t, target_h, target_w)
                        x_preview = spectral_upsample_preview(x_cur, target_t, target_h, target_w)
                callback({
                    "x": x_preview,
                    "i": i,
                    "sigma": sigma_model,
                    "sigma_hat": sigma_model,
                    "denoised": preview,
                })
                del preview, x_preview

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
                    saved_h = (
                        _update_packed_latent_shapes(model, extra_args, c2s_state, cur_packed_shapes)
                        if is_flat_packed
                        else []
                    )
                    try:
                        denoised_2 = model(x_euler, sigma_next * s_in, **extra_args)
                    finally:
                        if saved_h:
                            _restore_packed_latent_shapes(saved_h)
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
                st_t = cur_vis_shape[2] if is_video else 1
                st_h = cur_vis_shape[-2] if (is_video or is_image) else 1
                st_w = cur_vis_shape[-1] if (is_video or is_image) else 1
                step_logs.append({
                    "step": i,
                    "sigma_in": float(sigma_cur.item()),
                    "sigma_model": sigma_val,
                    "shape": f"{st_t}x{st_h}x{st_w}",
                    "tok_ratio": (st_t * st_h * st_w) / full_vox,
                    "expanded": expanded,
                    "step_ms": step_ms,
                    "backend": c2s_state.get("last_backend", default_backend_label),
                    "win": c2s_state.get("last_window", None),
                })
    finally:
        # Release per-run cached tensors (e.g. coarse H3 RoPE layouts) immediately after sampling
        # or on user interruption so VRAM/RAM is free before VAE decoding begins.
        c2s_state.pop("_h3_rope_layout_cache", None)
        c2s_state.pop("cur_packed_shapes", None)
        c2s_state.pop("step_sample_sigmas", None)

    # Ensure output matches target full latent resolution
    if is_flat_packed and cur_packed_shapes[packed_vis_idx] != full_primary_shape:
        x_cur = _upsample_packed_for_preview(
            x_cur, cur_packed_shapes, packed_vis_idx, target_t, target_h, target_w
        )
    elif not is_flat_packed and (is_video or is_image) and tuple(_get_primary_tensor(x_cur).shape) != full_primary_shape:
        x_cur = spectral_upsample_preview(x_cur, target_t, target_h, target_w)

    if config.debug_log:
        if use_cuda_sync:
            torch.cuda.synchronize()
        total_s = time.perf_counter() - t_total_start
        avg_tok = sum(r["tok_ratio"] for r in step_logs) / max(1, len(step_logs))
        lines = [
            "",
            "=== C2S EVAL REPORT (v7) ===",
            (
                f"allow_coarse={allow_coarse} | has_denoise_mask={has_denoise_mask} | "
                f"is_h3={is_h3} | flat_packed={is_flat_packed} | nested={nested} | "
                f"solver={ode_solver} | vsa_mode={config.vsa_mode}"
            ),
            (
                f"target={target_t}x{target_h}x{target_w} | A_sp={config.A_sp} beta_sp={config.beta_sp} | "
                f"delta={config.delta} eta={config.eta} | min_sp={config.min_spatial_scale} min_tm={config.min_temporal_scale}"
            ),
            "Step | sig_in | sig_al | Latent (TxHxW) | Tok%  | Exp | Time(ms) | AttnBackend         | Win",
            "-----+--------+--------+----------------+-------+-----+----------+---------------------+-------",
        ]
        for r in step_logs:
            w_str = f"{r['win'][0]}x{r['win'][1]}" if r["win"] is not None else "n/a"
            exp_s = "YES" if r["expanded"] else " - "
            lines.append(
                f"{r['step']:4d} | {r['sigma_in']:6.4f} | {r['sigma_model']:6.4f} | "
                f"{r['shape']:<14} | {r['tok_ratio']*100:4.0f}% | {exp_s} | "
                f"{r['step_ms']:8.1f} | {r['backend']:<19} | {w_str}"
            )
        lines.append(
            f"TOTAL: {total_s:.2f}s | avg_tokens={avg_tok*100:.1f}% (theoretical token speedup {1.0/max(avg_tok, 1e-6):.2f}x)"
        )
        lines.append("============================")
        lines.append("")
        print("\n".join(lines), flush=True)

    return x_cur
