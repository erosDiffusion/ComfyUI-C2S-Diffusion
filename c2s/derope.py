"""
Self-contained Temporal De-Rope + Fast Sol-VAE NVENC Save for MiniMax H3 / FastH3.

Inspired by matlowai's Motion Lab de-rope algorithm (ComfyUI-MAINodes):
1. Measures per-frame temporal jerk (|Delta^3 z|) directly on the pass-1 video latent.
2. Builds an adaptive frame-hold map (q, d_max, bridge) capped by `max_dilation` and
   snapped to MiniMax H3's exact 17k + 5 frame grid. Calm scenes below threshold skip
   pass 2 automatically.
3. Decodes pass 1 to compact CPU uint8 (4x smaller than float32) using Sol-H3-VAE's
   fast cached-geometry/2-parity-RoPE decoder, repeats fast frames onto the expanded
   slow-motion clock, and re-encodes to H3 latent (plus holds audio latent on the same
   clock so lip-sync/beats stay aligned).
4. Runs partial-denoise V2V pass 2 (`inject`) on exact PDD-32 tail knots
   (`build_pdd32_sigmas(..., denoise=inject)` — zero head-snapping color drift).
5. Streams pass 2 directly off Sol-H3-VAE, selecting ONLY the exact recovered real-time
   frame indices per 17-frame block on GPU (never allocating a full dilated pixel buffer),
   and pipes uint8 blocks straight into BT.709 High-profile NVENC MP4 with original
   real-time audio + ComfyUI workflow metadata.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import tempfile
import time
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .fast_vae import (
    _StreamingMP4Writer,
    _build_ffmpeg_cmd,
    _extract_video_and_audio_latents,
    _is_audio_vae,
    _is_video_vae,
    _pick_ffmpeg_codec,
    _write_audio_wav,
    _write_ffmetadata_file,
    fast_decode_and_stream_save,
    fast_noncausal_iter_decode,
)
from .sampler import sample_c2s
from .schedule import C2SConfig, build_pdd32_sigmas
from .spectral_ops import find_visual_part, is_nested_latent


def _snap_to_h3_grid_floor(n: int, min_n: int) -> int:
    """Largest 17k + 5 frame count <= n (at least min_n aligned to 17k + 5)."""
    min_aligned = max(5, min_n)
    rem_min = (min_aligned - 5) % 17
    if rem_min != 0:
        min_aligned += 17 - rem_min
    if n <= min_aligned:
        return min_aligned
    return 5 + ((n - 5) // 17) * 17


def _bridge_holds(holds: np.ndarray, bridge: int) -> np.ndarray:
    """Fill short `hold == 1` valleys (length <= bridge) inside fast-motion bursts."""
    if bridge <= 0 or len(holds) < 3:
        return holds
    out = holds.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i] > 1:
            j = i + 1
            while j < n and out[j] == 1:
                j += 1
            gap = j - i - 1
            if 0 < gap <= bridge and j < n and out[j] > 1:
                fill_val = max(2, min(int(out[i]), int(out[j])))
                out[i + 1:j] = fill_val
            i = j
        else:
            i += 1
    return out


def compute_latent_jerk_hold_map(
    vid_z: torch.Tensor,
    n_frames: int,
    q: float = 0.80,
    d_max: int = 3,
    bridge: int = 8,
    max_dilation: float = 1.8,
    min_jerk_ratio: float = 1.30,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Compute per-frame hold counts `holds` (int64, len=n_frames) and exact recovery indices
    `keep_indices` (int64, len=n_frames) from the pass-1 video latent `vid_z` [B, C, T, H, W].
    """
    n_frames = int(n_frames)
    if n_frames < 22 or vid_z.ndim != 5 or vid_z.shape[2] < 5 or d_max <= 1 or max_dilation <= 1.01:
        holds = np.ones(n_frames, dtype=np.int64)
        return holds, np.arange(n_frames, dtype=np.int64), {"skipped": True, "reason": "clip_too_short_or_disabled"}

    zf = vid_z[0].detach().float().cpu()  # [C, T, H, W]
    T = int(zf.shape[1])

    # Compute 2nd (accel) and 3rd (jerk) temporal differences per latent time token
    v = zf[:, 1:] - zf[:, :-1]             # [C, T-1, H, W]
    a = v[:, 1:] - v[:, :-1]               # [C, T-2, H, W]
    accel_mag = torch.sqrt(torch.mean(a * a, dim=(0, 2, 3)) + 1e-12)  # [T-2]
    if T >= 4:
        j = a[:, 1:] - a[:, :-1]           # [C, T-3, H, W]
        jerk_mag = torch.sqrt(torch.mean(j * j, dim=(0, 2, 3)) + 1e-12)  # [T-3]
        tok_scores = torch.zeros(T, dtype=torch.float32)
        tok_scores[2:T - 1] = jerk_mag
        tok_scores[1] = accel_mag[0]
        tok_scores[0] = accel_mag[0] * 0.5
        tok_scores[-1] = accel_mag[-1] * 0.5
    else:
        tok_scores = torch.zeros(T, dtype=torch.float32)
        tok_scores[1:T - 1] = accel_mag

    # Upsample latent token scores smoothly to pixel frame timeline
    frame_scores = torch.nn.functional.interpolate(
        tok_scores.view(1, 1, T), size=n_frames, mode="linear", align_corners=True
    ).view(-1).numpy()

    med = float(np.median(frame_scores))
    s_max = float(np.max(frame_scores))
    ratio = s_max / max(med, 1e-8)
    if ratio < min_jerk_ratio:
        holds = np.ones(n_frames, dtype=np.int64)
        return holds, np.arange(n_frames, dtype=np.int64), {
            "skipped": True,
            "reason": f"calm_scene (peak/median={ratio:.2f} < {min_jerk_ratio:.2f})",
            "peak_ratio": ratio,
        }

    thr = float(np.quantile(frame_scores, min(max(q, 0.5), 0.99)))
    denom = max(s_max - thr, 1e-8)
    holds = np.ones(n_frames, dtype=np.int64)
    hot = frame_scores > thr
    if np.any(hot):
        norm = np.clip((frame_scores[hot] - thr) / denom, 0.0, 1.0)
        holds[hot] = np.clip(np.rint(1.0 + (d_max - 1) * norm).astype(np.int64), 2, d_max)

    holds = _bridge_holds(holds, int(bridge))

    # Enforce max_dilation cap & exact MiniMax H3 17k + 5 frame grid
    cap_frames = _snap_to_h3_grid_floor(int(round(n_frames * float(max_dilation))), n_frames)
    cur_total = int(holds.sum())

    if cur_total > cap_frames:
        excess = holds - 1
        extra_budget = max(0, cap_frames - n_frames)
        scale = extra_budget / max(1, int(excess.sum()))
        holds = 1 + np.floor(excess * scale).astype(np.int64)
        cur_total = int(holds.sum())

    # Snap total dilated frames cleanly onto 17k + 5 (<= cap_frames, >= n_frames).
    # Never snap a detected burst (cur_total > n_frames) back down to n_frames if +17 fits in cap_frames.
    target_total = _snap_to_h3_grid_floor(cur_total, n_frames)
    if cur_total > n_frames and target_total <= n_frames and n_frames + 17 <= cap_frames:
        target_total = n_frames + 17
    elif target_total < cur_total and target_total + 17 <= cap_frames:
        # Round up to next 17k + 5 if closer and within cap
        if (target_total + 17 - cur_total) <= (cur_total - target_total):
            target_total += 17

    diff = target_total - cur_total
    if diff > 0:
        # Add +1 hold to the highest-jerk frames (below d_max)
        order = np.argsort(-frame_scores)
        for idx in order:
            if diff <= 0:
                break
            if holds[idx] < d_max:
                holds[idx] += 1
                diff -= 1
        # If all frames hit d_max, allow +1 on highest-jerk frames to guarantee exact 17k+5
        for idx in order:
            if diff <= 0:
                break
            holds[idx] += 1
            diff -= 1
    elif diff < 0:
        # Trim -1 hold from lowest-jerk held frames
        order = np.argsort(frame_scores)
        need = -diff
        for idx in order:
            if need <= 0:
                break
            while holds[idx] > 1 and need > 0:
                holds[idx] -= 1
                need -= 1

    dilated_len = int(holds.sum())
    if dilated_len <= n_frames:
        holds = np.ones(n_frames, dtype=np.int64)
        return holds, np.arange(n_frames, dtype=np.int64), {"skipped": True, "reason": "no_dilation_needed"}

    # Exact center-frame recovery indices: maps dilated timeline -> exact original N frames
    offsets = np.cumsum(holds) - holds
    keep_indices = offsets + (holds - 1) // 2

    info = {
        "skipped": False,
        "orig_frames": n_frames,
        "dilated_frames": dilated_len,
        "dilation_ratio": dilated_len / max(1, n_frames),
        "held_frames": int(np.sum(holds > 1)),
        "max_hold": int(holds.max()),
        "peak_ratio": ratio,
    }
    return holds, keep_indices, info


def _snap_to_h3_tok_grid(t: int, min_t: int) -> int:
    """Largest 5k + 2 latent token count <= t (at least min_t aligned to 5k + 2)."""
    min_aligned = max(7, min_t)
    rem = (min_aligned - 2) % 5
    if rem != 0:
        min_aligned += 5 - rem
    if t <= min_aligned:
        return min_aligned
    return 2 + ((t - 2) // 5) * 5


def compute_latent_burst_plan(
    vid_z: torch.Tensor,
    q: float = 0.80,
    d_max: int = 3,
    max_dilation: float = 1.8,
    max_burst_tokens: int = 17,
    collar: int = 2,
    min_jerk_ratio: float = 1.30,
) -> Dict[str, Any]:
    """
    Fast Latent Burst De-Rope planner (zero pixel decode/encode!):
    1. Computes per-token temporal jerk |Delta^3 z| on `vid_z` [B, C, T, H, W].
    2. Finds the peak high-jerk burst slice [t0, t1) of width <= `max_burst_tokens`
       (including `collar` untouched calm anchor tokens on each end).
    3. Builds per-token integer hold counts (collar = 1, peak interior up to `d_max`),
       snapping total dilated burst length T_dil cleanly onto MiniMax H3's exact 5k + 2 grid.
    """
    if vid_z.ndim != 5 or vid_z.shape[2] < 7 or d_max <= 1 or max_dilation <= 1.01:
        return {"skipped": True, "reason": "clip_too_short_or_disabled"}

    zf = vid_z[0].detach().float().cpu()  # [C, T, H, W]
    T = int(zf.shape[1])

    v = zf[:, 1:] - zf[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    accel_mag = torch.sqrt(torch.mean(a * a, dim=(0, 2, 3)) + 1e-12)
    j = a[:, 1:] - a[:, :-1]
    jerk_mag = torch.sqrt(torch.mean(j * j, dim=(0, 2, 3)) + 1e-12)

    tok_scores = np.zeros(T, dtype=np.float32)
    tok_scores[2:T - 1] = jerk_mag.numpy()
    tok_scores[1] = float(accel_mag[0].item())
    tok_scores[0] = float(accel_mag[0].item()) * 0.5
    tok_scores[-1] = float(accel_mag[-1].item()) * 0.5

    med = float(np.median(tok_scores))
    s_max = float(np.max(tok_scores))
    ratio = s_max / max(med, 1e-8)
    if ratio < min_jerk_ratio:
        return {
            "skipped": True,
            "reason": f"calm_scene (peak/median={ratio:.2f} < {min_jerk_ratio:.2f})",
            "peak_ratio": ratio,
        }

    # Select contiguous window [t0, t1) centered on highest jerk energy
    c = max(1, int(collar))
    win_len = min(T, max(2 * c + 3, int(max_burst_tokens)))
    if win_len >= T:
        t0, t1 = 0, T
    else:
        best_t0 = 0
        best_score = -1.0
        for cand_t0 in range(0, T - win_len + 1):
            interior_sum = float(np.sum(tok_scores[cand_t0 + c:cand_t0 + win_len - c]))
            if interior_sum > best_score:
                best_score = interior_sum
                best_t0 = cand_t0
        t0 = best_t0
        t1 = t0 + win_len

    win_scores = tok_scores[t0:t1]
    T_win = len(win_scores)
    # Interior region that will be dilated & denoised; collars stay hold=1 and mask=0
    has_left_collar = t0 > 0
    has_right_collar = t1 < T
    c_left = c if has_left_collar else 0
    c_right = c if has_right_collar else 0
    int_start = c_left
    int_end = max(int_start + 1, T_win - c_right)

    int_scores = win_scores[int_start:int_end]
    thr = float(np.quantile(tok_scores, min(max(q, 0.5), 0.95)))
    # If all interior scores are below global q (rare), fall back to interior median
    if not np.any(int_scores > thr):
        thr = float(np.median(int_scores))
    denom = max(float(np.max(int_scores)) - thr, 1e-8)

    tok_holds = np.ones(T_win, dtype=np.int64)
    for idx in range(int_start, int_end):
        if win_scores[idx] > thr:
            norm = min(max((win_scores[idx] - thr) / denom, 0.0), 1.0)
            tok_holds[idx] = int(np.clip(round(1.0 + (d_max - 1) * norm), 2, d_max))

    # Bridge single-token valleys inside the burst interior
    for idx in range(int_start + 1, int_end - 1):
        if tok_holds[idx] == 1 and tok_holds[idx - 1] > 1 and tok_holds[idx + 1] > 1:
            tok_holds[idx] = 2

    # Cap and snap T_dil cleanly onto MiniMax H3's 5k + 2 token grid (hard cap 37 tokens ~ 5s)
    min_t_dil = _snap_to_h3_tok_grid(T_win, T_win)
    raw_cap = min(37, max(min_t_dil + 5, int(round(T_win * float(max_dilation)))))
    cap_tok = _snap_to_h3_tok_grid(raw_cap, min_t_dil)
    cur_total = int(tok_holds.sum())

    if cur_total > cap_tok:
        excess = tok_holds - 1
        extra_budget = max(0, cap_tok - T_win)
        scale = extra_budget / max(1, int(excess.sum()))
        tok_holds = 1 + np.floor(excess * scale).astype(np.int64)
        tok_holds[:c_left] = 1
        if c_right > 0:
            tok_holds[-c_right:] = 1
        cur_total = int(tok_holds.sum())

    target_total = _snap_to_h3_tok_grid(cur_total, min_t_dil)
    if cur_total > T_win and target_total <= T_win and min_t_dil + 5 <= cap_tok:
        target_total = min_t_dil + 5
    elif target_total < cur_total and target_total + 5 <= cap_tok:
        if (target_total + 5 - cur_total) <= (cur_total - target_total):
            target_total += 5
    if target_total <= T_win and min_t_dil + 5 <= cap_tok:
        target_total = min_t_dil + 5

    diff = target_total - cur_total
    int_indices = np.arange(int_start, int_end)
    if diff > 0:
        order = int_indices[np.argsort(-win_scores[int_indices])]
        for idx in order:
            if diff <= 0:
                break
            if tok_holds[idx] < d_max:
                tok_holds[idx] += 1
                diff -= 1
        for idx in order:
            if diff <= 0:
                break
            tok_holds[idx] += 1
            diff -= 1
    elif diff < 0:
        order = int_indices[np.argsort(win_scores[int_indices])]
        need = -diff
        for idx in order:
            if need <= 0:
                break
            while tok_holds[idx] > 1 and need > 0:
                tok_holds[idx] -= 1
                need -= 1

    t_dil = int(tok_holds.sum())
    if t_dil <= T_win or (t_dil - 2) % 5 != 0:
        return {"skipped": True, "reason": "no_burst_dilation_needed"}

    offsets = np.cumsum(tok_holds) - tok_holds
    keep_tok_idx = offsets + (tok_holds - 1) // 2

    return {
        "skipped": False,
        "t0": int(t0),
        "t1": int(t1),
        "T_full": int(T),
        "T_win": int(T_win),
        "T_dil": int(t_dil),
        "c_left": int(c_left),
        "c_right": int(c_right),
        "tok_holds": tok_holds,
        "keep_tok_idx": keep_tok_idx,
        "dilation_ratio": t_dil / max(1, T_win),
        "held_tokens": int(np.sum(tok_holds > 1)),
        "max_hold": int(tok_holds.max()),
        "peak_ratio": ratio,
    }


def _dilate_latent_smooth(vid_burst: torch.Tensor, keep_tok_idx: np.ndarray, t_dil: int) -> torch.Tensor:
    """
    Smooth piecewise-linear temporal latent dilation [B, C, T_win, H, W] -> [B, C, T_dil, H, W].
    At every exact recovery index `d = keep_tok_idx[i]`, output equals `vid_burst[:, :, i]` identically
    (zero interpolation blur), while held intermediate slots smoothly bridge between adjacent tokens.
    """
    t_win = int(vid_burst.shape[2])
    dil_grid = np.arange(t_dil, dtype=np.float64)
    src_pos = np.interp(dil_grid, keep_tok_idx.astype(np.float64), np.arange(t_win, dtype=np.float64))
    i0 = np.clip(np.floor(src_pos).astype(np.int64), 0, t_win - 1)
    i1 = np.clip(i0 + 1, 0, t_win - 1)
    w = (src_pos - i0).astype(np.float32)

    dev = vid_burst.device
    dt = vid_burst.dtype
    i0_t = torch.from_numpy(i0).to(device=dev, dtype=torch.long)
    i1_t = torch.from_numpy(i1).to(device=dev, dtype=torch.long)
    w_t = torch.from_numpy(w).to(device=dev, dtype=torch.float32).view(1, 1, t_dil, 1, 1)

    z0 = vid_burst.index_select(2, i0_t).float()
    z1 = vid_burst.index_select(2, i1_t).float()
    out = z0 * (1.0 - w_t) + z1 * w_t
    return out.to(dtype=dt).contiguous()


def _stretch_audio_latent_to_holds(
    aud_z: torch.Tensor,
    holds: np.ndarray,
    dilated_frames: int,
    fps: float,
) -> torch.Tensor:
    """
    Stretch a MiniMax H3 stereo audio latent [B, 32, 2, T_a] onto the held video clock
    (target length = round(dilated_frames / fps * 40)) so pass-2 lip-sync/beats match
    the dilated video frames without needing an extra audio-VAE encode.
    """
    target_ta = max(1, int(round((dilated_frames / max(fps, 1.0)) * 40.0)))
    src_ta = int(aud_z.shape[-1])
    if src_ta <= 1 or target_ta == src_ta:
        return aud_z.clone()

    # Map each dilated frame -> original frame index in [0, N-1]
    n_orig = len(holds)
    orig_frame_of_dilated = np.repeat(np.arange(n_orig, dtype=np.float32), holds)
    # Sample at target_ta audio latent positions
    sample_pos = np.linspace(0.0, max(0.0, len(orig_frame_of_dilated) - 1.0), target_ta)
    orig_f = np.interp(sample_pos, np.arange(len(orig_frame_of_dilated), dtype=np.float32), orig_frame_of_dilated)
    src_idx = np.clip(np.rint(orig_f / max(1.0, n_orig - 1.0) * (src_ta - 1.0)).astype(np.int64), 0, src_ta - 1)
    idx_t = torch.from_numpy(src_idx).to(device=aud_z.device, dtype=torch.long)
    return aud_z.index_select(-1, idx_t).contiguous()


@torch.no_grad()
def _decode_video_to_uint8_cpu(vid_z: torch.Tensor, vae: Any) -> np.ndarray:
    """Decode video latent [1, 24, T, H, W] to compact CPU uint8 [F, H, W, 3] (4x less RAM than float32)."""
    fsm = getattr(vae, "first_stage_model", None)
    is_sol = bool(
        fsm is not None
        and getattr(fsm, "noncausal", False)
        and hasattr(fsm, "decoder")
        and hasattr(fsm.decoder, "_build_geometry")
    )
    if is_sol:
        vae.prepare_decode(vid_z.shape)
        z_dev = vid_z[:1].to(device=vae.device, dtype=vae.vae_dtype)
        latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z_dev)
        latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z_dev)
        z_denorm = z_dev * latents_std + latents_mean
        still = z_denorm.shape[2] == 1
        if still:
            z_denorm = z_denorm.repeat(1, 1, fsm.decoder.block, 1, 1)
        z_post = fsm.post_quant_conv(z_denorm)
        del z_dev, z_denorm
        p_std = fsm.pixel_std.to(device=vae.device, dtype=torch.float32)
        p_mean = fsm.pixel_mean.to(device=vae.device, dtype=torch.float32)
        chunks: List[np.ndarray] = []
        try:
            for _, part in fast_noncausal_iter_decode(fsm.decoder, z_post):
                if still:
                    part = part[:, :, :1]
                rgb_f = part.float().mul_(p_std).add_(p_mean).clamp_(0.0, 1.0)
                rgb_u8 = rgb_f.mul_(255.0).round_().to(torch.uint8)[0].permute(1, 2, 3, 0).contiguous()
                chunks.append(rgb_u8.cpu().numpy())
                del rgb_f, rgb_u8
                if still:
                    break
        finally:
            del z_post
        return np.concatenate(chunks, axis=0)

    images = vae.decode(vid_z)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return (images.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()


def _resolve_shift_and_pdd(model: Any) -> Tuple[float, int]:
    shift = 0.0
    try:
        topts = getattr(model, "model_options", {}).get("transformer_options", {})
        if "minimax_h3_sigma_shift_video" in topts:
            shift = float(topts["minimax_h3_sigma_shift_video"])
    except Exception:
        pass
    if shift <= 0.0:
        try:
            ms = model.get_model_object("model_sampling") if hasattr(model, "get_model_object") else None
            if ms is not None and hasattr(ms, "shift"):
                shift = float(ms.shift)
        except Exception:
            pass
    if shift <= 0.0:
        shift = 12.0

    pdd_steps = 32
    try:
        inner = getattr(model, "model", model)
        dm = getattr(inner, "diffusion_model", inner)
        fl = getattr(dm, "final_layer", None)
        if fl is not None and hasattr(fl, "pdd_steps") and int(fl.pdd_steps) > 1:
            pdd_steps = int(fl.pdd_steps)
    except Exception:
        pass
    return shift, pdd_steps


@torch.no_grad()
def derope_and_stream_save(
    samples: Dict[str, Any],
    guider: Any,
    model: Any,
    vae: Any,
    out_path: str,
    enable_derope: bool = True,
    fps: float = 24.0,
    seed: int = 0,
    steps: int = 6,
    inject: float = 0.45,
    schedule_mode: str = "pdd32_detail_tail",
    pass2_solver: str = "euler",
    q: float = 0.80,
    d_max: int = 3,
    bridge: int = 8,
    max_dilation: float = 1.8,
    derope_mode: str = "fast_latent_burst",
    max_burst_tokens: int = 17,
    audio: Optional[Dict[str, Any]] = None,
    audio_vae: Optional[Any] = None,
    codec: str = "h264_nvenc",
    quality_crf: int = 17,
    metadata: Optional[Dict[str, Any]] = None,
    debug_log: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """
    Self-contained De-Rope + Fast Sol-VAE NVENC streaming save.
    - `derope_mode="fast_latent_burst"` (default, ~8-10x faster): dilates ONLY the peak high-jerk
      burst slice directly in latent space (0s vae.encode!), runs collar-anchored `denoise_mask`
      PDD-32 V2V pass 2 only on that burst (~20-28s), splices seamlessly back into the pass-1 latent,
      and streams ONE single 6s Sol-VAE NVENC decode with untouched real-time audio.
    - `derope_mode="full_pixel_v2v"`: original full-clip decode -> pixel repeat -> vae.encode -> full V2V.
    - `enable_derope=False` (or calm scene): falls straight through to fast Sol-VAE NVENC save.
    """
    t0_all = time.perf_counter()

    # Auto-swap guard for swapped/double-wired video/audio VAEs
    if _is_audio_vae(vae) and _is_video_vae(audio_vae):
        if debug_log:
            print("[C2S De-Rope] Detected swapped video/audio VAE inputs — auto-swapping.", flush=True)
        vae, audio_vae = audio_vae, vae
    elif audio_vae is not None and _is_video_vae(audio_vae):
        if debug_log:
            print("[C2S De-Rope] WARNING: 'audio_vae' received a Video VAE — skipping audio decode.", flush=True)
        audio_vae = None

    if not enable_derope:
        info = fast_decode_and_stream_save(
            samples=samples, vae=vae, out_path=out_path, fps=fps,
            audio=audio, audio_vae=audio_vae, codec=codec,
            quality_crf=quality_crf, metadata=metadata, debug_log=debug_log,
        )
        return info, "De-Rope disabled — pass-1 clip saved via Fast Sol-VAE NVENC."

    vid_z, aud_z = _extract_video_and_audio_latents(samples)

    # =========================================================================
    # FAST LATENT BURST MODE (default): 0s vae.encode, burst-only collar-anchored V2V
    # =========================================================================
    if derope_mode == "fast_latent_burst":
        plan = compute_latent_burst_plan(
            vid_z=vid_z,
            q=q,
            d_max=d_max,
            max_dilation=max_dilation,
            max_burst_tokens=max_burst_tokens,
            collar=2,
        )
        if plan.get("skipped", False):
            reason = plan.get("reason", "skipped")
            if debug_log:
                print(f"[C2S De-Rope] Auto-skipped latent burst ({reason}) — saving pass 1 directly.", flush=True)
            info = fast_decode_and_stream_save(
                samples=samples, vae=vae, out_path=out_path, fps=fps,
                audio=audio, audio_vae=audio_vae, codec=codec,
                quality_crf=quality_crf, metadata=metadata, debug_log=debug_log,
            )
            return info, f"De-Rope auto-skipped ({reason}); pass-1 saved."

        t0 = plan["t0"]
        t1 = plan["t1"]
        T_full = plan["T_full"]
        T_win = plan["T_win"]
        T_dil = plan["T_dil"]
        c_left = plan["c_left"]
        c_right = plan["c_right"]
        tok_holds = plan["tok_holds"]
        keep_tok_idx = plan["keep_tok_idx"]

        if debug_log:
            print(
                f"[C2S De-Rope] Fast Latent Burst (peak/med={plan['peak_ratio']:.2f}): "
                f"tokens [{t0}:{t1}]/{T_full} ({T_win} -> {T_dil} tok, {plan['dilation_ratio']:.2f}x, "
                f"collar={c_left}/{c_right}, 0s vae.encode)",
                flush=True,
            )

        t_p2 = time.perf_counter()
        vid_burst = vid_z[:, :, t0:t1].contiguous()
        vid_burst_dil = _dilate_latent_smooth(vid_burst, keep_tok_idx, T_dil)

        import comfy.model_management
        import comfy.nested_tensor
        import comfy.sample
        import comfy.samplers

        # Build collar-anchored denoise_mask: lock calm boundary tokens to pass 1 (exact continuity!)
        vmask = torch.ones_like(vid_burst_dil)
        if c_left > 0:
            vmask[:, :, :c_left] = 0.0
        if c_right > 0:
            vmask[:, :, -c_right:] = 0.0

        if aud_z is not None:
            ta_full = int(aud_z.shape[-1])
            a0 = max(0, int(round(t0 / max(1, T_full) * ta_full)))
            a1 = min(ta_full, max(a0 + 2, int(round(t1 / max(1, T_full) * ta_full))))
            aud_burst = aud_z[:, :, :, a0:a1].contiguous()
            dil_frames_est = max(5, ((T_dil - 2) // 5) * 17 + 5)
            aud_burst_dil = _stretch_audio_latent_to_holds(aud_burst, tok_holds, dil_frames_est, fps)
            amask = torch.zeros_like(aud_burst_dil)  # lock stretched audio to pass 1
            latent_init = comfy.nested_tensor.NestedTensor([vid_burst_dil, aud_burst_dil])
            denoise_mask = comfy.nested_tensor.NestedTensor([vmask, amask])
        else:
            latent_init = vid_burst_dil
            denoise_mask = vmask if (c_left > 0 or c_right > 0) else None

        shift, pdd_steps = _resolve_shift_and_pdd(model)
        eff_steps = max(2, int(round(int(steps) * float(inject))))
        sigmas, _ = build_pdd32_sigmas(
            steps=eff_steps,
            shift=shift,
            mode=schedule_mode,
            pdd_steps=pdd_steps,
            denoise=float(inject),
        )

        p2_cfg = C2SConfig(
            enable_coarse=False,
            enable_sparse=False,
            is_minimax_h3=True,
            vsa_mode="auto_defer",
            debug_log=debug_log,
        )
        p2_fn = partial(
            sample_c2s,
            c2s_config=p2_cfg,
            ode_solver=pass2_solver,
            er_sde_noise=0.65,
            er_sde_noise_end=0.0,
            er_sde_max_stage=2,
        )
        p2_sampler = comfy.samplers.KSAMPLER(p2_fn)

        latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent_init)
        noise = comfy.sample.prepare_noise(latent_image, int(seed), None)
        out_p2 = guider.sample(
            noise,
            latent_image,
            p2_sampler,
            sigmas,
            denoise_mask=denoise_mask,
            callback=None,
            disable_pbar=False,
            seed=int(seed),
        )
        out_p2 = out_p2.to(comfy.model_management.intermediate_device())
        vid_burst_p2 = out_p2.unbind()[0] if is_nested_latent(out_p2) else out_p2

        # Exact token recovery + smooth 1-token edge feather right inside locked collars
        keep_t = torch.from_numpy(keep_tok_idx.astype(np.int64)).to(device=vid_burst_p2.device)
        vid_burst_rec = vid_burst_p2.index_select(2, keep_t).to(device=vid_z.device, dtype=vid_z.dtype)
        w_blend = torch.ones(T_win, device=vid_z.device, dtype=torch.float32)
        if c_left > 0:
            w_blend[:c_left] = 0.0
            if c_left < T_win - c_right - 1:
                w_blend[c_left] = 0.65
        if c_right > 0:
            w_blend[-c_right:] = 0.0
            if T_win - c_right - 1 > c_left:
                w_blend[T_win - c_right - 1] = 0.65
        w_view = w_blend.view(1, 1, T_win, 1, 1)

        vid_z_out = vid_z.clone()
        spliced = vid_z[:, :, t0:t1].float() * (1.0 - w_view) + vid_burst_rec.float() * w_view
        vid_z_out[:, :, t0:t1] = spliced.to(dtype=vid_z.dtype)

        del latent_init, latent_image, noise, denoise_mask, out_p2, vid_burst, vid_burst_dil, vid_burst_p2, vid_burst_rec
        gc.collect()
        p2_s = time.perf_counter() - t_p2

        # Single fast Sol-H3-VAE NVENC streaming decode with untouched real-time pass-1 audio!
        t_dec = time.perf_counter()
        if aud_z is not None:
            merged_samples = {"samples": comfy.nested_tensor.NestedTensor([vid_z_out, aud_z])}
            if "sample_rate" in samples:
                merged_samples["sample_rate"] = samples["sample_rate"]
        else:
            merged_samples = {"samples": vid_z_out}
        dec_info = fast_decode_and_stream_save(
            samples=merged_samples,
            vae=vae,
            out_path=out_path,
            fps=fps,
            audio=audio,
            audio_vae=audio_vae,
            codec=codec,
            quality_crf=quality_crf,
            metadata=metadata,
            debug_log=debug_log,
        )
        dec_s = time.perf_counter() - t_dec
        total_s = time.perf_counter() - t0_all
        report = (
            f"Fast Latent Burst De-Rope [{t0}:{t1}]/{T_full} ({T_win}->{T_dil} tok, {plan['dilation_ratio']:.2f}x) | "
            f"p2_burst({eff_steps}st {pass2_solver})={p2_s:.1f}s | sol_vae+{dec_info['codec']}={dec_s:.1f}s | total={total_s:.1f}s"
        )
        if debug_log:
            print(f"[C2S De-Rope] {report}", flush=True)
        dec_info["derope_mode"] = "fast_latent_burst"
        dec_info["burst_tokens"] = (t0, t1, T_dil)
        dec_info["dilated_tokens"] = T_dil
        dec_info["total_s"] = total_s
        return dec_info, report

    # =========================================================================
    # LEGACY FULL-CLIP PIXEL V2V MODE (matlowai full-clip algorithm)
    # =========================================================================
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is not None and (not hasattr(fsm, "encoder") and (not hasattr(vae, "encode") or getattr(fsm, "noncausal", False))):
        if debug_log:
            print("[C2S De-Rope] WARNING: Selected VAE is decoder-only (missing encoder) — use 'fast_latent_burst' mode or 'minimax_h3_sol_vae_int8_convrot.safetensors'. Saving pass 1.", flush=True)
        info = fast_decode_and_stream_save(
            samples=samples, vae=vae, out_path=out_path, fps=fps,
            audio=audio, audio_vae=audio_vae, codec=codec,
            quality_crf=quality_crf, metadata=metadata, debug_log=debug_log,
        )
        return info, "De-Rope skipped (decoder-only VAE has no encoder); pass-1 saved."

    # Decode pass-1 audio in real time ONCE (preserved untouched for final MP4 muxing!)
    if audio is None and audio_vae is not None and aud_z is not None:
        audio_wf = audio_vae.decode(aud_z).movedim(-1, 1)
        std = torch.std(audio_wf, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        audio_wf = audio_wf / std
        sr = int(
            samples.get(
                "sample_rate",
                getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100)),
            )
        )
        audio = {"waveform": audio_wf, "sample_rate": sr}

    # Estimate exact pixel frame count from VAE decoder geometry
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is not None and hasattr(fsm, "decode_output_shape"):
        n_frames = int(fsm.decode_output_shape(vid_z.shape)[2])
    else:
        n_frames = max(5, (int(vid_z.shape[2]) - 2) // 5 * 17 + 5)

    holds, keep_indices, jinfo = compute_latent_jerk_hold_map(
        vid_z=vid_z,
        n_frames=n_frames,
        q=q,
        d_max=d_max,
        bridge=bridge,
        max_dilation=max_dilation,
    )

    if jinfo.get("skipped", False):
        reason = jinfo.get("reason", "skipped")
        if debug_log:
            print(f"[C2S De-Rope] Auto-skipped pass 2 ({reason}) — saving pass 1 directly.", flush=True)
        info = fast_decode_and_stream_save(
            samples=samples, vae=vae, out_path=out_path, fps=fps,
            audio=audio, audio_vae=None, codec=codec,
            quality_crf=quality_crf, metadata=metadata, debug_log=debug_log,
        )
        return info, f"De-Rope auto-skipped ({reason}); pass-1 saved."

    dilated_len = int(jinfo["dilated_frames"])
    if debug_log:
        print(
            f"[C2S De-Rope] Fast burst detected (peak/med={jinfo['peak_ratio']:.2f}): "
            f"{n_frames}f -> {dilated_len}f ({jinfo['dilation_ratio']:.2f}x, {jinfo['held_frames']} held frames, max_hold={jinfo['max_hold']})",
            flush=True,
        )

    # Stage 2: Pass-1 decode to compact uint8 -> adaptive time smear -> re-encode
    t_p1 = time.perf_counter()
    frames_u8 = _decode_video_to_uint8_cpu(vid_z, vae)
    actual_n = int(frames_u8.shape[0])
    if actual_n != n_frames:
        holds, keep_indices, jinfo = compute_latent_jerk_hold_map(
            vid_z=vid_z, n_frames=actual_n, q=q, d_max=d_max, bridge=bridge, max_dilation=max_dilation
        )
        dilated_len = int(holds.sum())
    smeared_u8 = np.repeat(frames_u8, holds, axis=0)
    del frames_u8
    gc.collect()

    # Encode smeared frames in [0, 1] float32 (MiniMaxH3VideoVAE.encode_temporal chunks 17f clips to GPU)
    smeared_f = torch.from_numpy(smeared_u8).float().div_(255.0)
    del smeared_u8
    vid_z_dil = vae.encode(smeared_f)
    del smeared_f
    gc.collect()
    t_enc_s = time.perf_counter() - t_p1

    # Build MiniMax H3 AV NestedTensor for pass 2 (stretch audio latent onto held clock if present)
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.sample
    import comfy.samplers

    if aud_z is not None:
        aud_z_dil = _stretch_audio_latent_to_holds(aud_z, holds, dilated_len, fps)
        latent_init = comfy.nested_tensor.NestedTensor([vid_z_dil, aud_z_dil])
    else:
        latent_init = vid_z_dil

    # Stage 3: Partial-denoise V2V pass 2 on exact PDD-32 tail knots
    t_p2 = time.perf_counter()
    shift, pdd_steps = _resolve_shift_and_pdd(model)
    eff_steps = max(2, int(round(int(steps) * float(inject))))
    sigmas, _ = build_pdd32_sigmas(
        steps=eff_steps,
        shift=shift,
        mode=schedule_mode,
        pdd_steps=pdd_steps,
        denoise=float(inject),
    )

    # Use C2S sampler in full-res mode for pass 2 (guaranteed C2SModelPatcher + tapered er_sde compatibility)
    p2_cfg = C2SConfig(
        enable_coarse=False,
        enable_sparse=False,
        is_minimax_h3=True,
        vsa_mode="auto_defer",
        debug_log=debug_log,
    )
    p2_fn = partial(
        sample_c2s,
        c2s_config=p2_cfg,
        ode_solver=pass2_solver,
        er_sde_noise=0.65,
        er_sde_noise_end=0.0,
        er_sde_max_stage=2,
    )
    p2_sampler = comfy.samplers.KSAMPLER(p2_fn)

    latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent_init)
    noise = comfy.sample.prepare_noise(latent_image, int(seed), None)
    out_p2 = guider.sample(
        noise,
        latent_image,
        p2_sampler,
        sigmas,
        denoise_mask=None,
        callback=None,
        disable_pbar=False,
        seed=int(seed),
    )
    out_p2 = out_p2.to(comfy.model_management.intermediate_device())
    del latent_init, latent_image, noise, vid_z_dil
    gc.collect()
    p2_sample_s = time.perf_counter() - t_p2

    # Stage 4: Stream pass-2 decode, drop held frames ON GPU per block, pipe directly to BT.709 NVENC!
    t_dec2 = time.perf_counter()
    vid_z_p2 = out_p2.unbind()[0] if is_nested_latent(out_p2) else out_p2
    eff_codec = _pick_ffmpeg_codec(codec)
    tmp_dir = tempfile.mkdtemp(prefix="c2s_derope_")
    wav_path = None
    meta_path = None
    try:
        if audio is not None:
            cand_wav = os.path.join(tmp_dir, "audio.wav")
            if _write_audio_wav(audio, cand_wav):
                wav_path = cand_wav
        if metadata:
            meta_path = os.path.join(tmp_dir, "ffmeta.txt")
            _write_ffmetadata_file(meta_path, metadata)

        is_sol = bool(
            fsm is not None
            and getattr(fsm, "noncausal", False)
            and hasattr(fsm, "decoder")
            and hasattr(fsm.decoder, "_build_geometry")
        )
        written_frames = 0
        width = 0
        height = 0
        writer: Optional[_StreamingMP4Writer] = None

        if is_sol:
            vae.prepare_decode(vid_z_p2.shape)
            z_dev = vid_z_p2[:1].to(device=vae.device, dtype=vae.vae_dtype)
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z_dev)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z_dev)
            z_post = fsm.post_quant_conv(z_dev * latents_std + latents_mean)
            del z_dev
            p_std = fsm.pixel_std.to(device=vae.device, dtype=torch.float32)
            p_mean = fsm.pixel_mean.to(device=vae.device, dtype=torch.float32)
            try:
                for f0, part in fast_noncausal_iter_decode(fsm.decoder, z_post):
                    F_blk = int(part.shape[2])
                    # Select ONLY the exact recovered real-time frames inside [f0, f0 + F_blk)
                    mask = (keep_indices >= f0) & (keep_indices < f0 + F_blk)
                    if not np.any(mask):
                        continue
                    local_idx = torch.from_numpy((keep_indices[mask] - f0).astype(np.int64)).to(part.device)
                    kept = part.index_select(2, local_idx)
                    rgb_f = kept.float().mul_(p_std).add_(p_mean).clamp_(0.0, 1.0)
                    rgb_u8 = rgb_f.mul_(255.0).round_().to(torch.uint8)[0].permute(1, 2, 3, 0).contiguous()
                    del kept, rgb_f
                    n_k, H_px, W_px, _ = rgb_u8.shape
                    if writer is None:
                        width, height = int(W_px), int(H_px)
                        cmd = _build_ffmpeg_cmd(out_path, width, height, fps, eff_codec, quality_crf, wav_path, meta_path)
                        writer = _StreamingMP4Writer(cmd)
                    writer.write_bytes(rgb_u8.cpu().numpy().tobytes())
                    written_frames += int(n_k)
                    del rgb_u8
            finally:
                del z_post
                if writer is not None:
                    writer.close()
        else:
            frames_p2 = _decode_video_to_uint8_cpu(vid_z_p2, vae)
            valid_idx = np.clip(keep_indices, 0, len(frames_p2) - 1)
            rec = frames_p2[valid_idx]
            del frames_p2
            written_frames, height, width = int(rec.shape[0]), int(rec.shape[1]), int(rec.shape[2])
            cmd = _build_ffmpeg_cmd(out_path, width, height, fps, eff_codec, quality_crf, wav_path, meta_path)
            writer = _StreamingMP4Writer(cmd)
            try:
                for start in range(0, written_frames, 16):
                    writer.write_bytes(rec[start:start + 16].tobytes())
            finally:
                writer.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del out_p2, vid_z_p2

    dec2_s = time.perf_counter() - t_dec2
    total_s = time.perf_counter() - t0_all
    report = (
        f"De-Rope {actual_n}f -> {dilated_len}f ({jinfo['dilation_ratio']:.2f}x) -> {written_frames}f | "
        f"p1_dec+enc={t_enc_s:.1f}s | p2_v2v({eff_steps}st {pass2_solver})={p2_sample_s:.1f}s | "
        f"p2_dec+{eff_codec}={dec2_s:.1f}s | total={total_s:.1f}s"
    )
    if debug_log:
        print(f"[C2S De-Rope] {report}", flush=True)
    return {
        "path": out_path,
        "frames": written_frames,
        "width": width,
        "height": height,
        "codec": eff_codec,
        "dilated_frames": dilated_len,
        "total_s": total_s,
    }, report
