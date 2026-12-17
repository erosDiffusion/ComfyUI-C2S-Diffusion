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


def detect_pixel_shot_cuts(frames_u8: np.ndarray) -> List[int]:
    """
    Fast shot-cut detector on uint8 frames [N, H, W, 3] (~5ms for 243x1088x1920).
    Combines spatially-strided pixel L1 jump + 16-bin RGB histogram distance so hard
    camera cuts are separated cleanly from genuine fast intra-shot motion.
    Returns sorted frame indices where a new shot starts.
    """
    n = int(frames_u8.shape[0])
    if n < 6:
        return []
    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    sy = max(1, h // 36)
    sx = max(1, w // 64)
    small = frames_u8[:, ::sy, ::sx, :].astype(np.float32) * (1.0 / 255.0)

    diff = np.mean(np.abs(small[1:] - small[:-1]), axis=(1, 2, 3))
    med_d = float(np.median(diff))

    # 16-bin RGB histogram L1 distance (spikes on camera cuts, stays modest on fast pans/sprints)
    n_bins = 16
    hists = np.empty((n, n_bins * 3), dtype=np.float32)
    for fi in range(n):
        row = []
        for ch in range(3):
            row.append(np.histogram(small[fi, :, :, ch], bins=n_bins, range=(0.0, 1.0))[0])
        vec = np.concatenate(row).astype(np.float32)
        hists[fi] = vec / max(float(vec.sum()), 1.0)
    hdiff = np.sum(np.abs(hists[1:] - hists[:-1]), axis=1)
    med_h = float(np.median(hdiff))

    cuts: List[int] = []
    for i in range(len(diff)):
        lo = max(0, i - 3)
        hi = min(len(diff), i + 4)
        nbr = np.concatenate([diff[lo:i], diff[i + 1:hi]])
        nbr_med = float(np.median(nbr)) if len(nbr) else med_d
        is_cut = (
            (diff[i] > max(0.13, 2.5 * nbr_med, 2.0 * med_d) and hdiff[i] > max(0.11, 1.8 * med_h))
            or (diff[i] > max(0.25, 3.2 * nbr_med))
        )
        if is_cut:
            # Avoid double-flagging 1-frame dissolves
            if not cuts or (i + 1 - cuts[-1]) >= 4:
                cuts.append(i + 1)
    return cuts


def compute_pixel_burst_plan(
    frames_u8: np.ndarray,
    vid_z: torch.Tensor,
    q: float = 0.80,
    d_max: int = 3,
    bridge: int = 8,
    max_dilation: float = 1.8,
    max_burst_tokens: int = 17,
    min_jerk_ratio: float = 1.30,
) -> Dict[str, Any]:
    """
    Fast Block-Aligned Pixel Burst De-Rope planner:
    1. Detects hard camera cuts on pass-1 pixels so De-Rope NEVER dilates across a shot cut.
    2. Selects the highest-motion single-shot burst window [f0, f1) of length F_win = 17k + 5
       (default 56f ≈ 2.33s for max_burst_tokens=17), strictly inside one continuous shot.
    3. Keeps 5-frame calm collars (== 2 exact H3 latent tokens) on interior boundaries,
       dilates only the fast interior frames, and snaps F_dil cleanly onto 17k_dil + 5
       (so vae.encode produces 100% genuine, properly t%5-phased MiniMax H3 latent blocks!).
    """
    n_frames = int(frames_u8.shape[0])
    if n_frames < 22 or vid_z.ndim != 5 or vid_z.shape[2] < 5 or d_max <= 1 or max_dilation <= 1.01:
        return {"skipped": True, "reason": "clip_too_short_or_disabled"}

    cuts = detect_pixel_shot_cuts(frames_u8)
    shot_bounds = [0] + cuts + [n_frames]

    # Compute pixel motion magnitude (strided) + latent jerk, strictly zeroing out shot cuts!
    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    sy = max(1, h // 36)
    sx = max(1, w // 64)
    small = frames_u8[:, ::sy, ::sx, :].astype(np.float32) * (1.0 / 255.0)
    pix_vel = np.zeros(n_frames, dtype=np.float32)
    pix_vel[1:] = np.mean(np.abs(small[1:] - small[:-1]), axis=(1, 2, 3))
    pix_vel[0] = pix_vel[1]

    zf = vid_z[0].detach().float().cpu()
    T = int(zf.shape[1])
    v = zf[:, 1:] - zf[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    accel_mag = torch.sqrt(torch.mean(a * a, dim=(0, 2, 3)) + 1e-12)
    if T >= 4:
        j = a[:, 1:] - a[:, :-1]
        jerk_mag = torch.sqrt(torch.mean(j * j, dim=(0, 2, 3)) + 1e-12)
        tok_scores = torch.zeros(T, dtype=torch.float32)
        tok_scores[2:T - 1] = jerk_mag
        tok_scores[1] = accel_mag[0]
        tok_scores[0] = accel_mag[0] * 0.5
        tok_scores[-1] = accel_mag[-1] * 0.5
    else:
        tok_scores = torch.zeros(T, dtype=torch.float32)
        tok_scores[1:T - 1] = accel_mag

    lat_scores = torch.nn.functional.interpolate(
        tok_scores.view(1, 1, T), size=n_frames, mode="linear", align_corners=True
    ).view(-1).numpy()

    # Mask out ±6 frames around every detected shot cut so cuts NEVER trigger false dilation!
    cut_mask = np.ones(n_frames, dtype=np.float32)
    for c_idx in cuts:
        lo = max(0, c_idx - 6)
        hi = min(n_frames, c_idx + 6)
        cut_mask[lo:hi] = 0.0

    pv_masked = pix_vel * cut_mask
    ls_masked = lat_scores * cut_mask
    pv_norm = pv_masked / max(float(np.max(pv_masked)), 1e-8)
    ls_norm = ls_masked / max(float(np.max(ls_masked)), 1e-8)
    # Combined intra-shot motion + jerk oracle
    frame_scores = 0.55 * pv_norm + 0.45 * ls_norm

    valid_vals = frame_scores[cut_mask > 0.5]
    if len(valid_vals) < 10:
        return {"skipped": True, "reason": "no_valid_intragshot_frames", "cuts": cuts}

    med = float(np.median(valid_vals))
    s_max = float(np.max(valid_vals))
    ratio = s_max / max(med, 1e-8)
    max_intragshot_pix_vel = float(np.max(pv_masked)) if len(pv_masked) else 0.0
    if ratio < min_jerk_ratio and max_intragshot_pix_vel < 0.035:
        return {
            "skipped": True,
            "reason": f"calm_scene (peak/median={ratio:.2f} < {min_jerk_ratio:.2f}, max_vel={max_intragshot_pix_vel:.3f})",
            "peak_ratio": ratio,
            "cuts": cuts,
        }

    # Target burst window length F_win = 17 * k + 5 from max_burst_tokens (default 17 tok -> 56 frames ≈ 2.33s)
    k_target = max(1, (int(max_burst_tokens) - 2) // 5)
    f_win_target = 17 * k_target + 5
    collar_f = 5  # 5 frames == exact 2 H3 latent tokens at both start and end of 17k+5!

    # Find best single-shot window [f0, f1) strictly inside one continuous shot
    best_win = None
    best_energy = -1.0
    for s0, s1 in zip(shot_bounds[:-1], shot_bounds[1:]):
        shot_len = s1 - s0
        if shot_len < 22:
            continue
        k_use = min(k_target, (shot_len - 5) // 17)
        if k_use < 1:
            continue
        fw = 17 * k_use + 5
        for cand_f0 in range(s0, s1 - fw + 1):
            c_l = collar_f if cand_f0 > 0 else 0
            c_r = collar_f if (cand_f0 + fw) < n_frames else 0
            seg = frame_scores[cand_f0 + c_l:cand_f0 + fw - c_r]
            energy = float(np.mean(seg)) if len(seg) else 0.0
            if energy > best_energy:
                best_energy = energy
                best_win = (cand_f0, cand_f0 + fw, s0, s1)

    if best_win is None or best_energy <= 1e-6:
        return {"skipped": True, "reason": "no_shot_long_enough_for_burst", "cuts": cuts}

    f0, f1, shot_s0, shot_s1 = best_win
    f_win = f1 - f0
    c_left_f = collar_f if f0 > 0 else 0
    c_right_f = collar_f if f1 < n_frames else 0
    c_left_tok = 2 if c_left_f > 0 else 0
    c_right_tok = 2 if c_right_f > 0 else 0

    win_scores = frame_scores[f0:f1]
    int_start = c_left_f
    int_end = max(int_start + 1, f_win - c_right_f)
    int_scores = win_scores[int_start:int_end]

    thr = float(np.quantile(valid_vals, min(max(q, 0.5), 0.95)))
    if not np.any(int_scores > thr):
        thr = float(np.median(int_scores))
    denom = max(float(np.max(int_scores)) - thr, 1e-8)

    holds = np.ones(f_win, dtype=np.int64)
    for idx in range(int_start, int_end):
        if win_scores[idx] > thr:
            norm = min(max((win_scores[idx] - thr) / denom, 0.0), 1.0)
            holds[idx] = int(np.clip(round(1.0 + (d_max - 1) * norm), 2, d_max))

    # Bridge valleys strictly inside the interior
    if bridge > 0 and (int_end - int_start) >= 3:
        holds[int_start:int_end] = _bridge_holds(holds[int_start:int_end], int(bridge))
    holds[:c_left_f] = 1
    if c_right_f > 0:
        holds[-c_right_f:] = 1

    # Cap & snap F_dil cleanly onto MiniMax H3's exact 17k + 5 frame grid (hard cap 124f == 37 tok)
    raw_cap = min(124, max(f_win + 17, int(round(f_win * float(max_dilation)))))
    cap_frames = _snap_to_h3_grid_floor(raw_cap, f_win)
    cur_total = int(holds.sum())

    if cur_total > cap_frames:
        excess = holds - 1
        extra_budget = max(0, cap_frames - f_win)
        scale = extra_budget / max(1, int(excess.sum()))
        holds = 1 + np.floor(excess * scale).astype(np.int64)
        holds[:c_left_f] = 1
        if c_right_f > 0:
            holds[-c_right_f:] = 1
        cur_total = int(holds.sum())

    target_total = _snap_to_h3_grid_floor(cur_total, f_win)
    if cur_total > f_win and target_total <= f_win and f_win + 17 <= cap_frames:
        target_total = f_win + 17
    elif target_total < cur_total and target_total + 17 <= cap_frames:
        if (target_total + 17 - cur_total) <= (cur_total - target_total):
            target_total += 17
    if target_total <= f_win and f_win + 17 <= cap_frames:
        target_total = f_win + 17

    diff_f = target_total - cur_total
    int_indices = np.arange(int_start, int_end)
    if diff_f > 0:
        order = int_indices[np.argsort(-win_scores[int_indices])]
        for idx in order:
            if diff_f <= 0:
                break
            if holds[idx] < d_max:
                holds[idx] += 1
                diff_f -= 1
        for idx in order:
            if diff_f <= 0:
                break
            holds[idx] += 1
            diff_f -= 1
    elif diff_f < 0:
        order = int_indices[np.argsort(win_scores[int_indices])]
        need = -diff_f
        for idx in order:
            if need <= 0:
                break
            while holds[idx] > 1 and need > 0:
                holds[idx] -= 1
                need -= 1

    f_dil = int(holds.sum())
    if f_dil <= f_win or (f_dil - 5) % 17 != 0:
        return {"skipped": True, "reason": "no_burst_dilation_needed", "cuts": cuts}

    offsets = np.cumsum(holds) - holds
    keep_indices = offsets + (holds - 1) // 2

    return {
        "skipped": False,
        "f0": int(f0),
        "f1": int(f1),
        "n_frames": int(n_frames),
        "f_win": int(f_win),
        "f_dil": int(f_dil),
        "c_left_f": int(c_left_f),
        "c_right_f": int(c_right_f),
        "c_left_tok": int(c_left_tok),
        "c_right_tok": int(c_right_tok),
        "holds": holds,
        "keep_indices": keep_indices,
        "dilation_ratio": f_dil / max(1, f_win),
        "held_frames": int(np.sum(holds > 1)),
        "max_hold": int(holds.max()),
        "peak_ratio": ratio,
        "cuts": cuts,
        "shot": (int(shot_s0), int(shot_s1)),
    }


def _stream_u8_frames_to_mp4(
    frames_u8: np.ndarray,
    out_path: str,
    fps: float,
    codec: str,
    quality_crf: int,
    audio: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
) -> Tuple[str, int, int, int]:
    """Stream compact CPU uint8 frames [F, H, W, 3] directly into BT.709 High-profile NVENC MP4."""
    eff_codec = _pick_ffmpeg_codec(codec)
    n_f, height, width = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])
    tmp_dir = tempfile.mkdtemp(prefix="c2s_derope_enc_")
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
        cmd = _build_ffmpeg_cmd(out_path, width, height, fps, eff_codec, quality_crf, wav_path, meta_path)
        writer = _StreamingMP4Writer(cmd)
        try:
            for start in range(0, n_f, 16):
                writer.write_bytes(frames_u8[start:start + 16].tobytes())
        finally:
            writer.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return eff_codec, n_f, width, height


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
    derope_mode: str = "fast_pixel_burst",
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
    - `enable_derope=False`: immediate zero-overhead pass-through to `fast_decode_and_stream_save`
      (guaranteed identical quality & speed to non-De-Rope runs!).
    - `derope_mode="fast_pixel_burst"` (default, ~4.5-5x faster than full-clip, zero phase artifacts):
      1) Decodes pass 1 ONCE to compact CPU uint8 via Sol-VAE (~5.5s).
      2) Detects & masks hard camera cuts so De-Rope NEVER dilates across a shot cut.
      3) Encodes ONLY the single-shot ~2.3s fast-motion burst (17k+5 frames -> genuine properly
         t%5-phased H3 latent blocks, ~14s encode instead of 60.5s).
      4) Runs collar-anchored `denoise_mask` 3-step PDD-32 pass-2 V2V ONLY on that burst (~22s).
      5) Decodes ONLY the burst (~1.8s), splices exact recovered frames with a 5-frame cosine
         crossfade into pass-1 pixels, and pipes straight to BT.709 NVENC MP4 with untouched audio.
    - `derope_mode="full_pixel_v2v"`: legacy full-clip pixel V2V pass.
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

    # Guard against decoder-only VAEs (e.g. fast_h3_vae_noncausal_24l.safetensors has no encoder)
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is not None and (not hasattr(fsm, "encoder") and (not hasattr(vae, "encode") or getattr(fsm, "noncausal", False))):
        if debug_log:
            print("[C2S De-Rope] WARNING: Selected VAE is decoder-only (missing encoder) — use 'minimax_h3_sol_vae_int8_convrot.safetensors'. Saving pass 1.", flush=True)
        info = fast_decode_and_stream_save(
            samples=samples, vae=vae, out_path=out_path, fps=fps,
            audio=audio, audio_vae=audio_vae, codec=codec,
            quality_crf=quality_crf, metadata=metadata, debug_log=debug_log,
        )
        return info, "De-Rope skipped (decoder-only VAE has no encoder); pass-1 saved."

    vid_z, aud_z = _extract_video_and_audio_latents(samples)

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

    # =========================================================================
    # FAST BLOCK-ALIGNED PIXEL BURST MODE (default): 0 phase artifacts, shot-cut safe, ~4.5x faster
    # =========================================================================
    if derope_mode in ("fast_pixel_burst", "fast_latent_burst"):
        t_p1 = time.perf_counter()
        frames_p1 = _decode_video_to_uint8_cpu(vid_z, vae)
        p1_dec_s = time.perf_counter() - t_p1

        plan = compute_pixel_burst_plan(
            frames_u8=frames_p1,
            vid_z=vid_z,
            q=q,
            d_max=d_max,
            bridge=bridge,
            max_dilation=max_dilation,
            max_burst_tokens=max_burst_tokens,
        )
        if plan.get("skipped", False):
            reason = plan.get("reason", "skipped")
            if debug_log:
                print(f"[C2S De-Rope] Auto-skipped burst ({reason}) — streaming pass-1 directly.", flush=True)
            eff_codec, n_f, width, height = _stream_u8_frames_to_mp4(
                frames_p1, out_path, fps, codec, quality_crf, audio, metadata
            )
            del frames_p1
            total_s = time.perf_counter() - t0_all
            return {
                "path": out_path, "frames": n_f, "width": width, "height": height,
                "codec": eff_codec, "derope_mode": "fast_pixel_burst", "skipped": True, "total_s": total_s,
            }, f"De-Rope auto-skipped ({reason}); pass-1 saved in {total_s:.1f}s."

        f0 = plan["f0"]
        f1 = plan["f1"]
        n_frames = plan["n_frames"]
        f_win = plan["f_win"]
        f_dil = plan["f_dil"]
        c_left_f = plan["c_left_f"]
        c_right_f = plan["c_right_f"]
        c_left_tok = plan["c_left_tok"]
        c_right_tok = plan["c_right_tok"]
        holds = plan["holds"]
        keep_indices = plan["keep_indices"]

        if debug_log:
            print(
                f"[C2S De-Rope] Fast Pixel Burst (cuts={plan['cuts']}, shot={plan['shot']}, peak/med={plan['peak_ratio']:.2f}): "
                f"frames [{f0}:{f1}]/{n_frames} ({f_win}f -> {f_dil}f, {plan['dilation_ratio']:.2f}x, "
                f"collar={c_left_f}f/{c_right_f}f)",
                flush=True,
            )

        # Encode ONLY the dilated single-shot burst -> 100% genuine t%5-phased H3 blocks!
        t_enc = time.perf_counter()
        smeared_u8 = np.repeat(frames_p1[f0:f1], holds, axis=0)
        smeared_f = torch.from_numpy(smeared_u8).float().div_(255.0)
        del smeared_u8
        vid_z_burst_dil = vae.encode(smeared_f)
        del smeared_f
        gc.collect()
        enc_s = time.perf_counter() - t_enc

        import comfy.model_management
        import comfy.nested_tensor
        import comfy.sample
        import comfy.samplers

        # Lock exact 2-token (5-frame) collars on both ends of the burst to pass 1
        vmask = torch.ones_like(vid_z_burst_dil)
        t_dil_tok = int(vid_z_burst_dil.shape[2])
        if c_left_tok > 0 and c_left_tok < t_dil_tok:
            vmask[:, :, :c_left_tok] = 0.0
        if c_right_tok > 0 and c_right_tok < t_dil_tok:
            vmask[:, :, -c_right_tok:] = 0.0

        if aud_z is not None:
            ta_full = int(aud_z.shape[-1])
            a0 = max(0, int(round(f0 / max(1, n_frames) * ta_full)))
            a1 = min(ta_full, max(a0 + 2, int(round(f1 / max(1, n_frames) * ta_full))))
            aud_burst = aud_z[:, :, :, a0:a1].contiguous()
            aud_burst_dil = _stretch_audio_latent_to_holds(aud_burst, holds, f_dil, fps)
            amask = torch.zeros_like(aud_burst_dil)
            latent_init = comfy.nested_tensor.NestedTensor([vid_z_burst_dil, aud_burst_dil])
            denoise_mask = comfy.nested_tensor.NestedTensor([vmask, amask])
        else:
            latent_init = vid_z_burst_dil
            denoise_mask = vmask if (c_left_tok > 0 or c_right_tok > 0) else None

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
        del latent_init, latent_image, noise, denoise_mask, vid_z_burst_dil
        gc.collect()
        p2_s = time.perf_counter() - t_p2

        # Decode ONLY the small burst via Sol-VAE, recover exact F_win frames, cosine-crossfade into pass 1!
        t_splice = time.perf_counter()
        burst_p2_u8 = _decode_video_to_uint8_cpu(vid_burst_p2, vae)
        del out_p2, vid_burst_p2
        valid_idx = np.clip(keep_indices, 0, len(burst_p2_u8) - 1)
        rec_u8 = burst_p2_u8[valid_idx]
        del burst_p2_u8

        # Smooth cosine feather across the 5-frame locked collars so boundaries are 100% invisible
        alpha = np.ones(f_win, dtype=np.float32)
        if c_left_f > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, c_left_f + 2, dtype=np.float32)))[1:-1]
            alpha[:c_left_f] = ramp
        if c_right_f > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, c_right_f + 2, dtype=np.float32)))[1:-1]
            alpha[-c_right_f:] = ramp[::-1]

        for bi in range(f_win):
            a_w = float(alpha[bi])
            if a_w >= 0.999:
                frames_p1[f0 + bi] = rec_u8[bi]
            elif a_w > 0.001:
                blended = frames_p1[f0 + bi].astype(np.float32) * (1.0 - a_w) + rec_u8[bi].astype(np.float32) * a_w
                frames_p1[f0 + bi] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        del rec_u8

        eff_codec, n_f, width, height = _stream_u8_frames_to_mp4(
            frames_p1, out_path, fps, codec, quality_crf, audio, metadata
        )
        del frames_p1
        gc.collect()
        splice_s = time.perf_counter() - t_splice
        total_s = time.perf_counter() - t0_all
        report = (
            f"Fast Pixel Burst De-Rope [{f0}:{f1}]/{n_frames} ({f_win}f->{f_dil}f, {plan['dilation_ratio']:.2f}x, cuts={plan['cuts']}) | "
            f"p1_dec={p1_dec_s:.1f}s | burst_enc={enc_s:.1f}s | p2_burst({eff_steps}st {pass2_solver})={p2_s:.1f}s | "
            f"dec+{eff_codec}={splice_s:.1f}s | total={total_s:.1f}s"
        )
        if debug_log:
            print(f"[C2S De-Rope] {report}", flush=True)
        return {
            "path": out_path,
            "frames": n_f,
            "width": width,
            "height": height,
            "codec": eff_codec,
            "derope_mode": "fast_pixel_burst",
            "burst_frames": (f0, f1, f_dil),
            "dilated_frames": f_dil,
            "cuts": plan["cuts"],
            "total_s": total_s,
        }, report

    # =========================================================================
    # LEGACY FULL-CLIP PIXEL V2V MODE (matlowai full-clip algorithm)
    # =========================================================================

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
