"""
Coarse-to-Sparse (C2S) Diffusion — Spatiotemporal Coarse & Sparse Schedules.

Implements the mathematical formulation from:
  "Coarse-to-Sparse Diffusion for Efficient Image and Video Generation"
  Howard Xiao, Weiwei Wu, Gordon Wetzstein (Stanford University, arXiv:2612.10446)

Includes full support and presets for:
  - Image DiTs (FLUX 3, FLUX.2 Klein, Ideogram 4)
  - Video DiTs (WAN 2.2 A14B)
  - Audio-Video DiTs (MiniMax H3 / FastVideo FastH3 8-Step V2 & OmniRef)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch


# ---------------------------------------------------------------------------
# Official Presets (Table S1 & Table S2 of arXiv:2612.10446 + FastH3/H3)
# ---------------------------------------------------------------------------

SPECTRUM_PRESETS: Dict[str, Dict[str, float]] = {
    "Image (FLUX / Ideogram)": {
        "A_sp": 698.33,
        "beta_sp": 1.48,
        "A_tm": 0.0,
        "beta_tm": 0.0,
    },
    "Video (WAN 2.2)": {
        "A_sp": 1392.95,
        "beta_sp": 2.50,
        "A_tm": 9.96,
        "beta_tm": 1.13,
    },
    "Video (MiniMax H3 / FastH3)": {
        # Measured on FastH3 OmniRef production latents (patch-token domain fit,
        # 2026-12-16): spatial follows the paper's power law; temporal spectrum is
        # near-WHITE (beta_tm~0.06) -> temporal coarse stays off by construction.
        "A_sp": 48.016,
        "beta_sp": 2.421,
        "A_tm": 1.111,
        "beta_tm": 0.059,
    },
    "World-Action (LingBot-VA)": {
        "A_sp": 11.01,
        "beta_sp": 1.89,
        "A_tm": 12.45,
        "beta_tm": 0.88,
    },
}

MODEL_PRESETS: Dict[str, Dict[str, object]] = {
    "FastH3 8-Step V2 (768p / 1MP)": {
        "spectrum": "Video (MiniMax H3 / FastH3)",
        "delta": 0.02,
        "eta": 0.15,
        "min_spatial_scale": 0.5,
        "min_temporal_scale": 1.0,   # Keep T locked for 17k+5 grid, audio sync, and I2V keyframes
        "spatial_align": 2,          # 16x VAE * 2x2 patch = 32px pixel multiple
        "cond_token_position": "prefix",
        "is_minimax_h3": True,
    },
    "FastH3 OmniRef 8-Step": {
        "spectrum": "Video (MiniMax H3 / FastH3)",
        "delta": 0.02,
        "eta": 0.15,
        "min_spatial_scale": 0.5,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": True,
    },
    "MiniMax H3 Base (768p / 1MP)": {
        "spectrum": "Video (MiniMax H3 / FastH3)",
        "delta": 0.005,
        "eta": 0.10,
        "min_spatial_scale": 0.5,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": True,
    },
    "FLUX 3 / FLUX Base (4K)": {
        "spectrum": "Image (FLUX / Ideogram)",
        "delta": 0.01,
        "eta": 0.3,
        "min_spatial_scale": 0.25,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "FLUX 3 Distilled (4K)": {
        "spectrum": "Image (FLUX / Ideogram)",
        "delta": 0.05,
        "eta": 0.3,
        "min_spatial_scale": 0.25,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "FLUX.2 Klein Distilled (2K)": {
        "spectrum": "Image (FLUX / Ideogram)",
        "delta": 0.01,
        "eta": 0.7,
        "min_spatial_scale": 0.25,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "Ideogram 4 (4K / 2K)": {
        "spectrum": "Image (FLUX / Ideogram)",
        "delta": 0.1,
        "eta": 0.1,
        "min_spatial_scale": 0.25,
        "min_temporal_scale": 1.0,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "WAN 2.2 A14B (720p)": {
        "spectrum": "Video (WAN 2.2)",
        "delta": 0.005,
        "eta": 0.1,
        "min_spatial_scale": 2.0 / 3.0,
        "min_temporal_scale": 0.5,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "WAN 2.2 A14B (960p)": {
        "spectrum": "Video (WAN 2.2)",
        "delta": 0.005,
        "eta": 0.1,
        "min_spatial_scale": 0.5,
        "min_temporal_scale": 0.5,
        "spatial_align": 2,
        "cond_token_position": "prefix",
        "is_minimax_h3": False,
    },
    "Custom": {
        "spectrum": "Image (FLUX / Ideogram)",
        "delta": 0.05,
        "eta": 0.2,
        "min_spatial_scale": 0.25,
        "min_temporal_scale": 0.5,
        "spatial_align": 2,
        "cond_token_position": "auto",
        "is_minimax_h3": False,
    },
}


@dataclass
class C2SConfig:
    """Configuration for Coarse-to-Sparse (C2S) Diffusion inference."""

    # Power-law spectrum parameters: P_omega = A * |omega|^(-beta)
    A_sp: float = 698.33
    beta_sp: float = 1.48
    A_tm: float = 9.96
    beta_tm: float = 1.13

    # Core C2S hyperparameters (Sec. 4.1 & 4.2)
    delta: float = 0.01  # Error tolerance for coarse resolution schedule (0, 1)
    eta: float = 0.3     # Uncertainty threshold for sparse attention schedule (0, 1)

    # Supported scale bounds (Sec. B.2)
    min_spatial_scale: float = 0.25
    min_temporal_scale: float = 0.5

    # Stage mode: "continuous" (default C2S) or "discrete" (for feature caching Sec. C.6)
    stage_mode: str = "continuous"
    discrete_spatial_scales: Tuple[float, ...] = (0.25, 0.5, 1.0)
    discrete_temporal_scales: Tuple[float, ...] = (0.5, 1.0)

    # Ablation / feature toggles
    enable_coarse: bool = True
    enable_sparse: bool = True

    # Latent alignment (e.g., 2 for 2x2 patchified DiTs like FLUX / WAN / MiniMax H3)
    spatial_align: int = 2
    temporal_align: int = 1

    # Attention backend preference: "auto", "flash_attn", "natten", "sdpa"
    attention_backend: str = "auto"

    # Timestep alignment during spectral resolution transitions (Sec. 4.1)
    use_timestep_alignment: bool = True

    # Optional explicit patch sizes (0 = auto-infer from token count)
    patch_size_sp: int = 0
    patch_size_tm: int = 0

    # Conditioning token position in packed joint self-attention:
    #   "prefix" -> [text/ref/keyframe/audio cond tokens..., video tokens] — this is
    #              the MiniMax H3 / FastH3 PackedLayout ("target video, always last",
    #              comfy/ldm/minimax/model.py) and also FLUX / SD3.
    #   "suffix" -> [vis_tokens, cond_tokens...] (unusual layouts)
    #   "auto"   -> "prefix"
    cond_token_position: str = "auto"

    # MiniMax H3 / FastH3 specific handling
    is_minimax_h3: bool = False
    # How to handle FastH3 VSA-trained checkpoints / existing attention overrides:
    #   "auto_defer"       -> Defer to FastH3's trained VSA if an override/VSA is active
    #   "force_c2s_sparse" -> Always apply C2S 3D sparse attention
    #   "coarse_only"      -> Never install attention override (100% compatible with VSA/Sage/Sol-Attn)
    vsa_mode: str = "auto_defer"


# ---------------------------------------------------------------------------
# Core Mathematical Functions
# ---------------------------------------------------------------------------

def power_spectrum(omega: float, A: float, beta: float) -> float:
    """Eq. (3): P_omega = A * |omega|^(-beta)."""
    if omega <= 0.0:
        return float("inf")
    return A * (abs(omega) ** (-beta))


def activation_time(omega: float, A: float, beta: float, delta: float) -> float:
    """
    Eq. (5): delta-optimal activation time of frequency omega.
        t_omega = (1 + sqrt(delta / (P_omega * (1 + P_omega - delta))))^(-1)
    """
    delta = min(max(delta, 1e-7), 1.0 - 1e-7)
    p = power_spectrum(omega, A, beta)
    if not math.isfinite(p):
        return 1.0
    denom = p * (1.0 + p - delta)
    if denom <= 0.0:
        return 0.0
    return 1.0 / (1.0 + math.sqrt(delta / denom))


def frequency_cutoff(t: float, A: float, beta: float, delta: float) -> float:
    """Closed-form inversion of Eq. (5) & Eq. (6): omega_max(t)."""
    if A <= 0.0 or beta <= 0.0:
        return float("inf")
    if t >= 1.0 - 1e-6:
        return 0.0
    if t <= 1e-6:
        return float("inf")

    delta = min(max(delta, 1e-7), 1.0 - 1e-7)
    sigma_t = t / (1.0 - t)
    one_minus_d = 1.0 - delta
    p_crit = 0.5 * (-one_minus_d + math.sqrt(one_minus_d * one_minus_d + 4.0 * delta * sigma_t * sigma_t))
    if p_crit <= 0.0:
        return float("inf")
    return (A / p_crit) ** (1.0 / beta)


def _snap_dim(target_dim: int, scale: float, align: int, min_dim: int) -> int:
    """Snap scaled latent dimension up to a valid multiple of `align`, bounded by [min_dim, target_dim]."""
    raw = int(math.ceil(target_dim * scale))
    raw = max(raw, min_dim)
    if align > 1:
        raw = int(math.ceil(raw / align) * align)
    return min(raw, target_dim)


def compute_coarse_scales(
    t: float,
    target_h: int,
    target_w: int,
    target_t: int,
    config: C2SConfig,
) -> Tuple[float, float]:
    """Eq. (7): Timestep-dependent spatiotemporal coarse resolution scales s_sp*(t), s_tm*(t)."""
    if not config.enable_coarse:
        return 1.0, 1.0

    # Spatial scale
    omega_max = frequency_cutoff(t, config.A_sp, config.beta_sp, config.delta)
    nyq_sp_full = min(target_h, target_w) / 2.0

    if config.stage_mode == "discrete":
        candidates = sorted(s for s in config.discrete_spatial_scales if s >= config.min_spatial_scale - 1e-6)
        if not candidates or candidates[-1] < 1.0:
            candidates.append(1.0)
        s_sp = 1.0
        for s in candidates:
            if omega_max < s * nyq_sp_full:
                s_sp = s
                break
    else:
        if not math.isfinite(omega_max) or nyq_sp_full <= 0.0:
            s_sp = 1.0
        else:
            req_scale = omega_max / nyq_sp_full
            s_sp = min(max(req_scale, config.min_spatial_scale), 1.0)

    # Temporal scale (locked to 1.0 for images and MiniMax H3 AV-synced models)
    if (
        target_t <= 1
        or config.is_minimax_h3
        or config.A_tm <= 0.0
        or config.beta_tm <= 0.0
        or config.min_temporal_scale >= 1.0
    ):
        s_tm = 1.0
    else:
        nu_max = frequency_cutoff(t, config.A_tm, config.beta_tm, config.delta)
        nyq_tm_full = target_t / 2.0
        if config.stage_mode == "discrete":
            candidates_t = sorted(s for s in config.discrete_temporal_scales if s >= config.min_temporal_scale - 1e-6)
            if not candidates_t or candidates_t[-1] < 1.0:
                candidates_t.append(1.0)
            s_tm = 1.0
            for s in candidates_t:
                if nu_max < s * nyq_tm_full:
                    s_tm = s
                    break
        else:
            if not math.isfinite(nu_max) or nyq_tm_full <= 0.0:
                s_tm = 1.0
            else:
                req_t = nu_max / nyq_tm_full
                s_tm = min(max(req_t, config.min_temporal_scale), 1.0)

    return s_sp, s_tm


def build_resolution_schedule(
    sigmas: Sequence[float],
    target_h: int,
    target_w: int,
    target_t: int,
    config: C2SConfig,
) -> List[Tuple[int, int, int]]:
    """
    Build a monotonically non-decreasing list of latent shapes (T_i, H_i, W_i)
    for each denoising step i in `sigmas[:-1]`.
    """
    min_h = max(config.spatial_align, int(math.ceil(target_h * config.min_spatial_scale)))
    min_w = max(config.spatial_align, int(math.ceil(target_w * config.min_spatial_scale)))
    if target_t <= 1:
        min_t = 1
    elif config.is_minimax_h3 or config.min_temporal_scale >= 1.0:
        min_t = target_t
    else:
        min_t = max(config.temporal_align, int(math.ceil(target_t * config.min_temporal_scale)))

    schedule: List[Tuple[int, int, int]] = []
    prev_t, prev_h, prev_w = min_t, min_h, min_w

    for idx, sigma in enumerate(sigmas[:-1]):
        t = float(sigma)
        s_sp, s_tm = compute_coarse_scales(t, target_h, target_w, target_t, config)

        cur_h = _snap_dim(target_h, s_sp, config.spatial_align, min_h)
        cur_w = _snap_dim(target_w, s_sp, config.spatial_align, min_w)
        if target_t <= 1:
            cur_t = 1
        elif config.is_minimax_h3 or config.min_temporal_scale >= 1.0:
            cur_t = target_t
        else:
            cur_t = _snap_dim(target_t, s_tm, config.temporal_align, min_t)

        if idx > 0:
            cur_t = max(cur_t, prev_t)
            cur_h = max(cur_h, prev_h)
            cur_w = max(cur_w, prev_w)

        schedule.append((cur_t, cur_h, cur_w))
        prev_t, prev_h, prev_w = cur_t, cur_h, cur_w

    return schedule


def highest_resolved_frequency(t: float, A: float, beta: float, eta: float) -> float:
    """Eq. (10): omega_eta(t) = ((A * eta) / (sigma_t^2 * (1 - eta)))^(1 / beta)."""
    if A <= 0.0 or beta <= 0.0:
        return 0.0
    if t >= 1.0 - 1e-6:
        return 0.0
    if t <= 1e-6:
        return float("inf")

    eta = min(max(eta, 1e-6), 1.0 - 1e-6)
    sigma_t = t / (1.0 - t)
    val = (A * eta) / (sigma_t * sigma_t * (1.0 - eta))
    if val <= 0.0:
        return 0.0
    return val ** (1.0 / beta)


def compute_sparse_window(
    t: float,
    cur_t_tok: int,
    cur_h_tok: int,
    cur_w_tok: int,
    full_t_tok: int,
    full_h_tok: int,
    full_w_tok: int,
    config: C2SConfig,
) -> Tuple[int, int]:
    """
    Eq. (12) + Sec. B.2 lower-bound cap:
        a(t) = G(t) / omega_eta(t)
    Returns (win_tm, win_sp) in tokens at the current resolution.
    """
    if not config.enable_sparse:
        return cur_t_tok, max(cur_h_tok, cur_w_tok)

    g_sp = min(cur_h_tok, cur_w_tok)
    omega_eta_sp = highest_resolved_frequency(t, config.A_sp, config.beta_sp, config.eta)
    if omega_eta_sp <= 1e-6:
        win_sp = max(cur_h_tok, cur_w_tok)
    elif not math.isfinite(omega_eta_sp):
        win_sp = 1
    else:
        win_sp = int(math.ceil(g_sp / omega_eta_sp))

    if cur_t_tok <= 1 or config.A_tm <= 0.0 or config.beta_tm <= 0.0:
        win_tm = cur_t_tok
    else:
        omega_eta_tm = highest_resolved_frequency(t, config.A_tm, config.beta_tm, config.eta)
        if omega_eta_tm <= 1e-6:
            win_tm = cur_t_tok
        elif not math.isfinite(omega_eta_tm):
            win_tm = 1
        else:
            win_tm = int(math.ceil(cur_t_tok / omega_eta_tm))

    min_h_tok = max(1, int(math.ceil(full_h_tok * config.min_spatial_scale)))
    min_w_tok = max(1, int(math.ceil(full_w_tok * config.min_spatial_scale)))
    # Temporal window floor follows min_temporal_scale: with the H3 presets'
    # min_temporal_scale=1.0 (temporal grid locked for audio sync), temporal
    # attention stays fully dense; only allow smaller floors when temporal
    # coarse was explicitly enabled.
    floor_scale = config.min_temporal_scale if config.min_temporal_scale >= 1.0 else min(
        config.min_temporal_scale, 0.5 if config.is_minimax_h3 else 1.0
    )
    min_t_tok = 1 if full_t_tok <= 1 else max(1, int(math.ceil(full_t_tok * floor_scale)))

    if cur_t_tok <= 1:
        min_sp_for_1d = max(1, int(math.ceil((min_h_tok * min_w_tok) / max(1, g_sp))))
        win_sp = max(win_sp, min_sp_for_1d)
        win_sp = min(win_sp, max(cur_h_tok, cur_w_tok))
        win_tm = 1
    else:
        win_sp = max(win_sp, min(min_h_tok, min_w_tok))
        win_tm = max(win_tm, min_t_tok)
        win_sp = min(win_sp, max(cur_h_tok, cur_w_tok))
        win_tm = min(win_tm, cur_t_tok)

    return win_tm, win_sp


# ---------------------------------------------------------------------------
# Power Spectrum Measurement (Sec. B.1) — Supports NestedTensor (MiniMax H3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_power_spectrum_from_latents(
    latents: torch.Tensor,
) -> Tuple[float, float, float, float]:
    """
    Estimate (A_sp, beta_sp, A_tm, beta_tm) from clean VAE latents using
    orthonormal Fourier transforms and log-log least squares (Sec. B.1).

    Supports:
      - ComfyUI NestedTensor((video, audio)) -> automatically unwraps video tensor
      - 4D image latents [B, C, H, W] -> returns (A_sp, beta_sp, 0.0, 0.0)
      - 5D video latents [B, C, T, H, W] -> returns (A_sp, beta_sp, A_tm, beta_tm)
    """
    if getattr(latents, "is_nested", False) and hasattr(latents, "unbind"):
        latents = latents.unbind()[0]

    x = latents.detach().float()
    is_video = x.ndim == 5
    if not is_video and x.ndim != 4:
        raise ValueError(f"Expected 4D or 5D latents, got shape {tuple(x.shape)}")

    if is_video:
        x = x - x.mean(dim=(-3, -2, -1), keepdim=True)
        B, C, T, H, W = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    else:
        x = x - x.mean(dim=(-2, -1), keepdim=True)
        B, C, H, W = x.shape
        T = 1
        x_2d = x

    fft2 = torch.fft.fft2(x_2d, norm="ortho")
    power2 = (fft2.real ** 2 + fft2.imag ** 2).mean(dim=(0, 1))

    fy = torch.fft.fftfreq(H, d=1.0 / H, device=x.device)
    fx = torch.fft.fftfreq(W, d=1.0 / W, device=x.device)
    grid_y, grid_x = torch.meshgrid(fy, fx, indexing="ij")
    radial = torch.sqrt(grid_y ** 2 + grid_x ** 2)

    nyq_sp = min(H, W) // 2
    freqs_sp, pows_sp = [], []
    for r in range(1, max(2, nyq_sp + 1)):
        mask = (radial >= r - 0.5) & (radial < r + 0.5)
        if mask.any():
            val = power2[mask].mean().item()
            if val > 1e-12:
                freqs_sp.append(float(r))
                pows_sp.append(val)

    A_sp, beta_sp = _log_log_fit(freqs_sp, pows_sp)

    A_tm, beta_tm = 0.0, 0.0
    if is_video and T >= 4:
        fft1 = torch.fft.fft(x, dim=2, norm="ortho")
        power1 = (fft1.real ** 2 + fft1.imag ** 2).mean(dim=(0, 1, 3, 4))
        ft = torch.fft.fftfreq(T, d=1.0 / T, device=x.device).abs()
        nyq_tm = T // 2
        freqs_tm, pows_tm = [], []
        for f_idx in range(1, max(2, nyq_tm + 1)):
            mask = (ft >= f_idx - 0.5) & (ft < f_idx + 0.5)
            if mask.any():
                val = power1[mask].mean().item()
                if val > 1e-12:
                    freqs_tm.append(float(f_idx))
                    pows_tm.append(val)
        A_tm, beta_tm = _log_log_fit(freqs_tm, pows_tm)

    return A_sp, beta_sp, A_tm, beta_tm


def _log_log_fit(freqs: List[float], powers: List[float]) -> Tuple[float, float]:
    """Least-squares fit of log(P) = log(A) - beta * log(omega)."""
    if len(freqs) < 2:
        return 100.0, 1.5
    lx = torch.tensor([math.log(f) for f in freqs], dtype=torch.float64)
    ly = torch.tensor([math.log(p) for p in powers], dtype=torch.float64)
    lx_mean = lx.mean()
    ly_mean = ly.mean()
    denom = ((lx - lx_mean) ** 2).sum().item()
    if denom <= 1e-12:
        return float(math.exp(ly_mean.item())), 1.5
    slope = (((lx - lx_mean) * (ly - ly_mean)).sum().item()) / denom
    intercept = ly_mean.item() - slope * lx_mean.item()
    beta = max(0.1, -slope)
    A = max(1e-3, math.exp(intercept))
    return A, beta
