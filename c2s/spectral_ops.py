"""
Spectral operations for Coarse-to-Sparse (C2S) Diffusion resolution transitions.

Supports both standard 4D/5D PyTorch tensors AND ComfyUI NestedTensor((video, audio))
used by MiniMax H3 / FastH3 (applying spectral scaling strictly to the video branch
while keeping audio latents phase-locked and unmodified).
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import torch

try:
    from comfy.nested_tensor import NestedTensor as ComfyNestedTensor
except Exception:
    ComfyNestedTensor = None


def is_nested_latent(x: Any) -> bool:
    """Return True if `x` is a ComfyUI NestedTensor (e.g., MiniMax H3 AV latent)."""
    return bool(getattr(x, "is_nested", False) and hasattr(x, "unbind"))


def pack_nested_like(template: Any, tensors: List[torch.Tensor]) -> Any:
    """Re-pack unbound tensors into the same NestedTensor class as `template`."""
    if ComfyNestedTensor is not None and isinstance(template, ComfyNestedTensor):
        return ComfyNestedTensor(tensors)
    return type(template)(tensors)

def find_visual_part(x: Any) -> Tuple[int, torch.Tensor]:
    """
    Locate the visual (5D video or 4D image) tensor inside a NestedTensor or regular Tensor.
    Returns (index, tensor). If no 4D/5D tensor is found, returns (0, first_tensor).
    """
    if is_nested_latent(x):
        parts = x.unbind()
        for idx, t in enumerate(parts):
            if t.ndim == 5:
                return idx, t
        for idx, t in enumerate(parts):
            if t.ndim == 4:
                return idx, t
        return 0, parts[0]
    return 0, x



def _crop_fft_1d(spec: torch.Tensor, dim: int, target_size: int) -> torch.Tensor:
    cur_size = spec.shape[dim]
    if target_size == cur_size:
        return spec
    if target_size > cur_size:
        raise ValueError(f"target_size ({target_size}) must be <= cur_size ({cur_size})")

    pos_n = (target_size + 1) // 2
    neg_n = target_size - pos_n

    slices_pos = [slice(None)] * spec.ndim
    slices_pos[dim] = slice(0, pos_n)
    if neg_n == 0:
        return spec[tuple(slices_pos)]

    slices_neg = [slice(None)] * spec.ndim
    slices_neg[dim] = slice(cur_size - neg_n, cur_size)
    return torch.cat([spec[tuple(slices_pos)], spec[tuple(slices_neg)]], dim=dim)


def _pad_fft_1d(spec: torch.Tensor, dim: int, target_size: int) -> torch.Tensor:
    cur_size = spec.shape[dim]
    if target_size == cur_size:
        return spec
    if target_size < cur_size:
        raise ValueError(f"target_size ({target_size}) must be >= cur_size ({cur_size})")

    pos_n = (cur_size + 1) // 2
    neg_n = cur_size - pos_n
    pad_n = target_size - cur_size

    slices_pos = [slice(None)] * spec.ndim
    slices_pos[dim] = slice(0, pos_n)

    pad_shape = list(spec.shape)
    pad_shape[dim] = pad_n
    zeros = torch.zeros(pad_shape, dtype=spec.dtype, device=spec.device)

    if neg_n == 0:
        return torch.cat([spec[tuple(slices_pos)], zeros], dim=dim)

    slices_neg = [slice(None)] * spec.ndim
    slices_neg[dim] = slice(cur_size - neg_n, cur_size)
    return torch.cat([spec[tuple(slices_pos)], zeros, spec[tuple(slices_neg)]], dim=dim)


def _zero_low_freq_mask(
    full_shape: Tuple[int, ...],
    coarse_shape: Tuple[int, ...],
    dims: Tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    mask = torch.ones([full_shape[d] for d in dims], dtype=torch.bool, device=device)
    for axis_i, d in enumerate(dims):
        n_full = full_shape[d]
        n_coarse = coarse_shape[d]
        if n_coarse >= n_full:
            continue
        pos_n = (n_coarse + 1) // 2
        neg_n = n_coarse - pos_n
        idx = torch.zeros(n_full, dtype=torch.bool, device=device)
        idx[:pos_n] = True
        if neg_n > 0:
            idx[n_full - neg_n:] = True
        view_shape = [1] * len(dims)
        view_shape[axis_i] = n_full
        mask = mask & idx.view(view_shape)
    return mask


def spectral_downsample(
    x: Any,
    target_t: int,
    target_h: int,
    target_w: int,
) -> Any:
    """
    Orthonormal spectral downsampling of a 4D [B, C, H, W], 5D [B, C, T, H, W],
    or ComfyUI NestedTensor((video, audio)) latent.
    """
    if is_nested_latent(x):
        vis_idx, _ = find_visual_part(x)
        parts = list(x.unbind())
        parts[vis_idx] = spectral_downsample(parts[vis_idx], target_t, target_h, target_w)
        return pack_nested_like(x, parts)

    orig_dtype = x.dtype
    is_video = x.ndim == 5
    dims = (-3, -2, -1) if is_video else (-2, -1)
    targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    if all(x.shape[d] == t for d, t in zip(dims, targets)):
        return x

    spec = torch.fft.fftn(x.float(), dim=dims, norm="ortho")
    for d, t in zip(dims, targets):
        spec = _crop_fft_1d(spec, d, t)

    out = torch.fft.ifftn(spec, dim=dims, norm="ortho").real
    return out.to(orig_dtype)


def spectral_upsample_preview(
    x: Any,
    target_t: int,
    target_h: int,
    target_w: int,
) -> Any:
    """Amplitude-preserving Fourier upsampling for ComfyUI live previews and clean latents."""
    if is_nested_latent(x):
        vis_idx, _ = find_visual_part(x)
        parts = list(x.unbind())
        parts[vis_idx] = spectral_upsample_preview(parts[vis_idx], target_t, target_h, target_w)
        return pack_nested_like(x, parts)

    orig_dtype = x.dtype
    is_video = x.ndim == 5
    dims = (-3, -2, -1) if is_video else (-2, -1)
    targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    if all(x.shape[d] == t for d, t in zip(dims, targets)):
        return x

    n_old = math.prod(x.shape[d] for d in dims)
    n_new = math.prod(targets)
    scale = math.sqrt(n_new / max(1, n_old))

    spec = torch.fft.fftn(x.float(), dim=dims, norm="ortho")
    for d, t in zip(dims, targets):
        spec = _pad_fft_1d(spec, d, t)

    out = torch.fft.ifftn(spec, dim=dims, norm="ortho").real * scale
    return out.to(orig_dtype)


def spectral_noise_expansion(
    x_coarse: Any,
    target_t: int,
    target_h: int,
    target_w: int,
    t: float,
    use_timestep_alignment: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Any, float]:
    """
    Spectral noise expansion and timestep alignment (Sec. 4.1 / SPEED [97]).
    For MiniMax H3 NestedTensor((video, audio)), expands the video tensor while
    keeping audio latents completely untouched.
    """
    if is_nested_latent(x_coarse):
        vis_idx, _ = find_visual_part(x_coarse)
        parts = list(x_coarse.unbind())
        vid_exp, t_aligned = spectral_noise_expansion(
            parts[vis_idx],
            target_t=target_t,
            target_h=target_h,
            target_w=target_w,
            t=t,
            use_timestep_alignment=use_timestep_alignment,
            generator=generator,
        )
        parts[vis_idx] = vid_exp
        return pack_nested_like(x_coarse, parts), t_aligned

    orig_dtype = x_coarse.dtype
    is_video = x_coarse.ndim == 5
    dims = (-3, -2, -1) if is_video else (-2, -1)
    targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    if all(x_coarse.shape[d] == tgt for d, tgt in zip(dims, targets)):
        return x_coarse, t

    old_shape = x_coarse.shape
    new_shape = list(old_shape)
    for d, tgt in zip(dims, targets):
        new_shape[d] = tgt
    new_shape_t = tuple(new_shape)

    n_old = math.prod(old_shape[d] for d in dims)
    n_new = math.prod(targets)
    alpha = math.sqrt(n_new / max(1, n_old))

    spec_low = torch.fft.fftn(x_coarse.float(), dim=dims, norm="ortho")
    for d, tgt in zip(dims, targets):
        spec_low = _pad_fft_1d(spec_low, d, tgt)

    if generator is not None:
        eps = torch.randn(new_shape_t, dtype=torch.float32, device=x_coarse.device, generator=generator)
    else:
        eps = torch.randn(new_shape_t, dtype=torch.float32, device=x_coarse.device)
    spec_eps = torch.fft.fftn(eps, dim=dims, norm="ortho")

    low_mask = _zero_low_freq_mask(new_shape_t, old_shape, dims, x_coarse.device)
    view_shape = [1, 1] + list(low_mask.shape)
    spec_high_noise = spec_eps.masked_fill(low_mask.view(view_shape), 0.0)

    t_clamped = min(max(float(t), 1e-6), 1.0 - 1e-6)
    if use_timestep_alignment:
        denom = t_clamped + (1.0 - t_clamped) / alpha
        t_aligned = (alpha * t_clamped) / (1.0 + (alpha - 1.0) * t_clamped)
        spec_combined = (spec_low / denom) + (t_aligned * spec_high_noise)
    else:
        t_aligned = t_clamped
        spec_combined = (spec_low * alpha) + (t_clamped * spec_high_noise)

    x_expanded = torch.fft.ifftn(spec_combined, dim=dims, norm="ortho").real
    return x_expanded.to(orig_dtype), t_aligned
