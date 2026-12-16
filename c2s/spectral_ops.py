"""
Spectral operations for Coarse-to-Sparse (C2S) Diffusion resolution transitions.

Uses **Orthonormal DCT-II** (Discrete Cosine Transform, Type-II) along only the
spatial/temporal dimensions that actually change:
  - Exact pixel-center alignment `(n + 0.5) / N` -> **0.00 px spatial shift**
    across arbitrary non-integer and dyadic resolution transitions (eliminates
    the half-pixel shift of periodic FFT zero-padding).
  - Symmetric (mirror) boundary conditions -> **eliminates periodic wrap-around
    Gibbs ringing** between opposite image edges (e.g., dark roof vs bright bottom).
  - Purely real orthogonal basis -> **no even-size Nyquist Hermitian asymmetry**
    and exact preservation of i.i.d. unit-variance Gaussian noise.
  - Dimensions whose size does not change (e.g., locked temporal axis `T` on
    MiniMax H3) are never transformed, guaranteeing zero cross-frame leakage.

Supports standard 4D/5D PyTorch tensors, ComfyUI `NestedTensor((video, audio))`,
and ComfyUI 0.49+ flat-packed 3D latents `[B, 1, N]` with `latent_shapes`.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, List, Optional, Sequence, Tuple

import torch

try:
    from comfy.nested_tensor import NestedTensor as ComfyNestedTensor
except Exception:
    ComfyNestedTensor = None

try:
    import comfy.utils as _comfy_utils
except Exception:
    _comfy_utils = None


# Small LRU cache of orthonormal DCT-II basis matrices C[n, k] of shape [N, N]
# Forward DCT-II:  X = x @ C      (columns of C are orthonormal cosine basis vectors)
# Inverse IDCT-II: x = X @ C.T
_DCT_MATRIX_CACHE: "OrderedDict[Tuple[int, str], torch.Tensor]" = OrderedDict()
_DCT_CACHE_MAX = 64


def _get_dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Return float32 orthonormal DCT-II basis matrix `C` of shape `[n, n]` on `device`."""
    key = (int(n), str(device))
    mat = _DCT_MATRIX_CACHE.get(key)
    if mat is not None:
        _DCT_MATRIX_CACHE.move_to_end(key)
        return mat

    k = torch.arange(n, dtype=torch.float64, device=device)
    idx = torch.arange(n, dtype=torch.float64, device=device)
    w = torch.full((n,), math.sqrt(2.0 / n), dtype=torch.float64, device=device)
    w[0] = math.sqrt(1.0 / n)
    mat = (torch.cos(math.pi * (idx[:, None] + 0.5) * k[None, :] / n) * w[None, :]).to(torch.float32)

    _DCT_MATRIX_CACHE[key] = mat
    while len(_DCT_MATRIX_CACHE) > _DCT_CACHE_MAX:
        _DCT_MATRIX_CACHE.popitem(last=False)
    return mat


def _dct_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Orthonormal DCT-II along `dim` (expects float32 tensor)."""
    n = x.shape[dim]
    if n <= 1:
        return x
    c = _get_dct_matrix(n, x.device)
    xm = x.movedim(dim, -1)
    ym = torch.matmul(xm, c)
    return ym.movedim(-1, dim)


def _idct_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Orthonormal IDCT-II (DCT-III) along `dim` (expects float32 tensor)."""
    n = x.shape[dim]
    if n <= 1:
        return x
    c = _get_dct_matrix(n, x.device)
    xm = x.movedim(dim, -1)
    ym = torch.matmul(xm, c.transpose(0, 1))
    return ym.movedim(-1, dim)


def _dct_nd(x: torch.Tensor, dims: Sequence[int]) -> torch.Tensor:
    out = x
    for d in dims:
        out = _dct_1d(out, d)
    return out


def _idct_nd(x: torch.Tensor, dims: Sequence[int]) -> torch.Tensor:
    out = x
    for d in dims:
        out = _idct_1d(out, d)
    return out


def _crop_dct_1d(spec: torch.Tensor, dim: int, target_size: int) -> torch.Tensor:
    cur_size = spec.shape[dim]
    if target_size == cur_size:
        return spec
    if target_size > cur_size:
        raise ValueError(f"target_size ({target_size}) must be <= cur_size ({cur_size})")
    slices = [slice(None)] * spec.ndim
    slices[dim] = slice(0, target_size)
    return spec[tuple(slices)]


def _pad_dct_1d(spec: torch.Tensor, dim: int, target_size: int) -> torch.Tensor:
    cur_size = spec.shape[dim]
    if target_size == cur_size:
        return spec
    if target_size < cur_size:
        raise ValueError(f"target_size ({target_size}) must be >= cur_size ({cur_size})")
    pad_shape = list(spec.shape)
    pad_shape[dim] = target_size - cur_size
    zeros = torch.zeros(pad_shape, dtype=spec.dtype, device=spec.device)
    return torch.cat([spec, zeros], dim=dim)


def _low_freq_mask_dct(
    full_shape: Tuple[int, ...],
    coarse_shape: Tuple[int, ...],
    dims: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask selecting low-frequency DCT bins `[0..n_coarse-1]` along `dims`."""
    mask = torch.ones([full_shape[d] for d in dims], dtype=torch.bool, device=device)
    for axis_i, d in enumerate(dims):
        n_full = full_shape[d]
        n_coarse = coarse_shape[d]
        if n_coarse >= n_full:
            continue
        idx = torch.zeros(n_full, dtype=torch.bool, device=device)
        idx[:n_coarse] = True
        view_shape = [1] * len(dims)
        view_shape[axis_i] = n_full
        mask = mask & idx.view(view_shape)
    return mask


def unpack_flat_latent(x: torch.Tensor, latent_shapes: List[Tuple[int, ...]]) -> List[torch.Tensor]:
    """
    Unpack a ComfyUI flat-packed 3D latent [B, 1, N] into its component tensors
    matching `latent_shapes` (e.g., MiniMax H3 video [B,24,T,H,W] + audio [B,32,2,Ta]).
    """
    if _comfy_utils is not None and hasattr(_comfy_utils, "unpack_latents"):
        try:
            return list(_comfy_utils.unpack_latents(x, latent_shapes))
        except Exception:
            pass
    B = x.shape[0]
    flat = x.reshape(B, -1)
    sizes = [math.prod(s[1:]) for s in latent_shapes]
    chunks = torch.split(flat, sizes, dim=1)
    return [c.reshape((B,) + tuple(s[1:])) for c, s in zip(chunks, latent_shapes)]


def pack_flat_latent(streams: List[torch.Tensor]) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    """
    Pack a list of component tensors back into a ComfyUI flat-packed 3D latent [B, 1, N]
    and return `(packed_tensor, new_latent_shapes)`.
    """
    shapes = [tuple(t.shape) for t in streams]
    if _comfy_utils is not None and hasattr(_comfy_utils, "pack_latents"):
        try:
            packed, packed_shapes = _comfy_utils.pack_latents(streams)
            return packed, [tuple(s) for s in packed_shapes]
        except Exception:
            pass
    B = streams[0].shape[0]
    flat = torch.cat([t.reshape(B, 1, -1) for t in streams], dim=-1)
    return flat, shapes


def find_visual_shape_index(latent_shapes: List[Tuple[int, ...]]) -> int:
    """Return index of the 5D video (or 4D image) shape in `latent_shapes`."""
    for idx, s in enumerate(latent_shapes):
        if len(s) == 5:
            return idx
    for idx, s in enumerate(latent_shapes):
        if len(s) == 4:
            return idx
    return 0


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


def spectral_downsample(
    x: Any,
    target_t: int,
    target_h: int,
    target_w: int,
    preserve_amplitude: bool = False,
) -> Any:
    """
    Orthonormal DCT-II spectral downsampling of a 4D, 5D, or NestedTensor latent.
    Only transforms dimensions that actually change size (zero cross-frame leakage
    when `target_t == cur_t`).

    - `preserve_amplitude=False` (default): unit-variance preservation for initial
      Gaussian noise `x_1 ~ N(0, I)` at step 0.
    - `preserve_amplitude=True`: amplitude-preserving scaling (`sqrt(N_new / N_old)`)
      for clean conditioning latents (e.g., keyframe latents).
    """
    if is_nested_latent(x):
        vis_idx, _ = find_visual_part(x)
        parts = list(x.unbind())
        parts[vis_idx] = spectral_downsample(
            parts[vis_idx], target_t, target_h, target_w, preserve_amplitude=preserve_amplitude
        )
        return pack_nested_like(x, parts)

    orig_dtype = x.dtype
    is_video = x.ndim == 5
    all_dims = (-3, -2, -1) if is_video else (-2, -1)
    all_targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    changed = [(d, t) for d, t in zip(all_dims, all_targets) if x.shape[d] != t]
    if not changed:
        return x

    changed_dims = [d for d, _ in changed]
    spec = _dct_nd(x.float(), changed_dims)
    for d, t in changed:
        spec = _crop_dct_1d(spec, d, t)

    out = _idct_nd(spec, changed_dims)
    if preserve_amplitude:
        n_old = math.prod(x.shape[d] for d in changed_dims)
        n_new = math.prod(t for _, t in changed)
        out = out * math.sqrt(n_new / max(1, n_old))
    return out.to(orig_dtype)


def spectral_upsample_preview(
    x: Any,
    target_t: int,
    target_h: int,
    target_w: int,
) -> Any:
    """Amplitude-preserving Orthonormal DCT-II upsampling for previews and clean latents."""
    if is_nested_latent(x):
        vis_idx, _ = find_visual_part(x)
        parts = list(x.unbind())
        parts[vis_idx] = spectral_upsample_preview(parts[vis_idx], target_t, target_h, target_w)
        return pack_nested_like(x, parts)

    orig_dtype = x.dtype
    is_video = x.ndim == 5
    all_dims = (-3, -2, -1) if is_video else (-2, -1)
    all_targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    changed = [(d, t) for d, t in zip(all_dims, all_targets) if x.shape[d] != t]
    if not changed:
        return x

    changed_dims = [d for d, _ in changed]
    n_old = math.prod(x.shape[d] for d in changed_dims)
    n_new = math.prod(t for _, t in changed)
    scale = math.sqrt(n_new / max(1, n_old))

    spec = _dct_nd(x.float(), changed_dims)
    for d, t in changed:
        spec = _pad_dct_1d(spec, d, t)

    out = _idct_nd(spec, changed_dims) * scale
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
    Orthonormal DCT-II spectral noise expansion and timestep alignment (Sec. 4.1 / SPEED).
    Only transforms dimensions whose size increases (preserving locked temporal axes
    with zero cross-frame leakage, zero half-pixel shift, and mirror boundary conditions).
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
    all_dims = (-3, -2, -1) if is_video else (-2, -1)
    all_targets = (target_t, target_h, target_w) if is_video else (target_h, target_w)

    changed = [(d, tgt) for d, tgt in zip(all_dims, all_targets) if x_coarse.shape[d] != tgt]
    if not changed:
        return x_coarse, t

    changed_dims = [d for d, _ in changed]
    old_shape = x_coarse.shape
    new_shape = list(old_shape)
    for d, tgt in changed:
        new_shape[d] = tgt
    new_shape_t = tuple(new_shape)

    n_old = math.prod(old_shape[d] for d in changed_dims)
    n_new = math.prod(tgt for _, tgt in changed)
    alpha = math.sqrt(n_new / max(1, n_old))

    spec_low = _dct_nd(x_coarse.float(), changed_dims)
    for d, tgt in changed:
        spec_low = _pad_dct_1d(spec_low, d, tgt)

    if generator is not None:
        eps = torch.randn(new_shape_t, dtype=torch.float32, device=x_coarse.device, generator=generator)
    else:
        eps = torch.randn(new_shape_t, dtype=torch.float32, device=x_coarse.device)
    spec_eps = _dct_nd(eps, changed_dims)

    # Build broadcastable mask over ONLY `changed_dims`
    low_mask = _low_freq_mask_dct(new_shape_t, old_shape, changed_dims, x_coarse.device)
    view_shape = [1] * x_coarse.ndim
    for axis_i, d in enumerate(changed_dims):
        pos_d = d if d >= 0 else x_coarse.ndim + d
        view_shape[pos_d] = low_mask.shape[axis_i]
    spec_high_noise = spec_eps.masked_fill(low_mask.view(view_shape), 0.0)

    t_clamped = min(max(float(t), 1e-6), 1.0 - 1e-6)
    if use_timestep_alignment:
        denom = t_clamped + (1.0 - t_clamped) / alpha
        t_aligned = (alpha * t_clamped) / (1.0 + (alpha - 1.0) * t_clamped)
        spec_combined = (spec_low / denom) + (t_aligned * spec_high_noise)
    else:
        t_aligned = t_clamped
        spec_combined = (spec_low * alpha) + (t_clamped * spec_high_noise)

    x_expanded = _idct_nd(spec_combined, changed_dims)
    return x_expanded.to(orig_dtype), t_aligned


def align_flow_stream_timestep(
    x_stream: torch.Tensor,
    t_old: float,
    t_new: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Re-noise an unexpanded flow-matching stream (e.g., MiniMax H3 audio carried on
    the video sigma schedule) from `t_old` to `t_new` (`t_new > t_old`) so its
    signal-to-noise ratio remains exactly on the flow-matching marginal:
        x(t_new) = (1 - t_new) * x0 + t_new * eps_unit.
    """
    t_old_c = min(max(float(t_old), 1e-6), 1.0 - 1e-6)
    t_new_c = min(max(float(t_new), 1e-6), 1.0 - 1e-6)
    if t_new_c <= t_old_c + 1e-6:
        return x_stream
    r = (1.0 - t_new_c) / max(1e-6, 1.0 - t_old_c)
    var_rem = max(0.0, t_new_c * t_new_c - (r * t_old_c) ** 2)
    noise_std = math.sqrt(var_rem)
    orig_dtype = x_stream.dtype
    xf = x_stream.float()
    if noise_std > 0.0:
        if generator is not None:
            eps = torch.randn(xf.shape, dtype=torch.float32, device=xf.device, generator=generator)
        else:
            eps = torch.randn_like(xf)
        out = r * xf + noise_std * eps
    else:
        out = r * xf
    return out.to(orig_dtype)
