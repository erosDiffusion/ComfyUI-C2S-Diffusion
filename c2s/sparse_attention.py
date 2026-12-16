"""
Coarse-to-Sparse (C2S) Diffusion — Spatiotemporal Sparse Attention Override (v7).

Implements Sec. 4.2 & Sec. B.3 of arXiv:2612.10446 with full MiniMax H3 / FastH3 support:
  - 2D Images: Alternating row-major / column-major 1D sliding-window FlashAttention
    (with chunked SDPA fallback).
  - 3D Videos:
      1. NATTEN `na3d` (with `return_lse=True` probe for NATTEN >= 0.20)
      2. Spatially-tiled PyTorch `flex_attention` (`BlockMask.from_kv_blocks`) on CUDA
         (fast fused Triton FlashAttention with exact 3D local window + 100% dense cond,
          requiring zero external packages on PyTorch >= 2.5)
      3. Chunked 3D SDPA fallback (CPU / FP32 / tiny sequences)
  - Direct MiniMax H3 `PackedLayout` consumption (`transformer_options["minimax_h3_layout"]`)
    for exact `(t_tok, h_tok, w_tok, n_cond)` extraction without heuristic guessing.
  - Live telemetry reporting of the exact backend & window used at every step.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import inspect
import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .schedule import C2SConfig, compute_sparse_window

try:
    from flash_attn import flash_attn_func as _flash_attn_func
    HAS_FLASH_ATTN = True
except Exception:
    _flash_attn_func = None
    HAS_FLASH_ATTN = False

try:
    import natten
    _na3d = getattr(natten, "na3d", None) or getattr(getattr(natten, "functional", None), "na3d", None)
    HAS_NATTEN_3D = _na3d is not None
    if HAS_NATTEN_3D:
        try:
            _na3d_sig = inspect.signature(_na3d)
            HAS_NATTEN_3D_LSE = "return_lse" in _na3d_sig.parameters
        except Exception:
            HAS_NATTEN_3D_LSE = False
    else:
        HAS_NATTEN_3D_LSE = False
except Exception:
    _na3d = None
    HAS_NATTEN_3D = False
    HAS_NATTEN_3D_LSE = False

try:
    from torch.nn.attention.flex_attention import BlockMask as _FlexBlockMask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention_eager
    HAS_FLEX_ATTN = True
except Exception:
    _FlexBlockMask = None
    _flex_attention_eager = None
    HAS_FLEX_ATTN = False

try:
    import comfy_kitchen as _comfy_kitchen
    HAS_SPARK_ATTN = hasattr(_comfy_kitchen, "sol_attn") and hasattr(_comfy_kitchen, "sol_attn_is_available")
except Exception:
    _comfy_kitchen = None
    HAS_SPARK_ATTN = False

try:
    import comfy.model_prefetch as _comfy_model_prefetch
except Exception:
    _comfy_model_prefetch = None


_FLEX_BLOCK_SIZE = 128
_FLEX_PLAN_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_FLEX_PLAN_CACHE_MAX = 6
_COMPILED_FLEX_ATTN: Optional[Callable] = None
_FLEX_COMPILE_FAILED = False


def _pause_malloc_graph():
    if _comfy_model_prefetch is not None and hasattr(_comfy_model_prefetch, "pause_malloc_graph"):
        return _comfy_model_prefetch.pause_malloc_graph()
    return nullcontext()


def _get_compiled_flex_attention() -> Optional[Callable]:
    global _COMPILED_FLEX_ATTN, _FLEX_COMPILE_FAILED
    if not HAS_FLEX_ATTN or _FLEX_COMPILE_FAILED:
        return None
    if _COMPILED_FLEX_ATTN is None:
        try:
            _COMPILED_FLEX_ATTN = torch.compile(_flex_attention_eager, dynamic=True)
        except Exception:
            _FLEX_COMPILE_FAILED = True
            return None
    return _COMPILED_FLEX_ATTN


def _make_flex_3d_mask_mod(
    coords: torch.Tensor,
    params: torch.Tensor,
):
    """
    Module-level mask_mod factory reading `(n_cond, rt, rs)` from a 3-element
    device tensor `params` and `(t, h, w)` from `[pad_len, 3]` tensor `coords`
    so `torch.compile(flex_attention, dynamic=True)` compiles once and reuses
    the exact same Triton kernel across different window sizes and resolutions.
    """
    def _mask_mod(b, h, q_idx, kv_i):
        n_cond_t = params[0]
        rt_t = params[1]
        rs_t = params[2]
        q_c = q_idx < n_cond_t
        k_c = kv_i < n_cond_t
        local = (
            ((coords[q_idx, 0] - coords[kv_i, 0]).abs() <= rt_t)
            & ((coords[q_idx, 1] - coords[kv_i, 1]).abs() <= rs_t)
            & ((coords[q_idx, 2] - coords[kv_i, 2]).abs() <= rs_t)
        )
        return q_c | k_c | local

    return _mask_mod


def _get_or_build_flex_3d_plan(
    t_tok: int,
    h_tok: int,
    w_tok: int,
    n_cond: int,
    win_tm: int,
    win_sp: int,
    cond_pos: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Build (or retrieve cached) spatially-tiled 3D neighborhood BlockMask plan for
    PyTorch `flex_attention`.

    Reordering video tokens into 4x4 spatial tiles makes local 3D windows tightly
    clustered in 128-token blocks, turning C2S window sparsity directly into
    skipped FlashAttention blocks while keeping all conditioning tokens 100% dense.
    """
    key = (t_tok, h_tok, w_tok, n_cond, win_tm, win_sp, cond_pos, str(device))
    cached = _FLEX_PLAN_CACHE.get(key)
    if cached is not None:
        _FLEX_PLAN_CACHE.move_to_end(key)
        return cached

    with _pause_malloc_graph():
        n_vis = t_tok * h_tok * w_tok
        L = n_cond + n_vis
        rt = t_tok if win_tm >= t_tok else (win_tm // 2)
        rs = max(h_tok, w_tok) if win_sp >= max(h_tok, w_tok) else (win_sp // 2)

        th, tw = 4, 4
        vis_coords = torch.arange(n_vis, device=device)
        hw = h_tok * w_tok
        vt = vis_coords // hw
        vr = vis_coords % hw
        vh = vr // w_tok
        vw = vr % w_tok

        tt = max(1, min(t_tok, 4)) if win_tm < t_tok else t_tok
        n_w_tiles = (w_tok + tw - 1) // tw
        n_t_tiles = (t_tok + tt - 1) // tt
        sort_key = ((vh // th) * n_w_tiles + (vw // tw)) * n_t_tiles + (vt // tt)
        vis_order = torch.argsort(sort_key, stable=True)

        if n_cond > 0:
            if cond_pos == "suffix":
                cond_src = torch.arange(n_vis, L, device=device)
                vis_src = vis_order
            else:
                cond_src = torch.arange(0, n_cond, device=device)
                vis_src = vis_order + n_cond
            perm = torch.cat([cond_src, vis_src], dim=0)
        else:
            perm = vis_order

        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(L, device=device)

        n_blocks = (L + _FLEX_BLOCK_SIZE - 1) // _FLEX_BLOCK_SIZE
        pad_len = n_blocks * _FLEX_BLOCK_SIZE
        pt = torch.zeros(pad_len, dtype=torch.int32, device=device)
        ph = torch.zeros(pad_len, dtype=torch.int32, device=device)
        pw = torch.zeros(pad_len, dtype=torch.int32, device=device)
        pt[n_cond:L] = vt[vis_order].to(torch.int32)
        ph[n_cond:L] = vh[vis_order].to(torch.int32)
        pw[n_cond:L] = vw[vis_order].to(torch.int32)

        idx = torch.arange(pad_len, device=device)
        is_cond = idx < n_cond
        valid = idx < L
        has_cond = (is_cond & valid).view(n_blocks, _FLEX_BLOCK_SIZE).any(dim=1)
        vis_m = ((~is_cond) & valid).view(n_blocks, _FLEX_BLOCK_SIZE)

        inf_val = 10**6
        bt = pt.view(n_blocks, _FLEX_BLOCK_SIZE)
        bh = ph.view(n_blocks, _FLEX_BLOCK_SIZE)
        bw = pw.view(n_blocks, _FLEX_BLOCK_SIZE)

        t_min = torch.where(vis_m, bt, inf_val).amin(dim=1)
        t_max = torch.where(vis_m, bt, -inf_val).amax(dim=1)
        h_min = torch.where(vis_m, bh, inf_val).amin(dim=1)
        h_max = torch.where(vis_m, bh, -inf_val).amax(dim=1)
        w_min = torch.where(vis_m, bw, inf_val).amin(dim=1)
        w_max = torch.where(vis_m, bw, -inf_val).amax(dim=1)

        t_ok = (t_min[:, None] <= t_max[None, :] + rt) & (t_max[:, None] + rt >= t_min[None, :])
        h_ok = (h_min[:, None] <= h_max[None, :] + rs) & (h_max[:, None] + rs >= h_min[None, :])
        w_ok = (w_min[:, None] <= w_max[None, :] + rs) & (w_max[:, None] + rs >= w_min[None, :])
        active = has_cond[:, None] | has_cond[None, :] | (t_ok & h_ok & w_ok)

        t_full = (t_max[:, None] - t_min[None, :] <= rt) & (t_max[None, :] - t_min[:, None] <= rt)
        h_full = (h_max[:, None] - h_min[None, :] <= rs) & (h_max[None, :] - h_min[:, None] <= rs)
        w_full = (w_max[:, None] - w_min[None, :] <= rs) & (w_max[None, :] - w_min[:, None] <= rs)
        all_cond = (is_cond & valid).view(n_blocks, _FLEX_BLOCK_SIZE).all(dim=1)
        all_valid = valid.view(n_blocks, _FLEX_BLOCK_SIZE).all(dim=1)
        full = (
            (all_cond[:, None] | all_cond[None, :] | (t_full & h_full & w_full))
            & all_valid[:, None]
            & all_valid[None, :]
        )
        partial = active & ~full

        def _pack_bool(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            cnt = mat.sum(dim=1).to(torch.int32)
            order = torch.argsort(mat.to(torch.int8), dim=1, descending=True, stable=True).to(torch.int32)
            return cnt.view(1, 1, n_blocks), order.view(1, 1, n_blocks, n_blocks)

        kv_num, kv_idx = _pack_bool(partial)
        f_num, f_idx = _pack_bool(full)

        coords = torch.stack([pt, ph, pw], dim=-1).contiguous()
        params_t = torch.tensor([n_cond, rt, rs], dtype=torch.int32, device=device)
        mask_mod = _make_flex_3d_mask_mod(coords, params_t)

        block_mask = _FlexBlockMask.from_kv_blocks(
            kv_num_blocks=kv_num,
            kv_indices=kv_idx,
            full_kv_num_blocks=f_num,
            full_kv_indices=f_idx,
            BLOCK_SIZE=_FLEX_BLOCK_SIZE,
            mask_mod=mask_mod,
            seq_lengths=(L, L),
        )
        plan = {
            "perm": perm,
            "inv_perm": inv_perm,
            "block_mask": block_mask,
            "coords": coords,
            "params": params_t,
            "sparsity": 1.0 - float(active.float().mean().item()),
        }

        _FLEX_PLAN_CACHE[key] = plan
        while len(_FLEX_PLAN_CACHE) > _FLEX_PLAN_CACHE_MAX:
            _FLEX_PLAN_CACHE.popitem(last=False)
        return plan


def infer_token_grid(
    seq_len: int,
    latent_shape: Optional[Tuple[int, ...]],
    config: C2SConfig,
    is_h3: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Given attention sequence length `seq_len` and current visual latent shape
    (B, C, H, W) or (B, C, T, H, W), infer (t_tok, h_tok, w_tok, n_cond).
    Returns None cleanly if `latent_shape` is missing or not 4D/5D.
    """
    if latent_shape is None or len(latent_shape) not in (4, 5):
        return None

    is_video = len(latent_shape) == 5
    if is_video:
        _, _, T, H, W = latent_shape
        if is_h3 or config.is_minimax_h3:
            pt_candidates = [config.patch_size_tm] if config.patch_size_tm > 0 else [1]
            ps_candidates = [config.patch_size_sp] if config.patch_size_sp > 0 else [2]
            max_cond = 65536
        else:
            pt_candidates = [config.patch_size_tm] if config.patch_size_tm > 0 else [1, 2]
            ps_candidates = [config.patch_size_sp] if config.patch_size_sp > 0 else [2, 1, 4]
            max_cond = 4096
    else:
        _, _, H, W = latent_shape
        T = 1
        pt_candidates = [1]
        ps_candidates = [config.patch_size_sp] if config.patch_size_sp > 0 else [2, 1, 4]
        max_cond = 4096

    best: Optional[Tuple[int, int, int, int]] = None
    for pt in pt_candidates:
        if T % pt != 0:
            continue
        t_tok = T // pt
        for ps in ps_candidates:
            if H % ps != 0 or W % ps != 0:
                continue
            h_tok = H // ps
            w_tok = W // ps
            n_vis = t_tok * h_tok * w_tok
            if n_vis == seq_len:
                return (t_tok, h_tok, w_tok, 0)
            diff = seq_len - n_vis
            if 0 < diff <= max_cond:
                if best is None or diff < best[3]:
                    best = (t_tok, h_tok, w_tok, diff)
    return best


def _extract_h3_layout_grid(
    transformer_options: Dict[str, Any],
    seq_len: int,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Read exact `(t_tok, h_tok, w_tok, n_cond)` directly from ComfyUI's
    `minimax_h3_layout` (`PackedLayout`) when present and matching `seq_len`.
    Returns None if not an H3 DiT block call (e.g., TokenRefiner text-only attention).
    """
    layout = transformer_options.get("minimax_h3_layout")
    if layout is None:
        return None
    if getattr(layout, "seq_len", None) != seq_len:
        return None
    sig = getattr(layout, "signature", None)
    segs = getattr(layout, "segments", None)
    if not sig or len(sig) < 4 or not segs:
        return None
    _, latent_t, lat_h, lat_w = sig[:4]
    t_tok = int(latent_t)
    h_tok = int(lat_h) // 2
    w_tok = int(lat_w) // 2
    n_vis = t_tok * h_tok * w_tok
    video_seg = next(((a, b) for a, b, kind in segs if kind == "video"), None)
    if video_seg is None:
        return None
    va, vb = int(video_seg[0]), int(video_seg[1])
    if (vb - va) != n_vis or vb != seq_len:
        return None
    return (t_tok, h_tok, w_tok, va)


def _split_vis_cond(
    x: torch.Tensor,
    n_vis: int,
    n_cond: int,
    cond_pos: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if cond_pos == "suffix":
        return x[:, :, :n_vis, :], x[:, :, n_vis:, :]
    return x[:, :, n_cond:, :], x[:, :, :n_cond, :]


def _join_vis_cond(
    x_vis: torch.Tensor,
    x_cond: torch.Tensor,
    cond_pos: str,
) -> torch.Tensor:
    if cond_pos == "suffix":
        return torch.cat([x_vis, x_cond], dim=2)
    return torch.cat([x_cond, x_vis], dim=2)


def _sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_chunk_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, nh, Lq, D = q.shape
    scale = 1.0 / math.sqrt(D)
    if Lq <= q_chunk_size:
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        attn = torch.exp(scores - lse)
        out = torch.matmul(attn, v.float())
        return out, lse

    out = torch.empty((B, nh, Lq, D), dtype=torch.float32, device=q.device)
    lse_all = torch.empty((B, nh, Lq, 1), dtype=torch.float32, device=q.device)
    kf = k.float().transpose(-2, -1)
    vf = v.float()
    for s in range(0, Lq, q_chunk_size):
        e = min(Lq, s + q_chunk_size)
        scores = torch.matmul(q[:, :, s:e, :].float(), kf) * scale
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        attn = torch.exp(scores - lse)
        out[:, :, s:e, :] = torch.matmul(attn, vf)
        lse_all[:, :, s:e, :] = lse
    return out, lse_all


def _merge_attention_lse(
    out1: torch.Tensor,
    lse1: torch.Tensor,
    out2: torch.Tensor,
    lse2: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    o1, o2 = out1.float(), out2.float()
    l1, l2 = lse1.float(), lse2.float()
    m = torch.maximum(l1, l2)
    w1 = torch.exp(l1 - m)
    w2 = torch.exp(l2 - m)
    merged = (o1 * w1 + o2 * w2) / (w1 + w2 + 1e-12)
    return merged.to(out_dtype)


def _permute_2d_col_major(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    B, nh, _, D = x.shape
    return x.view(B, nh, h, w, D).permute(0, 1, 3, 2, 4).reshape(B, nh, w * h, D).contiguous()


def _unpermute_2d_col_major(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    B, nh, _, D = x.shape
    return x.view(B, nh, w, h, D).permute(0, 1, 3, 2, 4).reshape(B, nh, h * w, D).contiguous()


def _sliding_window_1d_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_radius: int,
    backend: str,
    return_lse: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], str]:
    B, nh, L, D = q.shape
    if window_radius >= L - 1:
        if return_lse:
            out, lse = _sdpa_with_lse(q, k, v)
            return out.to(q.dtype), lse, "dense_sdpa"
        return F.scaled_dot_product_attention(q, k, v), None, "dense_sdpa"

    use_flash = (
        HAS_FLASH_ATTN
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and backend in ("auto", "flash_attn")
    )

    if use_flash:
        qf = q.transpose(1, 2).contiguous()
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).contiguous()
        if return_lse:
            out_f, lse_f, _ = _flash_attn_func(
                qf, kf, vf,
                window_size=(window_radius, window_radius),
                return_attn_probs=True,
            )
            return out_f.transpose(1, 2), lse_f.unsqueeze(-1), "flash_attn_1d"
        out_f = _flash_attn_func(
            qf, kf, vf,
            window_size=(window_radius, window_radius),
        )
        return out_f.transpose(1, 2), None, "flash_attn_1d"

    out, lse = _chunked_1d_window_sdpa(q, k, v, window_radius, return_lse=return_lse)
    return out, lse, "chunked_sdpa_1d"


def _chunked_1d_window_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_radius: int,
    return_lse: bool = False,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, nh, L, D = q.shape
    out = torch.empty_like(q)
    lse_out = torch.empty((B, nh, L, 1), dtype=torch.float32, device=q.device) if return_lse else None
    scale = 1.0 / math.sqrt(D)

    for q_start in range(0, L, chunk_size):
        q_end = min(L, q_start + chunk_size)
        k_start = max(0, q_start - window_radius)
        k_end = min(L, q_end + window_radius)

        qc = q[:, :, q_start:q_end, :]
        kc = k[:, :, k_start:k_end, :]
        vc = v[:, :, k_start:k_end, :]

        q_pos = torch.arange(q_start, q_end, device=q.device).unsqueeze(1)
        k_pos = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
        local_mask = (q_pos - k_pos).abs() <= window_radius

        if return_lse:
            scores = torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * scale
            scores = scores.masked_fill(~local_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            attn = torch.exp(scores - lse)
            out[:, :, q_start:q_end, :] = torch.matmul(attn, vc.float()).to(q.dtype)
            lse_out[:, :, q_start:q_end, :] = lse
        else:
            out[:, :, q_start:q_end, :] = F.scaled_dot_product_attention(
                qc, kc, vc, attn_mask=local_mask
            )

    return out, lse_out


def c2s_image_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h_tok: int,
    w_tok: int,
    n_cond: int,
    win_sp: int,
    step_idx: int,
    backend: str = "auto",
    cond_pos: str = "prefix",
    stats_out: Optional[Any] = None,
) -> torch.Tensor:
    col_major = (step_idx % 2 == 1)
    stride = h_tok if col_major else w_tok
    num_lines = w_tok if col_major else h_tok
    if win_sp >= num_lines:
        window_radius = h_tok * w_tok
    else:
        window_radius = max(1, (win_sp * stride) // 2)

    if backend == "spark_attn" and HAS_SPARK_ATTN and q.is_cuda:
        keep_ratio = min(1.0, win_sp / max(1, num_lines))
        spark_out = _run_c2s_spark_attention(
            q, k, v, n_cond=n_cond, keep_ratio=keep_ratio, cond_pos=cond_pos
        )
        if spark_out is not None:
            if stats_out is not None:
                stats_out["last_backend"] = "c2s_sparse(spark)"
            return spark_out

    if n_cond == 0:
        if col_major:
            q_p = _permute_2d_col_major(q, h_tok, w_tok)
            k_p = _permute_2d_col_major(k, h_tok, w_tok)
            v_p = _permute_2d_col_major(v, h_tok, w_tok)
            out_p, _, used = _sliding_window_1d_attention(q_p, k_p, v_p, window_radius, backend, return_lse=False)
            if stats_out is not None:
                stats_out["last_backend"] = "c2s_sparse(flash1d)" if "flash" in used else ("c2s_coarse_dense" if "dense" in used else "c2s_sparse(sdpa1d)")
            return _unpermute_2d_col_major(out_p, h_tok, w_tok)
        out, _, used = _sliding_window_1d_attention(q, k, v, window_radius, backend, return_lse=False)
        if stats_out is not None:
            stats_out["last_backend"] = "c2s_sparse(flash1d)" if "flash" in used else ("c2s_coarse_dense" if "dense" in used else "c2s_sparse(sdpa1d)")
        return out

    n_vis = h_tok * w_tok
    q_img, q_cond = _split_vis_cond(q, n_vis, n_cond, cond_pos)
    k_img, k_cond = _split_vis_cond(k, n_vis, n_cond, cond_pos)
    v_img, v_cond = _split_vis_cond(v, n_vis, n_cond, cond_pos)

    out_cond = F.scaled_dot_product_attention(q_cond, k, v)

    if col_major:
        qi_p = _permute_2d_col_major(q_img, h_tok, w_tok)
        ki_p = _permute_2d_col_major(k_img, h_tok, w_tok)
        vi_p = _permute_2d_col_major(v_img, h_tok, w_tok)
        out_local_p, lse_local_p, used = _sliding_window_1d_attention(
            qi_p, ki_p, vi_p, window_radius, backend, return_lse=True
        )
        out_local = _unpermute_2d_col_major(out_local_p, h_tok, w_tok)
        lse_local = _unpermute_2d_col_major(lse_local_p, h_tok, w_tok)
    else:
        out_local, lse_local, used = _sliding_window_1d_attention(
            q_img, k_img, v_img, window_radius, backend, return_lse=True
        )

    if stats_out is not None:
        stats_out["last_backend"] = "c2s_sparse(flash1d)" if "flash" in used else ("c2s_coarse_dense" if "dense" in used else "c2s_sparse(sdpa1d)")
    out_img_cond, lse_img_cond = _sdpa_with_lse(q_img, k_cond, v_cond)
    out_img = _merge_attention_lse(out_local, lse_local, out_img_cond, lse_img_cond, q.dtype)
    return _join_vis_cond(out_img, out_cond, cond_pos)


def _to_odd_kernel(val: int, max_val: int) -> int:
    val = max(1, min(val, max_val))
    if val % 2 == 0:
        val = min(val + 1, max_val)
        if val % 2 == 0:
            val = max(1, val - 1)
    return val


def _video_3d_local_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t_tok: int,
    h_tok: int,
    w_tok: int,
    win_tm: int,
    win_sp: int,
    backend: str,
    return_lse: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], str]:
    B, nh, L, D = q.shape
    if win_tm >= t_tok and win_sp >= h_tok and win_sp >= w_tok:
        if return_lse:
            out, lse = _sdpa_with_lse(q, k, v)
            return out.to(q.dtype), lse, "dense_sdpa"
        return F.scaled_dot_product_attention(q, k, v), None, "dense_sdpa"

    can_natten = (
        HAS_NATTEN_3D
        and q.is_cuda
        and backend in ("auto", "natten")
        and (not return_lse or HAS_NATTEN_3D_LSE)
    )

    if can_natten:
        kt = _to_odd_kernel(win_tm, t_tok)
        kh = _to_odd_kernel(win_sp, h_tok)
        kw = _to_odd_kernel(win_sp, w_tok)
        try:
            q5 = q.permute(0, 2, 1, 3).reshape(B, t_tok, h_tok, w_tok, nh, D).contiguous()
            k5 = k.permute(0, 2, 1, 3).reshape(B, t_tok, h_tok, w_tok, nh, D).contiguous()
            v5 = v.permute(0, 2, 1, 3).reshape(B, t_tok, h_tok, w_tok, nh, D).contiguous()
            if return_lse:
                out5, lse5 = _na3d(q5, k5, v5, kernel_size=(kt, kh, kw), return_lse=True)
                out = out5.reshape(B, L, nh, D).permute(0, 2, 1, 3).contiguous()
                lse = lse5.reshape(B, L, nh, 1).permute(0, 2, 1, 3).contiguous()
                return out, lse, "natten_na3d_lse"
            out5 = _na3d(q5, k5, v5, kernel_size=(kt, kh, kw))
            out = out5.reshape(B, L, nh, D).permute(0, 2, 1, 3).contiguous()
            return out, None, "natten_na3d"
        except Exception:
            pass

    out, lse = _chunked_3d_window_sdpa(
        q, k, v, t_tok, h_tok, w_tok, win_tm, win_sp, return_lse=return_lse
    )
    return out, lse, "chunked_sdpa_3d"


def _chunked_3d_window_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t_tok: int,
    h_tok: int,
    w_tok: int,
    win_tm: int,
    win_sp: int,
    return_lse: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, nh, L, D = q.shape
    q5 = q.view(B, nh, t_tok, h_tok, w_tok, D)
    k5 = k.view(B, nh, t_tok, h_tok, w_tok, D)
    v5 = v.view(B, nh, t_tok, h_tok, w_tok, D)

    out5 = torch.empty_like(q5)
    lse5 = torch.empty((B, nh, t_tok, h_tok, w_tok, 1), dtype=torch.float32, device=q.device) if return_lse else None

    rt = t_tok if win_tm >= t_tok else (win_tm // 2)
    rs = max(h_tok, w_tok) if win_sp >= max(h_tok, w_tok) else (win_sp // 2)
    scale = 1.0 / math.sqrt(D)

    h_idx = torch.arange(h_tok, device=q.device)
    w_idx = torch.arange(w_tok, device=q.device)

    for ti in range(t_tok):
        t0 = max(0, ti - rt)
        t1 = min(t_tok, ti + rt + 1)
        dt = t1 - t0

        row_chunk = max(1, min(h_tok, 16))
        for h0 in range(0, h_tok, row_chunk):
            h1 = min(h_tok, h0 + row_chunk)
            kh0 = max(0, h0 - rs)
            kh1 = min(h_tok, h1 + rs)

            qc = q5[:, :, ti, h0:h1, :, :].reshape(B, nh, (h1 - h0) * w_tok, D)
            kc = k5[:, :, t0:t1, kh0:kh1, :, :].reshape(B, nh, dt * (kh1 - kh0) * w_tok, D)
            vc = v5[:, :, t0:t1, kh0:kh1, :, :].reshape(B, nh, dt * (kh1 - kh0) * w_tok, D)

            qh_pos = h_idx[h0:h1].unsqueeze(1).expand(h1 - h0, w_tok).reshape(-1, 1)
            qw_pos = w_idx.unsqueeze(0).expand(h1 - h0, w_tok).reshape(-1, 1)
            kh_pos = h_idx[kh0:kh1].unsqueeze(1).expand(kh1 - kh0, w_tok).reshape(1, -1)
            kw_pos = w_idx.unsqueeze(0).expand(kh1 - kh0, w_tok).reshape(1, -1)

            sp_mask = ((qh_pos - kh_pos).abs() <= rs) & ((qw_pos - kw_pos).abs() <= rs)
            full_mask = sp_mask.repeat(1, dt)

            if return_lse:
                scores = torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * scale
                scores = scores.masked_fill(~full_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                lse = torch.logsumexp(scores, dim=-1, keepdim=True)
                attn = torch.exp(scores - lse)
                oc = torch.matmul(attn, vc.float()).to(q.dtype)
                out5[:, :, ti, h0:h1, :, :] = oc.view(B, nh, h1 - h0, w_tok, D)
                lse5[:, :, ti, h0:h1, :, :] = lse.view(B, nh, h1 - h0, w_tok, 1)
            else:
                oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=full_mask)
                out5[:, :, ti, h0:h1, :, :] = oc.view(B, nh, h1 - h0, w_tok, D)

    out = out5.reshape(B, nh, L, D)
    lse_flat = lse5.reshape(B, nh, L, 1) if lse5 is not None else None
    return out, lse_flat


def _run_c2s_spark_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_cond: int,
    keep_ratio: float,
    cond_pos: str = "prefix",
    scale: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """
    Run ComfyUI's compiled `comfy_kitchen.sol_attn` in Spark-Attn mode
    (key-grouped block-sparse attention with per-row global block summaries),
    driven by C2S's dynamic sparsity budget `keep_ratio`.

    Expects q, k, v in [B, nh, L, D]. Returns None if ineligible so caller falls back cleanly.
    """
    if not HAS_SPARK_ATTN or not q.is_cuda:
        return None
    B, nh, L, D = q.shape
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    try:
        if not _comfy_kitchen.sol_attn_is_available(q.device, D):
            return None
    except Exception:
        return None

    block_size = 64
    if n_cond > 0 and cond_pos == "prefix":
        sink_end = (n_cond + block_size - 1) // block_size
        sink = [0, sink_end]
        key_order_from = sink_end * block_size
    else:
        sink = [0, 0]
        key_order_from = 0

    qs = q.transpose(1, 2).contiguous()
    ks = k.transpose(1, 2).contiguous()
    vs = v.transpose(1, 2).contiguous()
    orig_dtype = q.dtype
    if orig_dtype == torch.float32 and torch.cuda.get_device_capability(q.device) >= (8, 0):
        qs, ks, vs = qs.to(torch.bfloat16), ks.to(torch.bfloat16), vs.to(torch.bfloat16)

    eff_keep = float(min(max(keep_ratio, 0.12), 0.95))
    out = _comfy_kitchen.sol_attn(
        qs, ks, vs,
        tau=0.0,
        scale=scale,
        sink_blocks=sink,
        sink_q=sink,
        topk_ratio=eff_keep,
        token_aug=0,
        key_order_from=key_order_from,
    ).to(orig_dtype)
    return out.transpose(1, 2)


def c2s_video_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t_tok: int,
    h_tok: int,
    w_tok: int,
    n_cond: int,
    win_tm: int,
    win_sp: int,
    backend: str = "auto",
    cond_pos: str = "prefix",
    stats_out: Optional[Any] = None,
) -> torch.Tensor:
    """
    3D video C2S sparse attention with prefix (`[text, keyframes, refs, audio, video-last]`)
    or suffix condition tokens.
    """
    L = q.shape[2]
    if win_tm >= t_tok and win_sp >= h_tok and win_sp >= w_tok:
        if stats_out is not None:
            stats_out["last_backend"] = "c2s_coarse_dense"
        return F.scaled_dot_product_attention(q, k, v)

    # C2S theoretical token keep fraction from (win_tm, win_sp)
    keep_ratio = (
        min(1.0, win_tm / max(1, t_tok))
        * min(1.0, win_sp / max(1, h_tok))
        * min(1.0, win_sp / max(1, w_tok))
    )

    # 1. NATTEN NA3D (exact 3D neighborhood kernel, when installed)
    prefer_natten = (
        HAS_NATTEN_3D
        and q.is_cuda
        and backend in ("auto", "natten")
        and (n_cond == 0 or HAS_NATTEN_3D_LSE)
    )

    # 2. ComfyUI Spark-Attn (fast compiled comfy_kitchen kernel with global block summaries)
    #    Preferred in `spark_attn` mode, or in `auto` when NATTEN isn't installed and seq is long
    can_spark = (
        not prefer_natten
        and HAS_SPARK_ATTN
        and q.is_cuda
        and backend in ("auto", "spark_attn")
        and (backend == "spark_attn" or (L >= 12288 and keep_ratio < 0.85))
    )
    if can_spark:
        if keep_ratio >= 0.85 and backend == "auto":
            if stats_out is not None:
                stats_out["last_backend"] = "c2s_dense_wide"
            return F.scaled_dot_product_attention(q, k, v)
        spark_out = _run_c2s_spark_attention(
            q, k, v, n_cond=n_cond, keep_ratio=keep_ratio, cond_pos=cond_pos
        )
        if spark_out is not None:
            if stats_out is not None:
                stats_out["last_backend"] = "c2s_sparse(spark)"
            return spark_out

    # 3. Spatially-tiled PyTorch flex_attention (fused Triton 3D local window)
    can_flex = (
        not prefer_natten
        and HAS_FLEX_ATTN
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and backend in ("auto", "flex_attn")
        and (backend == "flex_attn" or L >= 1024)
    )
    if can_flex:
        compiled_flex = _get_compiled_flex_attention()
        if compiled_flex is not None:
            try:
                plan = _get_or_build_flex_3d_plan(
                    t_tok=t_tok, h_tok=h_tok, w_tok=w_tok, n_cond=n_cond,
                    win_tm=win_tm, win_sp=win_sp, cond_pos=cond_pos, device=q.device,
                )
                # Skip permute/unpermute overhead on wide windows with negligible block sparsity
                if backend == "auto" and plan["sparsity"] < 0.25:
                    if stats_out is not None:
                        stats_out["last_backend"] = "c2s_dense_wide"
                    return F.scaled_dot_product_attention(q, k, v)
                perm = plan["perm"]
                inv_perm = plan["inv_perm"]
                qp = q.index_select(2, perm)
                kp = k.index_select(2, perm)
                vp = v.index_select(2, perm)
                op = compiled_flex(qp, kp, vp, block_mask=plan["block_mask"])
                out = op.index_select(2, inv_perm)
                if stats_out is not None:
                    stats_out["last_backend"] = "c2s_sparse(flex3d)"
                return out
            except Exception:
                pass

    if n_cond == 0:
        out, _, used = _video_3d_local_attention(
            q, k, v, t_tok, h_tok, w_tok, win_tm, win_sp, backend, return_lse=False
        )
        if stats_out is not None:
            lbl = "c2s_sparse(natten)" if "natten" in used else ("c2s_coarse_dense" if "dense" in used else "c2s_sparse(sdpa3d)")
            stats_out["last_backend"] = lbl
        return out

    n_vis = t_tok * h_tok * w_tok
    q_vid, q_cond = _split_vis_cond(q, n_vis, n_cond, cond_pos)
    k_vid, k_cond = _split_vis_cond(k, n_vis, n_cond, cond_pos)
    v_vid, v_cond = _split_vis_cond(v, n_vis, n_cond, cond_pos)

    out_cond = F.scaled_dot_product_attention(q_cond, k, v)
    out_local, lse_local, used = _video_3d_local_attention(
        q_vid, k_vid, v_vid, t_tok, h_tok, w_tok, win_tm, win_sp, backend, return_lse=True
    )
    if stats_out is not None:
        lbl = "c2s_sparse(natten)" if "natten" in used else ("c2s_coarse_dense" if "dense" in used else "c2s_sparse(sdpa3d)")
        stats_out["last_backend"] = lbl
    out_vid_cond, lse_vid_cond = _sdpa_with_lse(q_vid, k_cond, v_cond)
    out_vid = _merge_attention_lse(out_local, lse_local, out_vid_cond, lse_vid_cond, q.dtype)
    return _join_vis_cond(out_vid, out_cond, cond_pos)


def make_c2s_attention_override(
    config: C2SConfig,
    state_ref: Any,
    prev_override: Optional[Callable] = None,
) -> Callable:
    """Creates a ComfyUI-compatible `optimized_attention_override` callback."""
    def c2s_attention_override(original_func, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}
        active_state = transformer_options.get("c2s_state", state_ref)
        fallback = (lambda *a, **kw: prev_override(original_func, *a, **kw)) if prev_override is not None else original_func

        if not config.enable_sparse or config.vsa_mode == "coarse_only":
            active_state["last_backend"] = "disabled_fallback"
            return fallback(*args, **kwargs)

        q = args[0] if len(args) > 0 else kwargs.get("q")
        k = args[1] if len(args) > 1 else kwargs.get("k")
        v = args[2] if len(args) > 2 else kwargs.get("v")
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        mask = args[4] if len(args) > 4 else kwargs.get("mask", None)
        skip_reshape = args[6] if len(args) > 6 else kwargs.get("skip_reshape", False)
        skip_output_reshape = args[7] if len(args) > 7 else kwargs.get("skip_output_reshape", False)

        if mask is not None or q is None or k is None or v is None:
            return fallback(*args, **kwargs)

        if skip_reshape:
            q_bhld, k_bhld, v_bhld = q, k, v
            B, nh, Lq, D = q_bhld.shape
            Lk = k_bhld.shape[2]
        else:
            B, Lq, C = q.shape
            Lk = k.shape[1]
            nh = heads
            D = C // nh
            q_bhld = q.view(B, Lq, nh, D).transpose(1, 2)
            k_bhld = k.view(B, Lk, nh, D).transpose(1, 2)
            v_bhld = v.view(B, Lk, nh, D).transpose(1, 2)

        if Lq != Lk:
            return fallback(*args, **kwargs)

        t = active_state.get("sigma", None)
        latent_shape = active_state.get("latent_shape", None)
        full_latent_shape = active_state.get("full_latent_shape", latent_shape)
        step_idx = active_state.get("step_idx", 0)
        is_h3 = bool(active_state.get("is_minimax_h3", config.is_minimax_h3))

        if t is None:
            return fallback(*args, **kwargs)

        # Prefer exact MiniMax H3 PackedLayout when available (avoids TokenRefiner & heuristic guesswork)
        h3_grid = _extract_h3_layout_grid(transformer_options, Lq)
        if h3_grid is not None:
            t_tok, h_tok, w_tok, n_cond = h3_grid
            cond_pos = "prefix"
            is_h3 = True
        else:
            # If H3 layout exists on transformer_options with a different seq_len (e.g., TokenRefiner), stay dense
            if transformer_options.get("minimax_h3_layout") is not None:
                return fallback(*args, **kwargs)
            grid = infer_token_grid(Lq, latent_shape, config, is_h3=is_h3)
            if grid is None:
                return fallback(*args, **kwargs)
            t_tok, h_tok, w_tok, n_cond = grid
            cond_pos = "prefix" if config.cond_token_position == "auto" else config.cond_token_position

        active_state["last_n_cond"] = n_cond
        active_state["last_cond_pos"] = cond_pos

        if (
            full_latent_shape is not None
            and latent_shape is not None
            and len(full_latent_shape) == len(latent_shape)
            and len(latent_shape) in (4, 5)
        ):
            is_vid = len(latent_shape) == 5
            if is_vid:
                pt = max(1, latent_shape[2] // max(1, t_tok))
                ps = max(1, latent_shape[3] // max(1, h_tok))
                full_t_tok = max(1, full_latent_shape[2] // pt)
                full_h_tok = max(1, full_latent_shape[3] // ps)
                full_w_tok = max(1, full_latent_shape[4] // ps)
            else:
                ps = max(1, latent_shape[2] // max(1, h_tok))
                full_t_tok = 1
                full_h_tok = max(1, full_latent_shape[2] // ps)
                full_w_tok = max(1, full_latent_shape[3] // ps)
        elif full_latent_shape is not None and len(full_latent_shape) == 5 and is_h3:
            full_t_tok = max(1, full_latent_shape[2])
            full_h_tok = max(1, full_latent_shape[3] // 2)
            full_w_tok = max(1, full_latent_shape[4] // 2)
        else:
            full_t_tok, full_h_tok, full_w_tok = t_tok, h_tok, w_tok

        win_tm, win_sp = compute_sparse_window(
            t=float(t),
            cur_t_tok=t_tok,
            cur_h_tok=h_tok,
            cur_w_tok=w_tok,
            full_t_tok=full_t_tok,
            full_h_tok=full_h_tok,
            full_w_tok=full_w_tok,
            config=config,
        )
        active_state["last_window"] = (win_tm, win_sp)

        if t_tok <= 1:
            if win_sp >= max(h_tok, w_tok):
                active_state["last_backend"] = "c2s_coarse_dense"
                return fallback(*args, **kwargs)
            if transformer_options.get("block_index", None) == 0:
                return fallback(*args, **kwargs)
            out_bhld = c2s_image_sparse_attention(
                q_bhld, k_bhld, v_bhld,
                h_tok=h_tok, w_tok=w_tok, n_cond=n_cond,
                win_sp=win_sp, step_idx=step_idx,
                backend=config.attention_backend,
                cond_pos=cond_pos,
                stats_out=active_state,
            )
        else:
            if win_tm >= t_tok and win_sp >= h_tok and win_sp >= w_tok:
                active_state["last_backend"] = "c2s_coarse_dense"
                return fallback(*args, **kwargs)
            # Keep block 0 dense (matching VSA / BlockSparseAttention dense_blocks="0") for global coherence
            if transformer_options.get("block_index", None) == 0:
                return fallback(*args, **kwargs)
            out_bhld = c2s_video_sparse_attention(
                q_bhld, k_bhld, v_bhld,
                t_tok=t_tok, h_tok=h_tok, w_tok=w_tok, n_cond=n_cond,
                win_tm=win_tm, win_sp=win_sp,
                backend=config.attention_backend,
                cond_pos=cond_pos,
                stats_out=active_state,
            )

        if skip_output_reshape:
            return out_bhld
        return out_bhld.transpose(1, 2).reshape(B, Lq, nh * D)

    return c2s_attention_override
