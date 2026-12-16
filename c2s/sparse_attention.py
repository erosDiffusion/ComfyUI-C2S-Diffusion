"""
Coarse-to-Sparse (C2S) Diffusion — Spatiotemporal Sparse Attention Override.

Implements Sec. 4.2 & Sec. B.3 of arXiv:2612.10446 with full MiniMax H3 / FastH3 support:
  - 2D Images: Alternating row-major / column-major 1D sliding-window FlashAttention
    (with chunked SDPA fallback).
  - 3D Videos: 3D neighborhood attention (NATTEN `na3d` with optional `return_lse=True`
    probe for NATTEN >= 0.20, falling back cleanly to chunked 3D SDPA).
  - Prefix conditioning layout (`[text, keyframes, refs, audio, video-last]` for H3,
    `[text, image]` for FLUX/SD3), plus optional suffix mode, merged via exact
    online-softmax log-sum-exp (LSE).
  - Live telemetry reporting of the exact backend & window used at every step.
"""

from __future__ import annotations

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


def infer_token_grid(
    seq_len: int,
    latent_shape: Tuple[int, ...],
    config: C2SConfig,
    is_h3: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Given attention sequence length `seq_len` and current visual latent shape
    (B, C, H, W) or (B, C, T, H, W), infer (t_tok, h_tok, w_tok, n_cond).
    """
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


def _split_vis_cond(
    x: torch.Tensor,
    n_vis: int,
    n_cond: int,
    cond_pos: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split [B, H, L, D] into (x_vis, x_cond):
      - "prefix" (default for FLUX, SD3, MiniMax H3): [cond (0:n_cond), vis (n_cond:)]
      - "suffix": [vis (0:n_vis), cond (n_vis:)]
    """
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
    stats_out: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    col_major = (step_idx % 2 == 1)
    stride = h_tok if col_major else w_tok
    num_lines = w_tok if col_major else h_tok
    if win_sp >= num_lines:
        window_radius = h_tok * w_tok
    else:
        window_radius = max(1, (win_sp * stride) // 2)

    if n_cond == 0:
        if col_major:
            q_p = _permute_2d_col_major(q, h_tok, w_tok)
            k_p = _permute_2d_col_major(k, h_tok, w_tok)
            v_p = _permute_2d_col_major(v, h_tok, w_tok)
            out_p, _, used = _sliding_window_1d_attention(q_p, k_p, v_p, window_radius, backend, return_lse=False)
            if stats_out is not None:
                stats_out["last_backend"] = used
            return _unpermute_2d_col_major(out_p, h_tok, w_tok)
        out, _, used = _sliding_window_1d_attention(q, k, v, window_radius, backend, return_lse=False)
        if stats_out is not None:
            stats_out["last_backend"] = used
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
        stats_out["last_backend"] = f"{used}+lse"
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
    stats_out: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    3D video C2S sparse attention with prefix (`[text, keyframes, refs, audio, video-last]`)
    or suffix condition tokens.
    """
    if n_cond == 0:
        out, _, used = _video_3d_local_attention(
            q, k, v, t_tok, h_tok, w_tok, win_tm, win_sp, backend, return_lse=False
        )
        if stats_out is not None:
            stats_out["last_backend"] = used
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
        stats_out["last_backend"] = f"{used}+lse"
    out_vid_cond, lse_vid_cond = _sdpa_with_lse(q_vid, k_cond, v_cond)
    out_vid = _merge_attention_lse(out_local, lse_local, out_vid_cond, lse_vid_cond, q.dtype)
    return _join_vis_cond(out_vid, out_cond, cond_pos)


def make_c2s_attention_override(
    config: C2SConfig,
    state_ref: Dict[str, Any],
    prev_override: Optional[Callable] = None,
) -> Callable:
    """Creates a ComfyUI-compatible `optimized_attention_override` callback."""
    def c2s_attention_override(original_func, *args, **kwargs):
        fallback = (lambda *a, **kw: prev_override(original_func, *a, **kw)) if prev_override is not None else original_func

        if not config.enable_sparse or config.vsa_mode == "coarse_only":
            state_ref["last_backend"] = "disabled_fallback"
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

        t = state_ref.get("sigma", None)
        latent_shape = state_ref.get("latent_shape", None)
        full_latent_shape = state_ref.get("full_latent_shape", latent_shape)
        step_idx = state_ref.get("step_idx", 0)
        is_h3 = bool(state_ref.get("is_minimax_h3", config.is_minimax_h3))

        if t is None or latent_shape is None:
            return fallback(*args, **kwargs)

        grid = infer_token_grid(Lq, latent_shape, config, is_h3=is_h3)
        if grid is None:
            return fallback(*args, **kwargs)

        t_tok, h_tok, w_tok, n_cond = grid
        # B2 fix: auto resolves to "prefix" for both FLUX/SD3 and MiniMax H3 (video always last)
        cond_pos = "prefix" if config.cond_token_position == "auto" else config.cond_token_position
        state_ref["last_n_cond"] = n_cond
        state_ref["last_cond_pos"] = cond_pos

        if full_latent_shape is not None and len(full_latent_shape) == len(latent_shape):
            is_vid = len(latent_shape) == 5
            if is_vid:
                pt = max(1, latent_shape[2] // t_tok)
                ps = max(1, latent_shape[3] // h_tok)
                full_t_tok = max(1, full_latent_shape[2] // pt)
                full_h_tok = max(1, full_latent_shape[3] // ps)
                full_w_tok = max(1, full_latent_shape[4] // ps)
            else:
                ps = max(1, latent_shape[2] // h_tok)
                full_t_tok = 1
                full_h_tok = max(1, full_latent_shape[2] // ps)
                full_w_tok = max(1, full_latent_shape[3] // ps)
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
        state_ref["last_window"] = (win_tm, win_sp)

        if t_tok <= 1:
            if win_sp >= max(h_tok, w_tok):
                state_ref["last_backend"] = "dense_full_win"
                return fallback(*args, **kwargs)
            out_bhld = c2s_image_sparse_attention(
                q_bhld, k_bhld, v_bhld,
                h_tok=h_tok, w_tok=w_tok, n_cond=n_cond,
                win_sp=win_sp, step_idx=step_idx,
                backend=config.attention_backend,
                cond_pos=cond_pos,
                stats_out=state_ref,
            )
        else:
            if win_tm >= t_tok and win_sp >= h_tok and win_sp >= w_tok:
                state_ref["last_backend"] = "dense_full_win"
                return fallback(*args, **kwargs)
            out_bhld = c2s_video_sparse_attention(
                q_bhld, k_bhld, v_bhld,
                t_tok=t_tok, h_tok=h_tok, w_tok=w_tok, n_cond=n_cond,
                win_tm=win_tm, win_sp=win_sp,
                backend=config.attention_backend,
                cond_pos=cond_pos,
                stats_out=state_ref,
            )

        if skip_output_reshape:
            return out_bhld
        return out_bhld.transpose(1, 2).reshape(B, Lq, nh * D)

    return c2s_attention_override
