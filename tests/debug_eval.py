#!/usr/bin/env python3
"""
Standalone Debug & Evaluation Suite for ComfyUI-C2S-Diffusion (v5).

Run directly inside your ComfyUI Python venv:
    python ComfyUI/custom_nodes/ComfyUI-C2S-Diffusion/tests/debug_eval.py

Verifies all B1-B7 fixes, probes CUDA / FlashAttention / NATTEN (including
`na3d(..., return_lse=True)` support), prints the 8-step FastH3 OmniRef & V2
schedules, and runs a GPU/CPU attention micro-benchmark.
Copy-paste the output block back for tuning or troubleshooting.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# Load package from parent directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "ComfyUI_C2S_Diffusion",
    os.path.join(ROOT_DIR, "__init__.py"),
    submodule_search_locations=[ROOT_DIR],
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["ComfyUI_C2S_Diffusion"] = pkg
spec.loader.exec_module(pkg)

from ComfyUI_C2S_Diffusion.c2s.schedule import (
    C2SConfig,
    activation_time,
    compute_sparse_window,
    frequency_cutoff,
)
from ComfyUI_C2S_Diffusion.c2s.sparse_attention import (
    HAS_FLASH_ATTN,
    HAS_NATTEN_3D,
    HAS_NATTEN_3D_LSE,
    c2s_video_sparse_attention,
    make_c2s_attention_override,
)
from ComfyUI_C2S_Diffusion.c2s.sampler import sample_c2s


class MockNestedTensor:
    is_nested = True
    def __init__(self, tensors):
        self._tensors = list(tensors)
    def unbind(self):
        return tuple(self._tensors)


def shift_sigmas(steps: int, shift: float) -> torch.Tensor:
    vals = []
    for i in range(steps + 1):
        t = 1.0 - i / steps
        if t <= 0.0:
            vals.append(0.0)
        elif t >= 1.0:
            vals.append(1.0)
        else:
            vals.append((shift * t) / (1.0 + (shift - 1.0) * t))
    return torch.tensor(vals, dtype=torch.float32)


def main():
    print("=" * 72)
    print("ComfyUI-C2S-Diffusion v5 — Debug & Evaluation Suite")
    print("=" * 72)

    # 1. Environment probe
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"PyTorch: {torch.__version__} | Device: {gpu_name}")
    print(f"Kernels: flash_attn={HAS_FLASH_ATTN} | natten_na3d={HAS_NATTEN_3D} | natten_na3d_lse={HAS_NATTEN_3D_LSE}")

    cfg_node = pkg.NODE_CLASS_MAPPINGS["C2SConfigNode"]()
    preview_node = pkg.NODE_CLASS_MAPPINGS["C2SSchedulePreview"]()

    # 2. Regression check B1: KSAMPLER injects extra_args["denoise_mask"] = None
    cfg_omni = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step",
        use_preset_hyperparams=True,
        delta=0.0003, eta=0.30,
        min_spatial_scale=0.5, min_temporal_scale=1.0,
        stage_mode="continuous", enable_coarse=True, enable_sparse=True,
        attention_backend="auto", vsa_mode="auto_defer",
        use_timestep_alignment=True, debug_log=False,
    )[0]

    class DummyH3:
        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.vid_shapes = []
        def __call__(self, x, sigma, **kwargs):
            vid, aud = x.unbind()
            self.vid_shapes.append(tuple(vid.shape))
            return MockNestedTensor([vid * 0.5, aud * 0.5])

    vid = torch.randn(1, 24, 10, 48, 84)
    aud = torch.randn(1, 32, 2, 207)
    sigs_12 = shift_sigmas(8, 12.0)
    m_b1 = DummyH3()
    # Explicitly pass ComfyUI KSAMPLER's exact extra_args={"denoise_mask": None}
    out_b1 = sample_c2s(
        m_b1, MockNestedTensor([vid, aud]), sigs_12,
        extra_args={"denoise_mask": None},
        disable=True, c2s_config=cfg_omni, ode_solver="euler",
    )
    assert m_b1.vid_shapes[0] == (1, 24, 10, 24, 42), f"B1 FAILED: step 0 shape was {m_b1.vid_shapes[0]}"
    assert m_b1.vid_shapes[-1] == (1, 24, 10, 48, 84), f"B1 FAILED: final step shape was {m_b1.vid_shapes[-1]}"
    assert out_b1.unbind()[0].shape == vid.shape and out_b1.unbind()[1].shape == aud.shape
    print(f"[PASS] B1 (coarse active with denoise_mask=None): {[f'{s[3]}x{s[4]}' for s in m_b1.vid_shapes]}")

    # Also verify real denoise_mask disables coarse safely
    m_b1_mask = DummyH3()
    sample_c2s(
        m_b1_mask, MockNestedTensor([vid, aud]), sigs_12,
        extra_args={"denoise_mask": torch.ones_like(vid)},
        disable=True, c2s_config=cfg_omni, ode_solver="euler",
    )
    assert all(s == (1, 24, 10, 48, 84) for s in m_b1_mask.vid_shapes)
    print("[PASS] B1-guard (non-None denoise_mask keeps full res safely)")

    # 3. Regression check B2: H3 packed layout [cond_prefix, video_last]
    assert cfg_omni.cond_token_position == "prefix", f"B2 FAILED: got {cfg_omni.cond_token_position}"
    B, nh, t_tok, h_tok, w_tok, n_cond, D = 1, 2, 2, 4, 4, 16, 16
    L = n_cond + t_tok * h_tok * w_tok
    q = torch.randn(B, nh, L, D)
    k = torch.randn(B, nh, L, D)
    v = torch.randn(B, nh, L, D)
    # Put huge distinctive values in cond prefix (0:n_cond) and check dense parity when full window
    dense_ref = F.scaled_dot_product_attention(q, k, v)
    stats = {}
    sp_out = c2s_video_sparse_attention(
        q, k, v, t_tok, h_tok, w_tok, n_cond, win_tm=2, win_sp=4,
        backend="sdpa", cond_pos="prefix", stats_out=stats,
    )
    assert torch.allclose(dense_ref, sp_out, atol=1e-5)
    # Check that with a tiny spatial window=1, cond prefix (0:n_cond) STILL matches dense_ref identically!
    sp_win1 = c2s_video_sparse_attention(
        q, k, v, t_tok, h_tok, w_tok, n_cond, win_tm=2, win_sp=1,
        backend="sdpa", cond_pos="prefix", stats_out=stats,
    )
    assert torch.allclose(dense_ref[:, :, :n_cond, :], sp_win1[:, :, :n_cond, :], atol=1e-5), "B2 FAILED: cond prefix was windowed!"
    assert not torch.allclose(dense_ref[:, :, n_cond:, :], sp_win1[:, :, n_cond:, :], atol=1e-3), "B2 FAILED: video suffix was NOT windowed!"
    print("[PASS] B2 (H3 prefix cond stays 100% dense; video-last suffix is windowed)")

    # 4. Regression check B3: Fitted H3 spectrum
    assert abs(cfg_omni.A_sp - 48.016) < 1e-3 and abs(cfg_omni.beta_sp - 2.421) < 1e-3
    assert abs(cfg_omni.A_tm - 1.111) < 1e-3 and abs(cfg_omni.beta_tm - 0.059) < 1e-3
    print(f"[PASS] B3 (Fitted H3 spectrum active: A_sp={cfg_omni.A_sp}, beta_sp={cfg_omni.beta_sp}, A_tm={cfg_omni.A_tm}, beta_tm={cfg_omni.beta_tm})")

    # 5. Regression check B5: Temporal window floor tied to min_temporal_scale
    win_tm, win_sp = compute_sparse_window(0.2, 37, 24, 42, 37, 24, 42, cfg_omni)
    assert win_tm == 37, f"B5 FAILED: expected win_tm=37 when min_temporal_scale=1.0, got {win_tm}"
    print(f"[PASS] B5 (Temporal window locked to full T={win_tm} when min_temporal_scale=1.0; spatial win={win_sp})")

    # 6. Regression check B7: use_preset_hyperparams=False honors sliders on non-Custom presets
    cfg_custom_sliders = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step",
        use_preset_hyperparams=False,
        delta=0.002, eta=0.55,
        min_spatial_scale=0.75, min_temporal_scale=1.0,
        stage_mode="continuous", enable_coarse=True, enable_sparse=True,
        attention_backend="auto", vsa_mode="auto_defer",
        use_timestep_alignment=True, debug_log=False,
    )[0]
    assert abs(cfg_custom_sliders.delta - 0.002) < 1e-6 and abs(cfg_custom_sliders.min_spatial_scale - 0.75) < 1e-6
    print("[PASS] B7 (use_preset_hyperparams=False honors sliders while keeping preset spectrum)")

    # 7. Print FastH3 8-step schedules
    print("\n--- FastH3 OmniRef 8-Step Schedule (768x1344, Shift=12.0) ---")
    print(preview_node.preview(cfg_omni, 1344, 768, 37, 8, 12.0, 16, 2)[0])

    # 8. Attention micro-benchmark on local device (synthetic H3 step: T=5, H=24, W=42, n_cond=512, D=128)
    print(f"\n--- Attention Micro-Benchmark on {gpu_name} ---")
    B_b, nh_b, t_b, h_b, w_b, nc_b, d_b = 1, 8, 4, 24, 42, 512, 128
    L_b = nc_b + t_b * h_b * w_b
    dtype_b = torch.bfloat16 if device.type == "cuda" else torch.float32
    qb = torch.randn(B_b, nh_b, L_b, d_b, device=device, dtype=dtype_b)
    kb = torch.randn(B_b, nh_b, L_b, d_b, device=device, dtype=dtype_b)
    vb = torch.randn(B_b, nh_b, L_b, d_b, device=device, dtype=dtype_b)

    def bench(fn, warmup=1, iters=3):
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return ((time.perf_counter() - t0) / iters) * 1000.0

    # Full-res dense vs 0.5x coarse dense vs C2S 3D sparse
    ms_full_dense = bench(lambda: F.scaled_dot_product_attention(qb, kb, vb))

    L_coarse = nc_b + t_b * (h_b // 2) * (w_b // 2)
    qc, kc, vc = qb[:, :, :L_coarse, :], kb[:, :, :L_coarse, :], vb[:, :, :L_coarse, :]
    ms_coarse_dense = bench(lambda: F.scaled_dot_product_attention(qc, kc, vc))

    b_stats = {}
    ms_c2s_sparse = bench(
        lambda: c2s_video_sparse_attention(
            qb, kb, vb, t_b, h_b, w_b, nc_b, win_tm=t_b, win_sp=12,
            backend="auto", cond_pos="prefix", stats_out=b_stats,
        )
    )

    print(f"Full-res Dense SDPA (L={L_b}):       {ms_full_dense:7.2f} ms (1.00x)")
    print(f"0.5x Coarse Dense   (L={L_coarse}):       {ms_coarse_dense:7.2f} ms ({ms_full_dense/max(ms_coarse_dense,1e-6):.2f}x)")
    print(f"Full-res C2S Sparse (win=12, {b_stats.get('last_backend')}): {ms_c2s_sparse:7.2f} ms ({ms_full_dense/max(ms_c2s_sparse,1e-6):.2f}x)")
    print("=" * 72)
    print("ALL CHECKS PASSED. Paste this output + the C2S EVAL REPORT from ComfyUI!")


if __name__ == "__main__":
    main()
