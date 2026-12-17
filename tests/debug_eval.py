#!/usr/bin/env python3
"""
Standalone Debug & Evaluation Suite for ComfyUI-C2S-Diffusion (v7).

Run directly inside your ComfyUI Python venv:
    python ComfyUI/custom_nodes/ComfyUI-C2S-Diffusion/tests/debug_eval.py

Verifies:
  - B1-B8 core C2S schedule, spectrum, NestedTensor, and flat-packed regressions
  - B9 real ComfyUI 0.49 MiniMaxH3 end-to-end sampling (CFGGuider/BasicGuider,
    KSAMPLER, flat-packed AV latents, PDD pdd_steps=32 heads, audio_scale=4.0,
    live preview callback, OmniRef refs, fl2va keyframes, and C2S sparse attention)
  - B10 CUDA spatially-tiled PyTorch flex_attention 3D sparse numerical parity
  - Attention micro-benchmark on the local GPU
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import torch
import torch.nn.functional as F

# Ensure ComfyUI root is importable if running from inside ComfyUI/custom_nodes/...
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT_DIR))
if os.path.isdir(os.path.join(COMFY_ROOT, "comfy")) and COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

spec = importlib.util.spec_from_file_location(
    "ComfyUI_C2S_Diffusion",
    os.path.join(ROOT_DIR, "__init__.py"),
    submodule_search_locations=[ROOT_DIR],
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["ComfyUI_C2S_Diffusion"] = pkg
spec.loader.exec_module(pkg)

from ComfyUI_C2S_Diffusion.c2s.schedule import compute_sparse_window
from ComfyUI_C2S_Diffusion.c2s.sparse_attention import (
    HAS_FLASH_ATTN,
    HAS_FLEX_ATTN,
    HAS_NATTEN_3D,
    HAS_NATTEN_3D_LSE,
    HAS_SPARK_ATTN,
    c2s_video_sparse_attention,
)
from ComfyUI_C2S_Diffusion.c2s.spectral_ops import pack_flat_latent, unpack_flat_latent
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


def run_real_comfy_h3_integration(cfg_node, patch_node, samp_node):
    """B9: End-to-end test against ComfyUI 0.49's real MiniMaxH3 + CFGGuider + KSAMPLER."""
    try:
        import comfy.model_patcher
        import comfy.samplers
        import comfy.nested_tensor
        import comfy.supported_models_base as smb
        from comfy.model_base import MiniMaxH3, ModelType
    except Exception as e:
        print(f"[SKIP] B9 (ComfyUI runtime not importable: {e})")
        return

    class TinyH3Config(smb.BASE):
        unet_config = {
            "hidden_size": 256,
            "num_layers": 2,
            "token_refiner_num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 128,
            "ffn_hidden_size": 256,
            "latents_dim": 24,
            "audio_latents_dim": 32,
            "patch_size": (1, 2, 2),
            "text_dim": 64,
            "timestep_input_dim": 32,
            "time_embed_hidden_size": 128,
            "time_embed_dim": 64,
            "rope_inv_freq_len": 16,
            "gate_compress": True,
            "pdd_steps": 32,
        }
        sampling_settings = {"shift": 12.0, "audio_shift": 3.0, "multiplier": 1000.0}

        def __init__(self):
            self.unet_config = dict(self.unet_config)
            self.latent_format = type(
                "LF",
                (),
                {"process_in": lambda s, x: x, "process_out": lambda s, x: x, "latent_channels": 24},
            )()
            self.memory_usage_factor = 1.0
            self.manual_cast_dtype = None
            self.supported_inference_dtypes = [torch.float32]

        def model_type(self):
            return ModelType.FLOW_AV

    m_base = MiniMaxH3(TinyH3Config(), model_type=ModelType.FLOW_AV, device="cpu")
    # Initialize uninitialized weights/buffers (comfy.ops.disable_weight_init leaves torch.empty garbage)
    with torch.no_grad():
        freqs = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16.0))
        m_base.diffusion_model.rope.inv_freq.copy_(freqs)
        for name, p in m_base.diffusion_model.named_parameters():
            if "norm" in name and "weight" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
    seen_video_shapes = []
    seen_pdd_intervals = []
    seen_video_rope_mids = []
    orig_fwd = m_base.diffusion_model._forward

    def spy_fwd(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        seen_video_shapes.append(tuple(x[0].shape))
        ss = transformer_options.get("sample_sigmas")
        if ss is not None:
            seen_pdd_intervals.append(tuple(round(float(v), 4) for v in ss.tolist()))
        out = orig_fwd(x, timestep, context, transformer_options=transformer_options, minimax_payload=minimax_payload, **kwargs)
        lay = transformer_options.get("minimax_h3_layout")
        if lay is not None:
            va, vb, _ = next(s for s in lay.segments if s[2] == "video")
            seen_video_rope_mids.append((
                float(lay.position_ids[va:vb, 1].mean().item()),
                float(lay.position_ids[va:vb, 2].mean().item()),
            ))
        return out

    m_base.diffusion_model._forward = spy_fwd
    patcher = comfy.model_patcher.ModelPatcher(
        m_base, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
    )

    c2s_cfg = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step — Fast (2 full-res)",
        use_preset_hyperparams=True,
        delta=0.0003,
        eta=0.30,
        min_spatial_scale=0.5,
        min_temporal_scale=1.0,
        stage_mode="continuous",
        enable_coarse=True,
        enable_sparse=True,
        attention_backend="auto",
        vsa_mode="auto_defer",
        use_timestep_alignment=True,
        debug_log=False,
    )[0]
    (patched,) = patch_node.patch_model(patcher, c2s_cfg)
    (sampler,) = samp_node.get_sampler(c2s_cfg, "euler")

    vid = torch.zeros(1, 24, 5, 48, 84)
    aud = torch.zeros(1, 32, 2, 20)
    latent = comfy.nested_tensor.NestedTensor([vid, aud])
    noise = comfy.nested_tensor.NestedTensor([torch.randn_like(vid), torch.randn_like(aud)])
    # Include an OmniRef reference image + a keyframe to test both ref2va and fl2va paths
    ref_img_lat = torch.randn(1, 24, 1, 24, 42)
    kf_lat = torch.randn(1, 24, 1, 48, 84)
    cond = [[
        torch.randn(1, 8, 64),
        {
            "minimax_refs": [{"kind": "image", "latent_h": 24, "latent_w": 42, "latent": ref_img_lat}],
            "minimax_keyframes": [{"resolved_frame_index": 0, "latent": kf_lat}],
        },
    ]]
    sigs_12 = shift_sigmas(8, 12.0)

    guider = comfy.samplers.CFGGuider(patched)
    guider.set_conds(cond, cond)
    guider.set_cfg(1.0)

    cb_shapes = []

    def preview_cb(step, x0, x, total_steps):
        assert x0.is_nested and x.is_nested, "Callback did not receive unpacked NestedTensors!"
        cb_shapes.append((tuple(x0.unbind()[0].shape), tuple(x.unbind()[0].shape)))

    out = guider.sample(noise, latent, sampler, sigs_12, callback=preview_cb, disable_pbar=True, seed=42)
    out_vid, out_aud = out.unbind()
    assert tuple(out_vid.shape) == (1, 24, 5, 48, 84), f"B9 FAILED: output vid shape {out_vid.shape}"
    assert tuple(out_aud.shape) == (1, 32, 2, 20), f"B9 FAILED: output aud shape {out_aud.shape}"
    assert torch.isfinite(out_vid).all() and torch.isfinite(out_aud).all(), "B9 FAILED: NaN/Inf in output!"
    assert seen_video_shapes[0] == (1, 24, 5, 24, 42), f"B9 FAILED: step 0 was {seen_video_shapes[0]}"
    assert seen_video_shapes[-1] == (1, 24, 5, 48, 84), f"B9 FAILED: final step was {seen_video_shapes[-1]}"
    assert len(cb_shapes) == 8 and all(s0 == (1, 24, 5, 48, 84) and sx == (1, 24, 5, 48, 84) for s0, sx in cb_shapes), (
        f"B9 FAILED: callback shapes mismatch: {cb_shapes}"
    )
    # Verify C2S attention override actually ran on late full-res steps without crashing
    c2s_state = patched.model_options["transformer_options"]["c2s_state"]
    assert c2s_state.get("last_window") is not None, "B9 FAILED: C2S sparse attention never executed!"
    assert any(len(iv) == 2 for iv in seen_pdd_intervals), "B9 FAILED: PDD sample_sigmas alignment not applied!"
    # B13: Verify coarse RoPE spatial midpoint matches full-res RoPE midpoint to < 1e-6 (eliminates +16px shift!)
    full_mid_h, full_mid_w = seen_video_rope_mids[-1]
    max_rope_drift = max(
        max(abs(mh - full_mid_h), abs(mw - full_mid_w))
        for mh, mw in seen_video_rope_mids
    )
    assert max_rope_drift < 1e-6, f"B13 FAILED: coarse RoPE midpoint drifted by {max_rope_drift:.6f}!"
    print(
        f"[PASS] B9+B13 (Real ComfyUI 0.49 MiniMaxH3 PDD-32 + refs + keyframes + preview cb + RoPE drift={max_rope_drift:.1e}): "
        f"{[f'{s[3]}x{s[4]}' for s in seen_video_shapes]} | last_backend={c2s_state.get('last_backend')} win={c2s_state.get('last_window')}"
    )


def main():
    print("=" * 72)
    print("ComfyUI-C2S-Diffusion v7 — Debug & Evaluation Suite")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"PyTorch: {torch.__version__} | Device: {gpu_name}")
    print(
        f"Kernels: spark_attn={HAS_SPARK_ATTN} | flash_attn={HAS_FLASH_ATTN} | "
        f"natten_na3d={HAS_NATTEN_3D} | natten_na3d_lse={HAS_NATTEN_3D_LSE} | flex_attn={HAS_FLEX_ATTN}"
    )

    cfg_node = pkg.NODE_CLASS_MAPPINGS["C2SConfigNode"]()
    patch_node = pkg.NODE_CLASS_MAPPINGS["C2SModelPatcher"]()
    samp_node = pkg.NODE_CLASS_MAPPINGS["C2SSamplerNode"]()
    preview_node = pkg.NODE_CLASS_MAPPINGS["C2SSchedulePreview"]()

    # 2. Regression check B1: KSAMPLER injects extra_args["denoise_mask"] = None
    cfg_omni = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step — Fast (2 full-res)",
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
    out_b1 = sample_c2s(
        m_b1, MockNestedTensor([vid, aud]), sigs_12,
        extra_args={"denoise_mask": None},
        disable=True, c2s_config=cfg_omni, ode_solver="euler",
    )
    assert m_b1.vid_shapes[0] == (1, 24, 10, 24, 42), f"B1 FAILED: step 0 shape was {m_b1.vid_shapes[0]}"
    assert m_b1.vid_shapes[-1] == (1, 24, 10, 48, 84), f"B1 FAILED: final step shape was {m_b1.vid_shapes[-1]}"
    assert out_b1.unbind()[0].shape == vid.shape and out_b1.unbind()[1].shape == aud.shape
    print(f"[PASS] B1 (coarse active with denoise_mask=None): {[f'{s[3]}x{s[4]}' for s in m_b1.vid_shapes]}")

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
    dense_ref = F.scaled_dot_product_attention(q, k, v)
    stats = {}
    sp_out = c2s_video_sparse_attention(
        q, k, v, t_tok, h_tok, w_tok, n_cond, win_tm=2, win_sp=4,
        backend="sdpa", cond_pos="prefix", stats_out=stats,
    )
    assert torch.allclose(dense_ref, sp_out, atol=1e-5)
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

    # 6. Regression check B7: use_preset_hyperparams=False & Custom (Manual Sliders) honor sliders while keeping fitted H3 spectrum
    cfg_custom_sliders = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step — Quality (4 full-res)",
        use_preset_hyperparams=False,
        delta=0.0002, eta=0.55,
        min_spatial_scale=0.75, min_temporal_scale=1.0,
        stage_mode="continuous", enable_coarse=True, enable_sparse=True,
        attention_backend="auto", vsa_mode="auto_defer",
        use_timestep_alignment=True, debug_log=False,
    )[0]
    assert abs(cfg_custom_sliders.delta - 0.0002) < 1e-6 and abs(cfg_custom_sliders.min_spatial_scale - 0.75) < 1e-6
    assert abs(cfg_custom_sliders.A_sp - 48.016) < 1e-3, "B7 FAILED: use_preset_hyperparams=False lost preset spectrum!"
    cfg_custom_preset = cfg_node.create_config(
        preset="Custom (Manual Sliders)",
        use_preset_hyperparams=True,
        delta=0.0002, eta=0.55,
        min_spatial_scale=0.75, min_temporal_scale=1.0,
        stage_mode="continuous", enable_coarse=True, enable_sparse=True,
        attention_backend="auto", vsa_mode="auto_defer",
        use_timestep_alignment=True, debug_log=False,
    )[0]
    assert abs(cfg_custom_preset.delta - 0.0002) < 1e-6 and abs(cfg_custom_preset.A_sp - 48.016) < 1e-3
    print("[PASS] B7 (use_preset_hyperparams=False & Custom honor sliders while keeping fitted H3 spectrum)")

    # 7. Regression check B8: ComfyUI 0.49 flat-packed 3D latent [1, 1, N] with latent_shapes
    vid_1080 = torch.randn(1, 24, 4, 68, 120)
    aud_1080 = torch.randn(1, 32, 2, 207)
    flat_x, flat_shapes = pack_flat_latent([vid_1080, aud_1080])
    assert flat_x.ndim == 3 and flat_x.shape[:2] == (1, 1)

    class DummyFlatH3:
        def __init__(self, init_shapes):
            self.model_options = {"transformer_options": {"latent_shapes": init_shapes}}
            self.seen_vid_shapes = []
            self.seen_aud_shapes = []

        def __call__(self, x_flat, sigma, **kwargs):
            cur_shapes = self.model_options["transformer_options"]["latent_shapes"]
            streams = unpack_flat_latent(x_flat, cur_shapes)
            self.seen_vid_shapes.append(tuple(streams[0].shape))
            self.seen_aud_shapes.append(tuple(streams[1].shape))
            out_flat, _ = pack_flat_latent([streams[0] * 0.5, streams[1] * 0.5])
            return out_flat

    m_b8 = DummyFlatH3(flat_shapes)
    out_b8 = sample_c2s(
        m_b8, flat_x, sigs_12,
        extra_args={"denoise_mask": None},
        disable=True, c2s_config=cfg_omni, ode_solver="euler",
    )
    assert out_b8.shape == flat_x.shape, f"B8 FAILED: output shape {out_b8.shape} != {flat_x.shape}"
    assert m_b8.seen_vid_shapes[0] == (1, 24, 4, 34, 60), f"B8 FAILED: step 0 was {m_b8.seen_vid_shapes[0]}"
    assert m_b8.seen_vid_shapes[-1] == (1, 24, 4, 68, 120), f"B8 FAILED: final step was {m_b8.seen_vid_shapes[-1]}"
    assert all(s == (1, 32, 2, 207) for s in m_b8.seen_aud_shapes), "B8 FAILED: audio shape changed!"
    assert m_b8.model_options["transformer_options"]["latent_shapes"] == flat_shapes, "B8 FAILED: latent_shapes not restored!"
    print(f"[PASS] B8 (Flat-packed [1,1,{flat_x.shape[2]}] unpacked, coarse-sampled & restored): {[f'{s[3]}x{s[4]}' for s in m_b8.seen_vid_shapes]}")

    # 8. Regression check B9: Real ComfyUI 0.49 MiniMaxH3 end-to-end integration
    run_real_comfy_h3_integration(cfg_node, patch_node, samp_node)

    # 9. Regression check B10: CUDA flex_attn_3d numerical parity against chunked_sdpa_3d
    if device.type == "cuda" and HAS_FLEX_ATTN:
        qt = torch.randn(1, 4, 128 + 2 * 12 * 16, 128, device=device, dtype=torch.bfloat16)
        kt = torch.randn_like(qt)
        vt = torch.randn_like(qt)
        st_flex, st_sdpa = {}, {}
        out_flex = c2s_video_sparse_attention(
            qt, kt, vt, 2, 12, 16, 128, win_tm=2, win_sp=6,
            backend="flex_attn", cond_pos="prefix", stats_out=st_flex,
        )
        out_sdpa = c2s_video_sparse_attention(
            qt, kt, vt, 2, 12, 16, 128, win_tm=2, win_sp=6,
            backend="sdpa", cond_pos="prefix", stats_out=st_sdpa,
        )
        max_err = (out_flex.float() - out_sdpa.float()).abs().max().item()
        assert st_flex.get("last_backend") == "c2s_sparse(flex3d)", f"B10 FAILED: backend was {st_flex}"
        assert max_err < 3e-2, f"B10 FAILED: flex_attn_3d max_err={max_err:.4f}"
        print(f"[PASS] B10 (CUDA c2s_sparse(flex3d) exact parity vs sdpa3d: max_err={max_err:.5f})")

    # 9b. Regression check B11: CUDA comfy_kitchen Spark-Attn backend
    if device.type == "cuda" and HAS_SPARK_ATTN:
        qs = torch.randn(1, 4, 128 + 4 * 12 * 16, 128, device=device, dtype=torch.bfloat16)
        ks = torch.randn_like(qs)
        vs = torch.randn_like(qs)
        st_spark = {}
        out_spark = c2s_video_sparse_attention(
            qs, ks, vs, 4, 12, 16, 128, win_tm=4, win_sp=6,
            backend="spark_attn", cond_pos="prefix", stats_out=st_spark,
        )
        assert st_spark.get("last_backend") == "c2s_sparse(spark)", f"B11 FAILED: backend was {st_spark}"
        assert out_spark.shape == qs.shape and torch.isfinite(out_spark).all(), "B11 FAILED: invalid spark output"
        print(f"[PASS] B11 (CUDA c2s_sparse(spark) via comfy_kitchen.sol_attn verified: shape={tuple(out_spark.shape)})")

    # 9c. Regression check B12: Orthonormal DCT-II zero spatial shift, zero wrap-around ringing, zero temporal leakage
    from ComfyUI_C2S_Diffusion.c2s.spectral_ops import spectral_noise_expansion, spectral_upsample_preview
    n1, n2 = 34, 68
    pos1 = (torch.arange(n1, dtype=torch.float32) + 0.5) / n1
    pos2 = (torch.arange(n2, dtype=torch.float32) + 0.5) / n2
    blob = torch.exp(-0.5 * ((pos1 - 0.5) / 0.1) ** 2).view(1, 1, 1, n1, 1).expand(1, 1, 2, n1, 60).clone()
    blob_up = spectral_upsample_preview(blob, 2, n2, 120)
    prof = blob_up[0, 0, 0, :, 60]
    shift_px = abs(((pos2 * prof).sum() / prof.sum() - 0.5).item()) * 1088.0
    assert shift_px < 1e-2, f"B12 FAILED: spatial shift was {shift_px:.4f} px!"
    # Ramp (dark roof -> bright bottom) border ringing check
    ramp = (pos1 * 2.0 - 1.0).view(1, 1, 1, n1, 1).expand(1, 1, 2, n1, 60).clone()
    ramp_up = spectral_upsample_preview(ramp, 2, n2, 120)
    ramp_true = (pos2 * 2.0 - 1.0)
    ramp_err = (ramp_up[0, 0, 0, :, 30] - ramp_true).abs().max().item()
    assert ramp_err < 0.02, f"B12 FAILED: boundary ringing err={ramp_err:.4f}!"
    # Zero cross-frame leakage when target_t == cur_t
    ramp_mod = ramp.clone()
    ramp_mod[:, :, 0] += 100.0
    ramp_mod_up = spectral_upsample_preview(ramp_mod, 2, n2, 120)
    frame1_diff = (ramp_mod_up[:, :, 1] - ramp_up[:, :, 1]).abs().max().item()
    assert frame1_diff < 1e-6, f"B12 FAILED: temporal leakage across locked T: {frame1_diff}"
    # White Gaussian noise preservation under spectral_noise_expansion
    gen = torch.Generator().manual_seed(123)
    x_noise = 0.15 * torch.full((1, 24, 5, 34, 60), 2.0) + 0.85 * torch.randn((1, 24, 5, 34, 60), generator=gen)
    x_exp, t_al = spectral_noise_expansion(x_noise, 5, 68, 120, t=0.85, use_timestep_alignment=True, generator=gen)
    rem_noise = (x_exp - (1.0 - t_al) * 2.0) / t_al
    assert abs(rem_noise.mean().item()) < 0.03 and abs(rem_noise.std().item() - 1.0) < 0.03, (
        f"B12 FAILED: expanded noise mean={rem_noise.mean().item():.4f} std={rem_noise.std().item():.4f}"
    )
    print(f"[PASS] B12 (Orthonormal DCT-II: shift={shift_px:.6f}px, border_ringing={ramp_err:.5f}, temporal_leak={frame1_diff:.1e}, noise_std={rem_noise.std().item():.4f})")

    # 9d. Regression check B14: New 1-NFE solvers (er_sde, gradient_estimation, dpmpp_2m) with C2S coarse expansion
    for solver_name in ("er_sde", "gradient_estimation", "dpmpp_2m"):
        m_s = DummyH3()
        out_s1 = sample_c2s(
            m_s, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
            extra_args={"denoise_mask": None, "seed": 777},
            disable=True, c2s_config=cfg_omni, ode_solver=solver_name,
            er_sde_noise=1.0, er_sde_max_stage=3, ge_gamma=2.0,
        )
        ov, oa = out_s1.unbind()
        assert ov.shape == vid.shape and oa.shape == aud.shape, f"B14 FAILED ({solver_name}): shape mismatch"
        assert torch.isfinite(ov).all() and torch.isfinite(oa).all(), f"B14 FAILED ({solver_name}): NaN/Inf!"
        assert m_s.vid_shapes[0] == (1, 24, 10, 24, 42) and m_s.vid_shapes[-1] == (1, 24, 10, 48, 84)
        # Verify exact reproducibility on same seed for stochastic er_sde
        if solver_name == "er_sde":
            m_s2 = DummyH3()
            out_s2 = sample_c2s(
                m_s2, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
                extra_args={"denoise_mask": None, "seed": 777},
                disable=True, c2s_config=cfg_omni, ode_solver="er_sde",
                er_sde_noise=1.0, er_sde_max_stage=3,
            )
            assert torch.equal(ov, out_s2.unbind()[0]), "B14 FAILED: er_sde not deterministic for same seed!"
    print("[PASS] B14 (er_sde, gradient_estimation, dpmpp_2m verified with C2S coarse expansion & seed reproducibility)")

    # 9e. Regression check B15: C2SPDD32SchedulerNode exact-knot landing on ComfyUI pdd_grid(32, 12.0) + er_sde taper
    from ComfyUI_C2S_Diffusion.c2s.schedule import build_pdd32_sigmas
    from ComfyUI_C2S_Diffusion.nodes import C2SPDD32SchedulerNode
    pdd_node = C2SPDD32SchedulerNode()
    pdd32_ref = [float((12.0 * (k / 32.0)) / (1.0 + 11.0 * (k / 32.0))) for k in range(32, -1, -1)]
    for mode in ("pdd32_detail_tail", "pdd32_extra_coarse", "pdd32_uniform"):
        for st in (4, 6, 8, 10, 12, 16):
            sigs_m, knots = build_pdd32_sigmas(st, shift=12.0, mode=mode, pdd_steps=32, denoise=1.0)
            assert len(sigs_m) == st + 1 and knots is not None and len(knots) == st + 1
            assert all(sigs_m[j] > sigs_m[j + 1] for j in range(st)), f"B15 FAILED: non-monotonic {mode}/{st}"
            max_snap_err = max(min(abs(float(s) - g) for g in pdd32_ref) for s in sigs_m)
            assert max_snap_err < 1e-6, f"B15 FAILED: {mode}/{st} off PDD-32 grid by {max_snap_err}"
    # Verify denoise < 1.0 & dense_flow_beta
    sigs_v2v, _ = build_pdd32_sigmas(4, shift=12.0, mode="pdd32_detail_tail", pdd_steps=32, denoise=0.5)
    assert len(sigs_v2v) == 5 and float(sigs_v2v[0]) < 1.0 and float(sigs_v2v[-1]) == 0.0
    sigs_dense, _ = build_pdd32_sigmas(25, shift=12.0, mode="dense_flow_beta")
    assert len(sigs_dense) == 26 and all(sigs_dense[j] > sigs_dense[j + 1] for j in range(25))
    # Verify er_sde_noise_end taper executes cleanly and differs from constant s_noise
    m_t1, m_t2 = DummyH3(), DummyH3()
    o_const = sample_c2s(
        m_t1, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
        extra_args={"denoise_mask": None, "seed": 777}, disable=True,
        c2s_config=cfg_omni, ode_solver="er_sde", er_sde_noise=0.8, er_sde_noise_end=-1.0, er_sde_max_stage=2,
    )
    o_taper = sample_c2s(
        m_t2, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
        extra_args={"denoise_mask": None, "seed": 777}, disable=True,
        c2s_config=cfg_omni, ode_solver="er_sde", er_sde_noise=0.8, er_sde_noise_end=0.0, er_sde_max_stage=2,
    )
    assert torch.isfinite(o_taper.unbind()[0]).all() and not torch.equal(o_const.unbind()[0], o_taper.unbind()[0])
    # Verify variance-preserving ER-SDE taper keeps std(x_t) == sigma_t (zero under-noising!)
    from ComfyUI_C2S_Diffusion.c2s.sampler import _er_sde_step
    x_var = torch.randn(1, 24, 8, 16, 16)
    z_zero = torch.zeros_like(x_var)
    sigs_v = [float(s) for s in sigs_12]
    for si in range(len(sigs_v) - 2):
        frac = si / max(1, len(sigs_v) - 3)
        sn = 0.8 + (0.0 - 0.8) * frac
        x_var, _, _ = _er_sde_step(
            x_var, z_zero, sigs_v[si], sigs_v[si + 1], True,
            None, None, None, None, 1, sn, 900 + si,
        )
        ratio_std = float(x_var.std().item()) / sigs_v[si + 1]
        assert abs(ratio_std - 1.0) < 0.03, f"B15 FAILED: ER-SDE taper variance drift at step {si}: std/sigma={ratio_std:.4f}"
    # Verify node auto-reads shift from model_options
    dummy_m = type("DM", (), {"model_options": {"transformer_options": {"minimax_h3_sigma_shift_video": 12.0}}})()
    (node_sigs,) = pdd_node.get_sigmas(dummy_m, "pdd32_detail_tail", 8)
    assert len(node_sigs) == 9 and abs(float(node_sigs[-2]) - 12.0 * (2 / 32) / (1 + 11 * (2 / 32))) < 1e-6
    print("[PASS] B15 (C2SPDD32SchedulerNode exact PDD-32 knots across 4-16 steps + denoise + er_sde noise taper)")

    # 9f. Regression check B16: fast_noncausal_iter_decode exact parity vs NonCausalViT3DDecoder + NVENC MP4 & metadata round-trip
    import json as _json, subprocess as _sp, tempfile as _tf
    from comfy.ldm.minimax.vae import NonCausalViT3DDecoder, MiniMaxH3VideoVAE
    from ComfyUI_C2S_Diffusion.c2s.fast_vae import fast_noncausal_iter_decode, fast_decode_and_stream_save
    tiny_dec = NonCausalViT3DDecoder(
        patch_size=4, patch_size_t=4, in_channels=8, out_channels=3,
        num_layers=2, heads=2, dim_head=32, window=4, block=5, time_shift=2, frames_to_trim=3,
    ).eval()
    for p_param in tiny_dec.parameters():
        torch.nn.init.normal_(p_param, mean=0.0, std=0.05)
    z_tiny = torch.randn(1, 8, 7, 6, 8)
    with torch.no_grad():
        ref_parts = [part for _, part in tiny_dec.iter_decode(z_tiny)]
        fast_parts = [part for _, part in fast_noncausal_iter_decode(tiny_dec, z_tiny)]
    assert len(ref_parts) == len(fast_parts) == 2
    max_vae_diff = max((a - b).abs().max().item() for a, b in zip(ref_parts, fast_parts))
    assert max_vae_diff < 1e-5, f"B16 FAILED: fast_noncausal_iter_decode diff={max_vae_diff}"
    # End-to-end streaming MP4 save + audio mux + ComfyUI JSON metadata round-trip
    class TinySolVAEWrap:
        def __init__(self, dec):
            self.device = torch.device("cpu")
            self.vae_dtype = torch.float32
            self.first_stage_model = type("FSM", (), {
                "noncausal": True,
                "decoder": dec,
                "latents_mean": torch.zeros(8),
                "latents_std": torch.ones(8),
                "pixel_mean": torch.full((1, 3, 1, 1, 1), 0.5),
                "pixel_std": torch.full((1, 3, 1, 1, 1), 0.5),
                "post_quant_conv": torch.nn.Identity(),
            })()
        def prepare_decode(self, shape):
            return 1
    test_meta = {
        "prompt": {"1": {"class_type": "C2SConfigNode", "inputs": {"note": "a=b;c#d\\e"}}},
        "workflow": {"nodes": [{"id": 159, "type": "C2SConfigNode"}]},
    }
    test_audio = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
    with _tf.TemporaryDirectory() as td:
        mp4_path = os.path.join(td, "test_fast_vae.mp4")
        res_info = fast_decode_and_stream_save(
            samples={"samples": z_tiny},
            vae=TinySolVAEWrap(tiny_dec),
            out_path=mp4_path,
            fps=24.0,
            audio=test_audio,
            codec="libx264",
            quality_crf=18,
            metadata=test_meta,
            debug_log=False,
        )
        assert res_info["fast_sol_path"] and res_info["frames"] == 22 and res_info["width"] == 32 and res_info["height"] == 24
        probe = _json.loads(_sp.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", mp4_path],
            capture_output=True, text=True, check=True,
        ).stdout)
        tags = probe["format"].get("tags", {})
        assert _json.loads(tags["prompt"]) == test_meta["prompt"], "B16 FAILED: prompt metadata round-trip mismatch"
        assert _json.loads(tags["workflow"]) == test_meta["workflow"], "B16 FAILED: workflow metadata round-trip mismatch"
        stream_types = {s["codec_type"] for s in probe["streams"]}
        assert stream_types == {"video", "audio"}, f"B16 FAILED: expected video+audio streams, got {stream_types}"
    print(f"[PASS] B16 (C2SFastH3VAEDecodeSave bit-exact Sol parity diff={max_vae_diff:.2e} + MP4/audio/metadata round-trip)")

    # 9g. Regression check B17: C2SH3DeRopeSave fast_pixel_burst (shot-cut safe, t%5 phase-safe burst encode, collar denoise_mask) + non-derope pass-through
    import numpy as np
    from ComfyUI_C2S_Diffusion.c2s.derope import (
        detect_pixel_shot_cuts,
        compute_pixel_burst_plan,
        compute_latent_jerk_hold_map,
        _stretch_audio_latent_to_holds,
        derope_and_stream_save,
    )
    # Synthetic 2-shot 124f video: Shot 1 [0:50) dark blue calm; hard cut at frame 50; Shot 2 [50:124) bright orange with fast burst @ 72..92
    f_syn = np.zeros((124, 36, 64, 3), dtype=np.uint8)
    f_syn[:50, :, :, 2] = 40
    f_syn[50:, :, :, 0] = 210
    f_syn[50:, :, :, 1] = 120
    for fi in range(72, 92):
        x0 = ((fi - 72) * 5) % 48
        f_syn[fi, 8:28, x0:x0 + 16, :] = 255
    cuts_syn = detect_pixel_shot_cuts(f_syn)
    assert cuts_syn == [50], f"B17 FAILED: expected cut [50], got {cuts_syn}"
    z_syn = torch.zeros(1, 24, 37, 4, 4)
    for t_i in range(21, 28):
        z_syn[:, :, t_i] = ((-1) ** t_i) * 5.0
    pplan = compute_pixel_burst_plan(f_syn, z_syn, q=0.75, d_max=3, bridge=6, max_dilation=1.8, max_burst_tokens=17)
    assert not pplan["skipped"], f"B17 FAILED: pixel burst skipped ({pplan})"
    assert pplan["f0"] >= 50 and pplan["f1"] <= 124, f"B17 FAILED: burst crossed shot cut! {pplan['f0']}:{pplan['f1']}"
    assert pplan["f_win"] == 56 and (pplan["f_dil"] - 5) % 17 == 0 and pplan["f_dil"] > 56
    assert pplan["c_left_tok"] == 2 and pplan["c_right_tok"] == 2
    # Verify calm scene auto-skips in both planners
    f_calm = np.full((124, 36, 64, 3), 100, dtype=np.uint8)
    z_calm = torch.linspace(0.0, 1.0, 37).view(1, 1, 37, 1, 1).expand(1, 24, 37, 4, 4).clone()
    assert compute_pixel_burst_plan(f_calm, z_calm)["skipped"], "B17 FAILED: calm scene not skipped in fast_pixel_burst"
    _, _, calm_info = compute_latent_jerk_hold_map(z_calm, n_frames=124)
    assert calm_info["skipped"], "B17 FAILED: calm scene not skipped in full_pixel_v2v"
    # Verify audio stretch onto held clock
    aud_str = _stretch_audio_latent_to_holds(torch.randn(1, 32, 2, 207), pplan["holds"], pplan["f_dil"], 24.0)
    assert aud_str.shape == (1, 32, 2, int(round(pplan["f_dil"] / 24.0 * 40.0)))
    # End-to-end real ComfyUI MiniMaxH3 PDD-32 + CFGGuider + shot-cut-safe fast_pixel_burst & bit-exact enable_derope=False pass-through
    import comfy.supported_models, comfy.model_patcher, comfy.nested_tensor, comfy.samplers
    mcfg_dr = comfy.supported_models.MiniMaxH3({
        "image_model": "minimax_h3", "in_channels": 24, "out_channels": 24,
        "hidden_size": 64, "num_heads": 4, "depth": 2, "text_dim": 64,
        "audio_channels": 32, "audio_time_factor": 4, "pdd_steps": 32,
    })
    m_dr = mcfg_dr.get_model({}, device=torch.device("cpu"))
    for prm in m_dr.parameters():
        torch.nn.init.normal_(prm, 0.0, 0.02)
    p_dr = comfy.model_patcher.ModelPatcher(m_dr, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    c2s_dr_cfg = cfg_node.create_config(
        preset="FastH3 OmniRef 8-Step — Ultra-Clean (0.65x floor)",
        use_preset_hyperparams=True, delta=1e-4, eta=0.25, min_spatial_scale=0.65, min_temporal_scale=1.0,
        stage_mode="continuous", enable_coarse=True, enable_sparse=True, attention_backend="auto",
        vsa_mode="auto_defer", use_timestep_alignment=True, debug_log=False,
    )[0]
    (patched_dr,) = patch_node.patch_model(p_dr, c2s_dr_cfg)
    g_dr = comfy.samplers.CFGGuider(patched_dr)
    cond_dr = [[torch.randn(1, 4, 64), {}]]
    g_dr.set_conds(cond_dr, cond_dr)
    g_dr.set_cfg(1.0)
    tiny_sol_24 = NonCausalViT3DDecoder(
        patch_size=4, patch_size_t=4, in_channels=24, out_channels=3,
        num_layers=1, heads=2, dim_head=32, window=4, block=5, time_shift=2, frames_to_trim=3,
    ).eval()
    class TinyDRSolVAE:
        device = torch.device("cpu")
        vae_dtype = torch.float32
        encoded_frames = []
        first_stage_model = type("FSM", (), {
            "noncausal": True, "encoder": True, "decoder": tiny_sol_24,
            "latents_mean": torch.zeros(24), "latents_std": torch.ones(24),
            "pixel_mean": torch.full((1, 3, 1, 1, 1), 0.5), "pixel_std": torch.full((1, 3, 1, 1, 1), 0.5),
            "post_quant_conv": torch.nn.Identity(),
            "decode_output_shape": lambda self, sh: (sh[0], 3, sh[2] * 4 - 3 * -(-sh[2] // 5), sh[3] * 4, sh[4] * 4),
        })()
        def prepare_decode(self, shape): return 1
        def encode(self, frames):
            f_n = int(frames.shape[0])
            self.encoded_frames.append(f_n)
            t_lat = max(2, (f_n - 5) // 17 * 5 + 2)
            return torch.zeros(1, 24, t_lat, int(frames.shape[1]) // 4, int(frames.shape[2]) // 4)
    z_v22 = torch.zeros(1, 24, 22, 4, 4)
    for t_i in range(8, 14):
        z_v22[:, :, t_i] = ((-1) ** t_i) * 6.0
    z_a22 = torch.zeros(1, 32, 2, 122)
    with _tf.TemporaryDirectory() as td:
        vae_fast = TinyDRSolVAE()
        vae_fast.encoded_frames = []
        fpb_mp4 = os.path.join(td, "derope_fast_pixel_burst.mp4")
        fpb_info, fpb_rep = derope_and_stream_save(
            samples={"samples": comfy.nested_tensor.NestedTensor([z_v22, z_a22])},
            guider=g_dr, model=patched_dr, vae=vae_fast,
            out_path=fpb_mp4, enable_derope=True, fps=24.0, seed=42,
            steps=6, inject=0.45, schedule_mode="pdd32_detail_tail", pass2_solver="euler",
            q=0.75, d_max=3, bridge=4, max_dilation=1.8, derope_mode="fast_pixel_burst", max_burst_tokens=12,
            codec="libx264", debug_log=False,
        )
        assert len(vae_fast.encoded_frames) == 1 and vae_fast.encoded_frames[0] == fpb_info["dilated_frames"]
        assert fpb_info["frames"] == 73 and (fpb_info["dilated_frames"] - 5) % 17 == 0, f"B17 FPB FAILED: {fpb_info}"
        off_mp4 = os.path.join(td, "derope_off.mp4")
        vae_off = TinyDRSolVAE()
        vae_off.encoded_frames = []
        off_info, _ = derope_and_stream_save(
            samples={"samples": comfy.nested_tensor.NestedTensor([z_v22, z_a22])},
            guider=g_dr, model=patched_dr, vae=vae_off,
            out_path=off_mp4, enable_derope=False, fps=24.0, codec="libx264", debug_log=False,
        )
        assert len(vae_off.encoded_frames) == 0 and off_info["frames"] == 73 and off_info["fast_sol_path"], f"B17 OFF FAILED: {off_info}"
    print(f"[PASS] B17 (C2SH3DeRopeSave fast_pixel_burst shot-cut-safe + t%5 phase-safe burst encode + non-derope pass-through: {fpb_rep})")

    # 9h. Regression check B18: ge_gamma_end taper + C2SFastH3Pipeline (All-in-One) across all 11 profiles
    from ComfyUI_C2S_Diffusion.nodes import C2SFastH3Pipeline, PIPELINE_PROFILES
    from ComfyUI_C2S_Diffusion.c2s.schedule import C2SConfig
    m_ge1, m_ge2 = DummyH3(), DummyH3()
    o_ge_const = sample_c2s(
        m_ge1, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
        extra_args={"denoise_mask": None, "seed": 555}, disable=True,
        c2s_config=cfg_omni, ode_solver="gradient_estimation", ge_gamma=2.0, ge_gamma_end=-1.0,
    )
    o_ge_taper = sample_c2s(
        m_ge2, MockNestedTensor([vid.clone(), aud.clone()]), sigs_12,
        extra_args={"denoise_mask": None, "seed": 555}, disable=True,
        c2s_config=cfg_omni, ode_solver="gradient_estimation", ge_gamma=2.0, ge_gamma_end=1.0,
    )
    assert torch.isfinite(o_ge_taper.unbind()[0]).all() and not torch.equal(o_ge_const.unbind()[0], o_ge_taper.unbind()[0])
    pipe_node = C2SFastH3Pipeline()
    for prof_name, prof_spec in PIPELINE_PROFILES.items():
        pm, psigs, psamp, pcfg = pipe_node.build_pipeline(
            model=p_dr, profile=prof_name, steps_override=0, debug_log=False
        )
        expected_st = int(prof_spec.get("steps", 8))
        assert len(psigs) == expected_st + 1, f"B18 FAILED: {prof_name} sigmas len {len(psigs)} != {expected_st + 1}"
        assert psamp is not None and isinstance(pcfg, C2SConfig)
        if prof_spec:
            assert pcfg.enable_coarse == bool(prof_spec["enable_coarse"]), f"B18 FAILED: {prof_name} coarse mismatch"
    # Test steps_override and actual end-to-end sample call with C2SFastH3Pipeline outputs!
    pm_ov, psigs_ov, psamp_ov, _ = pipe_node.build_pipeline(
        model=p_dr,
        profile="Cinema Action — High Motion & Clean Static (10 steps)",
        steps_override=4,
        debug_log=False,
    )
    assert len(psigs_ov) == 5, f"B18 FAILED: steps_override=4 gave {len(psigs_ov)} sigmas"
    g_pipe = comfy.samplers.CFGGuider(pm_ov)
    g_pipe.set_conds(cond_dr, cond_dr)
    g_pipe.set_cfg(1.0)
    z_pipe = comfy.nested_tensor.NestedTensor([torch.zeros(1, 24, 7, 8, 8), torch.zeros(1, 32, 2, 37)])
    noise_pipe = comfy.sample.prepare_noise(z_pipe, 123, None)
    out_pipe = g_pipe.sample(noise_pipe, z_pipe, psamp_ov, psigs_ov, disable_pbar=True, seed=123)
    assert torch.isfinite(out_pipe.unbind()[0]).all(), "B18 FAILED: non-finite output from C2SFastH3Pipeline"
    print(f"[PASS] B18 (ge_gamma_end taper + C2SFastH3Pipeline all {len(PIPELINE_PROFILES)} profiles + sparse/C2S/PDD-32/sampler end-to-end)")

    # 9i. Regression check B19: C2SStressPromptSuite (10 shipped preset prompts + custom folder .txt/.json + profile_override auto-wire)
    from ComfyUI_C2S_Diffusion.nodes import C2SStressPromptSuite
    from ComfyUI_C2S_Diffusion.c2s.stress_prompts import DEFAULT_PROMPTS_DIR, list_prompt_files
    suite_node = C2SStressPromptSuite()
    shipped_files = list_prompt_files(DEFAULT_PROMPTS_DIR)
    assert len(shipped_files) == 10, f"B19 FAILED: expected 10 shipped stress prompts, got {len(shipped_files)}"
    matched_profiles = set()
    for idx in range(len(shipped_files)):
        pr_txt, rec_prof, pref, sd, dur, inf = suite_node.load_prompt("Cycle by prompt_index", "", idx, -1)
        assert len(pr_txt) > 300 and "Audio:" in pr_txt, f"B19 FAILED: prompt {idx} missing rich audio/video content"
        assert rec_prof in PIPELINE_PROFILES and rec_prof != "Custom (Advanced Overrides)", f"B19 FAILED: bad profile {rec_prof}"
        assert pref.startswith("stress_") and sd > 0 and dur >= 10.0
        matched_profiles.add(rec_prof)
    non_custom_profiles = {k for k in PIPELINE_PROFILES if k != "Custom (Advanced Overrides)"}
    assert matched_profiles == non_custom_profiles, f"B19 FAILED: uncovered profiles {non_custom_profiles - matched_profiles}"
    # Verify wiring recommended_profile -> C2SFastH3Pipeline.profile_override overrides the dropdown cleanly
    _, rec_portrait, _, _, _, _ = suite_node.load_prompt("06_portrait_talking_head_jazz_studio.txt")
    _, psigs_po, _, pcfg_po = pipe_node.build_pipeline(
        model=p_dr, profile="Speed — 4-Step Express (4 steps, Draft / Preview)",
        profile_override=rec_portrait, debug_log=False,
    )
    assert len(psigs_po) == 9 and abs(pcfg_po.min_spatial_scale - 0.65) < 1e-6, "B19 FAILED: profile_override did not apply"
    # Verify custom_folder dynamic loading (.txt plain + .json multi-prompt)
    with _tf.TemporaryDirectory() as cdir:
        with open(os.path.join(cdir, "a_plain.txt"), "w") as f:
            f.write("A quick plain user test prompt with wind and rain sounds.")
        with open(os.path.join(cdir, "b_list.json"), "w") as f:
            _json.dump([
                {"name": "fire_test", "prompt": "Volcanic lava river erupting with deep rumble.", "profile": "Organic Texture — Rain / Water / Film Grain (8 steps)", "seed": 999, "duration_sec": 12.0}
            ], f)
        p0, prof0, _, sd0, dur0, _ = suite_node.load_prompt("Cycle by prompt_index", cdir, 0, -1)
        p1, prof1, _, sd1, dur1, _ = suite_node.load_prompt("Cycle by prompt_index", cdir, 1, -1)
        assert "plain user test" in p0 and prof0 in PIPELINE_PROFILES
        assert "Volcanic lava" in p1 and "Organic Texture" in prof1 and sd1 == 999 and abs(dur1 - 12.0) < 1e-6
    print(f"[PASS] B19 (C2SStressPromptSuite all 10 preset prompts + custom folder .txt/.json + profile_override auto-wire)")

    # 10. Print FastH3 8-step schedules
    print("\n--- FastH3 OmniRef 8-Step Schedule (768x1344, Shift=12.0) ---")
    print(preview_node.preview(cfg_omni, 1344, 768, 37, 8, 12.0, 16, 2)[0])

    # 11. Attention micro-benchmark on local device (moderate size safe alongside loaded ComfyUI)
    print(f"\n--- Attention Micro-Benchmark on {gpu_name} ---")
    B_b, nh_b, t_b, h_b, w_b, nc_b, d_b = 1, 8, 8, 24, 42, 512, 128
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
