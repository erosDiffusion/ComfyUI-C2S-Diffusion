"""
ComfyUI Custom Nodes for Coarse-to-Sparse (C2S) Diffusion (arXiv:2612.10446).

Full support for MiniMax H3 / FastVideo FastH3 (8-Step V2 & OmniRef),
WAN 2.2, FLUX, and Ideogram 4.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import torch

from .c2s.schedule import (
    C2SConfig,
    LEGACY_PRESET_ALIASES,
    MODEL_PRESETS,
    PDD32_SCHEDULE_MODES,
    SPECTRUM_PRESETS,
    build_pdd32_sigmas,
    build_resolution_schedule,
    compute_sparse_window,
    fit_power_spectrum_from_latents,
)
from .c2s.sparse_attention import make_c2s_attention_override
from .c2s.spectral_ops import (
    find_visual_part,
    find_visual_shape_index,
    is_nested_latent,
    spectral_downsample,
)
from .c2s.state import C2SRuntimeState
from .c2s.sampler import sample_c2s
from .c2s.fast_vae import fast_decode_and_stream_save
from .c2s.derope import derope_and_stream_save
from .c2s.stress_prompts import DEFAULT_PROMPTS_DIR, list_prompt_files, resolve_stress_prompt

try:
    import comfy.samplers
    HAS_COMFY = True
except Exception:
    comfy = None
    HAS_COMFY = False


def _detect_fasth3_vsa_weights(model: Any) -> bool:
    """Detect whether a ComfyUI MODEL carries FastH3's trained VSA `to_gate_compress` layers."""
    try:
        inner = getattr(model, "model", model)
        diff_model = getattr(inner, "diffusion_model", inner)
        if hasattr(diff_model, "named_parameters"):
            for name, _ in diff_model.named_parameters():
                if "to_gate_compress" in name:
                    return True
        if hasattr(diff_model, "named_modules"):
            for name, _ in diff_model.named_modules():
                if "to_gate_compress" in name:
                    return True
    except Exception:
        pass
    return False


def _detect_upstream_sparse_label(model: Any, topts: Dict[str, Any]) -> Optional[str]:
    """Detect upstream ComfyUI BlockSparseAttention mode (`vsa`, `spark`, `sol`, `sla`)."""
    try:
        from comfy.patcher_extension import CallbacksMP
        if hasattr(model, "get_callbacks"):
            cbs = model.get_callbacks(CallbacksMP.ON_PREPARE_STATE, "block_sparse_attention")
            for cb in cbs or ():
                for cell in getattr(cb, "__closure__", None) or ():
                    val = cell.cell_contents
                    if hasattr(val, "vsa") and hasattr(val, "spark_attn"):
                        if val.vsa:
                            return "upstream_vsa"
                        if val.spark_attn:
                            return "upstream_spark"
                        if getattr(val, "topk_ratio", 0.0) > 0.0:
                            return "upstream_sla"
                        return "upstream_sol"
    except Exception:
        pass
    dit_replace = topts.get("patches_replace", {}).get("dit", {})
    if any(isinstance(k, tuple) and len(k) >= 1 and k[0] == "double_block" for k in dit_replace.keys()):
        return "upstream_sparse"
    return None


def _has_upstream_block_sparse_attention(model: Any, topts: Dict[str, Any]) -> bool:
    """Detect whether ComfyUI's `BlockSparseAttention` (VSA/Spark/Sol-Attn) is wired upstream."""
    return _detect_upstream_sparse_label(model, topts) is not None


def _strip_upstream_block_sparse_attention(model: Any, topts: Dict[str, Any]) -> bool:
    """
    When `vsa_mode == 'force_c2s_sparse'`, remove upstream `BlockSparseAttention`
    `double_block` patches & `ON_PREPARE_STATE` callback on the cloned ModelPatcher
    so C2S sparse attention actually runs instead of being shadowed by VSA.
    """
    removed = False
    try:
        from comfy.patcher_extension import CallbacksMP
        if hasattr(model, "get_callbacks") and model.get_callbacks(CallbacksMP.ON_PREPARE_STATE, "block_sparse_attention"):
            model.remove_callbacks_with_key(CallbacksMP.ON_PREPARE_STATE, "block_sparse_attention")
            removed = True
            dit_replace = topts.get("patches_replace", {}).get("dit", {})
            for k in list(dit_replace.keys()):
                if isinstance(k, tuple) and len(k) >= 1 and k[0] == "double_block":
                    dit_replace.pop(k, None)
    except Exception:
        pass
    return removed


def _adapt_h3_keyframes_for_coarse(
    payload: Dict[str, Any],
    cur_h: int,
    cur_w: int,
) -> Optional[Dict[str, Any]]:
    """
    If a MiniMax H3 `fl2va` payload carries video `keyframes` whose spatial grid
    differs from the current coarse `(cur_h, cur_w)`, return a shallow copy of
    `payload` with spectrally downsampled keyframe latents and refreshed
    `cond_video_latents` (and dropped cached `layout` so `_forward` rebuilds it).
    """
    keyframes = payload.get("keyframes")
    if not keyframes:
        return None
    needs_resize = False
    for kf in keyframes:
        z = kf.get("latent")
        if z is not None and z.ndim == 5 and (z.shape[-2] != cur_h or z.shape[-1] != cur_w):
            needs_resize = True
            break
    if not needs_resize:
        return None

    new_kfs = []
    for kf in keyframes:
        z = kf.get("latent")
        if z is not None and z.ndim == 5 and (z.shape[-2] != cur_h or z.shape[-1] != cur_w):
            z_c = spectral_downsample(z, z.shape[2], cur_h, cur_w, preserve_amplitude=True)
            new_kfs.append({**kf, "latent": z_c})
        else:
            new_kfs.append(kf)

    refs = payload.get("refs") or []
    new_payload = {k: v for k, v in payload.items() if k != "layout"}
    new_payload["keyframes"] = new_kfs
    new_payload["cond_video_latents"] = (
        [kf["latent"] for kf in new_kfs if kf.get("latent") is not None]
        + [r["latent"] for r in refs if "latent" in r]
    )
    return new_payload


def _build_aligned_h3_coarse_layout(
    payload: Dict[str, Any],
    text_len: int,
    latent_t: int,
    cur_h: int,
    cur_w: int,
    full_h: int,
    full_w: int,
    audio_t: int,
    cache: Dict[Any, Any],
) -> Optional[Any]:
    """
    Build a MiniMax H3 `PackedLayout` for coarse `(cur_h, cur_w)` whose spatial
    RoPE `(h, w)` coordinates are center-aligned and aspect-locked to the target
    full resolution `(full_h, full_w)`.

    Stock `PackedLayout` uses `endpoint=False` (`arange(n) / n`), which shifts a
    0.5x coarse grid by +16 px in both H and W relative to full-res `ref_img` and
    late full-res steps, causing double-exposed/shifted ghost edges on static
    objects. Mapping coarse patch `i` to:
        u_i = (i + 0.5) / n_cur - 0.5 / n_full
    places every 0.5x coarse patch at the exact midpoint of its 2x2 full-res
    patches (0.0000 px shift) and preserves the exact full-res aspect ratio on
    all intermediate resolutions.
    """
    lat_h = (cur_h + 1) // 2 * 2
    lat_w = (cur_w + 1) // 2 * 2
    full_lh = (full_h + 1) // 2 * 2
    full_lw = (full_w + 1) // 2 * 2
    if lat_h == full_lh and lat_w == full_lw:
        return None

    keyframes = payload.get("keyframes")
    refs = payload.get("refs")
    cache_key = (
        text_len, latent_t, lat_h, lat_w, full_lh, full_lw, audio_t,
        len(keyframes) if keyframes else 0,
        len(refs) if refs else 0,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        from comfy.ldm.minimax.model import PackedLayout
    except Exception:
        return None

    layout = PackedLayout(
        text_len, latent_t, lat_h, lat_w, audio_t,
        keyframes=keyframes, refs=refs,
    )

    full_area = math.sqrt(full_lh * full_lw)
    full_rh = full_lh / full_area
    full_rw = full_lw / full_area
    full_nh = max(1, full_lh // 2)
    full_nw = max(1, full_lw // 2)
    cur_nh = max(1, lat_h // 2)
    cur_nw = max(1, lat_w // 2)

    uh = (torch.arange(cur_nh, dtype=torch.float64) + 0.5) / cur_nh - 0.5 / full_nh
    uw = (torch.arange(cur_nw, dtype=torch.float64) + 0.5) / cur_nw - 0.5 / full_nw
    ah = (uh * full_rh + (1.0 - full_rh) / 2.0) * 32.0
    aw = (uw * full_rw + (1.0 - full_rw) / 2.0) * 32.0

    hh, ww = torch.meshgrid(ah, aw, indexing="ij")
    aligned_frame = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)
    frame_rows = aligned_frame.shape[0]

    pos = layout.position_ids.clone()
    for a, b, kind in layout.segments:
        n_rows = b - a
        if kind in ("video", "cond") and n_rows > 0 and (n_rows % frame_rows == 0):
            n_frames = n_rows // frame_rows
            pos[a:b, 1:] = aligned_frame.repeat(n_frames, 1)
        elif kind in ("audio", "cond_audio") and n_rows > 0 and (n_rows % 2 == 0):
            half = n_rows // 2
            pos[a:a + half, 2] = float(aw[0])
            pos[a + half:b, 2] = float(aw[-1])
    layout.position_ids = pos

    if len(cache) >= 8:
        cache.clear()
    cache[cache_key] = layout
    return layout


class C2SConfigNode:
    DESCRIPTION = (
        "Configures Coarse-to-Sparse (C2S) Diffusion (arXiv:2612.10446): runs early denoising steps "
        "on a coarse latent grid with Orthonormal DCT-II spectral noise expansion + timestep alignment, "
        "then localizes self-attention late in denoising according to the model's power spectrum."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (
                    list(MODEL_PRESETS.keys()),
                    {
                        "default": "FastH3 OmniRef 8-Step — Quality (4 full-res)",
                        "tooltip": (
                            "Choose a ready-to-use FastH3 / MiniMax H3 schedule, or pick 'Custom (Manual Sliders)' "
                            "(or disable use_preset_hyperparams in Advanced) to tune delta/eta/scales manually:\n"
                            "- Quality (4 full-res): ~1.53x faster at 1080p, cleanest static backgrounds (recommended).\n"
                            "- Balanced (3 full-res): ~1.77x faster at 1080p.\n"
                            "- Fast (2 full-res): ~2.00x faster at 1080p (best for drafts / 16-25 steps).\n"
                            "- Ultra-Clean (0.65x floor): keeps coarse grid >= 700p (~1.46x faster).\n"
                            "- Custom (Manual Sliders): uses your manual sliders while keeping the fitted H3 spectrum."
                        ),
                    },
                ),
                "use_preset_hyperparams": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": (
                            "When enabled (and preset is not 'Custom (Manual Sliders)'), uses the preset's calibrated "
                            "delta, eta, min_spatial_scale, min_temporal_scale, and spatial_align. "
                            "Disable this to override those sliders while keeping the selected preset's fitted spectrum."
                        ),
                    },
                ),
                "delta": (
                    "FLOAT",
                    {
                        "default": 0.00006,
                        "min": 0.00001,
                        "max": 0.99,
                        "step": 0.00002,
                        "round": 0.00001,
                        "advanced": True,
                        "tooltip": (
                            "[Active when use_preset_hyperparams=False or preset='Custom (Manual Sliders)'] "
                            "Spectral error tolerance (paper Eq. 5-7) controlling how long sampling stays coarse. "
                            "Smaller delta (0.00006-0.00015) = switches to full-res earlier (cleanest static backgrounds); "
                            "larger delta (0.0003+) = stays coarse longer (faster, risk of static ghosting if > 0.0003 at 1080p)."
                        ),
                    },
                ),
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.001,
                        "max": 0.99,
                        "step": 0.01,
                        "round": 0.001,
                        "advanced": True,
                        "tooltip": (
                            "[Active when use_preset_hyperparams=False or preset='Custom (Manual Sliders)'] "
                            "Attention uncertainty threshold (paper Eq. 10-12) controlling late-step sparse windows. "
                            "Smaller eta = wider/denser attention windows (higher quality, slower); "
                            "larger eta = tighter/sparser windows (faster, more aggressive)."
                        ),
                    },
                ),
                "min_spatial_scale": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.125,
                        "max": 1.0,
                        "step": 0.025,
                        "advanced": True,
                        "tooltip": (
                            "[Active when use_preset_hyperparams=False or preset='Custom (Manual Sliders)'] "
                            "Minimum spatial resolution scale at the coarsest step (0.5 = half H and W = 25% tokens). "
                            "Also sets the minimum spatial sparse attention window floor. "
                            "Set to 1.0 to disable spatial coarsening."
                        ),
                    },
                ),
                "min_temporal_scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.25,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": (
                            "[Active when use_preset_hyperparams=False or preset='Custom (Manual Sliders)'] "
                            "Minimum temporal resolution scale for video models (1.0 = full temporal frames, no temporal coarsening). "
                            "Keep at 1.0 for MiniMax H3 / FastH3 to preserve audio sync and the 17k+5 frame grid."
                        ),
                    },
                ),
                "stage_mode": (
                    ["continuous", "discrete"],
                    {
                        "default": "continuous",
                        "advanced": True,
                        "tooltip": (
                            "'continuous': grows latent resolution smoothly per step from the closed-form power-law schedule (default C2S). "
                            "'discrete': snaps to fixed scale tiers (e.g. 0.5 -> 0.75 -> 1.0) for fewer resolution transitions."
                        ),
                    },
                ),
                "enable_coarse": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": (
                            "Enable progressive coarse-to-fine latent resolution sampling (main source of speedup). "
                            "Turn off to run full resolution on every step (useful for A/B baseline comparisons)."
                        ),
                    },
                ),
                "enable_sparse": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": (
                            "Enable C2S late-step sparse attention when C2S installs its own attention override. "
                            "Ignored when vsa_mode defers attention to upstream BlockSparseAttention (VSA/Spark)."
                        ),
                    },
                ),
                "attention_backend": (
                    ["auto", "spark_attn", "flash_attn", "natten", "flex_attn", "sdpa"],
                    {
                        "default": "auto",
                        "advanced": True,
                        "tooltip": (
                            "Kernel used when C2S runs its own sparse attention: "
                            "'auto' picks natten -> spark_attn (>=12k tokens) -> flex_attn -> sdpa; "
                            "'spark_attn' uses ComfyUI's compiled Spark-Attn with global block summaries driven by C2S's keep ratio; "
                            "'flex_attn' uses spatially-tiled PyTorch flex_attention 3D windows; "
                            "'natten' uses 3D NA3D (if installed); 'flash_attn' uses 1D sliding window for 2D images; 'sdpa' is chunked PyTorch fallback."
                        ),
                    },
                ),
                "vsa_mode": (
                    ["auto_defer", "force_c2s_sparse", "coarse_only"],
                    {
                        "default": "auto_defer",
                        "advanced": True,
                        "tooltip": (
                            "How C2S coexists with upstream ComfyUI BlockSparseAttention (VSA / Spark / Sol): "
                            "'auto_defer' (recommended for FastH3-VSA): keeps upstream VSA/Spark active and stacks C2S progressive coarse resolution on top; "
                            "'force_c2s_sparse': bypasses upstream BlockSparseAttention and runs C2S's own sparse attention directly (best for dense-trained models); "
                            "'coarse_only': never installs a C2S attention override."
                        ),
                    },
                ),
                "use_timestep_alignment": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": (
                            "Recalibrates the model timestep (and audio stream / PDD head interval on MiniMax H3) during "
                            "DCT-II spectral noise expansion so expanded latents stay exactly on the flow-matching manifold. "
                            "Strongly recommended, especially for distilled few-step models."
                        ),
                    },
                ),
                "debug_log": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": (
                            "Prints a per-step C2S EVAL REPORT table to the ComfyUI console showing sigma, aligned sigma, "
                            "latent TxHxW, token %, expansion flags, step latency (ms), active attention backend, and sparse window."
                        ),
                    },
                ),
            },
            "optional": {
                "A_sp_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": (
                            "Optional override for spatial power-law amplitude A_sp (P = A * |w|^(-beta)). "
                            "Leave at 0.0 to use the preset's fitted value, or wire from 'C2S Fit Power Spectrum (Latent)'."
                        ),
                    },
                ),
                "beta_sp_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": (
                            "Optional override for spatial power-law decay exponent beta_sp. "
                            "Leave at 0.0 to use the preset's fitted value."
                        ),
                    },
                ),
                "A_tm_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": (
                            "Optional override for temporal power-law amplitude A_tm (used when min_temporal_scale < 1.0). "
                            "Leave at 0.0 to use the preset's fitted value."
                        ),
                    },
                ),
                "beta_tm_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": (
                            "Optional override for temporal power-law decay exponent beta_tm. "
                            "Leave at 0.0 to use the preset's fitted value."
                        ),
                    },
                ),
                "spatial_align": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "advanced": True,
                        "tooltip": (
                            "Required latent spatial divisibility multiple (2 for 2x2 patchified DiTs like MiniMax H3, FLUX, WAN; "
                            "2 * 16x VAE = 32px pixel multiple)."
                        ),
                    },
                ),
                "cond_token_position": (
                    ["auto", "prefix", "suffix"],
                    {
                        "default": "auto",
                        "advanced": True,
                        "tooltip": (
                            "Where conditioning tokens (text, refs, keyframes, audio) sit relative to visual tokens in joint self-attention: "
                            "'auto' uses the preset default ('prefix' for MiniMax H3, FLUX, SD3, where visual tokens are last)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("C2S_CONFIG",)
    RETURN_NAMES = ("c2s_config",)
    OUTPUT_TOOLTIPS = ("C2S schedule and sparse-attention configuration passed to C2S Model Patcher and C2S Progressive Sampler.",)
    FUNCTION = "create_config"
    CATEGORY = "sampling/C2S Diffusion"

    def create_config(
        self,
        preset: str,
        use_preset_hyperparams: bool,
        delta: float,
        eta: float,
        min_spatial_scale: float,
        min_temporal_scale: float,
        stage_mode: str,
        enable_coarse: bool,
        enable_sparse: bool,
        attention_backend: str,
        vsa_mode: str,
        use_timestep_alignment: bool,
        debug_log: bool,
        A_sp_override: float = 0.0,
        beta_sp_override: float = 0.0,
        A_tm_override: float = 0.0,
        beta_tm_override: float = 0.0,
        spatial_align: int = 2,
        cond_token_position: str = "auto",
    ) -> Tuple[C2SConfig]:
        resolved_preset = LEGACY_PRESET_ALIASES.get(preset, preset)
        p = MODEL_PRESETS.get(resolved_preset, MODEL_PRESETS["Custom (Manual Sliders)"])
        spec = SPECTRUM_PRESETS[p["spectrum"]]
        is_h3 = bool(p.get("is_minimax_h3", False))

        is_custom = resolved_preset.startswith("Custom")
        if use_preset_hyperparams and not is_custom:
            eff_delta = float(p["delta"])
            eff_eta = float(p["eta"])
            eff_min_sp = float(p["min_spatial_scale"])
            eff_min_tm = float(p["min_temporal_scale"])
            eff_align = int(p.get("spatial_align", spatial_align))
        else:
            eff_delta = float(delta)
            eff_eta = float(eta)
            eff_min_sp = float(min_spatial_scale)
            eff_min_tm = float(min_temporal_scale)
            eff_align = int(spatial_align)

        eff_cond_pos = str(p.get("cond_token_position", "prefix")) if cond_token_position == "auto" else cond_token_position

        A_sp = A_sp_override if A_sp_override > 0.0 else spec["A_sp"]
        beta_sp = beta_sp_override if beta_sp_override > 0.0 else spec["beta_sp"]
        A_tm = A_tm_override if A_tm_override > 0.0 else spec["A_tm"]
        beta_tm = beta_tm_override if beta_tm_override > 0.0 else spec["beta_tm"]

        if "720p" in preset:
            discrete_sp = (2.0 / 3.0, 1.0)
        elif is_h3:
            discrete_sp = (0.5, 0.75, 1.0)
        else:
            discrete_sp = (0.25, 0.5, 1.0)

        cfg = C2SConfig(
            A_sp=A_sp,
            beta_sp=beta_sp,
            A_tm=A_tm,
            beta_tm=beta_tm,
            delta=eff_delta,
            eta=eff_eta,
            min_spatial_scale=eff_min_sp,
            min_temporal_scale=eff_min_tm,
            stage_mode=stage_mode,
            discrete_spatial_scales=discrete_sp,
            discrete_temporal_scales=(0.5, 1.0),
            enable_coarse=enable_coarse,
            enable_sparse=enable_sparse,
            spatial_align=eff_align,
            attention_backend=attention_backend,
            use_timestep_alignment=use_timestep_alignment,
            cond_token_position=eff_cond_pos,
            is_minimax_h3=is_h3,
            vsa_mode=vsa_mode,
            debug_log=debug_log,
        )
        return (cfg,)


class C2SModelPatcher:
    DESCRIPTION = (
        "Patches a ComfyUI MODEL for Coarse-to-Sparse (C2S) sampling: hooks flat-packed latent shapes, "
        "handles MiniMax H3 PDD head alignment and fl2va keyframes during coarse stages, and installs "
        "C2S sparse attention (or defers cleanly to upstream BlockSparseAttention when vsa_mode='auto_defer')."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": (
                            "Diffusion model to patch (wire AFTER BlockSparseAttention / MiniMaxH3SigmaShift "
                            "so C2S can detect upstream VSA/Spark patches properly)."
                        ),
                    },
                ),
                "c2s_config": (
                    "C2S_CONFIG",
                    {
                        "tooltip": "Configuration from 'C2S Schedule Config'.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("C2S-patched model ready for BasicGuider / CFGGuider and C2S Progressive Sampler.",)
    FUNCTION = "patch_model"
    CATEGORY = "sampling/C2S Diffusion"

    def patch_model(self, model: Any, c2s_config: C2SConfig):
        m = model.clone()
        topts = m.model_options.setdefault("transformer_options", {})

        # Always give the cloned model its own C2SRuntimeState so re-patching never
        # mutates the upstream model or retains stale per-run caches across clones.
        existing_state = topts.get("c2s_state")
        if isinstance(existing_state, C2SRuntimeState):
            c2s_state = C2SRuntimeState(dict(existing_state.items()))
            c2s_state.reset_for_run()
        elif isinstance(existing_state, dict):
            c2s_state = C2SRuntimeState(existing_state)
            c2s_state.reset_for_run()
        else:
            c2s_state = C2SRuntimeState()
        topts["c2s_state"] = c2s_state

        c2s_state["config"] = c2s_config

        has_vsa_weights = _detect_fasth3_vsa_weights(m)
        prev_override = topts.get("optimized_attention_override", None)
        upstream_sparse_label = _detect_upstream_sparse_label(m, topts)
        has_bsa = upstream_sparse_label is not None
        if has_vsa_weights:
            c2s_state["is_minimax_h3"] = True

        c2s_state["has_upstream_vsa"] = bool(
            has_bsa or (prev_override is not None and (has_vsa_weights or c2s_config.is_minimax_h3))
        )
        c2s_state["upstream_sparse_label"] = upstream_sparse_label or (
            "upstream_override" if prev_override is not None else None
        )

        prev_wrapper = m.model_options.get("model_function_wrapper", None)
        if getattr(prev_wrapper, "_is_c2s_unet_wrapper", False):
            prev_wrapper = getattr(prev_wrapper, "_c2s_prev_wrapper", None)

        def c2s_unet_wrapper(apply_model_fn, params):
            c_dict = params.get("c")
            c_topts = c_dict.get("transformer_options") if isinstance(c_dict, dict) else None
            active_state = (
                c_topts.get("c2s_state", c2s_state)
                if isinstance(c_topts, dict)
                else c2s_state
            )

            x_in = params.get("input", None)
            timestep = params.get("timestep", None)

            # Propagate active coarse `latent_shapes` into `params["c"]` for ComfyUI 0.49 flat-packed models
            # (Guarded by element-count match so Context Windows slicing T on 15-30s videos stays intact!)
            cur_packed = active_state.get("cur_packed_shapes")
            if isinstance(c_dict, dict) and cur_packed is not None and "latent_shapes" in c_dict:
                if (
                    x_in is not None
                    and isinstance(x_in, torch.Tensor)
                    and x_in.ndim == 3
                    and sum(math.prod(s[1:]) for s in cur_packed) == (x_in.numel() // max(1, x_in.shape[0]))
                ):
                    c_dict["latent_shapes"] = list(cur_packed)

            # Propagate per-step `[sigma_model, sigma_next]` for H3 PDD head bank alignment
            step_ss = active_state.get("step_sample_sigmas")
            if step_ss is not None and isinstance(c_topts, dict) and isinstance(c_topts.get("sample_sigmas"), torch.Tensor):
                orig_ss = c_topts["sample_sigmas"]
                c_topts["sample_sigmas"] = torch.tensor(
                    [step_ss[0], step_ss[1]], dtype=orig_ss.dtype, device=orig_ss.device
                )

            # Resolve visual latent shape safely (never clobbering with a 3D flat-packed shape!)
            vis_shape: Optional[Tuple[int, ...]] = None
            if x_in is not None:
                if not is_nested_latent(x_in) and isinstance(x_in, torch.Tensor) and x_in.ndim == 3:
                    ls = c_dict.get("latent_shapes") if isinstance(c_dict, dict) else None
                    if ls is None:
                        ls = cur_packed
                    if isinstance(ls, (list, tuple)) and len(ls) >= 1:
                        v_idx = find_visual_shape_index(ls)
                        cand = tuple(int(v) for v in ls[v_idx])
                        if len(cand) in (4, 5):
                            vis_shape = cand
                else:
                    _, primary = find_visual_part(x_in)
                    if primary.ndim in (4, 5):
                        vis_shape = tuple(primary.shape)

                if vis_shape is not None:
                    active_state["latent_shape"] = vis_shape
                    if "full_latent_shape" not in active_state:
                        active_state["full_latent_shape"] = vis_shape
                    if len(vis_shape) == 5 and vis_shape[1] == 24 and (is_nested_latent(x_in) or x_in.ndim == 3):
                        active_state["is_minimax_h3"] = True

                    # Adapt MiniMax H3 fl2va keyframes & center-align coarse RoPE PackedLayout
                    if (
                        len(vis_shape) == 5
                        and isinstance(c_dict, dict)
                        and isinstance(c_dict.get("minimax_payload"), dict)
                    ):
                        payload_cur = c_dict["minimax_payload"]
                        adapted = _adapt_h3_keyframes_for_coarse(
                            payload_cur, vis_shape[-2], vis_shape[-1]
                        )
                        if adapted is not None:
                            payload_cur = adapted
                            c_dict["minimax_payload"] = payload_cur

                        full_sh = active_state.get("full_latent_shape")
                        ctx = c_dict.get("c_crossattn")
                        if (
                            full_sh is not None
                            and len(full_sh) == 5
                            and (vis_shape[-2] != full_sh[-2] or vis_shape[-1] != full_sh[-1])
                            and ctx is not None
                            and ctx.ndim >= 2
                        ):
                            ls_cur = c_dict.get("latent_shapes") or cur_packed
                            aud_t = int(ls_cur[1][-1]) if (isinstance(ls_cur, (list, tuple)) and len(ls_cur) > 1) else 0
                            rope_cache = active_state.setdefault("_h3_rope_layout_cache", {})
                            aligned_layout = _build_aligned_h3_coarse_layout(
                                payload=payload_cur,
                                text_len=int(ctx.shape[1]),
                                latent_t=int(vis_shape[2]),
                                cur_h=int(vis_shape[-2]),
                                cur_w=int(vis_shape[-1]),
                                full_h=int(full_sh[-2]),
                                full_w=int(full_sh[-1]),
                                audio_t=aud_t,
                                cache=rope_cache,
                            )
                            if aligned_layout is not None:
                                c_dict["minimax_payload"] = {**payload_cur, "layout": aligned_layout}

            if timestep is not None and "sigma" not in active_state:
                t_val = float(timestep.flatten()[0].item())
                active_state["sigma"] = t_val / 1000.0 if t_val > 1.05 else t_val

            if prev_wrapper is not None:
                return prev_wrapper(apply_model_fn, params)
            return apply_model_fn(params["input"], params["timestep"], **params["c"])

        c2s_unet_wrapper._is_c2s_unet_wrapper = True
        c2s_unet_wrapper._c2s_prev_wrapper = prev_wrapper
        m.set_model_unet_function_wrapper(c2s_unet_wrapper)

        # Capture ComfyUI 0.49+ flat-packed `latent_shapes` from outer_sample
        try:
            from comfy.patcher_extension import WrappersMP

            def _c2s_outer_sample_wrapper(executor, *args, **kwargs):
                ls = kwargs.get("latent_shapes", None)
                if ls is not None:
                    c2s_state["packed_latent_shapes"] = [tuple(int(v) for v in s) for s in ls]
                return executor(*args, **kwargs)

            m.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "c2s_capture_latent_shapes", _c2s_outer_sample_wrapper)
        except Exception:
            pass

        if c2s_config.vsa_mode == "coarse_only":
            return (m,)

        if (
            c2s_config.vsa_mode == "auto_defer"
            and (has_bsa or prev_override is not None)
            and (has_vsa_weights or c2s_config.is_minimax_h3)
        ):
            if c2s_config.debug_log:
                print(
                    "[C2S] Detected upstream attention override / BlockSparseAttention (FastH3 VSA) — "
                    "deferring sparse attention and keeping C2S progressive resolution active.",
                    flush=True,
                )
            return (m,)

        if c2s_config.vsa_mode == "force_c2s_sparse" and has_bsa:
            if _strip_upstream_block_sparse_attention(m, topts):
                prev_override = None
                c2s_state["has_upstream_vsa"] = False
                c2s_state["upstream_sparse_label"] = None
                if c2s_config.debug_log:
                    print(
                        "[C2S] vsa_mode=force_c2s_sparse: bypassed upstream BlockSparseAttention on cloned model "
                        "so C2S sparse attention runs directly.",
                        flush=True,
                    )

        if has_vsa_weights and c2s_config.debug_log:
            print(
                "[C2S] WARNING: This checkpoint carries VSA-trained `to_gate_compress` layers (FastH3-VSA). "
                "Running without ComfyUI's BlockSparseAttention(vsa) can degrade visual quality; for FastH3-VSA "
                "checkpoints, keep BlockSparseAttention(vsa) enabled with vsa_mode='auto_defer' (C2S Coarse + VSA).",
                flush=True,
            )

        override = make_c2s_attention_override(c2s_config, c2s_state, prev_override=prev_override)
        topts["optimized_attention_override"] = override
        return (m,)


class C2SSamplerNode:
    DESCRIPTION = (
        "Custom ComfyUI SAMPLER implementing Coarse-to-Sparse (C2S) progressive-resolution sampling "
        "with Orthonormal DCT-II spectral downsampling, seeded spectral noise expansion, and timestep alignment. "
        "Includes 1-NFE solvers (euler, er_sde with optional late-step noise taper, gradient_estimation, dpmpp_2m, "
        "res_multistep) plus 2-NFE heun. Multistep solvers auto-reset history across resolution expansions — "
        "pair er_sde / dpmpp_2m / gradient_estimation with Quality or Balanced presets so Stage 2+ runs at full res "
        "(recommended for 6-8 step FastH3: er_sde with er_sde_noise=0.7-0.85, er_sde_noise_end=0.0, er_sde_max_stage=2)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "c2s_config": (
                    "C2S_CONFIG",
                    {
                        "tooltip": "Configuration from 'C2S Schedule Config' (connect the same config wired to C2S Model Patcher).",
                    },
                ),
                "ode_solver": (
                    ["euler", "er_sde", "gradient_estimation", "dpmpp_2m", "res_multistep", "heun"],
                    {
                        "default": "euler",
                        "tooltip": (
                            "C2S progressive-resolution solver (all multistep solvers auto-reset history on resolution expansions):\n"
                            "- 'euler' (1 NFE/step): cleanest & mathematically exact for FastH3 OmniRef PDD-32.\n"
                            "- 'er_sde' (1 NFE/step): Extended Reverse-Time SDE — richer fine texture (skin/hair/foliage) with exact PDD-32 knots.\n"
                            "- 'gradient_estimation' (1 NFE/step): deterministic crisp detail boost over euler, zero flicker.\n"
                            "- 'dpmpp_2m' (1 NFE/step): 2nd-order deterministic log-SNR multistep, smooth motion.\n"
                            "- 'res_multistep' (1 NFE/step): exponential-integrator multistep (great for dense MiniMax H3 Base / FastH3 V2).\n"
                            "- 'heun' (2 NFE/step): 2nd-order RK (~2x slower; for dense base models, avoid on PDD-32)."
                        ),
                    },
                ),
            },
            "optional": {
                "er_sde_noise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": (
                            "[er_sde only] Reverse-time SDE noise scale (s_noise) at the start of sampling. "
                            "1.0 = standard ER-SDE; 0.5-0.85 = subtler texture with steadier static backgrounds; 0.0 = deterministic."
                        ),
                    },
                ),
                "er_sde_noise_end": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": (
                            "[er_sde only] Optional end-of-trajectory SDE noise scale (linearly tapered from er_sde_noise "
                            "down to this value by the penultimate step). Leave at -1.0 for constant er_sde_noise; "
                            "set to 0.0 (with er_sde_noise=0.7-1.0) to keep rich early/mid texture while locking in crisp, grain-free final frames."
                        ),
                    },
                ),
                "er_sde_max_stage": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 3,
                        "step": 1,
                        "advanced": True,
                        "tooltip": (
                            "[er_sde only] Maximum multistep order (1, 2, or 3). "
                            "2 is recommended for 8-step FastH3 PDD-32 (avoids overshoot); 3 is great for 20-30 step dense MiniMax H3 Base."
                        ),
                    },
                ),
                "ge_gamma": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 1.0,
                        "max": 3.0,
                        "step": 0.1,
                        "advanced": True,
                        "tooltip": (
                            "[gradient_estimation only] Gradient extrapolation factor gamma at early/mid steps. "
                            "1.8-2.0 = crisp committed fast motion; 1.0 = plain Euler."
                        ),
                    },
                ),
                "ge_gamma_end": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 3.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": (
                            "[gradient_estimation only] Optional end-of-trajectory gamma (linearly tapered from ge_gamma "
                            "down to this value by the penultimate step). Leave at -1.0 for constant ge_gamma; "
                            "set to 1.0 (= pure Euler on final detail steps) to keep crisp fast motion without amplifying "
                            "128x128 VSA block seams on static close-ups."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    OUTPUT_TOOLTIPS = ("C2S progressive SAMPLER to wire into SamplerCustomAdvanced.",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/C2S Diffusion"

    def get_sampler(
        self,
        c2s_config: C2SConfig,
        ode_solver: str,
        er_sde_noise: float = 1.0,
        er_sde_noise_end: float = -1.0,
        er_sde_max_stage: int = 2,
        ge_gamma: float = 2.0,
        ge_gamma_end: float = -1.0,
    ):
        sampler_fn = partial(
            sample_c2s,
            c2s_config=c2s_config,
            ode_solver=ode_solver,
            er_sde_noise=er_sde_noise,
            er_sde_noise_end=er_sde_noise_end,
            er_sde_max_stage=er_sde_max_stage,
            ge_gamma=ge_gamma,
            ge_gamma_end=ge_gamma_end,
        )
        if HAS_COMFY:
            sampler = comfy.samplers.KSAMPLER(sampler_fn)
        else:
            sampler = sampler_fn
        return (sampler,)


class C2SPowerSpectrumFit:
    DESCRIPTION = (
        "Empirically fits the spatial and temporal power-law spectrum parameters (A_sp, beta_sp, A_tm, beta_tm) "
        "from a clean VAE-encoded or denoised latent (paper Sec. B.1). Wire its outputs into C2S Schedule Config "
        "overrides to calibrate C2S for a new model family."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": (
                    "LATENT",
                    {
                        "tooltip": (
                            "Clean 4D image, 5D video, or NestedTensor (MiniMax H3 AV) latent to measure. "
                            "For best accuracy, pass a VAE-encoded real image/video or a fully denoised latent."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("A_sp", "beta_sp", "A_tm", "beta_tm", "summary")
    OUTPUT_TOOLTIPS = (
        "Fitted spatial power-law amplitude A_sp.",
        "Fitted spatial power-law decay exponent beta_sp.",
        "Fitted temporal power-law amplitude A_tm (0 for images).",
        "Fitted temporal power-law decay exponent beta_tm (0 for images).",
        "Human-readable summary of the fitted spectrum parameters.",
    )
    FUNCTION = "fit_spectrum"
    CATEGORY = "sampling/C2S Diffusion"

    def fit_spectrum(self, latent: Dict[str, Any]):
        samples = latent["samples"]
        _, primary = find_visual_part(samples)
        A_sp, beta_sp, A_tm, beta_tm = fit_power_spectrum_from_latents(samples)
        summary = (
            f"Fitted C2S Power Spectrum (video shape={tuple(primary.shape)}):\n"
            f"  Spatial:  A_sp = {A_sp:.3f}, beta_sp = {beta_sp:.3f}\n"
            f"  Temporal: A_tm = {A_tm:.3f}, beta_tm = {beta_tm:.3f}"
        )
        return (A_sp, beta_sp, A_tm, beta_tm, summary)


class C2SSchedulePreview:
    DESCRIPTION = (
        "Dry-run preview of the exact per-step C2S latent resolution and sparse attention window table "
        "for a given resolution, step count, and flow shift before running inference."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "c2s_config": (
                    "C2S_CONFIG",
                    {"tooltip": "Configuration from 'C2S Schedule Config' to preview."},
                ),
                "width": (
                    "INT",
                    {
                        "default": 1344,
                        "min": 256,
                        "max": 8192,
                        "step": 32,
                        "tooltip": "Target output pixel width (e.g. 1344 for 768p, 1920 for 1080p).",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 768,
                        "min": 256,
                        "max": 8192,
                        "step": 32,
                        "tooltip": "Target output pixel height (e.g. 768 for 768p, 1088 for 1080p).",
                    },
                ),
                "latent_frames": (
                    "INT",
                    {
                        "default": 37,
                        "min": 1,
                        "max": 256,
                        "step": 1,
                        "tooltip": "Number of latent temporal frames (1 for images; 37 for 124-frame MiniMax H3 videos).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 8,
                        "min": 2,
                        "max": 200,
                        "step": 1,
                        "tooltip": "Number of denoising steps matching your scheduler.",
                    },
                ),
                "sigma_shift": (
                    "FLOAT",
                    {
                        "default": 12.0,
                        "min": 1.0,
                        "max": 20.0,
                        "step": 0.5,
                        "tooltip": "Flow-matching sigma shift (12.0 for MiniMax H3 OmniRef, 3.0 for FLUX, 1.0 for unshifted linear).",
                    },
                ),
                "vae_downscale": (
                    "INT",
                    {
                        "default": 16,
                        "min": 4,
                        "max": 32,
                        "step": 4,
                        "tooltip": "Spatial VAE downscale factor (16 for MiniMax H3, 8 for WAN / FLUX / SD3).",
                    },
                ),
                "patch_size": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 4,
                        "step": 1,
                        "tooltip": "DiT spatial patch size in latent space (2 for MiniMax H3, WAN, FLUX).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("schedule_table",)
    OUTPUT_TOOLTIPS = ("Formatted per-step table of sigma, latent TxHxW, token grid TxHxW, and C2S sparse window.",)
    FUNCTION = "preview"
    CATEGORY = "sampling/C2S Diffusion"

    def preview(
        self,
        c2s_config: C2SConfig,
        width: int,
        height: int,
        latent_frames: int,
        steps: int,
        sigma_shift: float,
        vae_downscale: int,
        patch_size: int,
    ):
        target_h = max(2, height // vae_downscale)
        target_w = max(2, width // vae_downscale)
        target_t = max(1, latent_frames)

        raw = torch.linspace(1.0, 0.0, steps + 1).tolist()
        sigmas = [
            1.0 if s >= 1.0 else (0.0 if s <= 0.0 else (sigma_shift * s) / (1.0 + (sigma_shift - 1.0) * s))
            for s in raw
        ]
        res_sched = build_resolution_schedule(sigmas, target_h, target_w, target_t, c2s_config)

        full_t_tok = target_t
        full_h_tok = max(1, target_h // patch_size)
        full_w_tok = max(1, target_w // patch_size)

        lines = [
            f"C2S Schedule (target={target_t}x{target_h}x{target_w}, shift={sigma_shift}, delta={c2s_config.delta}, eta={c2s_config.eta}, h3={c2s_config.is_minimax_h3})",
            "Step |  t     | Latent (TxHxW)  | Tokens (TxHxW) | Sparse Win (Tm x Sp)",
            "-----+--------+-----------------+----------------+---------------------",
        ]
        for i, (t_i, h_i, w_i) in enumerate(res_sched):
            t_val = sigmas[i]
            tt = t_i
            ht = max(1, h_i // patch_size)
            wt = max(1, w_i // patch_size)
            win_tm, win_sp = compute_sparse_window(
                t_val, tt, ht, wt, full_t_tok, full_h_tok, full_w_tok, c2s_config
            )
            lines.append(
                f"{i:4d} | {t_val:6.4f} | {t_i:2d}x{h_i:4d}x{w_i:<4d}    | "
                f"{tt:2d}x{ht:3d}x{wt:<3d}      | {win_tm:2d} x {win_sp:3d}"
            )
        return ("\n".join(lines),)


class C2SPDD32SchedulerNode:
    DESCRIPTION = (
        "Optional drop-in replacement for BasicScheduler that emits exact integer-knot SIGMAS on MiniMax H3's "
        "32-step PDD grid (zero head-snapping error in FinalLayer._pdd_head, preventing color shift/dt mismatch) "
        "or a smooth S-curved flow schedule (dense_flow_beta) for non-PDD dense MiniMax H3 Base (15-50 steps). "
        "Auto-reads shift_video from ModelSamplingMiniMaxH3 and pdd_steps from the model. "
        "Recommended with C2S + er_sde/euler: 'pdd32_detail_tail' (shrinks the final jump from 0.632->0 to 0.444->0 "
        "at 8 steps, and 0.706->0 to 0.554->0 at 6 steps) or 'pdd32_extra_coarse' for fast-motion 8-10 step runs."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": (
                            "Patched MiniMax H3 / FastH3 model (reads shift_video from ModelSamplingMiniMaxH3 "
                            "and pdd_steps from the model's FinalLayer automatically)."
                        ),
                    },
                ),
                "schedule_mode": (
                    PDD32_SCHEDULE_MODES,
                    {
                        "default": "pdd32_detail_tail",
                        "tooltip": (
                            "Exact-knot sigma schedule tailored for C2S + MiniMax H3:\n"
                            "- 'pdd32_detail_tail': exact PDD-32 knots with a tighter final jump (e.g. 0.444->0 at 8 steps, 0.554->0 at 6 steps); ideal with er_sde / euler.\n"
                            "- 'pdd32_extra_coarse': exact PDD-32 knots packing extra cheap coarse steps early for fast motion + clean detail tail (great at 8-10 steps).\n"
                            "- 'pdd32_uniform': uniform exact PDD-32 knots (matches BasicScheduler 'simple' at 4/8/16/32 steps).\n"
                            "- 'dense_flow_beta': smooth S-curved flow schedule for non-PDD dense MiniMax H3 Base (15-50 steps)."
                        ),
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Number of sampling steps (4, 6, 8, 10, 12, 16 for FastH3 PDD-32; 15-50 for dense base H3).",
                    },
                ),
            },
            "optional": {
                "denoise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": "Denoising strength (1.0 = full generation from noise; <1.0 slices the tail of the schedule for V2V/refinement).",
                    },
                ),
                "shift_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "advanced": True,
                        "tooltip": "Optional manual flow shift override. Leave at 0.0 to read shift_video automatically from ModelSamplingMiniMaxH3 (default 12.0).",
                    },
                ),
                "pdd_steps_override": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 128,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Optional PDD grid size override. Leave at 0 to auto-detect from model.final_layer.pdd_steps (32 for FastH3 OmniRef).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    OUTPUT_TOOLTIPS = ("Exact-knot PDD-32 / flow SIGMAS tensor to wire into SamplerCustomAdvanced.",)
    FUNCTION = "get_sigmas"
    CATEGORY = "sampling/C2S Diffusion"

    def get_sigmas(
        self,
        model: Any,
        schedule_mode: str,
        steps: int,
        denoise: float = 1.0,
        shift_override: float = 0.0,
        pdd_steps_override: int = 0,
    ):
        # 1. Resolve flow shift from ModelSamplingMiniMaxH3 / model_sampling
        shift = float(shift_override) if shift_override > 0.0 else 0.0
        if shift <= 0.0:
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

        # 2. Resolve PDD grid size from model.final_layer.pdd_steps (defaults to 32)
        pdd_steps = int(pdd_steps_override) if pdd_steps_override > 0 else 0
        if pdd_steps <= 0:
            try:
                inner = getattr(model, "model", model)
                dm = getattr(inner, "diffusion_model", inner)
                fl = getattr(dm, "final_layer", None)
                if fl is not None and hasattr(fl, "pdd_steps"):
                    n = int(fl.pdd_steps)
                    if n > 1:
                        pdd_steps = n
            except Exception:
                pass
        if pdd_steps <= 0:
            pdd_steps = 32

        sigmas, _ = build_pdd32_sigmas(
            steps=steps,
            shift=shift,
            mode=schedule_mode,
            pdd_steps=pdd_steps,
            denoise=denoise,
        )
        return (sigmas,)


class C2SFastH3VAEDecodeSave:
    DESCRIPTION = (
        "Fast streaming MiniMax H3 Video VAE decoder & direct hardware-NVENC MP4 writer (replaces "
        "VAEDecode + CreateVideo + SaveVideo in one node). Uses Sol-H3-VAE's 24L NonCausalViT3DDecoder "
        "with cached geometry and precomputed 2-parity 3D RoPE tables (12x fewer RoPE trig ops, bit-identical), "
        "finalizes decoded 17-frame blocks directly to uint8 on GPU (4x smaller PCIe transfer, avoids the "
        "6-18 GB CPU float32 RAM spike on 10-30s 2MP videos), and streams blocks asynchronously into NVENC "
        "(h264_nvenc / hevc_nvenc / av1_nvenc) with audio muxing and embedded ComfyUI workflow metadata."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": (
                    "LATENT",
                    {
                        "tooltip": (
                            "MiniMax H3 AV NestedTensor latent (from SamplerCustomAdvanced) or plain 5D video latent. "
                            "Extracts the video stream automatically (and audio stream if audio_vae is wired)."
                        ),
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": (
                            "MiniMax H3 Video VAE — use 'minimax_h3_sol_vae_int8_convrot.safetensors' for ~3.5-4x faster "
                            "non-causal whole-clip decoding (also works with stock tiled VAEs as a fallback)."
                        ),
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "h3_c2s",
                        "tooltip": "Output filename prefix inside ComfyUI's output directory (e.g. 'h3_c2s' -> h3_c2s_00001_.mp4).",
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": "Output video frame rate (24.0 for MiniMax H3 / FastH3).",
                    },
                ),
            },
            "optional": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Optional pre-decoded AUDIO (e.g. from VAEDecodeAudio) to mux into the MP4 in a single pass.",
                    },
                ),
                "audio_vae": (
                    "VAE",
                    {
                        "tooltip": (
                            "Optional MiniMax H3 Audio VAE: if wired (and 'audio' is not connected), automatically decodes "
                            "the stereo audio stream from the AV latent and muxes it into the MP4."
                        ),
                    },
                ),
                "codec": (
                    ["h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264"],
                    {
                        "default": "h264_nvenc",
                        "advanced": True,
                        "tooltip": (
                            "Hardware/CPU video encoder: 'h264_nvenc' (default, 0% CUDA SM contention on NVIDIA GPUs, "
                            "widest player compatibility), 'hevc_nvenc', 'av1_nvenc', or 'libx264' CPU fallback."
                        ),
                    },
                ),
                "quality_crf": (
                    "INT",
                    {
                        "default": 17,
                        "min": 10,
                        "max": 35,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Constant-quality factor (NVENC -cq / x264 -crf). Lower = higher quality/bitrate (17 = visually lossless).",
                    },
                ),
                "debug_log": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Print exact load/decode+encode timing and CPU float32 RAM saved to the ComfyUI console.",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_TOOLTIPS = ("Absolute path of the saved MP4 file (also previewed inline in ComfyUI).",)
    OUTPUT_NODE = True
    FUNCTION = "decode_and_save"
    CATEGORY = "sampling/C2S Diffusion"

    def decode_and_save(
        self,
        samples: Dict[str, Any],
        vae: Any,
        filename_prefix: str = "h3_c2s",
        fps: float = 24.0,
        audio: Optional[Dict[str, Any]] = None,
        audio_vae: Optional[Any] = None,
        codec: str = "h264_nvenc",
        quality_crf: int = 17,
        debug_log: bool = True,
        prompt: Optional[Dict[str, Any]] = None,
        extra_pnginfo: Optional[Dict[str, Any]] = None,
    ):
        import os
        import folder_paths
        from comfy.cli_args import args as comfy_args

        raw_samples = samples["samples"]
        if is_nested_latent(raw_samples):
            _, vid_t = find_visual_part(raw_samples)
        else:
            vid_t = raw_samples
        est_h = int(vid_t.shape[-2]) * 16 if vid_t.ndim >= 4 else 1088
        est_w = int(vid_t.shape[-1]) * 16 if vid_t.ndim >= 4 else 1920

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            est_w,
            est_h,
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        metadata: Optional[Dict[str, Any]] = None
        if not getattr(comfy_args, "disable_metadata", False):
            md: Dict[str, Any] = {}
            if extra_pnginfo is not None:
                md.update(extra_pnginfo)
            if prompt is not None:
                md["prompt"] = prompt
            if md:
                metadata = md

        fast_decode_and_stream_save(
            samples=samples,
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

        return {
            "ui": {
                "images": [{"filename": file, "subfolder": subfolder, "type": "output"}],
                "animated": (True,),
            },
            "result": (out_path,),
        }


class C2SH3DeRopeSave:
    DESCRIPTION = (
        "Shot-Cut-Safe Fast Burst Temporal De-Rope + Sol-H3-VAE NVENC Save for MiniMax H3 / FastH3. "
        "When 'enable_derope' is OFF: zero-overhead pass-through to the 6s Fast Sol-VAE NVENC save (bit-identical "
        "quality & speed to non-De-Rope runs). When ON: decodes pass 1 via Sol-VAE (~5.5s), detects & masks hard "
        "camera cuts, dilates ONLY the peak single-shot fast-motion burst (17k+5 frames -> genuine t%5-phased H3 "
        "blocks, zero ghosting/flashing), runs a 3-step collar-locked PDD-32 V2V pass (~22s), cosine-crossfades "
        "recovered frames into pass 1, and pipes BT.709 High-profile NVENC MP4 with untouched real-time audio."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": (
                    "LATENT",
                    {
                        "tooltip": "Pass-1 MiniMax H3 AV NestedTensor latent (from SamplerCustomAdvanced).",
                    },
                ),
                "guider": (
                    "GUIDER",
                    {
                        "tooltip": "The SAME BasicGuider used for pass-1 sampling (provides model + prompt/ref conditioning for pass 2).",
                    },
                ),
                "model": (
                    "MODEL",
                    {
                        "tooltip": "The patched MiniMax H3 / FastH3 model (used to read shift_video and pdd_steps for pass 2's exact PDD-32 schedule).",
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": "MiniMax H3 Video VAE — strongly recommend 'minimax_h3_sol_vae_int8_convrot.safetensors' (~3.5-4x faster for both pass-1 and pass-2 decodes).",
                    },
                ),
                "enable_derope": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable/disable the temporal de-rope V2V pass. Off = zero overhead, saves pass 1 directly via Fast Sol-VAE NVENC.",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "h3_c2s_derope",
                        "tooltip": "Output filename prefix inside ComfyUI's output directory.",
                    },
                ),
                "fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": "Output video frame rate (24.0 for MiniMax H3 / FastH3).",
                    },
                ),
            },
            "optional": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Optional pre-decoded AUDIO to mux cleanly in real time into the saved MP4.",
                    },
                ),
                "audio_vae": (
                    "VAE",
                    {
                        "tooltip": "Optional MiniMax H3 Audio VAE (`minimax_h3_audio_vae_fp32.safetensors`): decodes real-time pass-1 audio for final muxing.",
                    },
                ),
                "derope_mode": (
                    ["fast_pixel_burst", "full_pixel_v2v"],
                    {
                        "default": "fast_pixel_burst",
                        "advanced": True,
                        "tooltip": (
                            "'fast_pixel_burst' (default, ~4.5x faster than full-clip, ~40-45s overhead): detects & skips hard "
                            "camera cuts, re-encodes ONLY the single-shot ~2.3s fast-motion burst onto genuine t%5-phased H3 "
                            "blocks (zero ghosting/flashing), runs collar-locked 3-step pass 2, and cosine-blends back into pass 1. "
                            "'full_pixel_v2v': legacy full-clip pixel V2V (~200s on 10s 2MP)."
                        ),
                    },
                ),
                "max_burst_tokens": (
                    "INT",
                    {
                        "default": 17,
                        "min": 7,
                        "max": 47,
                        "step": 5,
                        "advanced": True,
                        "tooltip": (
                            "Max burst window size for 'fast_pixel_burst' in H3 latent tokens (17 tok = 56f ≈ 2.33s -> "
                            "dilates to 90f / 27 tok, ~44s total; 22 tok = 73f ≈ 3.04s -> 107f / 32 tok)."
                        ),
                    },
                ),
                "inject": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.15,
                        "max": 0.9,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "Pass-2 V2V denoise strength on the time-stretched burst. 0.45 = crisp de-smearing locked to pass-1 lighting/identity; 0.55-0.65 = freer re-synthesis.",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 6,
                        "min": 4,
                        "max": 32,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Base step count for pass-2 schedule; actual pass-2 steps = max(2, round(steps * inject)) (default 6 * 0.45 = 3 exact PDD-32 tail steps).",
                    },
                ),
                "schedule_mode": (
                    PDD32_SCHEDULE_MODES,
                    {
                        "default": "pdd32_detail_tail",
                        "advanced": True,
                        "tooltip": "Exact PDD-32 sigma schedule for pass-2 partial denoise ('pdd32_detail_tail' recommended to avoid color shift).",
                    },
                ),
                "pass2_solver": (
                    ["euler", "er_sde", "gradient_estimation", "dpmpp_2m", "res_multistep"],
                    {
                        "default": "euler",
                        "advanced": True,
                        "tooltip": "Pass-2 V2V solver ('euler' cleanest on PDD-32; 'er_sde' uses gentle tapered noise 0.65 -> 0.0 for organic micro-texture).",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": False,
                        "advanced": True,
                        "tooltip": "Noise seed for the pass-2 de-rope V2V refinement.",
                    },
                ),
                "q": (
                    "FLOAT",
                    {
                        "default": 0.80,
                        "min": 0.50,
                        "max": 0.98,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": "Latent jerk quantile threshold for flagging 'too fast' frames. Higher (0.82-0.88) = tighter/faster bursts only; lower (0.72-0.78) = catches more motion.",
                    },
                ),
                "d_max": (
                    "INT",
                    {
                        "default": 3,
                        "min": 2,
                        "max": 6,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Maximum frame hold multiplier on the highest-jerk frames (3 is fast & clean for 10s clips; 4 for intense 5s bursts).",
                    },
                ),
                "bridge": (
                    "INT",
                    {
                        "default": 8,
                        "min": 0,
                        "max": 20,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Fill short hold=1 gaps (<= bridge frames) inside a fast burst to prevent mid-motion pacing hiccups (0 = off).",
                    },
                ),
                "max_dilation": (
                    "FLOAT",
                    {
                        "default": 1.8,
                        "min": 1.1,
                        "max": 3.0,
                        "step": 0.1,
                        "advanced": True,
                        "tooltip": "Safety cap on total dilated clip length (1.8x keeps a 10s 2MP clip <= ~17s so pass 2 stays fast and inside H3's clean temporal window).",
                    },
                ),
                "codec": (
                    ["h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264"],
                    {
                        "default": "h264_nvenc",
                        "advanced": True,
                        "tooltip": "Hardware/CPU video encoder ('h264_nvenc' default, BT.709 High profile, 0% CUDA SM contention).",
                    },
                ),
                "quality_crf": (
                    "INT",
                    {
                        "default": 17,
                        "min": 10,
                        "max": 35,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "Constant-quality factor (NVENC -cq / x264 -crf). 17 = visually lossless, 19-20 = smaller files.",
                    },
                ),
                "debug_log": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Print detailed De-Rope dilation stats and pass-1/pass-2/decode timing to the ComfyUI console.",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "derope_report")
    OUTPUT_TOOLTIPS = (
        "Absolute path of the saved MP4 file (also previewed inline in ComfyUI).",
        "Human-readable summary of dilation ratio, held frames, and stage timings.",
    )
    OUTPUT_NODE = True
    FUNCTION = "derope_and_save"
    CATEGORY = "sampling/C2S Diffusion"

    def derope_and_save(
        self,
        samples: Dict[str, Any],
        guider: Any,
        model: Any,
        vae: Any,
        enable_derope: bool = True,
        filename_prefix: str = "h3_c2s_derope",
        fps: float = 24.0,
        audio: Optional[Dict[str, Any]] = None,
        audio_vae: Optional[Any] = None,
        derope_mode: str = "fast_pixel_burst",
        max_burst_tokens: int = 17,
        inject: float = 0.45,
        steps: int = 6,
        schedule_mode: str = "pdd32_detail_tail",
        pass2_solver: str = "euler",
        seed: int = 0,
        q: float = 0.80,
        d_max: int = 3,
        bridge: int = 8,
        max_dilation: float = 1.8,
        codec: str = "h264_nvenc",
        quality_crf: int = 17,
        debug_log: bool = True,
        prompt: Optional[Dict[str, Any]] = None,
        extra_pnginfo: Optional[Dict[str, Any]] = None,
    ):
        import os
        import folder_paths
        from comfy.cli_args import args as comfy_args

        raw_samples = samples["samples"]
        if is_nested_latent(raw_samples):
            _, vid_t = find_visual_part(raw_samples)
        else:
            vid_t = raw_samples
        est_h = int(vid_t.shape[-2]) * 16 if vid_t.ndim >= 4 else 1088
        est_w = int(vid_t.shape[-1]) * 16 if vid_t.ndim >= 4 else 1920

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            est_w,
            est_h,
        )
        file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, file)

        metadata: Optional[Dict[str, Any]] = None
        if not getattr(comfy_args, "disable_metadata", False):
            md: Dict[str, Any] = {}
            if extra_pnginfo is not None:
                md.update(extra_pnginfo)
            if prompt is not None:
                md["prompt"] = prompt
            if md:
                metadata = md

        _, report = derope_and_stream_save(
            samples=samples,
            guider=guider,
            model=model,
            vae=vae,
            out_path=out_path,
            enable_derope=enable_derope,
            fps=fps,
            seed=seed,
            steps=steps,
            inject=inject,
            schedule_mode=schedule_mode,
            pass2_solver=pass2_solver,
            q=q,
            d_max=d_max,
            bridge=bridge,
            max_dilation=max_dilation,
            derope_mode=derope_mode,
            max_burst_tokens=max_burst_tokens,
            audio=audio,
            audio_vae=audio_vae,
            codec=codec,
            quality_crf=quality_crf,
            metadata=metadata,
            debug_log=debug_log,
        )

        return {
            "ui": {
                "images": [{"filename": file, "subfolder": subfolder, "type": "output"}],
                "animated": (True,),
            },
            "result": (out_path, report),
        }


PIPELINE_PROFILES: Dict[str, Dict[str, Any]] = {
    "Balanced — Fast & Clean (8 steps, 1-2MP)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 18.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.65,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 8,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 1.8,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.8,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Cinema Action — High Motion & Clean Static (10 steps)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 20.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.65,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "pdd32_extra_coarse",
        "steps": 10,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 2.0,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.8,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Speed — 4-Step Express (4 steps, Draft / Preview)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 15.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.50,
        "delta": 0.00006,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 4,
        "ode_solver": "euler",
        "ge_gamma": 1.5,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.7,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Speed Action — 6-Step Punchy Motion (6 steps)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 16.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.55,
        "delta": 0.00008,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 6,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 1.6,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.75,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Organic Texture — Rain / Water / Film Grain (8 steps)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 18.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.65,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 8,
        "ode_solver": "er_sde",
        "ge_gamma": 1.6,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.80,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Portrait / Talking Head — Static & Seam-Free (8 steps)": {
        "sparse_method": "spark-attn",
        "vsa_keep_percent": 20.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.65,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 8,
        "ode_solver": "euler",
        "ge_gamma": 1.3,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.6,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Long Video — 15-30s Memory & Seam Guard (8 steps)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 18.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.50,
        "delta": 0.00008,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 8,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 1.6,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.75,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Low-Res Detail — 0.5-1MP Fine Polish (16 steps)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 20.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.65,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 16,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 1.5,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.75,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "MiniMax H3 Base — Undistilled Smooth Flow (25 steps)": {
        "sparse_method": "spark-attn",
        "vsa_keep_percent": 20.0,
        "enable_coarse": True,
        "min_spatial_scale": 0.50,
        "delta": 0.00010,
        "eta": 0.25,
        "schedule_mode": "dense_flow_beta",
        "steps": 25,
        "ode_solver": "dpmpp_2m",
        "ge_gamma": 1.5,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.85,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 3,
    },
    "Reference Full-Res — Clean Baseline (8 steps, No Coarse)": {
        "sparse_method": "vsa",
        "vsa_keep_percent": 20.0,
        "enable_coarse": False,
        "min_spatial_scale": 1.0,
        "delta": 0.00006,
        "eta": 0.25,
        "schedule_mode": "pdd32_detail_tail",
        "steps": 8,
        "ode_solver": "gradient_estimation",
        "ge_gamma": 1.8,
        "ge_gamma_end": 1.0,
        "er_sde_noise": 0.8,
        "er_sde_noise_end": 0.0,
        "er_sde_max_stage": 2,
    },
    "Custom (Advanced Overrides)": {},
}


class C2SFastH3Pipeline:
    DESCRIPTION = (
        "All-in-One C2S + Sparse Attention + PDD-32 Scheduler + Progressive Sampler node for MiniMax H3 / FastH3. "
        "Replaces 5 separate nodes (BlockSparseAttention, C2SConfigNode, C2SModelPatcher, C2SPDD32SchedulerNode, "
        "C2SSamplerNode) with ONE goal-oriented profile dropdown. Each profile coordinates VSA/Spark-Attn keep_percent "
        "(18-20% to eliminate 128x128 static block seams), C2S coarse floor (0.5x-0.65x), exact PDD-32 sigma knots, "
        "and tapered gradient_estimation (ge_gamma -> 1.0) or variance-preserving er_sde. Wire MODEL in -> get patched "
        "MODEL, SIGMAS, and SAMPLER out straight into BasicGuider + SamplerCustomAdvanced."
    )

    @classmethod
    def INPUT_TYPES(cls):
        profile_names = list(PIPELINE_PROFILES.keys())
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": "MiniMax H3 / FastH3 MODEL (e.g. directly after MiniMaxH3SigmaShift or ModelAttentionBackend).",
                    },
                ),
                "profile": (
                    profile_names,
                    {
                        "default": "Balanced — Fast & Clean (8 steps, 1-2MP)",
                        "tooltip": (
                            "Goal-oriented preset that coordinates VSA/Spark-Attn keep%, C2S coarse floor, PDD-32 sigma knots, "
                            "and solver/taper together:\n"
                            "- Balanced (8st): everyday 1-2MP sweet spot (~140s @ 10s 2MP), tapered GE + 18% VSA.\n"
                            "- Cinema Action (10st): 6 coarse/mid motion steps + 4 full-res + GE 2.0->1.0 + 20% VSA (~155s).\n"
                            "- Speed 4-Step Express: fastest ~68s draft/preview (0.5x coarse + Euler + 15% VSA).\n"
                            "- Speed Action (6st): punchy motion at ~100s.\n"
                            "- Organic Texture (8st): tapered variance-preserving ER-SDE for rain/water/film grain.\n"
                            "- Portrait / Talking Head (8st): Euler + Spark-Attn summary keys (zero 128x128 skin seams).\n"
                            "- Long Video (15-30s): balanced 0.5x coarse + 18% VSA guard.\n"
                            "- Low-Res Detail (16st): fine polish for 0.5-1MP runs.\n"
                            "- MiniMax H3 Base (25st): undistilled flow + dpmpp_2m + Spark-Attn.\n"
                            "- Reference Full-Res (8st): no coarse + 20% VSA + tapered GE ground-truth baseline.\n"
                            "- Custom: honors all Advanced knobs."
                        ),
                    },
                ),
                "steps_override": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 40,
                        "step": 1,
                        "tooltip": "0 = use the selected profile's optimal step count; set 4..40 to override steps directly while keeping the profile's sparse/C2S/solver calibration.",
                    },
                ),
            },
            "optional": {
                "profile_override": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional STRING profile name (e.g. wired from 'C2S Stress Test Prompt Suite' recommended_profile) to auto-select the matching profile dynamically.",
                    },
                ),
                "use_profile_settings": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "When enabled (and profile is not Custom), uses the profile's calibrated sparse attention, C2S, schedule, and solver settings. Turn off to override individual knobs below.",
                    },
                ),
                "sparse_method": (
                    ["vsa", "spark-attn", "sol-attn", "keep_upstream", "off"],
                    {
                        "default": "vsa",
                        "advanced": True,
                        "tooltip": (
                            "Block-sparse attention method applied to MODEL:\n"
                            "- 'vsa': FastH3-VSA 3D tiled attention (auto-falls back to spark-attn on non-VSA checkpoints).\n"
                            "- 'spark-attn': training-free summary-key attention (best for zero 128x128 seams on static portraits).\n"
                            "- 'sol-attn': adaptive threshold sparse attention.\n"
                            "- 'keep_upstream': keep an upstream BlockSparseAttention node untouched.\n"
                            "- 'off': do not apply block-sparse attention (dense / C2S sparse only)."
                        ),
                    },
                ),
                "vsa_keep_percent": (
                    "FLOAT",
                    {
                        "default": 18.0,
                        "min": 5.0,
                        "max": 60.0,
                        "step": 1.0,
                        "advanced": True,
                        "tooltip": "Percentage of key blocks kept exact by VSA/Spark-Attn. 10% is fast for 5s 720p; 18-20% eliminates 128x128 block seams on 10s 2MP static shots.",
                    },
                ),
                "sparse_start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "Sampling fraction where sparse attention starts (0.0 = from step 0).",
                    },
                ),
                "sparse_end_percent": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "Sampling fraction where sparse attention ends (1.0 = all steps; set ~0.85 on short <=5s clips to run the final step dense).",
                    },
                ),
                "enable_coarse": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Enable C2S progressive spatial resolution (off = full-res baseline every step).",
                    },
                ),
                "min_spatial_scale": (
                    "FLOAT",
                    {
                        "default": 0.65,
                        "min": 0.35,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "Coarse spatial floor. 0.65 (~736p on 1080p) preserves thin rails/foreground 3D physics; 0.50 (~540p) is fastest.",
                    },
                ),
                "delta": (
                    "FLOAT",
                    {
                        "default": 0.00010,
                        "min": 1e-6,
                        "max": 0.05,
                        "step": 1e-5,
                        "advanced": True,
                        "tooltip": "C2S spectral activation threshold delta (smaller = earlier expansion to full resolution).",
                    },
                ),
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "C2S sparse window threshold eta (used only when C2S native sparse attention runs).",
                    },
                ),
                "schedule_mode": (
                    PDD32_SCHEDULE_MODES,
                    {
                        "default": "pdd32_detail_tail",
                        "advanced": True,
                        "tooltip": "Exact PDD-32 knot distribution: 'pdd32_detail_tail' (cleanest final step), 'pdd32_extra_coarse' (more cheap motion steps), 'pdd32_uniform' (stock simple), 'dense_flow_beta' (undistilled H3 Base).",
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "Denoise fraction (1.0 for T2V/OmniRef; 0.4-0.7 for V2V refinement).",
                    },
                ),
                "ode_solver": (
                    ["gradient_estimation", "euler", "er_sde", "dpmpp_2m", "res_multistep"],
                    {
                        "default": "gradient_estimation",
                        "advanced": True,
                        "tooltip": "1-NFE solver: 'gradient_estimation' (best crisp fast motion when tapered to 1.0), 'euler' (cleanest/safest), 'er_sde' (organic rain/texture), 'dpmpp_2m'/'res_multistep' (12-25 steps).",
                    },
                ),
                "ge_gamma": (
                    "FLOAT",
                    {
                        "default": 1.8,
                        "min": 1.0,
                        "max": 3.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "[gradient_estimation] Early/mid-step velocity extrapolation (1.8-2.0 for dynamic motion).",
                    },
                ),
                "ge_gamma_end": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -1.0,
                        "max": 3.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "[gradient_estimation] Penultimate-step gamma (1.0 = tapers cleanly to pure Euler so late steps never amplify 128x128 VSA seams; -1.0 = constant ge_gamma).",
                    },
                ),
                "er_sde_noise": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.0,
                        "max": 1.5,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "[er_sde] Initial variance-preserving SDE churn (0.75-0.85 recommended).",
                    },
                ),
                "er_sde_noise_end": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.5,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "[er_sde] Penultimate-step churn (0.0 = tapers cleanly to exact deterministic ODE, zero speckles).",
                    },
                ),
                "er_sde_max_stage": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 3,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "[er_sde] Multistep order (2 for 6-12 step FastH3; 3 for 20-30 step H3 Base).",
                    },
                ),
                "debug_log": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Print active profile settings and the C2S EVAL REPORT after sampling.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "SIGMAS", "SAMPLER", "C2S_CONFIG")
    RETURN_NAMES = ("model", "sigmas", "sampler", "c2s_config")
    OUTPUT_TOOLTIPS = (
        "MODEL patched with the profile's sparse attention (VSA/Spark-Attn) + C2S progressive resolution -> wire into BasicGuider.",
        "Exact PDD-32 / Flow SIGMAS matching the profile & step count -> wire into SamplerCustomAdvanced.",
        "Configured C2S SAMPLER (with tapered gradient_estimation / er_sde / euler) -> wire into SamplerCustomAdvanced.",
        "Active C2S_CONFIG (optional: wire into C2S Schedule Preview).",
    )
    FUNCTION = "build_pipeline"
    CATEGORY = "sampling/C2S Diffusion"

    def build_pipeline(
        self,
        model: Any,
        profile: str,
        steps_override: int = 0,
        profile_override: Optional[str] = None,
        use_profile_settings: bool = True,
        sparse_method: str = "vsa",
        vsa_keep_percent: float = 18.0,
        sparse_start_percent: float = 0.0,
        sparse_end_percent: float = 1.0,
        enable_coarse: bool = True,
        min_spatial_scale: float = 0.65,
        delta: float = 0.00010,
        eta: float = 0.25,
        schedule_mode: str = "pdd32_detail_tail",
        denoise: float = 1.0,
        ode_solver: str = "gradient_estimation",
        ge_gamma: float = 1.8,
        ge_gamma_end: float = 1.0,
        er_sde_noise: float = 0.8,
        er_sde_noise_end: float = 0.0,
        er_sde_max_stage: int = 2,
        debug_log: bool = True,
    ):
        active_profile = profile
        if isinstance(profile_override, str) and profile_override.strip():
            cand = profile_override.strip()
            if cand in PIPELINE_PROFILES:
                active_profile = cand
            else:
                low = cand.lower()
                matched = next((p for p in PIPELINE_PROFILES if low in p.lower()), None)
                if matched is not None:
                    active_profile = matched
        prof = PIPELINE_PROFILES.get(active_profile, {})
        use_prof = bool(use_profile_settings and prof)

        eff_sparse = str(prof["sparse_method"]) if use_prof else str(sparse_method)
        eff_keep = float(prof["vsa_keep_percent"]) if use_prof else float(vsa_keep_percent)
        eff_coarse = bool(prof["enable_coarse"]) if use_prof else bool(enable_coarse)
        eff_min_sp = float(prof["min_spatial_scale"]) if use_prof else float(min_spatial_scale)
        eff_delta = float(prof["delta"]) if use_prof else float(delta)
        eff_eta = float(prof["eta"]) if use_prof else float(eta)
        eff_sched = str(prof["schedule_mode"]) if use_prof else str(schedule_mode)
        eff_steps = int(steps_override) if int(steps_override) > 0 else int(prof.get("steps", 8))
        eff_solver = str(prof["ode_solver"]) if use_prof else str(ode_solver)
        eff_ge_g = float(prof["ge_gamma"]) if use_prof else float(ge_gamma)
        eff_ge_end = float(prof["ge_gamma_end"]) if use_prof else float(ge_gamma_end)
        eff_er_n = float(prof["er_sde_noise"]) if use_prof else float(er_sde_noise)
        eff_er_end = float(prof["er_sde_noise_end"]) if use_prof else float(er_sde_noise_end)
        eff_er_st = int(prof["er_sde_max_stage"]) if use_prof else int(er_sde_max_stage)

        # 1. Apply BlockSparseAttention (VSA / Spark-Attn / Sol-Attn) cleanly when requested
        m_work = model
        has_vsa_weights = _detect_fasth3_vsa_weights(model)
        if eff_sparse == "vsa" and not has_vsa_weights:
            if debug_log:
                print("[C2S Pipeline] Checkpoint has no VSA to_gate_compress weights — switching sparse_method 'vsa' -> 'spark-attn'.", flush=True)
            eff_sparse = "spark-attn"

        if eff_sparse in ("vsa", "spark-attn", "sol-attn"):
            try:
                from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention
                m_work = apply_block_sparse_attention(
                    m_work,
                    tau=1.3,
                    topk_ratio=0.0 if eff_sparse == "sol-attn" else eff_keep / 100.0,
                    vsa=(eff_sparse == "vsa"),
                    spark_attn=(eff_sparse == "spark-attn"),
                    start_percent=float(sparse_start_percent),
                    end_percent=float(sparse_end_percent),
                    min_tokens=12288,
                    dense_blocks={0},
                    sink_conditioning="exact_kv_and_rows",
                    extra_tokens=0 if eff_sparse in ("vsa", "spark-attn") else 256,
                    verbose=False,
                )
            except Exception as exc:
                if debug_log:
                    print(f"[C2S Pipeline] WARNING: Could not apply {eff_sparse} ({exc}); continuing with incoming model.", flush=True)

        # 2. Build C2SConfig with fitted MiniMax H3 spectrum
        sp_spec = SPECTRUM_PRESETS["Video (MiniMax H3 / FastH3)"]
        c2s_cfg = C2SConfig(
            A_sp=float(sp_spec["A_sp"]),
            beta_sp=float(sp_spec["beta_sp"]),
            A_tm=float(sp_spec["A_tm"]),
            beta_tm=float(sp_spec["beta_tm"]),
            delta=eff_delta,
            eta=eff_eta,
            min_spatial_scale=eff_min_sp,
            min_temporal_scale=1.0,
            stage_mode="continuous",
            enable_coarse=eff_coarse,
            enable_sparse=True,
            attention_backend="auto",
            vsa_mode="auto_defer",
            use_timestep_alignment=True,
            spatial_align=2,
            cond_token_position="prefix",
            is_minimax_h3=True,
            debug_log=bool(debug_log),
        )

        # 3. Patch MODEL with C2S progressive resolution + RoPE alignment
        (patched_model,) = C2SModelPatcher().patch_model(m_work, c2s_cfg)

        # 4. Build exact PDD-32 / Flow SIGMAS from patched model
        (sigmas,) = C2SPDD32SchedulerNode().get_sigmas(
            model=patched_model,
            schedule_mode=eff_sched,
            steps=eff_steps,
            denoise=float(denoise),
        )

        # 5. Build C2S SAMPLER with calibrated solver & late-step tapers
        (sampler,) = C2SSamplerNode().get_sampler(
            c2s_config=c2s_cfg,
            ode_solver=eff_solver,
            er_sde_noise=eff_er_n,
            er_sde_noise_end=eff_er_end,
            er_sde_max_stage=eff_er_st,
            ge_gamma=eff_ge_g,
            ge_gamma_end=eff_ge_end,
        )

        if debug_log:
            extra_s = (
                f"ge={eff_ge_g:.2f}->{eff_ge_end:.2f}"
                if eff_solver == "gradient_estimation"
                else (f"er={eff_er_n:.2f}->{eff_er_end:.2f}(s{eff_er_st})" if eff_solver == "er_sde" else "")
            )
            print(
                f"[C2S Pipeline] Profile='{active_profile}' | sparse={eff_sparse}({eff_keep:.0f}%) | "
                f"coarse={eff_coarse}(floor={eff_min_sp:.2f}, delta={eff_delta:g}) | "
                f"sched={eff_sched}({eff_steps}st) | solver={eff_solver} {extra_s}".rstrip(),
                flush=True,
            )

        return (patched_model, sigmas, sampler, c2s_cfg)


class C2SStressPromptSuite:
    DESCRIPTION = (
        "Audiovisual Stress-Test Prompt Loader for MiniMax H3 / FastH3 presets. "
        "Ships 10 calibrated multi-person, multi-cut, fast/slow-motion, camera-move, fire/rain/lightning VFX, "
        "and layered foley/dialogue/music prompts in `prompts/` (one per C2S FastH3 Pipeline profile). "
        "Drop additional `.txt`, `.md`, or `.json` prompts into `prompts/` or point `custom_folder` to any "
        "directory on disk — no restart required. Wire `recommended_profile` -> `C2SFastH3Pipeline.profile_override` "
        "and `filename_prefix` -> `C2SH3DeRopeSave` to benchmark all presets cleanly."
    )

    @classmethod
    def INPUT_TYPES(cls):
        shipped = list_prompt_files(DEFAULT_PROMPTS_DIR)
        choices = ["Cycle by prompt_index"] + shipped
        default_choice = (
            "02_cinema_action_parkour_fire_vault.txt"
            if "02_cinema_action_parkour_fire_vault.txt" in shipped
            else (shipped[0] if shipped else "Cycle by prompt_index")
        )
        return {
            "required": {
                "prompt_select": (
                    choices,
                    {
                        "default": default_choice,
                        "tooltip": (
                            "Pick one of the 10 shipped preset stress-test prompts directly, or select "
                            "'Cycle by prompt_index' to iterate through `prompts/` (or `custom_folder`) by index."
                        ),
                    },
                ),
                "custom_folder": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "Optional folder path containing additional `.txt`, `.md`, or `.json` prompts "
                            "(loaded dynamically by `prompt_index` without restarting ComfyUI). Leave blank to use the shipped `prompts/` folder."
                        ),
                    },
                ),
                "prompt_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 9999,
                        "step": 1,
                        "control_after_generate": False,
                        "tooltip": (
                            "0-based index used when `prompt_select` is 'Cycle by prompt_index' or when `custom_folder` "
                            "is set (wraps modulo total prompts in the folder)."
                        ),
                    },
                ),
            },
            "optional": {
                "override_seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": False,
                        "advanced": True,
                        "tooltip": "-1 = use the prompt file's calibrated fixed benchmark seed; >= 0 = override with a custom seed.",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt_select: str,
        custom_folder: str = "",
        prompt_index: int = 0,
        override_seed: int = -1,
    ):
        import os
        folder = os.path.abspath(os.path.expanduser(custom_folder.strip())) if (custom_folder and custom_folder.strip()) else DEFAULT_PROMPTS_DIR
        files = list_prompt_files(folder)
        sig = []
        for fn in files:
            fp = os.path.join(folder, fn)
            try:
                st = os.stat(fp)
                sig.append((fn, int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                pass
        return f"{prompt_select}|{folder}|{prompt_index}|{override_seed}|{sig}"

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("prompt", "recommended_profile", "filename_prefix", "seed", "duration_sec", "info")
    OUTPUT_TOOLTIPS = (
        "Full audiovisual MiniMax H3 stress-test prompt -> wire into MiniMaxH3ReferenceToVideo / CLIPTextEncode.",
        "Matched C2S FastH3 Pipeline profile name -> wire into C2SFastH3Pipeline.profile_override.",
        "Clean output filename prefix -> wire into C2SH3DeRopeSave / C2SFastH3VAEDecodeSave.",
        "Calibrated fixed benchmark seed -> wire into RandomNoise (if converted to input).",
        "Recommended clip duration in seconds (10.0s, 15.0s, etc.) -> wire into frame-count math.",
        "Summary of the loaded prompt file, index, matched preset, and tested stress axes.",
    )
    FUNCTION = "load_prompt"
    CATEGORY = "sampling/C2S Diffusion"

    def load_prompt(
        self,
        prompt_select: str,
        custom_folder: str = "",
        prompt_index: int = 0,
        override_seed: int = -1,
    ):
        prompt, rec_profile, prefix, seed, dur, info = resolve_stress_prompt(
            prompt_select=prompt_select,
            custom_folder=custom_folder,
            prompt_index=prompt_index,
            override_seed=override_seed,
            valid_profiles=list(PIPELINE_PROFILES.keys()),
        )
        print(f"[C2S Stress Prompts] {info}", flush=True)
        return (prompt, rec_profile, prefix, seed, dur, info)


NODE_CLASS_MAPPINGS = {
    "C2SFastH3Pipeline": C2SFastH3Pipeline,
    "C2SStressPromptSuite": C2SStressPromptSuite,
    "C2SConfigNode": C2SConfigNode,
    "C2SModelPatcher": C2SModelPatcher,
    "C2SSamplerNode": C2SSamplerNode,
    "C2SPDD32SchedulerNode": C2SPDD32SchedulerNode,
    "C2SFastH3VAEDecodeSave": C2SFastH3VAEDecodeSave,
    "C2SH3DeRopeSave": C2SH3DeRopeSave,
    "C2SPowerSpectrumFit": C2SPowerSpectrumFit,
    "C2SSchedulePreview": C2SSchedulePreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "C2SFastH3Pipeline": "C2S FastH3 Pipeline (All-in-One)",
    "C2SStressPromptSuite": "C2S Stress Test Prompt Suite",
    "C2SConfigNode": "C2S Schedule Config",
    "C2SModelPatcher": "C2S Apply Sparse Attention (Model)",
    "C2SSamplerNode": "C2S Progressive Sampler",
    "C2SPDD32SchedulerNode": "C2S PDD-32 / Flow Scheduler",
    "C2SFastH3VAEDecodeSave": "C2S Fast H3 VAE Decode & Save (NVENC)",
    "C2SH3DeRopeSave": "C2S H3 De-Rope & Save (NVENC)",
    "C2SPowerSpectrumFit": "C2S Fit Power Spectrum (Latent)",
    "C2SSchedulePreview": "C2S Schedule Preview",
}
