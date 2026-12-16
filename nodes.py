"""
ComfyUI Custom Nodes for Coarse-to-Sparse (C2S) Diffusion (arXiv:2612.10446).

Full support for Image DiTs (FLUX, Ideogram), Video DiTs (WAN 2.2), and
Audio-Video DiTs (MiniMax H3 / FastVideo FastH3 8-Step V2 & OmniRef).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, Tuple

import torch

from .c2s.schedule import (
    C2SConfig,
    MODEL_PRESETS,
    SPECTRUM_PRESETS,
    build_resolution_schedule,
    compute_sparse_window,
    fit_power_spectrum_from_latents,
)
from .c2s.sparse_attention import make_c2s_attention_override
from .c2s.spectral_ops import find_visual_part, is_nested_latent
from .c2s.sampler import sample_c2s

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


# ---------------------------------------------------------------------------
# 1. C2S Config Node
# ---------------------------------------------------------------------------

class C2SConfigNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(MODEL_PRESETS.keys()), {"default": "FastH3 8-Step V2 (768p / 1MP)"}),
                "delta": ("FLOAT", {"default": 0.02, "min": 0.0001, "max": 0.99, "step": 0.001, "round": 0.0001}),
                "eta": ("FLOAT", {"default": 0.15, "min": 0.001, "max": 0.99, "step": 0.01, "round": 0.001}),
                "min_spatial_scale": ("FLOAT", {"default": 0.5, "min": 0.125, "max": 1.0, "step": 0.025}),
                "min_temporal_scale": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "stage_mode": (["continuous", "discrete"], {"default": "continuous"}),
                "enable_coarse": ("BOOLEAN", {"default": True}),
                "enable_sparse": ("BOOLEAN", {"default": True}),
                "attention_backend": (["auto", "flash_attn", "natten", "sdpa"], {"default": "auto"}),
                "vsa_mode": (["auto_defer", "force_c2s_sparse", "coarse_only"], {"default": "auto_defer"}),
                "use_timestep_alignment": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "A_sp_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "beta_sp_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "A_tm_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
                "beta_tm_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "spatial_align": ("INT", {"default": 2, "min": 1, "max": 16, "step": 1}),
                "cond_token_position": (["auto", "prefix", "suffix"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("C2S_CONFIG",)
    RETURN_NAMES = ("c2s_config",)
    FUNCTION = "create_config"
    CATEGORY = "sampling/C2S Diffusion"

    def create_config(
        self,
        preset: str,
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
        A_sp_override: float = 0.0,
        beta_sp_override: float = 0.0,
        A_tm_override: float = 0.0,
        beta_tm_override: float = 0.0,
        spatial_align: int = 2,
        cond_token_position: str = "auto",
    ) -> Tuple[C2SConfig]:
        p = MODEL_PRESETS.get(preset, MODEL_PRESETS["Custom"])
        spec = SPECTRUM_PRESETS[p["spectrum"]]
        is_h3 = bool(p.get("is_minimax_h3", False))

        if preset != "Custom":
            eff_delta = float(p["delta"])
            eff_eta = float(p["eta"])
            eff_min_sp = float(p["min_spatial_scale"])
            eff_min_tm = float(p["min_temporal_scale"])
            eff_align = int(p.get("spatial_align", spatial_align))
            eff_cond_pos = str(p.get("cond_token_position", "auto")) if cond_token_position == "auto" else cond_token_position
        else:
            eff_delta = float(delta)
            eff_eta = float(eta)
            eff_min_sp = float(min_spatial_scale)
            eff_min_tm = float(min_temporal_scale)
            eff_align = int(spatial_align)
            eff_cond_pos = cond_token_position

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
        )
        return (cfg,)


# ---------------------------------------------------------------------------
# 2. C2S Model Patcher (Sparse Attention Hook + FastH3 VSA Coexistence)
# ---------------------------------------------------------------------------

class C2SModelPatcher:
    """
    Patches a ComfyUI MODEL with C2S spatiotemporal sparse attention (Eq. 10 & 12).

    MiniMax H3 / FastH3 behavior:
      - Safely unwraps NestedTensor((video, audio)) inputs in the UNet wrapper.
      - In `vsa_mode="auto_defer"` (default), if FastH3's VSA (`Model Sparse Attention`
        or `H3 VSA Attention`) is already attached to the model, C2S preserves VSA's
        trained attention path and still enables C2S progressive resolution!
      - If no VSA override is attached, C2S installs its 3D spatiotemporal sparse
        attention while keeping audio, text, and reference tokens 100% dense.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "c2s_config": ("C2S_CONFIG",),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch_model"
    CATEGORY = "sampling/C2S Diffusion"

    def patch_model(self, model: Any, c2s_config: C2SConfig):
        m = model.clone()
        topts = m.model_options.setdefault("transformer_options", {})
        c2s_state = topts.setdefault("c2s_state", {})
        c2s_state["config"] = c2s_config

        has_vsa_weights = _detect_fasth3_vsa_weights(m)
        prev_override = topts.get("optimized_attention_override", None)
        if has_vsa_weights:
            c2s_state["is_minimax_h3"] = True

        # Wrap unet function so standard KSamplers & NestedTensor AV models populate state
        prev_wrapper = m.model_options.get("model_function_wrapper", None)

        def c2s_unet_wrapper(apply_model_fn, params):
            x_in = params.get("input", None)
            timestep = params.get("timestep", None)
            if x_in is not None:
                _, primary = find_visual_part(x_in)
                c2s_state["latent_shape"] = tuple(primary.shape)
                if "full_latent_shape" not in c2s_state:
                    c2s_state["full_latent_shape"] = tuple(primary.shape)
                if is_nested_latent(x_in) and primary.ndim == 5 and primary.shape[1] == 24:
                    c2s_state["is_minimax_h3"] = True
            if timestep is not None and "sigma" not in c2s_state:
                t_val = float(timestep.flatten()[0].item())
                c2s_state["sigma"] = t_val / 1000.0 if t_val > 1.05 else t_val
            if prev_wrapper is not None:
                return prev_wrapper(apply_model_fn, params)
            return apply_model_fn(params["input"], params["timestep"], **params["c"])

        m.set_model_unet_function_wrapper(c2s_unet_wrapper)

        # Respect FastH3 VSA / existing sparse attention when requested
        if c2s_config.vsa_mode == "coarse_only":
            return (m,)
        if c2s_config.vsa_mode == "auto_defer" and prev_override is not None and (has_vsa_weights or c2s_config.is_minimax_h3):
            print("[C2S] Detected existing attention override (e.g., FastH3 VSA / Sage) — deferring sparse attention and keeping C2S progressive resolution active.")
            return (m,)

        override = make_c2s_attention_override(c2s_config, c2s_state, prev_override=prev_override)
        topts["optimized_attention_override"] = override
        return (m,)


# ---------------------------------------------------------------------------
# 3. C2S Progressive-Resolution Sampler Node
# ---------------------------------------------------------------------------

class C2SSamplerNode:
    """
    Returns a ComfyUI `SAMPLER` implementing the C2S progressive-resolution
    denoising loop with spectral noise expansion and timestep alignment.

    Use `res_multistep` (default) for FastH3 8-Step V2 T2V/I2V, or `euler` for
    FastH3 OmniRef / FLUX / WAN 2.2. Connect to `SamplerCustomAdvanced`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "c2s_config": ("C2S_CONFIG",),
                "ode_solver": (["res_multistep", "euler", "heun"], {"default": "res_multistep"}),
            }
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/C2S Diffusion"

    def get_sampler(self, c2s_config: C2SConfig, ode_solver: str):
        sampler_fn = partial(sample_c2s, c2s_config=c2s_config, ode_solver=ode_solver)
        if HAS_COMFY:
            sampler = comfy.samplers.KSAMPLER(sampler_fn)
        else:
            sampler = sampler_fn
        return (sampler,)


# ---------------------------------------------------------------------------
# 4. C2S Power Spectrum Estimator Node (Sec. B.1)
# ---------------------------------------------------------------------------

class C2SPowerSpectrumFit:
    """
    Measures the orthonormal Fourier power spectrum of encoded VAE latents
    (including MiniMax H3 NestedTensor AV latents) and fits (A_sp, beta_sp, A_tm, beta_tm).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("A_sp", "beta_sp", "A_tm", "beta_tm", "summary")
    FUNCTION = "fit_spectrum"
    CATEGORY = "sampling/C2S Diffusion"

    def fit_spectrum(self, latent: Dict[str, Any]):
        samples = latent["samples"]
        _, primary = find_visual_part(samples)
        A_sp, beta_sp, A_tm, beta_tm = fit_power_spectrum_from_latents(samples)
        summary = (
            f"Fitted C2S Power Spectrum (video shape={tuple(primary.shape)}):\n"
            f"  Spatial:  A_sp = {A_sp:.2f}, beta_sp = {beta_sp:.3f}\n"
            f"  Temporal: A_tm = {A_tm:.2f}, beta_tm = {beta_tm:.3f}"
        )
        return (A_sp, beta_sp, A_tm, beta_tm, summary)


# ---------------------------------------------------------------------------
# 5. C2S Schedule Inspector / Preview Node
# ---------------------------------------------------------------------------

class C2SSchedulePreview:
    """
    Inspect the per-step latent resolution and sparse attention window sizes.
    For MiniMax H3 / FastH3: use `vae_downscale=16`, `patch_size=2`, `steps=8`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "c2s_config": ("C2S_CONFIG",),
                "width": ("INT", {"default": 1344, "min": 256, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 768, "min": 256, "max": 8192, "step": 32}),
                "latent_frames": ("INT", {"default": 37, "min": 1, "max": 256, "step": 1}),
                "steps": ("INT", {"default": 8, "min": 2, "max": 200, "step": 1}),
                "vae_downscale": ("INT", {"default": 16, "min": 4, "max": 32, "step": 4}),
                "patch_size": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("schedule_table",)
    FUNCTION = "preview"
    CATEGORY = "sampling/C2S Diffusion"

    def preview(
        self,
        c2s_config: C2SConfig,
        width: int,
        height: int,
        latent_frames: int,
        steps: int,
        vae_downscale: int,
        patch_size: int,
    ):
        target_h = max(2, height // vae_downscale)
        target_w = max(2, width // vae_downscale)
        target_t = max(1, latent_frames)

        sigmas = torch.linspace(1.0, 0.0, steps + 1).tolist()
        res_sched = build_resolution_schedule(sigmas, target_h, target_w, target_t, c2s_config)

        full_t_tok = target_t
        full_h_tok = max(1, target_h // patch_size)
        full_w_tok = max(1, target_w // patch_size)

        lines = [
            f"C2S Schedule (target latent={target_t}x{target_h}x{target_w}, delta={c2s_config.delta}, eta={c2s_config.eta}, h3={c2s_config.is_minimax_h3})",
            "Step |  t    | Latent (TxHxW)  | Tokens (TxHxW) | Sparse Win (Tm x Sp)",
            "-----+-------+-----------------+----------------+---------------------",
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
                f"{i:4d} | {t_val:5.3f} | {t_i:2d}x{h_i:4d}x{w_i:<4d}    | "
                f"{tt:2d}x{ht:3d}x{wt:<3d}      | {win_tm:2d} x {win_sp:3d}"
            )
        return ("\n".join(lines),)


NODE_CLASS_MAPPINGS = {
    "C2SConfigNode": C2SConfigNode,
    "C2SModelPatcher": C2SModelPatcher,
    "C2SSamplerNode": C2SSamplerNode,
    "C2SPowerSpectrumFit": C2SPowerSpectrumFit,
    "C2SSchedulePreview": C2SSchedulePreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "C2SConfigNode": "C2S Schedule Config",
    "C2SModelPatcher": "C2S Apply Sparse Attention (Model)",
    "C2SSamplerNode": "C2S Progressive Sampler",
    "C2SPowerSpectrumFit": "C2S Fit Power Spectrum (Latent)",
    "C2SSchedulePreview": "C2S Schedule Preview",
}
