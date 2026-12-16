

https://github.com/user-attachments/assets/e9742bd0-576e-4733-826f-a3d4921bbf8f

# ComfyUI-C2S-Diffusion (v1.1 — MiniMax H3 / FastH3 Ready)

**Unofficial ComfyUI implementation** of **Coarse-to-Sparse (C2S) Diffusion** —
*Howard Xiao, Weiwei Wu, Gordon Wetzstein, Stanford University* —
[arXiv:2612.10446](https://arxiv.org/abs/2612.10446) ·
[project page](https://weiweiwu007.github.io/c2s/).
Training-free acceleration of pretrained Diffusion Transformers: the sampler runs
the early denoising steps on a **coarse latent resolution** and switches attention
to **local 3D windows** late in the trajectory, with the whole schedule derived in
closed form from the model's power spectrum (two hyperparameters: δ, η).

> ⚠️ **Tested on MiniMax H3 / FastH3 only** (FastVideo FastH3 8-Step V2 & OmniRef).
> The node layer also carries presets for WAN 2.2, FLUX and Ideogram 4 from the
> paper's model families, but these paths have **not been validated yet** — try
> them and open an issue.

## Example output

https://github.com/erosDiffusion/ComfyUI-C2S-Diffusion/releases/download/v1.1.0/h3_c2s_00002_.mp4

FastH3 **OmniRef 8-Step** + C2S — 1920×1088 (2.0 MP), 124 frames @ 24 fps, 8 steps,
seed `87810657189914` — generated with the shipped workflow on an RTX 5090.
Poster (last frame):

![C2S FastH3 OmniRef final frame](assets/poster.jpg)

## Installation

Place this folder into `ComfyUI/custom_nodes/` — by git clone:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/erosDiffusion/ComfyUI-C2S-Diffusion.git
```

or from a ZIP: extract so that `ComfyUI/custom_nodes/ComfyUI-C2S-Diffusion/__init__.py` exists.

Restart ComfyUI. Requirements are just `torch>=2.1.0` and `tqdm` (already in any
ComfyUI environment). Optional faster kernels — used automatically when present:

```bash
pip install flash-attn   # 2D image alternating 1D sliding-window attention
pip install natten       # 3D video neighborhood attention (NA3D)
```

Without them a chunked PyTorch SDPA fallback runs (correct, a bit slower).

## Example workflow

[`example_workflows/c2s_fasth3_omniref_1080p.json`](example_workflows/c2s_fasth3_omniref_1080p.json)
is the exact 26-node graph that generated the video above — drag it onto the
ComfyUI canvas (API-format JSON, auto-converted on load).

Models (FastH3 OmniRef — the ones used for the video):

| Node expects | File |
|---|---|
| UNETLoader | `fasth3_omniref_8step_pruned_int8_convrot.safetensors` |
| CLIPLoader (`type=minimax`) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| VAELoader (video) | `minimax_h3_video_vae_int8_convrot.safetensors` |
| VAELoader (audio) | `minimax_h3_audio_vae_fp32.safetensors` |
| ModelPreviewOverride | `taeh3.safetensors` (preview only — remove the node if you don't have it) |

Images: the `assets/` folder ships with

- [`assets/start_frame.jpg`](assets/start_frame.jpg) — the **starting frame** of the
  example video: feed it to the `LoadImage` node to reproduce the exact run (or use
  it as your own reference),
- [`assets/ref_input.jpg`](assets/ref_input.jpg) — the reference image actually
  loaded in the example run,
- [`assets/poster.jpg`](assets/poster.jpg) — final frame poster.

Copy the images you want into ComfyUI's `input/` folder (or pick any image in the
`LoadImage` node).

Settings used for the video (all inside the JSON): `ResolutionSelector` 16:9 @
**2.0 MP** (multiple of 32 → 1920×1088), `MiniMaxH3SigmaShift` 12/3,
`BasicScheduler` **8 steps** `simple`, `euler`, production `BlockSparseAttention
(vsa)` left active, and C2S at `preset = FastH3 OmniRef 8-Step`,
`delta = 0.02`, `eta = 0.15`, `min_spatial_scale = 0.5`, `stage_mode = continuous`,
`vsa_mode = auto_defer`. The three C2S nodes are `C2S Schedule Config` →
`C2S Apply Sparse Attention (Model)` → `C2S Progressive Sampler`; everything else
is a stock FastH3 chain.

## FastVideo FastH3 (MiniMax H3) Compatibility

FastH3 in ComfyUI (`FastVideo/FastVideo-FastH3-Comfy`) has several unique architectural requirements that are handled natively in this pack:

1. **AV `NestedTensor((video, audio))` Latents:** MiniMax H3 passes `[B, 24, T_v, H/16, W/16]` video and `[B, 32, 2, T_a]` stereo audio packed in a `NestedTensor`. C2S unwraps the `NestedTensor`, runs progressive spatial coarse-to-fine + spectral noise expansion on the **video** branch only, and keeps the **audio** branch phase-locked and untouched.
2. **Locked Temporal Grid (`17k + 5`):** MiniMax H3 presets automatically lock `min_temporal_scale = 1.0` and `spatial_align = 2` (32px pixel multiple for 16× VAE + 2×2 patchify) so audio sync and I2V/first-last-frame keyframes never drift.
3. **`res_multistep` 8-Step Solver:** FastH3 8-Step V2 is DMD2-distilled for 8 steps with `res_multistep` (or `euler` for OmniRef). `C2S Progressive Sampler` includes a NestedTensor-safe `res_multistep` solver that cleanly resets multistep history across spatial resolution transitions.
4. **FastH3 VSA Coexistence (`vsa_mode`):** FastH3 checkpoints carry trained `to_gate_compress` VSA layers. With `vsa_mode = "auto_defer"` (default), if you already have ComfyUI's `Model Sparse Attention (vsa)` or `H3 VSA Attention (FastH3)` wired before C2S, C2S preserves FastH3's trained VSA attention and stacks **C2S progressive spatial resolution** on top. If VSA is not active, C2S applies its own 3D spatiotemporal sparse attention while keeping all audio, Qwen3-VL text, and reference tokens 100% dense.
5. **I2V / `denoise_mask` Safety:** If a pixel-locked `denoise_mask` is active on the sampler, C2S automatically disables spatial downsampling to prevent mask shape mismatches while still running sparse attention.

## Hyperparameters (paper Sec. 3)

- `delta` (δ): spectral error tolerance → how long the sampler stays coarse.
  Larger δ = more coarse steps = faster but riskier (start 0.005–0.02).
- `eta` (η): attention window budget → smaller η = sparser windows (start 0.10–0.15).
- `min_spatial_scale`: coarse-grid floor (0.5 = half resolution at the coarsest stage).
- Presets pre-fit the per-model power laws (A, β); `A_sp_override` etc. let you
  re-fit on your own latents with the `C2S Fit Power Spectrum (Latent)` node, and
  `C2S Schedule Preview` shows the resulting stage/window table before you run.
- Grid switches use **unitary-FFT spectral resampling + spectral noise expansion +
  timestep alignment** (paper §3 / SPEED): band energies are preserved exactly, and
  the re-noised state stays on the model's training manifold — which is what makes
  coarse stages safe under DMD-style 8-step distillation. Naive bilinear latent
  upsampling, by contrast, collapses distilled chains (≈4× excess LF noise energy).

## License

MIT (see `LICENSE`). Unofficial implementation — all mathematical credit to
Xiao, Wu & Wetzstein (arXiv:2612.10446).
