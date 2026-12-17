# ComfyUI-C2S-Diffusion (v7 — MiniMax H3 / FastH3 Ready)

**Unofficial ComfyUI implementation** of **Coarse-to-Sparse (C2S) Diffusion** —
*Howard Xiao, Weiwei Wu, Gordon Wetzstein, Stanford University* —
[arXiv:2612.10446](https://arxiv.org/abs/2612.10446) ·
[project page](https://weiweiwu007.github.io/c2s/).
Training-free acceleration of pretrained Diffusion Transformers: the sampler runs
the early denoising steps on a **coarse latent resolution** and switches attention
to **local 3D windows** late in the trajectory, with the whole schedule derived in
closed form from the model's power spectrum (two hyperparameters: δ, η).

> ⚠️ **Tested on MiniMax H3 / FastH3 only** (FastVideo FastH3 8-Step V2 & OmniRef).
> Built and validated on ComfyUI 0.49.0 / PyTorch 2.13 (RTX 5090).

## Example output



https://github.com/user-attachments/assets/0cdb7d34-810b-437d-86da-0f676d0e52bc



FastH3 **OmniRef 8-Step** + C2S — 1920×1088 (2.0 MP), 124 frames @ 24 fps, 8 steps,
seed `87810657189914` — generated with the shipped workflow on an RTX 5090.
Poster (last frame):

![C2S FastH3 OmniRef final frame](assets/poster.jpg)

### Generation Time (RTX 5090 — 1920×1088, 124 frames, 8 steps)

With **C2S (`Balanced`, 3 full-res steps)**: **54.05 s** sampling (**66.82 s** total including Video + Audio VAE decode) vs **104 s** without C2S:

![C2S Eval Report — 54.05s sampling / 66.82s total vs 104s without C2S](assets/benchmark_eval_report.jpg)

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

## Example workflows

1. **[`example_workflows/c2s_fasth3_omniref_1080p.json`](example_workflows/c2s_fasth3_omniref_1080p.json)** — 5s 1920×1088 (124 frames, 8 steps, OmniRef reference-to-video) graph that generated the video above.
2. **[`example_workflows/h3_c2s_decode.json`](example_workflows/h3_c2s_decode.json)** — **10s 1920×1088 (243 frames, 4 steps) Fast Decode workflow** using `C2S PDD-32 / Flow Scheduler` (`pdd32_detail_tail`, 4 steps) + `Quality` + `euler` + **`C2S Fast H3 VAE Decode & Save (NVENC)`** with `minimax_h3_sol_vae_int8_convrot.safetensors` (**63.3 s** sampling + **5.9 s** decode/NVENC MP4 save with audio, avoiding 5.67 GB of float32 CPU RAM; vs **11.3 s** stock `VAEDecode` + `SaveVideo` with the same Sol VAE):

![C2S Fast H3 10s 1080p 4-step + Fast Sol-VAE NVENC last frame](assets/h3_c2s_decode_last_frame.jpg)

Models (FastH3 OmniRef — the ones used for the workflows):

| Node expects | File |
|---|---|
| UNETLoader | `fasth3_omniref_8step_pruned_int8_convrot.safetensors` |
| CLIPLoader (`type=minimax`) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| VAELoader (video) | `minimax_h3_sol_vae_int8_convrot.safetensors` *(recommended, ~3.5–4× faster non-causal 24L)* or `minimax_h3_video_vae_int8_convrot.safetensors` |
| VAELoader (audio) | `minimax_h3_audio_vae_fp32.safetensors` |
| ModelPreviewOverride | `taeh3.safetensors` (preview only — remove or bypass the node if you don't have it) |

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

## Long Videos (10–30s), Samplers & Sigma Schedules

### Tuning for Long Videos (RTX 5090 32 GB)

| Duration | Resolution | C2S Preset | VSA `keep_percent` / `dense_blocks` | Preview (`taeh3`) |
|---|---|---|---|---|
| **3–5 s** | 1.0–2.0 MP | `Quality` or `Balanced` | `10%` / `"0"` | On |
| **10–15 s** | 1.0–1.5 MP (or 2 MP) | `Balanced` | `7–8%` / `""` (at 2 MP) | Optional |
| **20–30 s** | 0.5–1.0 MP | `Fast` or `Balanced` | `5–6%` / `""` | Bypass |

- **`BlockSparseAttention` (VSA):** Block `0` runs dense (`O(N²)`) when `dense_blocks="0"`; clearing `dense_blocks=""` on 12–30s high-res clips avoids a major attention time & VRAM spike. At 10–30s you can lower `keep_percent` to `5–8%` (each query still attends to more tokens than `10%` at 5s).
- **Keep `ref_image_size = "match"`** on `MiniMaxH3ReferenceToVideo` (never `"max"` on long clips), keep **`min_temporal_scale = 1.0`** and **`vsa_mode = "auto_defer"`** (preserves ComfyUI's 4K-token chunked QKV producer), and use `minimax_h3_video_vae_int8_convrot.safetensors` (`MiniMaxH3VideoVAE` natively runs temporally chunked windowed decoding; watch system RAM on 20–30s @ 2 MP since decoded float32 RGB frames reach ~18 GB).
- **Trained duration:** MiniMax H3's trained single-shot range is ~124–362 frames (~5–15s); for 20–30s consider `0.5–1.0 MP` or chaining shots with `MiniMaxH3ImageToVideo` / `MiniMaxH3AddGuide`.

### Samplers & Sigma Schedules

- **Built-in C2S solvers (`C2S Progressive Sampler`, all 1 NFE/step except `heun`, bit-for-bit reproducible per seed, automatic multistep history reset on C2S resolution jumps):**
  - **`euler`**: Cleanest & mathematically exact for FastH3 OmniRef PDD-32 (`FinalLayer._pdd_head` already outputs the exact `dt`-weighted velocity integral over `[sigma_i → sigma_{i+1}]`).
  - **`er_sde`**: Extended Reverse-Time SDE — evaluates strictly on exact PDD-32 knots while adding controlled SDE micro-texture (skin, hair, foliage) with far less flicker than `lcm` or `euler_ancestral`. Under **Advanced**, set **`er_sde_max_stage = 2`** (recommended for 6–8 step PDD-32; `3` for 20–30 step dense H3) and **`er_sde_noise = 0.7–0.85` + `er_sde_noise_end = 0.0`** to taper SDE noise to zero before the final frame (rich texture with zero late grain or color drift).
  - **`gradient_estimation`**: Deterministic crisp detail/contrast boost over `euler` with zero stochastic flicker (`ge_gamma = 2.0` default in Advanced).
  - **`dpmpp_2m`**: 2nd-order deterministic log-SNR multistep for smooth motion and sharp edges.
  - **`res_multistep`**: Exponential-integrator multistep — best deterministic choice for **non-PDD** dense `MiniMax H3 Base` (`pdd_steps = 1`) or DMD2 `FastH3 V2`.
  - **`heun`** (2 NFE/step, ~2× slower): For dense `pdd_steps = 1` base models only — avoid mid-step 2nd-order solvers (`heun`, `res_2s`) on PDD-32 because midpoint `sigma_mid` breaks PDD-32's `argmin` head lookup.
  - **Preset pairing tip:** Because C2S resets multistep history on each resolution jump (`Exp = YES`), multistep solvers (`er_sde`, `dpmpp_2m`, `gradient_estimation`, `res_multistep`) pair best with **`Quality`** or **`Balanced`** (2 jumps, so Stage 2+ fires at full resolution) rather than **`Fast`** (3 consecutive late jumps).
- **Sigma schedules & optional `C2S PDD-32 / Flow Scheduler` node (drop-in replacement for `BasicScheduler`):**
  - FastH3 OmniRef's 32-head PDD output layer is distilled on the exact uniform base grid `k / 32` under `shift = 12.0` (`MiniMaxH3SigmaShift(12, 3)`). Stock `BasicScheduler → simple` lands cleanly on those knots at **`4 / 8 / 16 / 32`** steps, whereas arbitrary warped schedulers (`beta`, `karras`, `exponential`) bunch/skip PDD heads unevenly and risk exposure/color drift.
  - **`C2S PDD-32 / Flow Scheduler`** auto-reads `shift_video` and `pdd_steps` from the model and emits strictly exact integer PDD-32 knots (**zero** head-snapping error):
    - **`pdd32_detail_tail`** *(recommended with `er_sde` / `euler`)*: shrinks the final denoising jump from `0.632 → 0` to **`0.444 → 0`** at 8 steps (`k = [32,27,22,17,12,8,5,2,0]`) and from `0.706 → 0` to **`0.554 → 0`** at 6 steps (`k = [32,26,20,14,8,3,0]`). Great combo for 6–8 step runs: **`Quality` + `pdd32_detail_tail` + `er_sde` (`er_sde_noise=0.8, er_sde_noise_end=0.0`)**.
    - **`pdd32_extra_coarse`**: packs extra cheap 25%-token coarse steps early for fast motion + a crisp late tail (great at 8–10 steps).
    - **`pdd32_uniform`**: uniform exact PDD-32 knots (matches `BasicScheduler simple` at `4/8/16/32` steps, snaps cleanly on `6/10/12`).
    - **`dense_flow_beta`**: smooth S-curved flow schedule for non-PDD dense `MiniMax H3 Base` (15–50 steps).

## TL;DR — Porting & MiniMax H3 / ComfyUI 0.49 Adaptations

Porting C2S from the paper's reference setting to live **ComfyUI 0.49 + MiniMax H3 / FastH3** (1080p audio-video, OmniRef, 8-step PDD-32 distillation, VSA) required several non-trivial architectural adaptations:

- **Flat-packed 3D latents (`[B, 1, N]`):** ComfyUI 0.49's `CFGGuider` packs MiniMax H3's `(video, audio)` `NestedTensor` into a flat 3D tensor before sampling. C2S intercepts `latent_shapes` in `OUTER_SAMPLE`, unpacks/re-packs the video stream per coarse step, updates `latent_shapes` consistently across `KSamplerX0Inpaint`, `CFGGuider.conds[*]['model_conds']`, and `c_dict` (element-count-guarded so Context Windows slicing `T` on 15–30s runs stays intact), and upsamples both `denoised` and `x` before preview callbacks (`taeh3`).
- **Mutation-safe runtime state & zero VRAM leaks (`c2s/state.py`):** ComfyUI's `copy_nested_dicts` recursively clones every `dict`/`list` in `transformer_options`, silently detaching plain-dict state across wrappers. Wrapping runtime state in a lightweight non-dict `C2SRuntimeState` preserves a single shared reference end-to-end, while a `try ... finally` block in `sample_c2s` releases all per-run cached layouts/tensors immediately on completion or interrupt (verified **0 bytes** VRAM growth across 5 consecutive CUDA runs; global DCT/Flex caches are strictly LRU-bounded).
- **Orthonormal DCT-II instead of periodic FFT (`c2s/spectral_ops.py`):** Periodic `fftn` introduces a `-8 px` half-pixel spatial shift and wrap-around Gibbs border ringing (`0.985`), plus even-size Nyquist asymmetry. Replacing it with cached Orthonormal DCT-II applied **only along dimensions that change** cuts shift to `< 0.0001 px`, lowers border ringing **145×** (`0.00678`), eliminates temporal leakage (`0.0` when `T` is locked), and preserves unit noise variance (`std ≈ 1.001`).
- **Center-aligned MiniMax H3 coarse RoPE (`_build_aligned_h3_coarse_layout`):** MiniMax H3's default `endpoint=False` axis mapping (`arange(n)/n`) shifts a 0.5× coarse grid by **`+16 px`** relative to full-res `ref_img` and late steps, causing wavy static-background ghosts. Rebuilding the coarse `PackedLayout` with center-aligned coordinates `u_i = (i + 0.5)/n_cur - 0.5/n_full` reduces RoPE spatial drift to **`8.9e-15`**.
- **Distilled PDD-32 head & audio-stream timestep alignment:** When spectral noise expansion shifts `sigma` upward (`use_timestep_alignment=True`), C2S injects the exact `[sigma_model, sigma_next]` pair into `sample_sigmas` so MiniMax H3's 32-head PDD `FinalLayer` integrates the true interval instead of snapping to the prior sigma, re-noises the unexpanded stereo audio stream via `align_flow_stream_timestep` to stay on the flow-matching marginal, and spectrally downsamples `fl2va` keyframes with amplitude preservation.
- **FastH3-VSA coexistence & compiled sparse kernels (`c2s/sparse_attention.py`):** Reads ComfyUI's `minimax_h3_layout` directly (skipping `TokenRefiner`, keeping text/ref/keyframe/audio prefix tokens and block 0 100% dense). Defaults to `vsa_mode="auto_defer"` to preserve FastH3's trained VSA `to_gate_compress` layers while stacking C2S progressive resolution on top (**1.53×–2.00×** faster at 1080p: ~52–65s vs 102.5s baseline on RTX 5090). For dense-trained models, C2S supports **ComfyUI Spark-Attn** (`comfy_kitchen.sol_attn`), **spatially-tiled `torch.flex_attention` 3D** (device-tensor window params for zero Triton recompilation, ~1.5× faster than dense SDPA), NATTEN NA3D, FlashAttention, and chunked SDPA.
- **Fast Streaming Sol-H3-VAE Decode + NVENC (`c2s/fast_vae.py`, `C2S Fast H3 VAE Decode & Save (NVENC)`):** Replaces `VAEDecode` + `VAEDecodeAudio` + `CreateVideo` + `SaveVideo` in one node. Caches `NonCausalViT3DDecoder` CPU geometry tables (bounded LRU, 0 VRAM), precomputes the 2 shift-parity 3D RoPE tables instead of recomputing 24× (**`0.00e+00`** bit-exact parity), finalizes each 17-frame block directly to `uint8` on GPU (4× less PCIe bandwidth, eliminates the 6–18 GB float32 CPU RAM spike on 10–30s 2MP clips), and streams asynchronously to `h264_nvenc` / `hevc_nvenc` / `av1_nvenc` with BT.709/sRGB High-profile tags, single-pass audio muxing, embedded ComfyUI workflow metadata, and auto-swap protection if video/audio VAEs are reversed. Benchmarked on RTX 5090 (10s / 243f @ 1920×1088): **5.90 s** total vs **11.28 s** stock Sol-VAE + `SaveVideo`.
- **Empirically fitted H3 spectrum, PDD-32 exact-knot scheduler & preset-first UI:** Uses a power law fitted directly on MiniMax H3 latents (`A_sp=48.016, beta_sp=2.421, A_tm=1.111, beta_tm=0.059`, locking `min_temporal_scale=1.0` for the white temporal spectrum & `17k+5` audio-synced grid). Ships `C2S Progressive Sampler` with 1-NFE expansion-safe `euler`, `er_sde` (with late-step noise taper), `gradient_estimation`, `dpmpp_2m`, and `res_multistep`, plus the optional `C2S PDD-32 / Flow Scheduler` emitting exact integer PDD-32 knots. `C2S Schedule Config` exposes only the `preset` dropdown (`Quality`, `Balanced`, `Fast`, `Ultra-Clean`, `FastH3 V2`, `MiniMax H3 Base`, `Custom`) by default and tucks all 18 tuning knobs (including `use_preset_hyperparams`) into ComfyUI's collapsible **Advanced** drawer.

## License

MIT (see `LICENSE`). Unofficial implementation — all mathematical credit to
Xiao, Wu & Wetzstein (arXiv:2612.10446).
