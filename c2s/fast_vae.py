"""
Fast streaming MiniMax H3 Video VAE decoder + hardware NVENC MP4 writer.

Optimizations over ComfyUI's stock VAEDecode -> CreateVideo -> SaveVideo path:
1. Works directly with Sol-H3-VAE's `NonCausalViT3DDecoder` (24L, zero spatial/temporal
   tiling overlap) and caches CPU geometry tables across runs (bounded LRU, 0 VRAM).
2. Precomputes the 2 shift-parity 3D RoPE tables once per decode instead of recomputing
   cos/sin 24 times (12x fewer RoPE trig ops, bit-identical output).
3. Finalizes each decoded 5-latent block straight to `uint8` on GPU (4x smaller PCIe
   transfer, eliminates the 6-18 GB CPU float32 IMAGE tensor allocation on 10-30s 2MP
   videos) and streams blocks asynchronously into a background `ffmpeg` NVENC encoder
   so GPU block decode overlaps with hardware H.264/HEVC/AV1 encoding.
4. Embeds ComfyUI `prompt` and `workflow` metadata via ffmetadata (immune to OS
   command-line length limits) and muxes audio in a single pass.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from typing import Any, Dict, Generator, Optional, Tuple

import numpy as np
import torch

from .spectral_ops import find_visual_part, is_nested_latent

# Bounded CPU-only geometry cache for NonCausalViT3DDecoder (zero VRAM retained)
_SOL_GEO_CACHE: "OrderedDict[Tuple[int, int, int, int, int, int, int], Dict[str, Any]]" = OrderedDict()
_SOL_GEO_CACHE_MAX = 4

# Cap precomputed GPU RoPE table size to ~250 MB so 30s 2MP clips stay safe on 32 GB GPUs
_MAX_PRECOMPUTED_ROPE_TOKENS = 700_000


def _get_cached_sol_geometry(decoder: Any, T: int, H: int, W: int) -> Dict[str, Any]:
    key = (
        T,
        H,
        W,
        int(decoder.window),
        int(decoder.block),
        int(decoder.time_shift),
        int(decoder.num_global),
    )
    geo = _SOL_GEO_CACHE.get(key)
    if geo is not None:
        _SOL_GEO_CACHE.move_to_end(key)
        return geo
    geo = decoder._build_geometry(T, H, W)
    _SOL_GEO_CACHE[key] = geo
    while len(_SOL_GEO_CACHE) > _SOL_GEO_CACHE_MAX:
        _SOL_GEO_CACHE.popitem(last=False)
    return geo


@torch.no_grad()
def fast_noncausal_iter_decode(
    decoder: Any,
    z: torch.Tensor,
) -> Generator[Tuple[int, torch.Tensor], None, None]:
    """
    Bit-identical drop-in replacement for `NonCausalViT3DDecoder.iter_decode(z)`
    that caches CPU geometry tables and precomputes the 2 shift-parity RoPE tables
    instead of recomputing `pos_embed` on all 24 layers.
    """
    import comfy.ops
    from comfy.ldm.minimax.vae import unpatchify
    from comfy.ldm.modules.attention import optimized_attention

    _, C, T, H, W = z.shape
    heads, dh, D, S, R = decoder.heads, decoder.dim_head, decoder.dim, decoder.num_global, decoder.ring
    dev = z.device

    geo = _get_cached_sol_geometry(decoder, T, H, W)
    rows, slot_rows = geo["rows"], geo["slot_rows"]
    total_rows = rows[-1][1]

    gslot = geo["gslot"].to(dev, non_blocking=True)
    shifts = [
        (
            sh["ids"].to(dev, non_blocking=True),
            [[(qi.to(dev, non_blocking=True), ki.to(dev, non_blocking=True)) for qi, ki in wins] for wins in sh["windows_at"]],
            sh["blocks_at"],
        )
        for sh in geo["shifts"]
    ]

    # Precompute the 2 shift-parity RoPE tables once instead of 24x (bounded to <250 MB VRAM)
    precomputed_rope = None
    if total_rows <= _MAX_PRECOMPUTED_ROPE_TOKENS:
        precomputed_rope = [
            [decoder.pos_embed(sh_ids[None, r0:r1].to(z.dtype)) for (r0, r1) in rows]
            for sh_ids, _, _ in shifts
        ]

    x = torch.empty(total_rows, D, dtype=z.dtype, device=dev)
    x[geo["tok"].to(dev, non_blocking=True)] = decoder.x_embedder(z[0].permute(1, 2, 3, 0).reshape(-1, C))
    reg = torch.cat([comfy.ops.cast_to_input(decoder.register_tokens[0], x), x.new_zeros(1, D)], 0)
    x[geo["glob"].to(dev, non_blocking=True)] = reg.repeat(len(rows), 1)
    del reg

    q = torch.empty(R * slot_rows, heads, dh, dtype=z.dtype, device=dev)
    k = torch.empty(R * slot_rows, heads, dh, dtype=z.dtype, device=dev)
    v = torch.empty(R * slot_rows, heads, dh, dtype=z.dtype, device=dev)
    attn_out = torch.empty(R * slot_rows, D, dtype=z.dtype, device=dev)

    try:
        for li, blk in enumerate(decoder.blocks):
            parity = li % 2
            attn = blk.attn
            ids, windows_at, blocks_at = shifts[parity]
            rope_parity = precomputed_rope[parity] if precomputed_rope is not None else None
            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + r1 - r0
                qkv = comfy.ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=blk.norm1)
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                rope_b = rope_parity[b] if rope_parity is not None else decoder.pos_embed(ids[None, r0:r1].to(z.dtype))
                qq, kk = attn.rms_rope(qq, kk, rope_b)
                q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
                for qi, ki in windows_at[b]:
                    attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
                gs = gslot[b]
                attn_out[gs] = optimized_attention(
                    *(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1])),
                    heads,
                    skip_reshape=True,
                )[0]
                for c in blocks_at[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    x[c0:c1] = blk.post_attention(attn_out[cs:cs + c1 - c0], x[c0:c1])
    finally:
        del q, k, v, attn_out, shifts, gslot, precomputed_rope

    f0 = 0
    for r0, r1 in rows:
        y = unpatchify(
            decoder.proj_out(decoder.norm_out(x[r0:r1 - S]))[None],
            1,
            (r1 - r0 - S) // (H * W),
            H,
            W,
            decoder.out_channels,
            decoder.patch_size_t,
            decoder.patch_size,
        )
        y = y[:, :, decoder.frames_to_trim:]
        yield f0, y
        f0 += y.shape[2]


def _escape_ffmetadata_value(val: str) -> str:
    return (
        val.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def _write_ffmetadata_file(path: str, metadata: Dict[str, Any]) -> None:
    lines = [";FFMETADATA1\n"]
    for k, v in metadata.items():
        if v is None:
            continue
        s = v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
        lines.append(f"{k}={_escape_ffmetadata_value(s)}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _write_audio_wav(audio: Dict[str, Any], wav_path: str) -> bool:
    """Write a ComfyUI AUDIO dict (`waveform`: [B, C, L], `sample_rate`: int) to a 16-bit PCM WAV."""
    waveform = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    if waveform is None:
        return False
    w = waveform.detach().cpu().float()
    if w.ndim == 3:
        w = w[0]  # [C, L]
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if w.shape[-1] == 0:
        return False
    # [C, L] -> [L, C] int16
    pcm = (w.clamp(-1.0, 1.0).transpose(0, 1).contiguous().numpy() * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(int(w.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return True


def _pick_ffmpeg_codec(requested: str) -> str:
    """Verify the requested encoder exists in ffmpeg, falling back cleanly to libx264."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH; required for C2S Fast H3 VAE Decode & Save.")
    try:
        res = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        avail = res.stdout
    except Exception:
        avail = ""
    if requested in avail:
        return requested
    if "libx264" in avail:
        return "libx264"
    return requested


def _build_ffmpeg_cmd(
    out_path: str,
    width: int,
    height: int,
    fps: float,
    codec: str,
    quality_crf: int,
    wav_path: Optional[str],
    meta_path: Optional[str],
) -> list:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps}",
        "-i",
        "pipe:0",
    ]
    input_idx = 1
    audio_idx = None
    if wav_path is not None:
        cmd += ["-i", wav_path]
        audio_idx = input_idx
        input_idx += 1
    meta_idx = None
    if meta_path is not None:
        cmd += ["-f", "ffmetadata", "-i", meta_path]
        meta_idx = input_idx
        input_idx += 1

    cmd += ["-map", "0:v:0"]
    if audio_idx is not None:
        cmd += ["-map", f"{audio_idx}:a:0"]
    if meta_idx is not None:
        cmd += ["-map_metadata", str(meta_idx)]

    # Convert full-range sRGB rgb24 -> TV-range BT.709 yuv420p (matching ComfyUI SaveVideo sRGB/BT.709)
    cmd += [
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
    ]

    if codec in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
        cmd += [
            "-c:v",
            codec,
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            str(int(quality_crf)),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
        if codec == "h264_nvenc":
            cmd += ["-profile:v", "high"]
    else:
        cmd += [
            "-c:v",
            codec,
            "-preset",
            "fast",
            "-crf",
            str(int(quality_crf)),
            "-pix_fmt",
            "yuv420p",
        ]
        if codec == "libx264":
            cmd += ["-profile:v", "high"]

    if audio_idx is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]

    cmd += ["-movflags", "+faststart+use_metadata_tags", out_path]
    return cmd


class _StreamingMP4Writer:
    """Background thread feeding raw uint8 RGB blocks into ffmpeg while the GPU decodes the next block."""

    def __init__(self, cmd: list):
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=2)
        self._err: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            assert self._proc.stdin is not None
            while True:
                chunk = self._q.get()
                if chunk is None:
                    break
                self._proc.stdin.write(chunk)
        except BaseException as exc:
            self._err = exc
        finally:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass

    def write_bytes(self, data: bytes) -> None:
        if self._err is not None:
            raise self._err
        self._q.put(data)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        stderr = b""
        if self._proc.stderr is not None:
            stderr = self._proc.stderr.read()
            self._proc.stderr.close()
        ret = self._proc.wait()
        if self._err is not None:
            raise self._err
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}: {stderr.decode('utf-8', errors='replace')}")


def _extract_video_and_audio_latents(samples: Dict[str, Any]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    raw = samples["samples"]
    if is_nested_latent(raw):
        parts = raw.unbind()
        vis_idx, vid = find_visual_part(raw)
        aud = None
        for idx, p in enumerate(parts):
            if idx != vis_idx:
                aud = p
                break
        return vid, aud
    return raw, None


def _is_audio_vae(v: Any) -> bool:
    if v is None:
        return False
    fsm = getattr(v, "first_stage_model", None)
    cls_name = type(fsm).__name__.lower() if fsm is not None else ""
    if "audio" in cls_name or "dac" in cls_name:
        return True
    if getattr(v, "audio_sample_rate", None) is not None or getattr(v, "audio_sample_rate_output", None) is not None:
        return True
    return False


def _is_video_vae(v: Any) -> bool:
    if v is None:
        return False
    if _is_audio_vae(v):
        return False
    fsm = getattr(v, "first_stage_model", None)
    if fsm is not None and (hasattr(fsm, "noncausal") or "video" in type(fsm).__name__.lower()):
        return True
    return getattr(v, "latent_dim", None) == 3


@torch.no_grad()
def fast_decode_and_stream_save(
    samples: Dict[str, Any],
    vae: Any,
    out_path: str,
    fps: float = 24.0,
    audio: Optional[Dict[str, Any]] = None,
    audio_vae: Optional[Any] = None,
    codec: str = "h264_nvenc",
    quality_crf: int = 17,
    metadata: Optional[Dict[str, Any]] = None,
    debug_log: bool = True,
) -> Dict[str, Any]:
    """
    Decode MiniMax H3 video latent directly to uint8 blocks on GPU and stream-encode to MP4.
    Falls back cleanly to standard `vae.decode` if `vae` is not a Sol-H3 non-causal decoder.
    """
    t_total = time.perf_counter()
    vid_z, aud_z = _extract_video_and_audio_latents(samples)

    # Guard against accidentally swapped or double-wired video/audio VAEs
    if _is_audio_vae(vae) and _is_video_vae(audio_vae):
        if debug_log:
            print("[C2S FastVAE] Detected swapped video/audio VAE inputs — auto-swapping.", flush=True)
        vae, audio_vae = audio_vae, vae
    elif audio_vae is not None and _is_video_vae(audio_vae):
        if debug_log:
            print(
                "[C2S FastVAE] WARNING: 'audio_vae' input received a Video VAE instead of MiniMaxH3AudioVAE — "
                "skipping audio decode (wire minimax_h3_audio_vae_fp32.safetensors to 'audio_vae' for audio).",
                flush=True,
            )
        audio_vae = None

    # Optionally decode audio latent if audio_vae is supplied and no pre-decoded audio is wired
    if audio is None and audio_vae is not None and aud_z is not None:
        t_aud = time.perf_counter()
        audio_wf = audio_vae.decode(aud_z).movedim(-1, 1)
        std = torch.std(audio_wf, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        audio_wf = audio_wf / std
        sr = int(
            samples.get(
                "sample_rate",
                getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100)),
            )
        )
        audio = {"waveform": audio_wf, "sample_rate": sr}
        if debug_log:
            print(f"[C2S FastVAE] Decoded audio in {time.perf_counter() - t_aud:.2f}s (sr={sr} Hz)", flush=True)

    fsm = getattr(vae, "first_stage_model", None)
    is_sol_noncausal = bool(
        fsm is not None
        and getattr(fsm, "noncausal", False)
        and hasattr(fsm, "decoder")
        and hasattr(fsm.decoder, "_build_geometry")
    )

    eff_codec = _pick_ffmpeg_codec(codec)
    tmp_dir = tempfile.mkdtemp(prefix="c2s_fastvae_")
    wav_path = None
    meta_path = None

    try:
        if audio is not None:
            cand_wav = os.path.join(tmp_dir, "audio.wav")
            if _write_audio_wav(audio, cand_wav):
                wav_path = cand_wav

        if metadata:
            meta_path = os.path.join(tmp_dir, "ffmeta.txt")
            _write_ffmetadata_file(meta_path, metadata)

        total_frames = 0
        width = 0
        height = 0

        if is_sol_noncausal:
            t_load = time.perf_counter()
            vae.prepare_decode(vid_z.shape)
            load_s = time.perf_counter() - t_load

            z_dev = vid_z[:1].to(device=vae.device, dtype=vae.vae_dtype)
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z_dev)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z_dev)
            z_denorm = z_dev * latents_std + latents_mean

            still = z_denorm.shape[2] == 1
            if still:
                z_denorm = z_denorm.repeat(1, 1, fsm.decoder.block, 1, 1)

            z_post = fsm.post_quant_conv(z_denorm)
            del z_dev, z_denorm

            p_std = fsm.pixel_std.to(device=vae.device, dtype=torch.float32)
            p_mean = fsm.pixel_mean.to(device=vae.device, dtype=torch.float32)

            writer: Optional[_StreamingMP4Writer] = None
            t_dec = time.perf_counter()
            try:
                for _, part in fast_noncausal_iter_decode(fsm.decoder, z_post):
                    if still:
                        part = part[:, :, :1]
                    # Finalize straight to uint8 [F, H, W, 3] on GPU (4x smaller PCIe transfer!)
                    rgb_f = part.float().mul_(p_std).add_(p_mean).clamp_(0.0, 1.0)
                    rgb_u8 = rgb_f.mul_(255.0).round_().to(torch.uint8)[0].permute(1, 2, 3, 0).contiguous()
                    del rgb_f

                    F_blk, H_px, W_px, _ = rgb_u8.shape
                    if writer is None:
                        width, height = int(W_px), int(H_px)
                        cmd = _build_ffmpeg_cmd(out_path, width, height, fps, eff_codec, quality_crf, wav_path, meta_path)
                        writer = _StreamingMP4Writer(cmd)
                    # Copy compact uint8 block to CPU and hand off to background NVENC encoder
                    writer.write_bytes(rgb_u8.cpu().numpy().tobytes())
                    total_frames += int(F_blk)
                    del rgb_u8
                    if still:
                        break
            finally:
                del z_post
                if writer is not None:
                    writer.close()

            dec_and_enc_s = time.perf_counter() - t_dec
            total_s = time.perf_counter() - t_total
            ram_saved_gb = (total_frames * height * width * 3 * 4) / (1024.0 ** 3)
            if debug_log:
                print(
                    f"[C2S FastVAE] Sol-H3-VAE fast stream decode+encode: {total_frames}f @ {width}x{height} | "
                    f"load={load_s:.2f}s | decode+{eff_codec}={dec_and_enc_s:.2f}s | total={total_s:.2f}s | "
                    f"CPU float32 RAM avoided={ram_saved_gb:.2f} GB",
                    flush=True,
                )
            return {
                "path": out_path,
                "frames": total_frames,
                "width": width,
                "height": height,
                "codec": eff_codec,
                "fast_sol_path": True,
                "total_s": total_s,
            }

        # Fallback for non-Sol VAEs (e.g. stock 36L tiled H3 VAE): still uses direct uint8 NVENC streaming
        t_dec = time.perf_counter()
        images = vae.decode(vid_z)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        total_frames, height, width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        cmd = _build_ffmpeg_cmd(out_path, width, height, fps, eff_codec, quality_crf, wav_path, meta_path)
        writer = _StreamingMP4Writer(cmd)
        try:
            # Stream in 16-frame chunks to avoid a full-clip uint8 copy
            for start in range(0, total_frames, 16):
                blk = (images[start:start + 16].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
                writer.write_bytes(blk.tobytes())
        finally:
            writer.close()
        total_s = time.perf_counter() - t_total
        if debug_log:
            print(
                f"[C2S FastVAE] Standard VAE + {eff_codec} stream save: {total_frames}f @ {width}x{height} | "
                f"total={total_s:.2f}s (tip: switch to minimax_h3_sol_vae_int8_convrot.safetensors for ~3.5-4x faster decode!)",
                flush=True,
            )
        return {
            "path": out_path,
            "frames": total_frames,
            "width": width,
            "height": height,
            "codec": eff_codec,
            "fast_sol_path": False,
            "total_s": total_s,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
