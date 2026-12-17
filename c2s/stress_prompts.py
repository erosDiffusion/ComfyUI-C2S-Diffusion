"""
Stress-test prompt loader for C2S FastH3 Pipeline presets.

Supports:
- Built-in audiovisual stress-test prompts shipped in `prompts/` (one per pipeline preset).
- User-added `.txt`, `.md`, or `.json` files dropped into `prompts/` or loaded dynamically
  from any `custom_folder` without restarting ComfyUI.
- Optional `# key: value` metadata headers in `.txt` files:
      # profile: Cinema Action — High Motion & Clean Static (10 steps)
      # seed: 700282278318260
      # duration_sec: 10.0
      # stress_axes: parkour, fire VFX, multi-cut, taiko percussion
- Raw `.txt` files with no headers (falls back cleanly to Balanced profile & fixed seed).
- `.json` files containing either a single prompt dict or a list of prompt dicts.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_PROMPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "prompts")
)
DEFAULT_PROFILE = "Balanced — Fast & Clean (8 steps, 1-2MP)"
DEFAULT_SEED = 700282278318260
DEFAULT_DURATION = 10.0
SUPPORTED_EXTS = (".txt", ".md", ".json")


def list_prompt_files(folder: Optional[str] = None) -> List[str]:
    """Return sorted prompt filenames in `folder` (defaults to the shipped `prompts/` directory)."""
    target = os.path.abspath(os.path.expanduser(folder.strip())) if (folder and folder.strip()) else DEFAULT_PROMPTS_DIR
    if not os.path.isdir(target):
        return []
    files = [
        fn for fn in sorted(os.listdir(target))
        if not fn.startswith(".") and fn.lower().endswith(SUPPORTED_EXTS) and os.path.isfile(os.path.join(target, fn))
    ]
    return files


def _sanitize_prefix(stem: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", stem).strip("_")
    if not clean:
        clean = "stress_prompt"
    if not clean.lower().startswith("stress_"):
        clean = f"stress_{clean}"
    return clean[:64]


def _parse_txt_prompt(path: str) -> Dict[str, Any]:
    meta: Dict[str, str] = {}
    body_lines: List[str] = []
    in_header = True
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if in_header:
                stripped = line.strip()
                if not stripped:
                    if meta:
                        in_header = False
                    continue
                if stripped.startswith("#") and ":" in stripped:
                    k, v = stripped[1:].split(":", 1)
                    meta[k.strip().lower()] = v.strip()
                    continue
                in_header = False
            body_lines.append(line)

    prompt_text = "\n".join(body_lines).strip()
    stem = os.path.splitext(os.path.basename(path))[0]

    try:
        seed = int(meta["seed"]) if "seed" in meta else DEFAULT_SEED
    except ValueError:
        seed = DEFAULT_SEED
    try:
        duration_sec = float(meta.get("duration_sec", meta.get("duration", DEFAULT_DURATION)))
    except ValueError:
        duration_sec = DEFAULT_DURATION

    return {
        "name": os.path.basename(path),
        "path": path,
        "prompt": prompt_text,
        "profile": meta.get("profile", meta.get("preset", DEFAULT_PROFILE)),
        "seed": seed,
        "duration_sec": max(1.0, duration_sec),
        "stress_axes": meta.get("stress_axes", meta.get("notes", "custom user prompt")),
        "filename_prefix": _sanitize_prefix(meta.get("filename_prefix", stem)),
    }


def _parse_json_prompts(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else [data]
    stem = os.path.splitext(os.path.basename(path))[0]
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict):
            continue
        text = str(item.get("prompt", item.get("text", ""))).strip()
        if not text:
            continue
        name = str(item.get("name", f"{stem}_{idx:02d}" if len(items) > 1 else os.path.basename(path)))
        try:
            seed = int(item.get("seed", DEFAULT_SEED))
        except (TypeError, ValueError):
            seed = DEFAULT_SEED
        try:
            dur = float(item.get("duration_sec", item.get("duration", DEFAULT_DURATION)))
        except (TypeError, ValueError):
            dur = DEFAULT_DURATION
        out.append({
            "name": name,
            "path": path,
            "prompt": text,
            "profile": str(item.get("profile", item.get("preset", DEFAULT_PROFILE))),
            "seed": seed,
            "duration_sec": max(1.0, dur),
            "stress_axes": str(item.get("stress_axes", item.get("notes", "json prompt"))),
            "filename_prefix": _sanitize_prefix(str(item.get("filename_prefix", name))),
        })
    return out


def load_all_prompts_from_folder(folder: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load all prompt entries from `folder` (supports `.txt`, `.md`, and `.json` single/list files)."""
    target = os.path.abspath(os.path.expanduser(folder.strip())) if (folder and folder.strip()) else DEFAULT_PROMPTS_DIR
    entries: List[Dict[str, Any]] = []
    for fn in list_prompt_files(target):
        fp = os.path.join(target, fn)
        try:
            if fn.lower().endswith(".json"):
                entries.extend(_parse_json_prompts(fp))
            else:
                parsed = _parse_txt_prompt(fp)
                if parsed["prompt"]:
                    entries.append(parsed)
        except Exception:
            continue
    return entries


def resolve_stress_prompt(
    prompt_select: str,
    custom_folder: str = "",
    prompt_index: int = 0,
    override_seed: int = -1,
    valid_profiles: Optional[List[str]] = None,
) -> Tuple[str, str, str, int, float, str]:
    """
    Resolve a stress-test prompt entry from either:
    - `custom_folder` (when non-empty) or `prompt_select == 'Cycle by prompt_index'`
    - A specific shipped prompt filename in `prompts/`
    Returns: (prompt_text, recommended_profile, filename_prefix, seed, duration_sec, info_summary)
    """
    use_folder = custom_folder.strip() if (custom_folder and custom_folder.strip()) else ""
    folder_path = os.path.abspath(os.path.expanduser(use_folder)) if use_folder else DEFAULT_PROMPTS_DIR

    entry: Optional[Dict[str, Any]] = None
    total_count = 0
    selected_idx = 0

    if use_folder or prompt_select in ("Cycle by prompt_index", "From Custom Folder (by index)"):
        entries = load_all_prompts_from_folder(folder_path)
        total_count = len(entries)
        if entries:
            selected_idx = int(prompt_index) % total_count
            entry = entries[selected_idx]
    else:
        direct_path = os.path.join(DEFAULT_PROMPTS_DIR, prompt_select)
        if os.path.isfile(direct_path):
            if direct_path.lower().endswith(".json"):
                parsed_list = _parse_json_prompts(direct_path)
                total_count = len(parsed_list)
                if parsed_list:
                    selected_idx = int(prompt_index) % total_count
                    entry = parsed_list[selected_idx]
            else:
                entry = _parse_txt_prompt(direct_path)
                total_count = len(list_prompt_files(DEFAULT_PROMPTS_DIR))
        else:
            # Fallback to folder index if filename disappeared
            entries = load_all_prompts_from_folder(DEFAULT_PROMPTS_DIR)
            total_count = len(entries)
            if entries:
                selected_idx = int(prompt_index) % total_count
                entry = entries[selected_idx]

    if entry is None:
        raise FileNotFoundError(
            f"[C2S Stress Prompts] No .txt/.md/.json prompt files found in '{folder_path}'."
        )

    rec_profile = entry["profile"]
    if valid_profiles and rec_profile not in valid_profiles:
        # Try case-insensitive / prefix match, otherwise fall back to Balanced
        low = rec_profile.lower()
        matched = next((p for p in valid_profiles if low in p.lower()), None)
        rec_profile = matched if matched is not None else DEFAULT_PROFILE

    eff_seed = int(override_seed) if int(override_seed) >= 0 else int(entry["seed"])
    dur = float(entry["duration_sec"])
    prefix = str(entry["filename_prefix"])
    info = (
        f"Loaded [{selected_idx + 1}/{max(1, total_count)}] {entry['name']} | "
        f"profile='{rec_profile}' | seed={eff_seed} | dur={dur:.1f}s | "
        f"axes: {entry['stress_axes']} | folder='{folder_path}'"
    )
    return entry["prompt"], rec_profile, prefix, eff_seed, dur, info
