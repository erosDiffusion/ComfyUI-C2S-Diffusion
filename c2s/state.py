"""
Shared mutable runtime state holder for ComfyUI-C2S-Diffusion.

ComfyUI's `create_model_options_clone` and `merge_nested_dicts` recursively copy
every plain `dict` and `list` inside `model_options["transformer_options"]`.
Wrapping C2S runtime telemetry & step state in a non-dict object preserves a
single shared reference across `OUTER_SAMPLE`, `sample_c2s`, `c2s_unet_wrapper`,
and `c2s_attention_override`.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator


class C2SRuntimeState:
    """Mutable dict-like state container immune to ComfyUI's `copy_nested_dicts`."""

    __slots__ = ("_data",)

    def __init__(self, initial: Dict[str, Any] | None = None):
        self._data: Dict[str, Any] = dict(initial) if initial else {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def pop(self, key: str, default: Any = None) -> Any:
        return self._data.pop(key, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        return self._data.setdefault(key, default)

    def update(self, other: Dict[str, Any]) -> None:
        self._data.update(other)

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def reset_for_run(self) -> None:
        """Clear per-run transient keys while preserving patch-time config & flags."""
        for k in (
            "sigma",
            "step_idx",
            "latent_shape",
            "full_latent_shape",
            "cur_packed_shapes",
            "step_sample_sigmas",
            "last_backend",
            "last_window",
            "last_n_cond",
            "last_cond_pos",
            "_h3_rope_layout_cache",
        ):
            self._data.pop(k, None)

    def __repr__(self) -> str:
        return f"C2SRuntimeState({self._data!r})"
