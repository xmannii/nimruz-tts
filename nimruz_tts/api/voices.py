"""Voice registry loading pre-baked Caramel-2 KV caches and optional metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from safetensors import safe_open

from nimruz_tts.api.schemas import VoiceInfo

REQUIRED_VOICE_SUFFIXES: tuple[str, ...] = (".bk", ".bv", ".rk", ".rv", ".vec")

# Commercial license firewall: never ship local research-only reference clips.
FORBIDDEN_PATH_FRAGMENTS: tuple[str, ...] = (
    "research_refs",
    "parsvoice",
    "shemo",
    "filimo",
    "yt_persets",
    "parsigoo",
)


def inspect_voices_safetensors(voices_path: Path) -> Dict[str, int]:
    """Return ``{voice_id: ref_patches}`` for every complete voice in a safetensors file."""
    if not voices_path.exists():
        raise FileNotFoundError(f"Voices file not found: {voices_path}")

    keys_by_voice: Dict[str, Set[str]] = {}
    ref_len_by_voice: Dict[str, int] = {}

    with safe_open(str(voices_path), framework="numpy") as f:
        for key in f.keys():
            for suffix in REQUIRED_VOICE_SUFFIXES:
                if key.endswith(suffix):
                    vid = key[: -len(suffix)]
                    keys_by_voice.setdefault(vid, set()).add(suffix)
                    if suffix == ".bk":
                        # shape: (14, 1, 2, T_ref + 2, 128)
                        slice_shape = f.get_slice(key).get_shape()
                        if len(slice_shape) >= 4:
                            ref_len_by_voice[vid] = max(0, int(slice_shape[3]) - 2)
                    break

    required = set(REQUIRED_VOICE_SUFFIXES)
    return {
        vid: ref_len_by_voice.get(vid, 0)
        for vid in sorted(keys_by_voice)
        if keys_by_voice[vid] == required
    }


def _check_commercial_firewall(manifest_path: Optional[Path], raw_entries: Iterable[dict]) -> None:
    if manifest_path is not None:
        low = str(manifest_path).lower()
        for bad in FORBIDDEN_PATH_FRAGMENTS:
            if bad in low:
                raise ValueError(f"Commercial license firewall blocked voices manifest path: {manifest_path}")
    for entry in raw_entries:
        for field_name in ("source", "ref_wav", "license", "provenance"):
            val = str(entry.get(field_name, "")).lower()
            for bad in FORBIDDEN_PATH_FRAGMENTS:
                if bad in val:
                    raise ValueError(
                        f"Commercial license firewall blocked voice {entry.get('id')!r} "
                        f"referencing forbidden source {bad!r} in {field_name}"
                    )


class VoiceRegistry:
    """In-memory catalog of available TTS voices with optional OpenAI/custom aliases."""

    def __init__(
        self,
        voices: Optional[Dict[str, VoiceInfo]] = None,
        aliases: Optional[Dict[str, str]] = None,
        default_voice: Optional[str] = None,
    ) -> None:
        self._voices: Dict[str, VoiceInfo] = dict(voices or {})
        self._aliases: Dict[str, str] = dict(aliases or {})
        self._default_voice: Optional[str] = default_voice

    @classmethod
    def from_paths(
        cls,
        voices_path: Optional[Path],
        manifest_path: Optional[Path] = None,
        voice_ids: Optional[Iterable[str]] = None,
        default_voice: Optional[str] = None,
        sample_rate: int = 48000,
    ) -> "VoiceRegistry":
        discovered: Dict[str, Optional[int]] = {}
        if voices_path is not None and voices_path.exists():
            discovered = {k: v for k, v in inspect_voices_safetensors(voices_path).items()}
        elif voice_ids is not None:
            discovered = {vid: None for vid in voice_ids}

        meta_by_id: Dict[str, dict] = {}
        aliases: Dict[str, str] = {}
        if manifest_path is not None and manifest_path.exists():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_voices = payload.get("voices", payload if isinstance(payload, list) else [])
            _check_commercial_firewall(manifest_path, raw_voices)
            for item in raw_voices:
                vid = item.get("id")
                if vid:
                    meta_by_id[vid] = item
            if isinstance(payload, dict):
                for alias, target in payload.get("aliases", {}).items():
                    aliases[str(alias)] = str(target)
                if default_voice is None and payload.get("default_voice"):
                    default_voice = str(payload["default_voice"])

        voices: Dict[str, VoiceInfo] = {}
        for vid, ref_patches in discovered.items():
            meta = meta_by_id.get(vid, {})
            voices[vid] = VoiceInfo(
                id=vid,
                name=str(meta.get("name") or vid),
                language=str(meta.get("language") or "fa-IR"),
                gender=meta.get("gender"),
                description=meta.get("description"),
                default_tone=meta.get("default_tone", "normal"),
                tags=list(meta.get("tags") or []),
                sample_rate=sample_rate,
                ref_patches=ref_patches,
            )

        return cls(voices=voices, aliases=aliases, default_voice=default_voice)

    def list_voices(self) -> List[VoiceInfo]:
        return list(self._voices.values())

    def voice_ids(self) -> List[str]:
        return list(self._voices.keys())

    def get(self, voice_id: str) -> Optional[VoiceInfo]:
        resolved = self._aliases.get(voice_id, voice_id)
        return self._voices.get(resolved)

    def resolve(self, voice_id: Optional[str]) -> str:
        """Resolve an optional voice ID or alias to a registered voice ID."""
        if not self._voices:
            raise ValueError("No voices are loaded in the registry.")
        if voice_id is None or not voice_id.strip():
            if self._default_voice and self._default_voice in self._voices:
                return self._default_voice
            return next(iter(self._voices))

        candidate = voice_id.strip()
        resolved = self._aliases.get(candidate, candidate)
        if resolved in self._voices:
            return resolved
        available = ", ".join(self._voices.keys())
        raise KeyError(f"Unknown voice {voice_id!r}. Available voices: {available}")

    @property
    def default_voice_id(self) -> Optional[str]:
        if not self._voices:
            return None
        if self._default_voice and self._default_voice in self._voices:
            return self._default_voice
        return next(iter(self._voices))

    def __len__(self) -> int:
        return len(self._voices)
