"""Pashmak-3 (Caramel-2-Plus) architectural modules, hybrid text formatter, and continuous style conditioning.

All architectural additions are strictly zero-initialized at step 0 so upgrading a trained
Caramel-2 / Pashmak-2 checkpoint preserves exact forward-pass equivalence before fine-tuning:
- Zero-init TransformerBlock expansion for `base_lm` (14L -> 16L) and `residual_lm` (4L -> 6L).
- ContinuousStyleEncoder (10D: 6 emotions + speaking_rate_z + energy_z + expressiveness_z + studio_cleanliness)
  with zero-init projections into both `base_lm` (post-ref tokens) and `LocDiT` (`t_emb`).
- Option 2A Hybrid Dual-Stream `<text>...</text><phon>...</phon>` formatting using existing unused
  tokenizer IDs (`73422..73428`, zero vocab resize) with `<en>...</en>` native English protection
  and word-level `<mask>` Persian phoneme dropout.
"""

from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Existing `<unused1>..<unused7>` token IDs inside Caramel-2's 73,448-token vocabulary (zero vocab resize).
HYBRID_TEXT_START_ID = 73422  # <unused1>
HYBRID_TEXT_END_ID = 73423    # <unused2>
HYBRID_PHON_START_ID = 73424  # <unused3>
HYBRID_PHON_END_ID = 73425    # <unused4>
HYBRID_PHON_MASK_ID = 73426   # <unused5>
HYBRID_EN_START_ID = 73427    # <unused6>
HYBRID_EN_END_ID = 73428      # <unused7>

PASHMAK3_SPECIAL_TOKENS: Dict[str, int] = {
    "<text>": HYBRID_TEXT_START_ID,
    "</text>": HYBRID_TEXT_END_ID,
    "<phon>": HYBRID_PHON_START_ID,
    "</phon>": HYBRID_PHON_END_ID,
    "<mask>": HYBRID_PHON_MASK_ID,
    "<en>": HYBRID_EN_START_ID,
    "</en>": HYBRID_EN_END_ID,
}

STYLE_NAMES: Tuple[str, ...] = ("normal", "thinking", "happy", "excited", "serious", "shout")
STYLE_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(STYLE_NAMES)}
# 6 tone one-hot dims + speaking_rate_z + energy_z + expressiveness_z + studio_cleanliness
STYLE_VECTOR_DIM = 10

_PAUSE_TAGS = ("<p:200>", "<p:500>", "<p:900>")
_PAUSE_SET = set(_PAUSE_TAGS)
_EN_SPAN_RE = re.compile(r"(<en>.*?</en>|<p:(?:200|500|900)>)")
_LATIN_SPAN_RE = re.compile(
    r"[A-Za-z](?:[A-Za-z0-9_+]|'(?=[A-Za-z]))*(?:[.-][A-Za-z0-9_+]+)*(?:\s+[A-Za-z](?:[A-Za-z0-9_+]|'(?=[A-Za-z]))*(?:[.-][A-Za-z0-9_+]+)*)*"
)
_PERSIAN_RE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")


class ContinuousStyleEncoder(nn.Module):
    """Maps a continuous 10D style/prosody/cleanliness vector to zero-init LM & LocDiT embeddings.

    Layout of `style_vec` (B, 10):
      [0..5] tone one-hot: normal, thinking, happy, excited, serious, shout
      [6]    speaking_rate_z in [-1, 1]  (negative=slower, 0=natural, positive=faster)
      [7]    energy_z        in [-1, 1]  (negative=softer, 0=natural, positive=louder)
      [8]    expressiveness_z in [-1, 1] (negative=calm/flat, 0=natural, positive=dynamic)
      [9]    studio_cleanliness in [0, 1] (0=noisy web audio, 1=studio-clean; locked to 1.0 at inference)
    """

    def __init__(
        self,
        style_dim: int = STYLE_VECTOR_DIM,
        hidden_dim: int = 256,
        lm_hidden: int = 2048,
        dit_hidden: int = 1024,
    ) -> None:
        super().__init__()
        self.style_dim = int(style_dim)
        self.hidden_dim = int(hidden_dim)
        self.lm_hidden = int(lm_hidden)
        self.dit_hidden = int(dit_hidden)

        self.in_proj = nn.Linear(self.style_dim, self.hidden_dim, bias=True)
        self.mid_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.to_lm = nn.Linear(self.hidden_dim, self.lm_hidden, bias=True)
        self.to_dit = nn.Linear(self.hidden_dim, self.dit_hidden, bias=True)

        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Keep output projections strictly zero at step 0 for exact Pashmak-2 parity."""
        nn.init.zeros_(self.to_lm.weight)
        nn.init.zeros_(self.to_lm.bias)
        nn.init.zeros_(self.to_dit.weight)
        nn.init.zeros_(self.to_dit.bias)

    def forward(self, style_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = style_vec.to(device=self.in_proj.weight.device, dtype=self.in_proj.weight.dtype)
        h = torch.nn.functional.silu(self.in_proj(x))
        h = torch.nn.functional.silu(self.mid_proj(h))
        return self.to_lm(h), self.to_dit(h)


def build_style_vector(
    tone: str = "normal",
    speaking_rate: float = 0.0,
    energy: float = 0.0,
    expressiveness: float = 0.0,
    studio_cleanliness: float = 1.0,
) -> List[float]:
    """Construct a 10D continuous style vector for training or inference."""
    vec = [0.0] * STYLE_VECTOR_DIM
    idx = STYLE_TO_INDEX.get(str(tone or "normal").strip().lower(), 0)
    vec[idx] = 1.0
    vec[6] = max(-1.0, min(1.0, float(speaking_rate)))
    vec[7] = max(-1.0, min(1.0, float(energy)))
    vec[8] = max(-1.0, min(1.0, float(expressiveness)))
    vec[9] = max(0.0, min(1.0, float(studio_cleanliness)))
    return vec


def compute_clip_acoustic_metrics(item: dict) -> Tuple[float, float, float]:
    """Extract fast, zero-decode prosody scalars `(rate, energy, expressiveness)` from latent patches."""
    latents = item["latents"]  # (T_p, 4, 64) float16
    n_patches = int(latents.shape[0])
    text = str(item.get("text") or "")
    n_chars = max(1, len(re.sub(r"\s+", "", text)))
    # Higher patches/char => slower speech; invert so positive = faster speaking rate
    chars_per_patch = float(n_chars) / float(max(1, n_patches))

    # Latent patch L2 norm mean and temporal std correlate strongly with vocal energy & dynamic variation
    lat_f = latents.float()
    frame_norms = torch.linalg.vector_norm(lat_f, dim=-1).mean(dim=-1)  # (T_p,)
    energy = float(frame_norms.mean().item()) if frame_norms.numel() > 0 else 0.0
    expressiveness = float(frame_norms.std(unbiased=False).item()) if frame_norms.numel() > 1 else 0.0
    return chars_per_patch, energy, expressiveness


def compute_corpus_prosody_stats(items: Sequence[dict]) -> Dict[str, Tuple[float, float]]:
    """Compute corpus mean/std for speaking rate, energy, and expressiveness in one fast pass."""
    rates: List[float] = []
    energies: List[float] = []
    exprs: List[float] = []
    for item in items:
        r, e, x = compute_clip_acoustic_metrics(item)
        rates.append(r)
        energies.append(e)
        exprs.append(x)

    def _mean_std(vals: List[float]) -> Tuple[float, float]:
        if not vals:
            return 0.0, 1.0
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        return mean, max(math.sqrt(var), 1e-4)

    return {
        "rate": _mean_std(rates),
        "energy": _mean_std(energies),
        "expressiveness": _mean_std(exprs),
    }


def compute_studio_cleanliness(item: dict) -> float:
    """Map source quality + HNR to a continuous studio cleanliness tag in [0.0, 1.0]."""
    source = str(item.get("source") or "").strip().lower()
    if source in {"caramel2_replay", "local"}:
        return 1.0

    hnr = item.get("hnr")
    if hnr is None:
        if source in {"mana", "neyshekar"}:
            return 0.90
        if source == "cv22_sidon":
            return 0.65
        return 0.50

    h = float(hnr)
    # Map HNR [0.45 .. 0.82] -> [0.05 .. 1.0]
    norm_h = max(0.05, min(1.0, (h - 0.45) / (0.82 - 0.45)))
    if source in {"mana", "neyshekar"}:
        return max(0.25, min(1.0, norm_h * 1.05))
    if source == "cv22_sidon":
        return min(0.88, norm_h)
    # Web/YouTube sources (nava_yt, yodas2_sidon) cap slightly below studio perfection unless ultra-clean
    return min(0.82, norm_h * 0.92)


def extract_training_style_vector(
    item: dict,
    style_name: str,
    corpus_stats: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[float]:
    """Compute a normalized 10D style vector directly from a training shard item."""
    rate, energy, expr = compute_clip_acoustic_metrics(item)
    if corpus_stats:
        r_m, r_s = corpus_stats["rate"]
        e_m, e_s = corpus_stats["energy"]
        x_m, x_s = corpus_stats["expressiveness"]
        rate_z = (rate - r_m) / (2.5 * r_s)
        energy_z = (energy - e_m) / (2.5 * e_s)
        expr_z = (expr - x_m) / (2.5 * x_s)
    else:
        rate_z, energy_z, expr_z = 0.0, 0.0, 0.0

    clean = compute_studio_cleanliness(item)
    return build_style_vector(
        tone=style_name,
        speaking_rate=rate_z,
        energy=energy_z,
        expressiveness=expr_z,
        studio_cleanliness=clean,
    )


def _extract_raw_latin_spans(raw_text: str) -> List[str]:
    """Return distinct non-pause Latin spans present in `raw_text`, longest first."""
    cleaned = raw_text
    for tag in _PAUSE_TAGS:
        cleaned = cleaned.replace(tag, " ")
    spans = [m.group(0).strip() for m in _LATIN_SPAN_RE.finditer(cleaned)]
    # Deduplicate preserving longest-first order for safe boundary wrapping
    uniq = sorted({s for s in spans if s}, key=len, reverse=True)
    return uniq


def wrap_inline_english_in_phonemes(raw_text: str, phoneme_text: str) -> str:
    """Wrap raw English spans that appear verbatim inside `phoneme_text` with `<en>...</en>`.

    This removes all ambiguity between Negara's uppercase ASCII phonemes (`C`=چ, `S`=ش, `A`=آ, `x`=خ)
    and native English words (`Caramel-2`, `GPU`, `Cloud`, `Artificial Intelligence`).
    """
    if not phoneme_text or "<en>" in phoneme_text:
        return phoneme_text
    spans = _extract_raw_latin_spans(raw_text)
    if not spans:
        return phoneme_text

    # Protect pause tags while matching whole English spans
    parts = re.split(r"(<p:(?:200|500|900)>)", phoneme_text)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(s) for s in spans) + r")(?![A-Za-z0-9_])"
    )
    out: List[str] = []
    for part in parts:
        if part in _PAUSE_SET:
            out.append(part)
        else:
            out.append(pattern.sub(r"<en>\1</en>", part))
    return "".join(out)


def apply_phoneme_word_dropout(
    phoneme_text: str,
    drop_prob: float = 0.18,
    rng: Optional[random.Random] = None,
) -> str:
    """Randomly replace Persian phoneme words with `<mask>` while preserving `<en>...</en>`, `<p:...>`, and punctuation.

    Forces `base_lm` to read raw Persian script from `<text>...</text>` instead of blindly
    trusting G2P phonemes, building resilience against Negara G2P errors.
    """
    if drop_prob <= 0.0 or not phoneme_text.strip():
        return phoneme_text
    gen = rng if rng is not None else random
    out_parts: List[str] = []
    for seg in _EN_SPAN_RE.split(phoneme_text):
        if not seg:
            continue
        if seg.startswith("<en>") or seg in _PAUSE_SET:
            out_parts.append(seg)
            continue
        tokens = seg.split(" ")
        masked_tokens: List[str] = []
        for tok in tokens:
            if not tok:
                masked_tokens.append(tok)
                continue
            # Split trailing punctuation so prosodic marks remain visible even when word is masked
            m = re.match(r"^([A-Za-z']+)([,.!?;:…\"')\]-]*)$", tok)
            if m and gen.random() < drop_prob:
                masked_tokens.append(f"<mask>{m.group(2)}")
            else:
                masked_tokens.append(tok)
        out_parts.append(" ".join(masked_tokens))
    return re.sub(r"\s+", " ", "".join(out_parts)).strip()


def format_hybrid_text(
    raw_text: str,
    phoneme_text: Optional[str] = None,
    *,
    is_english: bool = False,
    phon_drop_prob: float = 0.0,
    rng: Optional[random.Random] = None,
    source_tagged: bool = False,
) -> str:
    """Format an utterance in Option 2A Hybrid Dual-Stream representation.

    - Pure English clips (`is_english=True` or no Persian characters and no phoneme_text) pass
      through cleanly without wrapping so Caramel-2's native English distribution stays untouched.
    - When `source_tagged=True` (recommended, from `NegaraG2P.convert(..., tag_latin=True)`),
      `<en>...</en>` spans are already tagged at source segment boundaries so no reverse regex runs.
    """
    raw_clean = re.sub(r"\s+", " ", raw_text.strip())
    if is_english or (not _PERSIAN_RE.search(raw_clean) and not phoneme_text):
        return raw_clean

    ph_clean = re.sub(r"\s+", " ", (phoneme_text or "").strip())
    if not ph_clean:
        return f"<text>{raw_clean}</text>"

    ph_wrapped = ph_clean if source_tagged else wrap_inline_english_in_phonemes(raw_clean, ph_clean)
    if phon_drop_prob > 0.0:
        ph_wrapped = apply_phoneme_word_dropout(ph_wrapped, drop_prob=phon_drop_prob, rng=rng)
    return f"<text>{raw_clean}</text><phon>{ph_wrapped}</phon>"


def compute_insertion_indices(orig_layers: int, extra_layers: int, mode: str = "interleave") -> List[int]:
    """Compute final layer indices of newly inserted blocks after expanding `orig_layers` by `extra_layers`."""
    if extra_layers <= 0:
        return []
    if mode == "append":
        return list(range(orig_layers, orig_layers + extra_layers))
    if mode == "interleave":
        # Evenly spread inside upper-middle and top of the stack (e.g. 14+2 -> final indices [7, 15])
        total = orig_layers + extra_layers
        positions: List[int] = []
        for k in range(1, extra_layers + 1):
            pos = min(total - 1, int(round(k * total / (extra_layers + 1))))
            while pos in positions and pos < total - 1:
                pos += 1
            positions.append(pos)
        return sorted(positions)
    raise ValueError(f"Unknown expansion mode={mode!r}; expected 'interleave' or 'append'")
