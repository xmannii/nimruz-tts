"""Thread-safe Persian/mixed-language text frontend (Nimruz G2P-v3 + text normalization)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

from nimruz_tts.textnorm import normalize_for_tts

# Paragraph boundary: one or more blank lines
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
# Sentence boundary: . ! ? ؟ ؛ … followed by whitespace (avoiding decimal/domain dots & Dr./Mr. abbrevs)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?؟؛…])(?=\s+))|(?<=\n)"
)
# Clause boundary for long run-on sentences: Persian/Latin comma, colon, dash, or after a pause tag
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<=[،,:—–])|(?<=<p:\d{2}>)|(?<=<p:\d{3}>)|(?<=<p:\d{4}>))\s+"
)
# Keep pause tags (<p:500>) atomic when falling back to word splitting
_TOKEN_RE = re.compile(r"<p:\d{2,4}>|\S+")

CLAUSE_PAUSE_MS = 110
WORD_PAUSE_MS = 60
SENTENCE_PAUSE_MS = 240
PARAGRAPH_PAUSE_MS = 520


@dataclass(frozen=True)
class TextChunk:
    """One synthesis-ready slice of a long input with natural inter-chunk pause metadata."""

    text: str
    pause_after_ms: int = 0
    paragraph_break: bool = False


def _split_long_sentence(sentence: str, max_chars: int) -> List[Tuple[str, int]]:
    """Split an oversized sentence at clause boundaries first, then word boundaries."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    units: List[Tuple[str, int]] = []  # (text, pause_after_ms)

    def _pack_words(piece: str) -> List[Tuple[str, int]]:
        tokens = _TOKEN_RE.findall(piece)
        packed: List[Tuple[str, int]] = []
        buf = ""
        for tok in tokens:
            cand = f"{buf} {tok}".strip() if buf else tok
            if len(cand) > max_chars and buf:
                packed.append((buf, WORD_PAUSE_MS))
                buf = tok
            else:
                buf = cand
        if buf:
            packed.append((buf, CLAUSE_PAUSE_MS))
        return packed

    buf = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if buf:
                units.append((buf, CLAUSE_PAUSE_MS))
                buf = ""
            units.extend(_pack_words(clause))
            continue
        cand = f"{buf} {clause}".strip() if buf else clause
        if len(cand) > max_chars and buf:
            units.append((buf, CLAUSE_PAUSE_MS))
            buf = clause
        else:
            buf = cand
    if buf:
        units.append((buf, SENTENCE_PAUSE_MS))

    if units:
        last_txt, _ = units[-1]
        units[-1] = (last_txt, SENTENCE_PAUSE_MS)
    return units


def plan_text_chunks(
    text: str,
    max_chars: int = 240,
    min_chunk_chars: int = 40,
) -> List[TextChunk]:
    """Plan drift-free, prosody-aware chunks for short or book-length Persian/FA-EN text.

    Design principles (calibrated for Caramel-2 / Pashmak-2's 2–16 s zero-drift window):
      1. Paragraphs (blank lines) stay strictly separate with a natural 520 ms breath pause.
      2. Sentences pack greedily up to ``max_chars`` (~240 chars ≈ 11–15 s speech) with 240 ms gaps.
      3. Run-on sentences split at Persian/Latin commas, colons, dashes, or ``<p:...>`` tags (110 ms)
         before falling back to word boundaries (60 ms), never breaking inside pause tags.
      4. Tiny orphan tail chunks within a paragraph are balanced with the preceding chunk when possible
         while strictly respecting ``max_chars``.
    """
    normalized_nl = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized_nl:
        return []

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(normalized_nl) if p.strip()]
    planned: List[TextChunk] = []

    for p_idx, para in enumerate(paragraphs):
        is_last_para = p_idx == len(paragraphs) - 1
        # Collapse horizontal whitespace while keeping single newlines as sentence boundaries
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in para.split("\n")]
        para_clean = "\n".join(ln for ln in lines if ln)

        if len(para_clean) <= max_chars:
            flat = re.sub(r"\s*\n\s*", " ", para_clean).strip()
            planned.append(
                TextChunk(
                    text=flat,
                    pause_after_ms=0 if is_last_para else PARAGRAPH_PAUSE_MS,
                    paragraph_break=not is_last_para,
                )
            )
            continue

        # Split paragraph into atomic sentences (keeping single newlines as sentence breaks)
        raw_sentences: List[str] = []
        for line in para_clean.split("\n"):
            parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
            raw_sentences.extend(parts)

        # Expand sentences into (text, pause_after_ms) units all <= max_chars
        atomic_units: List[Tuple[str, int]] = []
        for sent in raw_sentences:
            if len(sent) <= max_chars:
                atomic_units.append((sent, SENTENCE_PAUSE_MS))
            else:
                atomic_units.extend(_split_long_sentence(sent, max_chars=max_chars))

        # Pack atomic units into chunks <= max_chars while remembering member units for tail balancing
        packed_groups: List[List[Tuple[str, int]]] = []
        cur_group: List[Tuple[str, int]] = []
        cur_len = 0
        for unit_text, unit_pause in atomic_units:
            add_len = len(unit_text) if not cur_group else len(unit_text) + 1
            if cur_group and (cur_len + add_len) > max_chars:
                packed_groups.append(cur_group)
                cur_group = [(unit_text, unit_pause)]
                cur_len = len(unit_text)
            else:
                cur_group.append((unit_text, unit_pause))
                cur_len += add_len
        if cur_group:
            packed_groups.append(cur_group)

        # Tail balancing: avoid tiny dangling last chunk inside a paragraph if we can shift one unit over
        if len(packed_groups) >= 2:
            last_str = " ".join(u[0] for u in packed_groups[-1])
            if len(last_str) < min_chunk_chars and len(packed_groups[-2]) >= 2:
                moved = packed_groups[-2][-1]
                cand_last = f"{moved[0]} {last_str}"
                if len(cand_last) <= max_chars:
                    packed_groups[-2].pop()
                    packed_groups[-1].insert(0, moved)

        for g_idx, group in enumerate(packed_groups):
            is_last_in_para = g_idx == len(packed_groups) - 1
            chunk_text = " ".join(u[0] for u in group).strip()
            if not chunk_text:
                continue
            if is_last_in_para:
                pause_ms = 0 if is_last_para else PARAGRAPH_PAUSE_MS
                p_break = not is_last_para
            else:
                pause_ms = group[-1][1]
                p_break = False
            planned.append(TextChunk(text=chunk_text, pause_after_ms=pause_ms, paragraph_break=p_break))

    if planned:
        last = planned[-1]
        if last.pause_after_ms != 0:
            planned[-1] = TextChunk(text=last.text, pause_after_ms=0, paragraph_break=False)
    return planned


def split_text_chunks(text: str, max_chars: int = 240) -> List[str]:
    """Split long input text at natural paragraph/sentence/clause boundaries while preserving pause tags."""
    return [c.text for c in plan_text_chunks(text, max_chars=max_chars)]


class TextFrontend:
    """Converts raw Persian / FA-EN text into Caramel-2 ready prompt strings.

    Always runs ``normalize=True`` before Negara/G2P-v3 (preventing raw digits
    from hitting ByT5) and defaults to ``phonemize_latin=True`` at inference so
    inline English spans are collision-free in Persian phoneme mode.
    """

    def __init__(
        self,
        g2p_dir: Optional[Path] = None,
        device: str = "cpu",
        default_text_mode: str = "phoneme",
        default_phonemize_latin: bool = True,
        cache_size: int = 256,
        ezafe_head_path: Optional[Path] = None,
        parsbert_dir: Optional[Path] = None,
    ) -> None:
        self.g2p_dir = Path(g2p_dir) if g2p_dir is not None else None
        self.ezafe_head_path = Path(ezafe_head_path) if ezafe_head_path is not None else None
        self.parsbert_dir = Path(parsbert_dir) if parsbert_dir is not None else None
        self.device = device
        self.default_text_mode = default_text_mode
        self.default_phonemize_latin = default_phonemize_latin
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[Tuple[str, str, bool], str] = OrderedDict()
        self._lock = threading.Lock()
        self._g2p = None

        if self.g2p_dir is not None and self.g2p_dir.exists():
            from nimruz_tts.g2p_negara import NegaraG2P

            active_parsbert = (
                self.parsbert_dir
                if (self.parsbert_dir is not None and (self.parsbert_dir / "model.safetensors").exists())
                else None
            )
            active_ezafe = (
                self.ezafe_head_path
                if (active_parsbert is None and self.ezafe_head_path is not None and self.ezafe_head_path.exists())
                else None
            )
            self._g2p = NegaraG2P(
                checkpoint_dir=self.g2p_dir,
                device=device,
                num_beams=1,
                ezafe_head_path=active_ezafe,
                parsbert_dir=active_parsbert,
            )

    @property
    def g2p_loaded(self) -> bool:
        return self._g2p is not None

    def prepare(
        self,
        text: str,
        text_mode: Optional[str] = None,
        phonemize_latin: Optional[bool] = None,
    ) -> str:
        """Normalize and optionally phonemize a single text chunk."""
        mode = text_mode or self.default_text_mode
        ph_latin = self.default_phonemize_latin if phonemize_latin is None else phonemize_latin
        key = (text, mode, ph_latin)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        if mode == "tagged":
            if self._g2p is None:
                raise RuntimeError("text_mode='tagged' requires Negara/Nimruz G2P to be loaded.")
            with self._lock:
                out = self._g2p.convert(text, normalize=True, phonemize_latin=False, tag_latin=True)
        elif mode == "hybrid":
            if self._g2p is None:
                raise RuntimeError("text_mode='hybrid' requires Negara/Nimruz G2P to be loaded.")
            from nimruz_tts.g2p_negara import has_persian, normalize_mixed_text
            from nimruz_tts.pashmak3 import format_hybrid_text

            raw_norm = normalize_mixed_text(text)
            if has_persian(raw_norm):
                with self._lock:
                    ph = self._g2p.convert(text, normalize=True, phonemize_latin=False, tag_latin=True)
                out = format_hybrid_text(raw_norm, ph, is_english=False, source_tagged=True)
            else:
                out = raw_norm
        elif mode == "phoneme" and self._g2p is not None:
            with self._lock:
                out = self._g2p.convert(text, normalize=True, phonemize_latin=ph_latin)
        else:
            out = normalize_for_tts(text)

        if self._cache_size > 0:
            with self._lock:
                self._cache[key] = out
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return out
