"""Nimruz G2P-v5: ParsBERT-ZWNJ Ezafe Tagger + Verified Iranian Stem Lexicon.

Architecture (100% Apache-2.0, ~10-15 ms/sentence):
  1. `ParsBERTEzafeTagger`: Fine-tuned `HooshvareLab/bert-fa-zwnj-base` (12L Persian
     BERT with native ZWNJ support) predicting per-word Ezafe probability in a single
     non-autoregressive forward pass.
  2. `VerifiedStemLexicon`: Audited top-15k Iranian Persian word -> Negara stem table
     (fixes `گوشه‌ای->guSeyi`, `چالش‌های->CAleShAye`, `برسد->beresad`, `گفت‌وگو->goftogu`,
     `می‌خوام->mixAm`, etc.) with strict Negara-alphabet safety and homograph guard.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from nimruz_tts.ezafe_head import (
    HARD_NO_EZAFE_NEXT,
    NON_EZAFE_HEADS,
    ezafe_candidates,
    is_protected_boundary,
    word_byte_spans,
)

DEFAULT_PARSBERT_BASE = "HooshvareLab/bert-fa-zwnj-base"
# Words with built-in vowel+y+e endings (برای/روی/توی/سوی/جای/پای) whose final -e must NEVER be stripped
BUILTIN_YE_WORDS: Set[str] = {
    "برای", "روی", "توی", "سوی", "جای", "پای", "بوی", "موی", "گوی",
}
RE_SUPERLATIVE = re.compile(r"(?:ترین|‌ترین)$")

# Context-sensitive homographs that must NEVER be overwritten by a static single-stem lookup
HOMOGRAPH_SURFACES: Set[str] = {
    "ببر", "مهر", "دور", "ده", "سیر", "نه", "شیر", "کره", "مرد", "ملک",
    "تست", "درهم", "گل", "قدر", "شش", "بعد", "خلق", "سمت", "نرم", "کشتی",
    "پر", "سر", "تن", "دم", "دل", "بر", "در", "پس", "پیش", "رو", "سو",
    "تیر", "شکر", "سحر", "قدم", "جنگ", "مرغ", "خوش", "برد", "کرد", "شد",
    "تو", "یکم",
}


class ParsBERTEzafeTagger:
    """Fast (~10-15 ms) Apache-2.0 ParsBERT-ZWNJ word-level Ezafe tagger + verified stem lexicon."""

    def __init__(
        self,
        model_dir: str | Path,
        lexicon_path: Optional[str | Path] = None,
        device: str = "cpu",
        threshold: Optional[float] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.threshold = 0.50

        meta_path = self.model_dir / "g2p_v5_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "threshold" in meta:
                self.threshold = float(meta["threshold"])
        if threshold is not None:
            self.threshold = float(threshold)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForTokenClassification.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(device).eval()

        self.lexicon: Dict[str, str] = {}
        lex_p = Path(lexicon_path) if lexicon_path else (self.model_dir / "stem_lexicon_v5.json")
        if lex_p.exists():
            raw_lex = json.loads(lex_p.read_text(encoding="utf-8"))
            if isinstance(raw_lex, dict):
                self.lexicon = {
                    str(k): str(v)
                    for k, v in raw_lex.items()
                    if isinstance(v, str) and v.strip() and str(k) not in HOMOGRAPH_SURFACES
                }

    @torch.inference_mode()
    def predict_probs_batch(self, sentences_words: Sequence[Sequence[str]], batch_size: int = 64) -> List[List[float]]:
        """Return per-word Ezafe probability in [0, 1] for each word list."""
        all_probs: List[List[float]] = []
        for start in range(0, len(sentences_words), batch_size):
            chunk = [list(ws) for ws in sentences_words[start : start + batch_size]]
            if not chunk:
                continue
            enc = self.tokenizer(
                chunk,
                is_split_into_words=True,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**inputs).logits  # (B, L, 2)
            probs = torch.softmax(logits, dim=-1)[..., 1].detach().cpu()

            for bi, ws in enumerate(chunk):
                w_ids = enc.word_ids(batch_index=bi)
                word_probs = [0.0] * len(ws)
                seen: Set[int] = set()
                for ti, wid in enumerate(w_ids):
                    if wid is None or wid in seen or wid >= len(ws):
                        continue
                    seen.add(wid)
                    word_probs[wid] = float(probs[bi, ti].item())
                if word_probs:
                    word_probs[-1] = 0.0
                all_probs.append(word_probs)
        return all_probs

    def apply_to_clause(
        self,
        surface_clause: str,
        base_phoneme_clause: str,
        ezafe_probs: Sequence[float],
    ) -> str:
        """Apply ParsBERT-ZWNJ Ezafe tags + verified stem lexicon to a single Negara clause."""
        spans = word_byte_spans(surface_clause)
        words = [w for w, _, _ in spans]
        toks = base_phoneme_clause.split()
        if not words or len(words) != len(toks) or len(ezafe_probs) != len(words):
            return base_phoneme_clause

        out_toks: List[str] = []
        for i, (w, tok, prob) in enumerate(zip(words, toks, ezafe_probs)):
            m = re.match(r"^([A-Za-z]+)([^A-Za-z]*)$", tok)
            if not m:
                out_toks.append(tok)
                continue
            core, trail = m.group(1), m.group(2)

            # 1. Deterministic sh/ch/zh repair + verified stem lexicon swap (non-homographs)
            core = core.replace("sh", "S").replace("ch", "C").replace("zh", "Z")
            clean_w = w.replace("\u064e", "").replace("\u0650", "").replace("\u064f", "").replace("\u0651", "")
            base_stem = self.lexicon.get(clean_w, core)

            # 2. Protected boundaries (punctuation, temperature, IPv4, built-in -ye preps) keep stem untouched
            if clean_w in BUILTIN_YE_WORDS or is_protected_boundary(surface_clause, spans, i):
                out_toks.append(base_stem + trail)
                continue

            # 3. Use battle-tested ezafe_candidates for exact (no_ez, with_ez) pair
            cand = ezafe_candidates(w, base_stem)
            if cand is None:
                out_toks.append(base_stem + trail)
                continue
            no_ez, with_ez, _ = cand

            nxt_w = words[i + 1] if i + 1 < len(words) else ""
            clean_nxt = nxt_w.replace("\u064e", "").replace("\u0650", "").replace("\u064f", "").replace("\u0651", "")
            blocked = (
                clean_w in NON_EZAFE_HEADS
                or bool(RE_SUPERLATIVE.search(clean_w))
                or clean_nxt in HARD_NO_EZAFE_NEXT
                or clean_nxt.endswith("\u064b")  # tanvin adverbs (دقیقاً، معمولاً، واقعاً، کاملاً) never follow Ezafe
            )
            want_ez = False if blocked else (float(prob) >= self.threshold)
            out_toks.append((with_ez if want_ez else no_ez) + trail)

        return " ".join(out_toks)
