"""Audio-grounded Persian pause & punctuation aligner (Apache-2.0 Wav2Vec2 CTC + RMS verification).

Aligns exact existing transcripts against real 16 kHz studio audio using
``jonatasgrosman/wav2vec2-large-xlsr-53-persian`` (Apache-2.0) and pure-NumPy
Viterbi CTC forced alignment, then verifies every inter-word gap against the
actual waveform RMS envelope so commas (``،``) and ``<p:500>`` pause tags are
inserted ONLY where the human speaker physically paused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

DEFAULT_ALIGNER_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-persian"

_ARABIC_NORM = str.maketrans({
    "\u064a": "ی",  # ي -> ی
    "\u0643": "ک",  # ك -> ک
    "\u0629": "ه",  # ة -> ه
    "\u0623": "ا",  # أ -> ا
    "\u0625": "ا",  # إ -> ا
    "\u0624": "و",  # ؤ -> و
    "\u0626": "ی",  # ئ -> ی
    "\u06c0": "ه",  # ۀ -> ه
    "\u200c": " ",  # ZWNJ -> word-internal space for CTC matching
})
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_PUNCT_STRIP_RE = re.compile(r"[،,؛;:.؟?!…«»\"'()\[\]—–\-]+")
_TERMINAL_PUNCT = (".", "؟", "?", "!", "؛", "،", ",", "…")
_DANGLING_END_WORDS = {"و", "که", "اما", "ولی", "یا", "چون", "تا", "اگر", "اگه", "برای", "از", "به", "در", "با"}
_QUESTION_WORDS = {
    "آیا", "چرا", "چطور", "چطوری", "چجور", "چجوری", "کجا", "کجاست", "کجان",
    "چند", "چقدر", "چقده", "مگه", "مگر", "چیه", "کیه", "کدوم", "کدام", "چیست",
}


@dataclass(frozen=True)
class WordSpan:
    word: str
    start_s: float
    end_s: float


def viterbi_ctc_align(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    blank_id: int = 0,
) -> Optional[List[Tuple[int, int]]]:
    """Exact Viterbi CTC forced alignment returning ``(start_frame, end_frame)`` per token.

    Pure NumPy (zero torchaudio ABI dependency). ``end_frame`` is exclusive.
    Returns ``None`` if the audio is too short to align the token sequence.
    """
    T, V = log_probs.shape
    L = len(token_ids)
    if L == 0 or T == 0:
        return None
    # Minimum frames needed: L tokens + 1 blank between any consecutive identical tokens
    min_frames = L + sum(1 for i in range(1, L) if token_ids[i] == token_ids[i - 1])
    if T < min_frames:
        return None

    # Expanded CTC state sequence: [blank, c_0, blank, c_1, ..., c_{L-1}, blank]
    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int32)
    states[1::2] = np.asarray(token_ids, dtype=np.int32)

    # Allow skipping blank between distinct characters: state s -> s-2 when s is odd (>=3) and states[s] != states[s-2]
    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if states[s] != states[s - 2]:
            can_skip[s] = True
    skip_idx = np.flatnonzero(can_skip)

    neg_inf = -1e30
    dp = np.full(S, neg_inf, dtype=np.float64)
    dp[0] = float(log_probs[0, states[0]])
    dp[1] = float(log_probs[0, states[1]])
    backptr = np.zeros((T, S), dtype=np.int16)

    state_idx = np.arange(S, dtype=np.int16)
    prev1_idx = np.maximum(0, state_idx - 1)
    prev2_idx = np.maximum(0, state_idx - 2)

    for t in range(1, T):
        emit = log_probs[t, states]
        stay = dp
        step1 = np.empty(S, dtype=np.float64)
        step1[0] = neg_inf
        step1[1:] = dp[:-1]

        best = np.where(step1 > stay, step1, stay)
        bp = np.where(step1 > stay, prev1_idx, state_idx)

        if skip_idx.size > 0:
            step2 = dp[skip_idx - 2]
            better2 = step2 > best[skip_idx]
            if np.any(better2):
                upd = skip_idx[better2]
                best[upd] = step2[better2]
                bp[upd] = prev2_idx[upd]

        dp = best + emit
        backptr[t] = bp

    end_state = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[end_state] <= neg_inf * 0.5:
        return None

    path = np.empty(T, dtype=np.int32)
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(backptr[t, cur])

    spans: List[Tuple[int, int]] = []
    for k in range(L):
        s_id = 2 * k + 1
        frames = np.flatnonzero(path == s_id)
        if frames.size == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1]) + 1))
    return spans


def measure_acoustic_pause_sec(
    wav_16k: np.ndarray,
    start_s: float,
    end_s: float,
    *,
    sr: int = 16000,
    speech_rms: Optional[float] = None,
    pad_s: float = 0.04,
) -> float:
    """Measure the longest contiguous low-energy silence run inside an inter-word window."""
    if wav_16k.size == 0:
        return 0.0
    frame_len = max(1, int(round(sr * 0.010)))  # 10 ms frames
    if speech_rms is None:
        n_all = wav_16k.size // frame_len
        if n_all == 0:
            return 0.0
        all_rms = np.sqrt(np.mean(wav_16k[: n_all * frame_len].reshape(n_all, frame_len) ** 2, axis=1) + 1e-12)
        pk = float(np.max(all_rms))
        active = all_rms[all_rms >= pk * 0.15]
        speech_rms = float(np.median(active)) if active.size > 0 else pk

    sil_thresh = max(1e-4, speech_rms * 0.18)
    lo = max(0, int(round((start_s - pad_s) * sr)))
    hi = min(wav_16k.size, int(round((end_s + pad_s) * sr)))
    if hi - lo < frame_len:
        return 0.0
    seg = wav_16k[lo:hi]
    n_f = seg.size // frame_len
    if n_f == 0:
        return 0.0
    rms = np.sqrt(np.mean(seg[: n_f * frame_len].reshape(n_f, frame_len) ** 2, axis=1) + 1e-12)
    is_sil = rms < sil_thresh
    best_run = 0
    cur_run = 0
    for flag in is_sil:
        if flag:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    return best_run * 0.010


def insert_audio_pauses_into_text(
    words: Sequence[str],
    word_spans: Sequence[WordSpan],
    wav_16k: np.ndarray,
    *,
    sr: int = 16000,
    comma_min_s: float = 0.18,
    pause500_min_s: float = 0.45,
    add_terminal_punct: bool = True,
    deepseek_marks: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Annotate exact transcript words by fusing real acoustic silence with optional DeepSeek punctuation.

    When ``deepseek_marks`` (``{str(word_idx): '،' | '.' | '؟' | '!'}``) is provided:
      - Mid-clip sentence endings (``.`` / ``؟`` / ``!``) are kept when audio confirms a pause >= 100 ms
        (plus ``<p:500>`` if the real pause is >= 420 ms).
      - Final-word terminal punctuation comes strictly from DeepSeek (never adding a fake period on
        incomplete clauses like ``... و`` or ``باز جالبه بدونید که``).
      - Grammatical commas (``،``) are kept when audio confirms a pause >= 100 ms (and paired with
        ``<p:500>`` if >= 450 ms); skipped if the speaker rushed straight through (< 100 ms).
      - Unpunctuated real human pauses become ``<p:500>`` (>= 450 ms) or ``<p:200>`` (220–449 ms,
        avoiding weird commas on mid-phrase hesitations like ``این <p:200> تفکر``).
    """
    if not words or len(words) != len(word_spans):
        return " ".join(words), {"commas": 0, "p200": 0, "p500": 0, "sent_ends": 0}

    frame_len = max(1, int(round(sr * 0.010)))
    n_all = wav_16k.size // frame_len
    if n_all > 0:
        all_rms = np.sqrt(np.mean(wav_16k[: n_all * frame_len].reshape(n_all, frame_len) ** 2, axis=1) + 1e-12)
        pk = float(np.max(all_rms))
        active = all_rms[all_rms >= pk * 0.15]
        speech_rms = float(np.median(active)) if active.size > 0 else pk
    else:
        speech_rms = 0.05

    has_ds = deepseek_marks is not None
    ds = deepseek_marks or {}
    out: List[str] = []
    n_commas = 0
    n_p200 = 0
    n_p500 = 0
    n_sent_ends = 0
    n = len(words)
    for i, w in enumerate(words):
        out.append(w)
        if i + 1 >= n:
            break
        if w.endswith(_TERMINAL_PUNCT) or w.startswith("<p:"):
            continue

        ds_mark = ds.get(str(i), "")
        gap_ctc = word_spans[i + 1].start_s - word_spans[i].end_s
        min_check = 0.06 if ds_mark else comma_min_s * 0.6
        if gap_ctc < min_check:
            continue
        sil_s = measure_acoustic_pause_sec(
            wav_16k,
            word_spans[i].end_s,
            word_spans[i + 1].start_s,
            sr=sr,
            speech_rms=speech_rms,
        )
        eff_pause = min(gap_ctc + 0.04, sil_s) if sil_s > 0 else 0.0
        clean_w = _PUNCT_STRIP_RE.sub("", w)

        if has_ds:
            if ds_mark in {".", "؟", "!"}:
                if eff_pause >= 0.42:
                    out[-1] = f"{w}{ds_mark}"
                    out.append("<p:500>")
                    n_sent_ends += 1
                    n_p500 += 1
                elif eff_pause >= 0.10:
                    out[-1] = f"{w}{ds_mark}"
                    n_sent_ends += 1
            elif ds_mark == "،":
                if eff_pause >= pause500_min_s:
                    out[-1] = f"{w}،"
                    out.append("<p:500>")
                    n_commas += 1
                    n_p500 += 1
                elif eff_pause >= 0.10:
                    out[-1] = f"{w}،"
                    n_commas += 1
            else:
                # No text punctuation, but speaker physically paused for emphasis/breath
                if eff_pause >= pause500_min_s and clean_w not in {"و"}:
                    out.append("<p:500>")
                    n_p500 += 1
                elif eff_pause >= 0.22 and clean_w not in _DANGLING_END_WORDS:
                    out.append("<p:200>")
                    n_p200 += 1
        else:
            if eff_pause >= pause500_min_s and clean_w not in {"و"}:
                out.append("<p:500>")
                n_p500 += 1
            elif eff_pause >= comma_min_s and clean_w not in _DANGLING_END_WORDS:
                out[-1] = f"{w}،"
                n_commas += 1

    text = " ".join(out)
    if has_ds:
        end_mark = ds.get(str(n - 1), "")
        if end_mark in {".", "؟", "!"} and text and not text.endswith(_TERMINAL_PUNCT):
            text = f"{text}{end_mark}"
            n_sent_ends += 1
    elif add_terminal_punct and text and not text.endswith(_TERMINAL_PUNCT):
        last_clean = _PUNCT_STRIP_RE.sub("", words[-1])
        if last_clean and last_clean not in _DANGLING_END_WORDS:
            tail_words = [_PUNCT_STRIP_RE.sub("", tw) for tw in words[max(0, n - 10) :]]
            if any(tw in _QUESTION_WORDS for tw in tail_words):
                text = f"{text}؟"
            else:
                text = f"{text}."
            n_sent_ends += 1
    return text, {"commas": n_commas, "p200": n_p200, "p500": n_p500, "sent_ends": n_sent_ends}


class PersianAudioPauseAligner:
    """Fast GPU/CPU Apache-2.0 Wav2Vec2 CTC aligner for audio-grounded pause annotation."""

    def __init__(self, model_id: str = DEFAULT_ALIGNER_MODEL, device: str = "cuda"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.vocab: Dict[str, int] = dict(self.processor.tokenizer.get_vocab())
        self.blank_id: int = int(self.processor.tokenizer.pad_token_id or 0)
        self.space_id: Optional[int] = self.vocab.get("|", self.vocab.get(" "))

    def _words_to_ctc_tokens(self, words: Sequence[str]) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Map Persian words to CTC character IDs plus per-word ``(tok_start, tok_end)`` ranges."""
        tok_ids: List[int] = []
        word_ranges: List[Tuple[int, int]] = []
        for w in words:
            norm = _DIACRITICS_RE.sub("", w.translate(_ARABIC_NORM))
            norm = _PUNCT_STRIP_RE.sub("", norm)
            start = len(tok_ids)
            for ch in norm:
                if ch == " ":
                    if self.space_id is not None and tok_ids and tok_ids[-1] != self.space_id:
                        tok_ids.append(self.space_id)
                    continue
                tid = self.vocab.get(ch)
                if tid is not None and tid != self.blank_id:
                    tok_ids.append(tid)
            end = len(tok_ids)
            word_ranges.append((start, end))
            if self.space_id is not None and end > start:
                tok_ids.append(self.space_id)
        if self.space_id is not None and tok_ids and tok_ids[-1] == self.space_id:
            tok_ids.pop()
        return tok_ids, word_ranges

    @torch.no_grad()
    def align_and_annotate(
        self,
        wav_16k: np.ndarray,
        text: str,
        *,
        sr: int = 16000,
        comma_min_s: float = 0.18,
        pause500_min_s: float = 0.45,
        deepseek_marks: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """Align ``text`` to ``wav_16k`` and fuse audio-verified pauses with optional DeepSeek marks."""
        words = text.strip().split()
        if len(words) < 2 or wav_16k.size < sr // 2:
            return text.strip(), {"commas": 0, "p200": 0, "p500": 0, "sent_ends": 0, "aligned": 0}

        tok_ids, word_ranges = self._words_to_ctc_tokens(words)
        if not tok_ids or any(end <= start for start, end in word_ranges):
            return text.strip(), {"commas": 0, "p200": 0, "p500": 0, "sent_ends": 0, "aligned": 0}

        inputs = self.processor(
            wav_16k.astype(np.float32),
            sampling_rate=sr,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(self.device)
        logits = self.model(input_values).logits[0]  # (T, V)
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

        tok_spans = viterbi_ctc_align(log_probs, tok_ids, blank_id=self.blank_id)
        if tok_spans is None:
            return text.strip(), {"commas": 0, "p200": 0, "p500": 0, "sent_ends": 0, "aligned": 0}

        dur_s = wav_16k.size / float(sr)
        n_frames = log_probs.shape[0]
        frame_s = dur_s / float(max(n_frames, 1))

        word_spans: List[WordSpan] = []
        for w, (ts, te) in zip(words, word_ranges):
            f_start = tok_spans[ts][0]
            f_end = tok_spans[te - 1][1]
            word_spans.append(WordSpan(word=w, start_s=f_start * frame_s, end_s=f_end * frame_s))

        annotated, stats = insert_audio_pauses_into_text(
            words,
            word_spans,
            wav_16k,
            sr=sr,
            comma_min_s=comma_min_s,
            pause500_min_s=pause500_min_s,
            deepseek_marks=deepseek_marks,
        )
        stats["aligned"] = 1
        return annotated, stats
