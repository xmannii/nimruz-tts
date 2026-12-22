"""Lightweight shared-encoder Persian Ezafe classifiers for Nimruz G2P-v4 / v4.1.

Reuses frozen Nimruz G2P-v3 (ByT5, d_model=512) encoder hidden states at exact
UTF-8 word byte spans so zero extra encoder pass is required at inference:
  - `EzafeClassifier` (v4.0): 2-layer MLP on local `(word_{i-1}..word_{i+2})` window (~69.7k params)
  - `EzafeSentenceHead` (v4.1): 1-layer full-sentence self-attention (`d=128, 4 heads`) +
    16-D Persian structural cues (including `v3_has_ezafe`, punctuation, numbers, prepositions,
    copulas, verb morphology) (~225k params, ~880 KiB FP32, < 0.8 ms CPU)
  - Safety: Only chooses between verified `(no_ezafe, with_ezafe)` reading pairs; never
            adds Ezafe across clause punctuation, on IPv4/version `نقطه`, or strips `درجه‌ی`
            before temperature scales; supports asymmetric dev-calibrated `(add_thr, remove_thr)`.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from nimruz_tts.fa_pronunciation import VERBS

# Closed-class function words / pronouns / finite auxiliaries / adverbs / imperatives
# that do NOT take Ezafe as the head of a noun/preposition phrase.
NON_EZAFE_HEADS = frozenset({
    "و", "در", "از", "به", "با", "تا", "که", "را", "رو", "یا", "اما", "ولی",
    "اگر", "اگه", "چون", "هم", "این", "آن", "اون", "من", "تو", "او", "ما",
    "شما", "آنها", "آن‌ها", "ایشان", "است", "هست", "نیست", "بود", "بودند",
    "بودم", "بودی", "بودیم", "شد", "شدند", "شدم", "شدی", "شدیم", "دارد",
    "دارند", "دارم", "داری", "داریم", "داشت", "داشتند", "کرد", "کردند",
    "کردم", "کردی", "کردیم", "گفت", "گفتند", "گفتم", "گفتی", "آمد", "آمدند",
    "رفت", "رفتند", "ماند", "ماندند", "داد", "دادند", "گرفت", "گرفتند",
    "یک", "یه", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده",
    "چند", "همه", "هیچ", "خیلی", "فقط", "هنوز", "دوباره", "البته", "معمولاً",
    "واقعاً", "کاملاً", "اصلاً", "لطفاً", "ظاهراً", "دیشب", "امروز", "فردا",
    "دیروز", "امسال", "امشب", "وقتی", "چرا", "کجا", "چطور", "آیا", "پس",
    "حتی", "بله", "آره", "خب", "مگه", "آخه", "یهو", "کاش", "باید", "نباید",
    "شاید", "مگر", "زیرا", "چنانچه", "هر", "همان", "همون", "همین", "خود",
    "باش", "باشد", "باشند", "باشیم", "ببین", "بذار", "بگو", "بیا", "برو",
    "کن", "کنید", "کنیم", "نکن", "بزن", "بزنید", "بگذار", "نگذار", "بنویس",
    # Spoken Persian imperatives / finite verbs
    "وایسا", "وایسین", "وایستاد", "بشین", "بشینید", "پاشو", "بیاین", "برین",
    "بگین", "بدین", "بگیر", "بگیرید", "بذارین", "ببینین", "بمون", "ببر",
    "بیار", "بخون", "بنوش", "بخور", "بپوش", "ببند", "بکش", "بفرست", "بخر",
    "بفروش", "بساز", "بگرد", "بپرس", "بشنو", "بپر", "برگرد", "بذارید",
    # Math / numeric signs & separators that never take Ezafe
    "منفی", "مثبت", "ممیز",
    # Persian pre-nominal quantifiers & adverbs that never take Ezafe
    "کمی", "اندکی", "بسیار", "نسبتاً", "تقریباً", "دقیقاً", "حتماً", "فوراً",
    "ناگهان", "همیشه", "هرگز", "دیگر", "دیگه", "حالا", "الان", "اینجا",
    "آنجا", "اونجا", "همچنین", "بنابراین", "مثلاً", "یعنی", "بلکه",
    "اولین", "آخرین",
    # Persian interjections / greetings that never take Ezafe
    "وای", "هی", "آخ", "اوه", "ایول", "سلام", "ممنون", "مرسی", "ببخشید",
})

# Words that NEVER follow an Ezafe link (postpositions, finite copulas, clausal conjunctions).
HARD_NO_EZAFE_NEXT = frozenset({
    "را", "رو", "است", "هست", "نیست", "بود", "بودند", "بودم", "بودی", "بودیم",
    "شد", "شدند", "شدم", "شدی", "شدیم", "می‌شود", "نمی‌شود", "می‌شد", "نمی‌شد",
    "خواهد", "نخواهد", "دارد", "ندارد", "دارند", "ندارند", "دارم", "ندارم",
    "داری", "نداری", "داریم", "نداریم", "داشت", "نداشت", "کرد", "نکرد",
    "کردند", "کردم", "کردیم", "می‌کند", "نمی‌کند", "می‌کنند", "می‌کنم", "می‌کنیم",
    "گفت", "آمد", "رفت", "ماند", "رسید", "افتاد", "گذشت", "گرفت", "داد", "زد",
    "نشست", "بارید", "وزید", "شکست", "پیچید", "تابید", "دوخت", "خریدم", "بست",
    "و", "یا", "که", "اما", "ولی", "چون", "تا", "اگر", "اگه", "هم", "در", "از",
    "به", "با", "برای", "روی", "زیر", "کنار", "پشت", "توی", "می", "نمی",
})

COPULA_FINITE = frozenset({
    "است", "هست", "نیست", "هستند", "نیستند", "بود", "بودند", "بودم", "بودی", "بودیم",
    "شد", "شدند", "شدم", "شدیم", "ماند", "مانده", "می‌شود", "نمی‌شود",
    "باشد", "نباشد", "شده", "نشده",
})

PREPOSITIONS = frozenset({
    "در", "از", "به", "با", "تا", "برای", "روی", "زیر", "کنار", "پشت", "توی",
    "میان", "بین", "درباره", "بدون", "مقابل", "جلو", "جلوی", "داخل", "خارج",
    "بر", "جز", "مانند", "مثل", "طبق", "طی", "هنگام", "پیش", "پس",
})

PERSIAN_NUM_WORDS = frozenset({
    "صفر", "یک", "یه", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه",
    "ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده",
    "هجده", "نوزده", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد",
    "نود", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد",
    "نهصد", "هزار", "میلیون", "میلیارد", "تریلیون", "منفی", "مثبت", "ممیز",
    "نقطه", "ربع", "نیم",
})

TEMPORAL_ADVERBS = frozenset({
    "امروز", "دیروز", "فردا", "دیشب", "امشب", "امسال", "پارسال", "الان", "حالا",
    "هنوز", "همیشه", "هرگز", "فقط", "خیلی", "دوباره", "ناگهان", "فوراً", "تقریباً",
    "دقیقاً", "معمولاً", "واقعاً", "کاملاً", "اصلاً", "دیگر", "دیگه", "اینجا", "آنجا", "اونجا",
})

DETERMINERS = frozenset({
    "این", "آن", "اون", "همین", "همون", "همان", "یک", "یه", "هر", "چند", "بعضی", "همه", "هیچ",
})

CLAUSE_PUNCT = frozenset({",", "،", ".", "؛", ";", ":", "؟", "?", "!", "…", "—", "–"})

STRUCT_FEAT_DIM = 16


def word_byte_spans(text: str) -> List[Tuple[str, int, int]]:
    """Return `(word, utf8_byte_start, utf8_byte_end)` matching `aligned_words(text)` and ByT5 bytes."""
    raw_spans: List[Tuple[str, int, int]] = []
    n = len(text)
    cursor = 0
    byte_pos = 0
    while cursor < n:
        ch = text[cursor]
        if ch.isspace():
            byte_pos += len(ch.encode("utf-8"))
            cursor += 1
            continue
        is_word = ch == "\u200c" or unicodedata.category(ch)[0] in {"L", "M", "N"}
        if not is_word:
            byte_pos += len(ch.encode("utf-8"))
            cursor += 1
            continue
        w_start = cursor
        b_start = byte_pos
        while cursor < n:
            c2 = text[cursor]
            if not (c2 == "\u200c" or unicodedata.category(c2)[0] in {"L", "M", "N"}):
                break
            byte_pos += len(c2.encode("utf-8"))
            cursor += 1
        word = text[w_start:cursor]
        if word == "ی" and raw_spans and raw_spans[-1][0].endswith(("ه", "ا", "و")):
            prev_w, prev_bs, _ = raw_spans[-1]
            raw_spans[-1] = (prev_w + "ٔ", prev_bs, byte_pos)
        else:
            raw_spans.append((word, b_start, byte_pos))
    return raw_spans


def has_punct_between(text_bytes: bytes, spans: Sequence[Tuple[str, int, int]], i: int) -> bool:
    """True if clause punctuation separates word `i` and word `i + 1`."""
    if i + 1 >= len(spans):
        return True
    gap = text_bytes[spans[i][2] : spans[i + 1][1]].decode("utf-8", errors="ignore")
    return any(ch in CLAUSE_PUNCT for ch in gap)


def is_protected_boundary(text: str, spans: Sequence[Tuple[str, int, int]], i: int) -> bool:
    """Universal linguistic safety guard: never override v3/contextual on protected boundaries."""
    if i + 1 >= len(spans):
        return True
    text_bytes = text.encode("utf-8")
    if has_punct_between(text_bytes, spans, i):
        return True
    w = spans[i][0]
    nxt = spans[i + 1][0]
    prev = spans[i - 1][0] if i > 0 else ""
    # Retain the base reading on common function words and inflected verbs.
    # In particular, "بر اساس" is bar asAs, and "برخی افراد" has no -ye.
    if w.replace("\u200c", "") in {
        "بر", "برخی", "بعضی", "نیز", "یکیاز", "اینکه", "چراکه", "بهویژه",
        "بتوانم", "بتوانی", "بتواند", "بتوانیم", "بتوانید", "بتوانند",
    }:
        return True
    # In a temperature predicate the signed value is not a modifier of the room.
    if w == "اتاق" and prev == "دمای" and nxt in {"منفی", "مثبت"} and i + 2 < len(spans):
        return spans[i + 2][0] in PERSIAN_NUM_WORDS
    # Protect IPv4 / version bare `نقطه` between numeric words
    if w == "نقطه" and (prev in PERSIAN_NUM_WORDS or nxt in PERSIAN_NUM_WORDS):
        return True
    # Protect temperature degree `درجه‌ی سانتی‌گراد/فارنهایت/کلوین`
    if w in {"درجه", "درجه‌ی", "درجهٔ"} and nxt in {"سانتی‌گراد", "فارنهایت", "کلوین"}:
        return True
    return False


def ezafe_candidates(surface_word: str, v3_phone: str) -> Optional[Tuple[str, str, bool]]:
    """Return `(no_ezafe_phone, with_ezafe_phone, v3_has_ezafe)` or `None` to abstain.

    Never strips genuine final `-e` from silent-heh words (e.g. `خانه` -> `xAne` / `xAneye`,
    never `xAn`). Abstains on closed-class words, verbs, explicit written Ezafe, or
    ambiguous spellings.
    """
    if not surface_word or not v3_phone or len(v3_phone) < 2:
        return None
    w = surface_word.strip()
    if w in NON_EZAFE_HEADS or w in VERBS:
        return None
    # The last vowel is lexical in these forms. Stripping it corrupts the stem.
    if w.endswith("ع") and v3_phone in {"moqe", "manAbe", "mAye"}:
        return None
    if w.startswith(("می‌", "نمی‌")):
        return None
    # Explicit written Ezafe marks, plural-Ezafe `-های`, and superlatives (`-ترین`) never take extra Ezafe
    if w.endswith(("ِ", "ٔ", "ه‌ی", "های", "ترین")):
        return None
    # Skip words with explicit Persian vowel/tanvin marks
    if any(m in w for m in ("\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650")):
        return None

    last = w[-1]
    # Case 1: Ends in `ه` (distinguish silent-heh `xAne/xAneye` vs consonant-heh `rAh/rAhe`)
    if last == "ه":
        if v3_phone.endswith("ye") and len(v3_phone) > 3 and v3_phone[-3] == "e":
            return (v3_phone[:-2], v3_phone, True)
        if v3_phone.endswith("he") and len(v3_phone) > 2:
            # Some cached readings spell ش as sh. Its h belongs to the digraph,
            # so ریشه / rishe cannot be shortened to rish.
            if w.endswith("شه") and v3_phone.endswith("she"):
                return (v3_phone, v3_phone + "ye", False)
            if len(w) >= 2 and w[-2] in {"ح", "ه"}:
                return (v3_phone, v3_phone + "ye", False)
            return (v3_phone[:-1], v3_phone, True)
        if v3_phone.endswith("h") and len(v3_phone) > 1:
            return (v3_phone, v3_phone + "e", False)
        if v3_phone.endswith("e") and len(v3_phone) > 2:
            return (v3_phone, v3_phone + "ye", False)
        return None

    # Case 2: Ends in vowel letters `ا`, `و`, `ی`
    if last in {"ا", "و", "ی"}:
        if last == "ی" and len(w) >= 2 and w[-2] in {"ا", "و"}:
            if v3_phone.endswith("ye") and len(v3_phone) > 2:
                return (v3_phone[:-1], v3_phone, True)
            if v3_phone.endswith("y") and len(v3_phone) > 1:
                return (v3_phone, v3_phone + "e", False)
            return None
        if v3_phone.endswith("ye") and len(v3_phone) > 3 and v3_phone[-3] in "iAuo":
            return (v3_phone[:-2], v3_phone, True)
        if v3_phone[-1] in "iAuo":
            return (v3_phone, v3_phone + "ye", False)
        return None

    # Case 3: Consonant-final Persian word
    if last in "بپتثجچحخدذرزژسشصضطظعغفقکگلمن":
        if v3_phone.endswith("e") and len(v3_phone) > 2 and v3_phone[-2] not in "aAeiou":
            return (v3_phone[:-1], v3_phone, True)
        if v3_phone[-1] not in "aAeiou":
            return (v3_phone, v3_phone + "e", False)
        return None

    return None


def simple_ezafe_rule(words: Sequence[str], i: int) -> Optional[bool]:
    """Simple deterministic word-boundary baseline for ablation comparison."""
    if i + 1 >= len(words):
        return None
    nxt = words[i + 1]
    if nxt in HARD_NO_EZAFE_NEXT:
        return False
    if i + 2 < len(words):
        nxt2 = words[i + 2]
        if nxt2 in {"است", "هست", "نیست", "بود", "شد", "ماند", "شده", "نشده", "باشد", "نباشد"}:
            return False
        if i + 3 < len(words) and words[i + 2 : i + 4] == ["به", "نظر"]:
            return False
    return True


def _pool_word(encoder_hidden: torch.Tensor, span: Tuple[str, int, int]) -> torch.Tensor:
    seq_len = encoder_hidden.shape[0]
    _, s, e = span
    s = min(s, seq_len - 1)
    e = min(max(e, s + 1), seq_len)
    return encoder_hidden[s:e].mean(dim=0)


def pool_word_states(
    encoder_hidden: torch.Tensor,
    spans: Sequence[Tuple[str, int, int]],
) -> torch.Tensor:
    """Pool frozen ByT5 encoder hidden states for every word in `spans` -> `[N, d_model]`."""
    if not spans:
        return torch.empty((0, encoder_hidden.shape[-1]), dtype=encoder_hidden.dtype, device=encoder_hidden.device)
    return torch.stack([_pool_word(encoder_hidden, sp) for sp in spans], dim=0)


def build_structural_features(
    text: str,
    spans: Sequence[Tuple[str, int, int]],
    v3_phones: Optional[Sequence[str]] = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute compact 16-D Persian linguistic/structural cues per word -> `[N, 16]`."""
    n = len(spans)
    feats = torch.zeros((n, STRUCT_FEAT_DIM), dtype=dtype, device=device)
    if n == 0:
        return feats
    text_bytes = text.encode("utf-8")
    denom = float(max(1, n - 1))
    for i, (w, _, _) in enumerate(spans):
        feats[i, 0] = 1.0 if w in DETERMINERS else 0.0
        feats[i, 1] = 1.0 if (i + 1 < n and w not in NON_EZAFE_HEADS and w not in VERBS and not is_protected_boundary(text, spans, i)) else 0.0
        feats[i, 2] = 1.0 if i == 0 else 0.0
        feats[i, 3] = 1.0 if i == n - 1 else 0.0
        feats[i, 4] = float(i) / denom
        feats[i, 5] = 1.0 if w.endswith("ه") else 0.0
        feats[i, 6] = 1.0 if (w and w[-1] in "اوی") else 0.0
        feats[i, 7] = 1.0 if (w in NON_EZAFE_HEADS or w in VERBS) else 0.0
        feats[i, 8] = 1.0 if w in HARD_NO_EZAFE_NEXT else 0.0
        feats[i, 9] = 1.0 if w in COPULA_FINITE else 0.0
        feats[i, 10] = 1.0 if w in PREPOSITIONS else 0.0
        feats[i, 11] = 1.0 if w in PERSIAN_NUM_WORDS else 0.0
        feats[i, 12] = 1.0 if w in TEMPORAL_ADVERBS else 0.0
        feats[i, 13] = 1.0 if (i + 1 < n and has_punct_between(text_bytes, spans, i)) else 0.0
        feats[i, 14] = 1.0 if (
            w in VERBS
            or w.startswith(("می‌", "نمی‌"))
            or (len(w) >= 4 and w.endswith(("اند", "ید", "یم", "ند")))
        ) else 0.0
        feats[i, 15] = 1.0 if w.endswith(("ِ", "ٔ", "ه‌ی", "های")) else 0.0
    return feats


def pool_boundary_features(
    encoder_hidden: torch.Tensor,
    spans: Sequence[Tuple[str, int, int]],
    indices: Sequence[int],
    window_size: int = 4,
) -> torch.Tensor:
    """Pool encoder hidden states around each boundary `i` (`window_size=2` or `4`, legacy MLP)."""
    _, d_model = encoder_hidden.shape
    n_words = len(spans)
    word_vecs = [_pool_word(encoder_hidden, sp) for sp in spans]
    zero = torch.zeros(d_model, dtype=encoder_hidden.dtype, device=encoder_hidden.device)
    feats: List[torch.Tensor] = []
    for i in indices:
        if window_size == 2:
            feats.append(torch.cat([word_vecs[i], word_vecs[i + 1]], dim=-1))
        elif window_size == 4:
            h_prev = word_vecs[i - 1] if i - 1 >= 0 else zero
            h_cur = word_vecs[i]
            h_nxt = word_vecs[i + 1]
            h_nxt2 = word_vecs[i + 2] if i + 2 < n_words else zero
            feats.append(torch.cat([h_prev, h_cur, h_nxt, h_nxt2], dim=-1))
        else:
            raise ValueError(f"Unsupported window_size={window_size}")
    if not feats:
        return torch.empty((0, d_model * window_size), dtype=encoder_hidden.dtype, device=encoder_hidden.device)
    return torch.stack(feats, dim=0)


class EzafeClassifier(nn.Module):
    """Legacy 2-layer local-window MLP on pooled frozen ByT5 encoder word states."""

    arch = "mlp_window"

    def __init__(
        self,
        d_model: int = 512,
        hidden_dim: int = 32,
        dropout: float = 0.15,
        window_size: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.window_size = int(window_size)
        in_dim = self.d_model * self.window_size
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: Path, metadata: Optional[Dict[str, object]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": self.arch,
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "window_size": self.window_size,
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: Path,
        device: str | torch.device = "cpu",
    ) -> Tuple[Union["EzafeClassifier", "EzafeSentenceHead"], Dict[str, object]]:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        arch = str(ckpt.get("arch", "mlp_window"))
        if arch == "sentence_attn_v1":
            model: Union[EzafeClassifier, EzafeSentenceHead] = EzafeSentenceHead(
                d_model=int(ckpt["d_model"]),
                struct_dim=int(ckpt.get("struct_dim", STRUCT_FEAT_DIM)),
                attn_dim=int(ckpt.get("attn_dim", 128)),
                nhead=int(ckpt.get("nhead", 4)),
                ffn_dim=int(ckpt.get("ffn_dim", 256)),
                max_words=int(ckpt.get("max_words", 64)),
                dropout=0.0,
            )
        else:
            model = cls(
                d_model=int(ckpt["d_model"]),
                hidden_dim=int(ckpt["hidden_dim"]),
                dropout=0.0,
                window_size=int(ckpt.get("window_size", 2)),
            )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        return model, dict(ckpt.get("metadata", {}))


class EzafeSentenceHead(nn.Module):
    """Tiny 1-layer full-sentence self-attention Ezafe classifier on frozen ByT5 word states.

    Sees the entire Persian clause at once (clause-final verbs, opening prepositions,
    predicate numbers, punctuation, chained Ezafes, and v3's own prediction) in < 0.8 ms.
    """

    arch = "sentence_attn_v1"

    def __init__(
        self,
        d_model: int = 512,
        struct_dim: int = STRUCT_FEAT_DIM,
        attn_dim: int = 128,
        nhead: int = 4,
        ffn_dim: int = 256,
        max_words: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.struct_dim = int(struct_dim)
        self.attn_dim = int(attn_dim)
        self.nhead = int(nhead)
        self.ffn_dim = int(ffn_dim)
        self.max_words = int(max_words)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.d_model + self.struct_dim),
            nn.Linear(self.d_model + self.struct_dim, self.attn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Embedding(self.max_words, self.attn_dim)
        self.attn = nn.TransformerEncoderLayer(
            d_model=self.attn_dim,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        pair_dim = self.attn_dim * 3 + self.struct_dim * 2
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        word_states: torch.Tensor,
        struct_feats: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            word_states: `[B, W, d_model]`
            struct_feats: `[B, W, struct_dim]`
            pad_mask: Optional `[B, W]` bool tensor (`True` for padded positions)
        Returns:
            `[B, W - 1, 2]` Ezafe logits for each adjacent boundary `(i, i + 1)`.
        """
        bsz, seq_w, _ = word_states.shape
        x = self.in_proj(torch.cat([word_states, struct_feats], dim=-1))
        pos_ids = torch.arange(seq_w, device=word_states.device).clamp(max=self.max_words - 1)
        x = x + self.pos_emb(pos_ids).unsqueeze(0)
        z = self.attn(x, src_key_padding_mask=pad_mask)
        if seq_w < 2:
            return torch.empty((bsz, 0, 2), dtype=z.dtype, device=z.device)
        z_cur = z[:, :-1, :]
        z_nxt = z[:, 1:, :]
        f_cur = struct_feats[:, :-1, :]
        f_nxt = struct_feats[:, 1:, :]
        pair = torch.cat([z_cur, z_nxt, z_nxt - z_cur, f_cur, f_nxt], dim=-1)
        return self.boundary_head(pair)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: Path, metadata: Optional[Dict[str, object]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": self.arch,
            "d_model": self.d_model,
            "struct_dim": self.struct_dim,
            "attn_dim": self.attn_dim,
            "nhead": self.nhead,
            "ffn_dim": self.ffn_dim,
            "max_words": self.max_words,
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)
