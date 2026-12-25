"""Clause- and code-switch-preserving Persian G2P frontend powered by Negara v7.1 (Apache-2.0).

Converts normalized Persian text into explicit ASCII phonemes (preserving short vowels,
Ezafe, punctuation, `<p:200/500/900>` pause tags, and inline English/Latin spans) so
Caramel-2 can leverage its 37,677 pretrained Latin tokens and native prosodic punctuation.

Example:
    Input:  "مدل Caramel-2 روی مک‌بوک در 0.2 ثانیه اولین بخش صدا را پخش می‌کند."
    Output: "modele Caramel-2 ruye makbuk dar sefr momayyez do sAniye avvalin baxSe sedA rA paxS mikonad."
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from nimruz_tts.ezafe_head import (
    EzafeClassifier,
    EzafeSentenceHead,
    build_structural_features,
    ezafe_candidates,
    is_protected_boundary,
    pool_boundary_features,
    pool_word_states,
    simple_ezafe_rule,
    word_byte_spans,
)
from nimruz_tts.fa_pronunciation import contextual, finish_clause, join_verbs, VERBS, VOCALIZED
from nimruz_tts.model_torch import PAUSE_TOKENS
from nimruz_tts.textnorm import expand_structured_text, normalize_for_tts

DEFAULT_NEGARA_DIR = Path(__file__).resolve().parent.parent / "weights" / "negara-g2p-v7.1"

# Small, indisputable Nimruz lexical fixes layered on top of Negara v7.1's overlay.json.
NIMRUZ_DEFAULT_OVERRIDES: Dict[str, str] = {
    "پشمک": "paSmak",
    "ممیز": "momayyez",
    "نیمروز": "nimruz",
    "بریم": "berim",
    "رفتم": "raftam",
    "اِ": "e",
    "خب": "xob",
}

# Map Persian/Arabic punctuation to ASCII equivalents so Caramel-2's pretrained
# prosodic punctuation embeddings (commas, questions, exclamations) fire natively.
_PUNCT_TO_ASCII = str.maketrans({
    "،": ",",
    "؟": "?",
    "؛": ";",
    "«": '"',
    "»": '"',
    "–": "-",
    "—": "-",
})

# Split preserving:
#   1) <p:200> / <p:500> / <p:900> pause tags
#   2) English / Latin spans (including hyphenated/dotted tokens like Caramel-2, Pashmak-1, v1.5)
#   3) Clause/sentence punctuation marks
_PAUSE_ALT = "|".join(re.escape(k) for k in PAUSE_TOKENS)
# Keep product numbers with the Latin name. Other numbers (including 0.2
# after a Persian preposition) still go through Persian number expansion.
_PRODUCT = r"(?i:iphone|ipad|ios|android|python|windows|gpt|caramel|pashmak|rtx|gtx)\s+[0-9]+(?:\.[0-9]+)*(?![0-9A-Za-z])"
_LATIN_WORD = rf"(?:{_PRODUCT}|[A-Za-z](?:[A-Za-z0-9_+]|'(?=[A-Za-z]))*(?:[.-][A-Za-z0-9_+]+)*)"
_FA_SUFFIX_TAIL = r"(?:های|هاش|هام|ها|مون|تون|شون|م)"
_LATIN_FA_SUFFIX = rf"{_LATIN_WORD}\u200c?{_FA_SUFFIX_TAIL}(?![\u0621-\u064a\u067e\u0686\u0698\u06af\u06a9\u06cc\u200c])"
_LATIN_FA_SUFFIX_RE = re.compile(rf"^({_LATIN_WORD})\u200c?({_FA_SUFFIX_TAIL})$")
_LATIN_SPAN = rf"{_LATIN_WORD}(?:\s+{_LATIN_WORD})*"
_PROTECTED = re.compile(rf"({_PAUSE_ALT}|{_LATIN_FA_SUFFIX}|{_LATIN_SPAN})")


_HTML_TAG_RE = re.compile(r"&lt;/?[A-Za-z]{1,8}(?:\s[^&]*)?&gt;|</?(?:b|i|u|em|strong|font|span|br)(?:\s[^>]*)?>", re.IGNORECASE)
_HTML_ENT_RE = re.compile(r"&(?:nbsp|amp|quot|#39|apos);")


def normalize_mixed_text(text: str) -> str:
    """Normalize only the gaps between intact Latin spans and pause tags."""
    text = _HTML_ENT_RE.sub(" ", _HTML_TAG_RE.sub(" ", text))
    if has_persian(text):
        # Expand emails, symbol currencies ($19.99/month), number+units (500 Mbps, 2.5 GB),
        # and inline math (x + y = 10) before isolating Latin spans, while keeping pause tags intact.
        parts = []
        for seg in re.split(rf"({_PAUSE_ALT})", text):
            parts.append(seg if seg in PAUSE_TOKENS else expand_structured_text(seg))
        text = "".join(parts)
    chunks = (part if i % 2 else join_verbs(normalize_for_tts(part))
              for i, part in enumerate(_PROTECTED.split(text)))
    return " ".join(filter(None, chunks))



_PUNCT_SPAN = r"[,.!?;:،؟؛…\"'()\[\]]+"
_CHUNK_RE = re.compile(rf"({_PAUSE_ALT}|{_LATIN_FA_SUFFIX}|{_LATIN_SPAN}|{_PUNCT_SPAN})")
_HAS_PERSIAN_RE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_GPU_PAIR_RE = re.compile(r"^(rtx|gtx)\s+([1-9][0-9])([0-9]{2})$", re.IGNORECASE)

# Negara's ASCII phoneme alphabet reserves C=چ, S=ش, Z=ژ, A=آ, x=خ.
# Leaving raw inline English spans verbatim inside Persian phoneme prompts causes
# symbol collisions (e.g. "Caramel-2" -> چرامل, "MLX" -> امل خخ).
# The helpers below convert inline Latin spans into safe Persian-pronunciation
# Negara phonemes at inference time without touching pure-English text.
_NUM_WORD_TO_NEGARA: Dict[str, str] = {
    "صفر": "sefr", "یک": "yek", "دو": "do", "سه": "se", "چهار": "CahAr",
    "پنج": "panj", "شش": "SeS", "هفت": "haft", "هشت": "haSt", "نه": "noh",
    "ده": "dah", "یازده": "yAzdah", "دوازده": "davAzdah", "سیزده": "sizdah",
    "چهارده": "CahArdah", "پانزده": "pAnzdah", "شانزده": "SAnzdah",
    "هفده": "hefdah", "هجده": "hejdah", "نوزده": "nuzdah",
    "بیست": "bist", "سی": "si", "چهل": "Cehel", "پنجاه": "panjAh",
    "شصت": "Sast", "هفتاد": "haftAd", "هشتاد": "haStAd", "نود": "navad",
    "صد": "sad", "دویست": "divist", "سیصد": "sisad", "چهارصد": "CahArsad",
    "پانصد": "pAnsad", "ششصد": "SeSsad", "هفتصد": "haftsad",
    "هشتصد": "haStsad", "نهصد": "nohsad",
    "هزار": "hezAr", "میلیون": "milyun", "میلیارد": "milyArd", "تریلیون": "terilyun",
    "و": "o", "ممیز": "momayyez", "منفی": "manfi",
}

_LETTER_TO_NEGARA: Dict[str, str] = {
    "a": "ey", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ef",
    "g": "ji", "h": "eyC", "i": "Ay", "j": "jey", "k": "key", "l": "el",
    "m": "em", "n": "en", "o": "o", "p": "pi", "q": "kiyu", "r": "Ar",
    "s": "es", "t": "ti", "u": "yu", "v": "vi", "w": "dabelyu", "x": "iks",
    "y": "vAy", "z": "zed",
}

_LATIN_LEXICON_NEGARA: Dict[str, str] = {
    "caramel": "kArAmel", "pashmak": "paSmak", "nimruz": "nimruz",
    "negara": "negArA", "macbook": "makbuk", "iphone": "Ayfon",
    "ipad": "Aypad", "ios": "Ay o es", "android": "androyd",
    "python": "pAyton", "pytorch": "pAytorC", "windows": "vindoz",
    "linux": "linuks", "macos": "mak o es", "google": "gugel",
    "apple": "apel", "openai": "open ey Ay", "chatgpt": "Cat ji pi ti",
    "claude": "klod", "gemini": "jeminAy", "deepseek": "dip sik",
    "whisper": "visper", "telegram": "telegrAm", "instagram": "instAgrAm",
    "youtube": "yutyub", "whatsapp": "vAtsap", "github": "githAb",
    "kaggle": "kagel", "colab": "kolab", "huggingface": "hAging feys",
    "nvidia": "envidiyA", "docker": "dAker", "fastapi": "fast ey pi Ay",
    "websocket": "vebsoket", "elevenlabs": "eleven labz", "voxcpm": "vAks si pi em",
    "react": "riakt", "lora": "lorA", "modal": "modAl",
    "tts": "ti ti es", "stt": "es ti ti", "asr": "ey es Ar",
    "llm": "el el em", "api": "ey pi Ay", "gpu": "ji pi yu",
    "cpu": "si pi yu", "mlx": "em el iks", "rtx": "Ar ti iks",
    "gpt": "ji pi ti", "ai": "ey Ay", "ui": "yu Ay", "ux": "yu iks",
    "sdk": "es di key", "wav": "veyv", "mp3": "em pi tri",
    "json": "jeyson", "http": "eyC ti ti pi", "https": "eyC ti ti pi es",
    "url": "yu Ar el", "ssd": "es es di", "ram": "ram", "vram": "vi ram",
    "t4": "ti CahAr", "m4": "em CahAr",
    "config": "kAnfig", "cuda": "kudA", "js": "jey es", "ts": "ti es",
    "py": "pAy", "yaml": "yAmel", "yml": "yAmel", "csv": "si es vi",
    "html": "eyC ti em el", "css": "si es es", "sql": "es kiyu el",
    "io": "Ay o", "ir": "Ay Ar", "org": "org", "com": "kAm", "net": "net",
    "site": "sAyt", "dev": "dev", "app": "ap",
    "friday": "frAydey", "monday": "mAndey", "tuesday": "tyuzdey",
    "wednesday": "venzdey", "thursday": "terzdey", "saturday": "saterdey", "sunday": "sAndey",
    "of": "Av", "to": "tu", "you're": "yur", "me": "mi", "memory": "memori",
    "apache": "apACi", "out": "Aut", "nextjs": "nekst jey es",
    "typescript": "tAypskript", "javascript": "jAvAskript", "postgres": "postgres",
    "kubernetes": "kubernetiz", "streaming": "estriming", "latency": "leytensi",
    "checkpoint": "Cekpoynt", "dataset": "deytAset", "inference": "inferens",
    "prompt": "prAmpt", "token": "token", "tokens": "tokenz", "pipeline": "pAyplAyn",
    "backend": "bakend", "frontend": "frAntend", "deploy": "diploy",
    "benchmark": "benCmArk", "finetune": "fAyntiyun", "fine": "fAyn",
    # General tech/dev loanwords (from Nimruz G2P-v4 authored dev vocabulary)
    "feature": "fiCer", "budget": "bajet", "server": "server", "file": "fAyl",
    "model": "model", "design": "dizAyn", "screen": "eskrin", "button": "bAten",
    "project": "proZe", "voice": "voys", "podcast": "pAdkast", "episode": "epizod",
    "meeting": "miting", "deadline": "dedlAyn", "feedback": "fidbak", "report": "riport",
    "dashboard": "daSbord", "chat": "Cat", "bot": "bAt", "plugin": "plAgin",
    "filter": "filter", "cache": "keS", "log": "lAg", "version": "verZen",
    "ticket": "tiket", "bug": "bAg", "test": "test", "task": "task",
    "branch": "branC", "commit": "komit", "build": "bild", "link": "link",
    "email": "imeyl", "pdf": "pi di ef", "png": "pi en ji", "usb": "yu es bi",
    "gps": "ji pi es", "batch": "batC", "size": "sAyz", "tuning": "tiuning",
    "learning": "lerning", "rate": "reyt", "frame": "freym", "real": "ril",
    "time": "tAym", "machine": "maSin", "deep": "dip", "user": "yuzer",
    "experience": "ekspiriyens", "open": "open", "source": "sors", "next": "nekst",
    "text": "tekst", "speech": "espiC", "hugging": "hAging", "face": "feys",
}

_ARPA_TO_NEGARA: Dict[str, str] = {
    "AA": "A", "AE": "a", "AH": "a", "AO": "o", "AW": "Au", "AY": "Ay",
    "EH": "e", "ER": "er", "EY": "ey", "IH": "i", "IY": "i", "OW": "o",
    "OY": "oy", "UH": "u", "UW": "u",
    "B": "b", "CH": "C", "D": "d", "DH": "d", "F": "f", "G": "g",
    "HH": "h", "JH": "j", "K": "k", "L": "l", "M": "m", "N": "n",
    "NG": "ng", "P": "p", "R": "r", "S": "s", "SH": "S", "T": "t",
    "TH": "t", "V": "v", "W": "v", "Y": "y", "Z": "z", "ZH": "Z",
}

_CMU_DICT_CACHE: Optional[Dict[str, List[List[str]]]] = None
_CMU_TRIED = False


def _get_cmudict() -> Optional[Dict[str, List[List[str]]]]:
    global _CMU_DICT_CACHE, _CMU_TRIED
    if not _CMU_TRIED:
        _CMU_TRIED = True
        try:
            import cmudict as _cmudict

            _CMU_DICT_CACHE = _cmudict.dict()
        except Exception:
            _CMU_DICT_CACHE = None
    return _CMU_DICT_CACHE


def _arpabet_to_negara(phones: Sequence[str]) -> str:
    """Convert an ARPAbet phoneme sequence to Iranian-natural Negara 28-char ASCII."""
    out: List[str] = []
    n = len(phones)
    for i, raw in enumerate(phones):
        stress = raw[-1] if raw and raw[-1].isdigit() else ""
        base = raw[:-1] if stress else raw
        nxt_base = phones[i + 1].rstrip("012") if i + 1 < n else ""
        if i == 0 and base == "S" and nxt_base in {"P", "T", "K", "L", "M", "N", "W"}:
            # Iranian Persian prothetic 'e' before initial s+consonant clusters (script, stack, slide, smart, switch)
            out.append("es")
        elif base == "AH" and stress == "0":
            if i == n - 1:
                # Word-final unstressed -a in Iranian loanwords (schema -> eskimA, data -> deytA, beta -> betA)
                out.append("A")
            elif i > 0 and nxt_base in {"N", "L", "S", "T", "D"}:
                # Unstressed schwa before N/L/S/T/D inside words sounds like 'e'
                out.append("e")
            else:
                out.append("a")
        elif base == "IH" and stress == "0" and i == 0 and nxt_base in {"K", "G", "N", "M", "S"}:
            # Word-initial unstressed 'ex-/en-/em-' -> 'e' (experience -> ekspiriyens, example -> egzampel)
            out.append("e")
        elif base == "IH" and stress == "0" and i == n - 2 and nxt_base in {"T", "D", "N", "S", "Z", "JH", "L"}:
            # Final unstressed -et/-ed/-en/-age (budget -> bajet, package -> pakej, image -> imej)
            out.append("e")
        else:
            mapped = _ARPA_TO_NEGARA.get(base, "")
            # Glide 'iy' when IY is followed by another vowel (experience -> ekspiriyens)
            if base == "IY" and nxt_base in {"AA", "AE", "AH", "AO", "EH", "ER", "EY", "OW"}:
                out.append("iy")
            else:
                out.append(mapped)
    res = "".join(out)
    return re.sub(r"([bcdfghjklmnpqrstvzCSZ])\1+", r"\1", res)


def _cmudict_word_to_negara(word: str) -> Optional[str]:
    cmu = _get_cmudict()
    if not cmu:
        return None
    low = word.lower()
    entries = cmu.get(low)
    if entries:
        return _arpabet_to_negara(entries[0])
    # Try simple plural/possessive stripping if base word is in CMU (e.g. "features", "budgets")
    if low.endswith("s") and len(low) > 3 and low[:-1] in cmu:
        base_ph = _arpabet_to_negara(cmu[low[:-1]][0])
        suffix = "s" if base_ph.endswith(("p", "t", "k", "f")) else "z"
        return base_ph + suffix
    # General 2-part English compound splitter (e.g. webhook, workflow, codebase, timeout, rollback)
    if low.isalpha() and len(low) >= 6:
        for cut in range(3, len(low) - 2):
            left, right = low[:cut], low[cut:]
            l_ph = _LATIN_LEXICON_NEGARA.get(left) or (_arpabet_to_negara(cmu[left][0]) if left in cmu else None)
            if not l_ph:
                continue
            r_ph = _LATIN_LEXICON_NEGARA.get(right) or (_arpabet_to_negara(cmu[right][0]) if right in cmu else None)
            if r_ph:
                return l_ph + r_ph
    return None

_DIGRAPH_RULES: Tuple[Tuple[str, str], ...] = (
    ("tion", "Sen"),
    ("sion", "Zen"),
    ("tch", "C"),
    ("ch", "C"),
    ("sh", "S"),
    ("zh", "Z"),
    ("ph", "f"),
    ("th", "t"),
    ("ck", "k"),
    ("qu", "kv"),
    ("ee", "i"),
    ("oo", "u"),
    ("ea", "i"),
    ("ai", "ey"),
    ("ay", "ey"),
    ("ow", "o"),
    ("ou", "Au"),
    ("gh", ""),
)


def _number_token_to_negara(tok: str) -> str:
    persian_words = normalize_for_tts(tok).split()
    return " ".join(_NUM_WORD_TO_NEGARA.get(w, w) for w in persian_words)


def _fallback_latin_word_to_negara(word: str) -> str:
    w = word.lower()
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]
    out: List[str] = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for src, dst in _DIGRAPH_RULES:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        if ch == "c":
            out.append("s" if nxt in "eiy" else "k")
        elif ch == "x":
            out.append("ks")
        elif ch == "w":
            out.append("v")
        elif ch == "q":
            out.append("k")
        elif ch == "y":
            out.append("i" if i == n - 1 else "y")
        elif ch in "abdefghijklmnoprstuvz":
            out.append(ch)
        i += 1
    res = "".join(out)
    return re.sub(r"([bcdfghjklmnpqrstvzCSZ])\1+", r"\1", res) or w


def _latin_atom_to_negara(atom: str) -> str:
    low = atom.lower()
    if low in _LATIN_LEXICON_NEGARA:
        return _LATIN_LEXICON_NEGARA[low]
    # Pure integer or decimal (e.g. "2", "15", "3.11", "4090")
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", atom):
        return _number_token_to_negara(atom)
    # Version token like v1.5 or v3.2.1 -> "vi yek noqte panj"
    m_ver = re.fullmatch(r"[vV]([0-9]+(?:\.[0-9]+)*)", atom)
    if m_ver:
        parts = [_number_token_to_negara(p) for p in m_ver.group(1).split(".")]
        return "vi " + " noqte ".join(parts)
    # Mixed alpha + trailing digits like "GPT4", "L4", "A100"
    m_alnum = re.fullmatch(r"([A-Za-z]+)([0-9]+(?:\.[0-9]+)?)", atom)
    if m_alnum:
        return f"{_latin_atom_to_negara(m_alnum.group(1))} {_number_token_to_negara(m_alnum.group(2))}"
    # Dotted multi-part tokens like "config.json", "nimruz.site", "Next.js"
    if "." in atom:
        return " dAt ".join(_latin_atom_to_negara(p) for p in atom.split(".") if p)
    # Short all-caps initialism / acronym (no vowels or <=4 uppercase letters)
    if atom.isupper() and atom.isalpha() and 2 <= len(atom) <= 5:
        if not any(v in low for v in "aeiou") or len(atom) <= 3:
            return " ".join(_LETTER_TO_NEGARA[ch] for ch in low)
    cmu_ph = _cmudict_word_to_negara(atom)
    if cmu_ph:
        return cmu_ph
    return _fallback_latin_word_to_negara(atom)


def split_latin_fa_suffix(token: str) -> Optional[Tuple[str, str]]:
    """Split a mixed-script token like 'Featureهای' or 'Budgetمون' into (stem, persian_suffix)."""
    m = _LATIN_FA_SUFFIX_RE.fullmatch(token)
    if not m:
        return None
    return m.group(1), m.group(2)


def attach_fa_suffix_to_negara(base_phones: str, suffix: str) -> str:
    """Glue a Persian inflectional/possessive suffix onto Negara phonemes of a Latin stem."""
    if not base_phones:
        return suffix
    vowel_end = base_phones[-1] in "iAuo"
    vowel_or_e = base_phones[-1] in "iAuoe"
    mapping = {
        "ها": "hA",
        "های": "hAye",
        "هاش": "hAS",
        "هام": "hAm",
        "مون": "mun" if vowel_or_e else "emun",
        "تون": "tun" if vowel_or_e else "etun",
        "شون": "Sun" if vowel_or_e else "eSun",
        "م": "m" if vowel_end else "am",
    }
    return base_phones + mapping[suffix]


def latin_to_negara_phonemes(span: str) -> str:
    """Convert an inline Latin/English span (or Latin+Persian-suffix token) into Negara phonemes."""
    stripped = span.strip()
    m_suf = split_latin_fa_suffix(stripped)
    if m_suf is not None:
        stem, suffix = m_suf
        return attach_fa_suffix_to_negara(latin_to_negara_phonemes(stem), suffix)
    m_gpu = _GPU_PAIR_RE.fullmatch(stripped)
    if m_gpu is not None:
        brand, hi, lo = m_gpu.group(1), m_gpu.group(2), m_gpu.group(3)
        brand_ph = _latin_atom_to_negara(brand)
        if lo == "00":
            return f"{brand_ph} {_number_token_to_negara(hi + lo)}"
        return f"{brand_ph} {_number_token_to_negara(hi)} {_number_token_to_negara(lo)}"
    out: List[str] = []
    for word in stripped.split():
        for atom in re.split(r"[-_+]+", word):
            if not atom:
                continue
            out.append(_latin_atom_to_negara(atom))
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def surface_words(text: str) -> List[str]:
    """Dependency-free ZWNJ-preserving word scan matching Negara v7.1's `run_negara_v71.py`."""
    result: List[str] = []
    cursor = 0
    n = len(text)
    while cursor < n:
        if text[cursor].isspace():
            cursor += 1
            continue
        is_word = text[cursor] == "\u200c" or unicodedata.category(text[cursor])[0] in {"L", "M", "N"}
        if not is_word:
            cursor += 1
            continue
        start = cursor
        cursor += 1
        while cursor < n and (text[cursor] == "\u200c" or unicodedata.category(text[cursor])[0] in {"L", "M", "N"}):
            cursor += 1
        result.append(text[start:cursor])
    return result


def split_preserving_segments(text: str) -> List[Tuple[str, str]]:
    """Split text into tagged segments: ('persian' | 'pause' | 'latin' | 'punct', content)."""
    segments: List[Tuple[str, str]] = []
    for part in _CHUNK_RE.split(text):
        if not part or not part.strip():
            continue
        stripped = part.strip()
        if stripped in PAUSE_TOKENS:
            segments.append(("pause", stripped))
        elif re.fullmatch(_PUNCT_SPAN, stripped):
            segments.append(("punct", stripped.translate(_PUNCT_TO_ASCII)))
        elif _LATIN_FA_SUFFIX_RE.fullmatch(stripped):
            segments.append(("latin_fa", stripped))
        elif not _HAS_PERSIAN_RE.search(stripped):
            segments.append(("latin", stripped))
        else:
            segments.append(("persian", stripped))
    return segments


_PRE_LATIN_BOUNDARY_FIXES: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "روی": (("ravi", "ruy", "ru"), "ruye"),
    "تعداد": (("tedAd",), "tedAde"),
    "مقدار": (("meqdAr",), "meqdAre"),
    "فایل": (("fAyl",), "fAyle"),
    "مدل": (("model",), "modele"),
    "نسخه": (("nosxe",), "nosxeye"),
    "سرعت": (("sorat",), "sorate"),
    "حجم": (("hajm",), "hajme"),
    "کد": (("kod",), "kode"),
    "کارت": (("kArt",), "kArte"),
    "مجوز": (("mojavvez",), "mojavveze"),
    "عبارت": (("ebArat",), "ebArate"),
    "بالای": (("bAlAy",), "bAlAye"),
    "و": (("o",), "va"),
}


def _repair_pre_latin_boundary(raw_persian: str, phones: str) -> str:
    """Restore Ezafe / preposition 'ruye' on a Persian span ending right before an inline Latin token."""
    words = aligned_words(raw_persian)
    tokens = phones.split()
    if not words or not tokens:
        return phones
    rule = _PRE_LATIN_BOUNDARY_FIXES.get(words[-1])
    if rule and tokens[-1] in rule[0]:
        tokens[-1] = rule[1]
        return " ".join(tokens)
    return phones


def join_segments(segments: Sequence[Tuple[str, str]]) -> str:
    """Reassemble phonemized chunks + preserved punctuation/pauses/English with clean spacing."""
    out: List[str] = []
    for kind, val in segments:
        if not val:
            continue
        if out and out[-1] in {"(", "["}:
            out[-1] += val
        elif kind == "punct":
            # Attach closing punctuation directly to previous word (no stray leading space)
            if out and val[0] in ",.!?;:…)]\"'":
                out[-1] = out[-1] + val
            else:
                out.append(val)
        else:
            out.append(val)
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def aligned_words(text: str) -> List[str]:
    """Detached Ezafe in conversational transcripts is part of the previous phone word."""
    words = []
    for word in surface_words(text):
        if word == "ی" and words and words[-1].endswith(("ه", "ا", "و")):
            words[-1] += "ٔ"
        else:
            words.append(word)
    return words


def repeats(tokens: List[str]) -> list[int]:
    """Lengths of adjacent repeated phrases. Ignore singleton homophones."""
    return [n for n in range(2, min(len(tokens)//2, 6) + 1)
            for i in range(len(tokens) - 2*n + 1)
            if tokens[i] == tokens[i+n] and tokens[i:i+n] == tokens[i+n:i+2*n]]


# Stable readings act as landmarks. Check their order even if the total
# word count looks right. Do not rewrite an unaligned guess in place.
_LANDMARKS = {
    "شروع": ("Soru",), "آقا": ("AqA", "AghA"), "سال": ("sAl",),
    "هزار": ("hezAr",), "من": ("man",), "که": ("ke",),
    "می‌گم": ("migam",), "برای": ("barAy",), "اما": ("amA", "ammA"),
    "چون": ("Con",), "ولی": ("vali",), "وقتی": ("vaqti",), "همون": ("hamun",),
    "خودت": ("xod",), "مدیر": ("modir",), "عامل": ("Amel",),
    "درصد": ("darsad",), "مدل": ("model",), "دقیقه": ("daqiq",),
}


def skips_landmark(words, tokens):
    remaining = iter(tokens)
    for word in words:
        if word in _LANDMARKS and not any(t.startswith(_LANDMARKS[word]) for t in remaining):
            return True
    return False


def suspect(text: str, phones: str) -> bool:
    # A real repeated phrase has corresponding source words. Do not deduplicate
    # text or generated phones blindly. A separate Ezafe ی often fuses.
    words = aligned_words(text)
    n = len(words)
    tokens = phones.split()
    m = len(tokens)
    if n >= 5 and skips_landmark(words, tokens):
        return True
    if n > 2 and (m != n or len(set(tokens)) < m):
        if repeats(tokens) != repeats(words):
            return True
    return (not phones or not phones.isascii() or m > n + (n >= 8)
            or (m > n and any(a == b for a, b in zip(tokens, tokens[1:])))
            or m < n - max(1, n // 10)
            or len(phones) > max(22, 2 * len(text) + 5))


class NegaraG2P:
    """Batched, clause-preserving wrapper around `Reza2kn/negara-g2p-clean-v7.1`."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_NEGARA_DIR,
        device: str = "cpu",
        num_beams: int = 1,
        custom_overrides: Optional[Dict[str, str]] = None,
        ezafe_head_path: Optional[str | Path] = None,
        parsbert_dir: Optional[str | Path] = None,
        ezafe_mode: str = "off",
        ezafe_threshold: Optional[float] = None,
        ezafe_add_threshold: Optional[float] = None,
        ezafe_remove_threshold: Optional[float] = None,
    ) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device)
        self.num_beams = int(num_beams)
        self.custom_overrides: Dict[str, str] = dict(NIMRUZ_DEFAULT_OVERRIDES)
        if custom_overrides:
            self.custom_overrides.update(custom_overrides)
        self.parsbert_tagger = None
        if parsbert_dir is not None:
            from nimruz_tts.parsbert_ezafe import ParsBERTEzafeTagger

            self.parsbert_tagger = ParsBERTEzafeTagger(
                model_dir=Path(parsbert_dir),
                device=str(self.device),
                threshold=ezafe_threshold,
            )
        self.ezafe_head: Optional[EzafeClassifier | EzafeSentenceHead] = None
        self.ezafe_meta: Dict[str, object] = {}
        if self.parsbert_tagger is not None:
            self.ezafe_mode = "parsbert"
        elif ezafe_head_path is not None:
            self.ezafe_head, self.ezafe_meta = EzafeClassifier.load(Path(ezafe_head_path), device=self.device)
            self.ezafe_mode = "head" if ezafe_mode == "off" else ezafe_mode
        else:
            self.ezafe_mode = ezafe_mode
        default_thr = float(self.ezafe_meta.get("recommended_threshold", 0.65))
        base_thr = float(ezafe_threshold) if ezafe_threshold is not None else default_thr
        self.ezafe_threshold = base_thr
        if ezafe_add_threshold is not None:
            self.ezafe_add_threshold = float(ezafe_add_threshold)
        elif ezafe_threshold is None and "add_threshold" in self.ezafe_meta:
            self.ezafe_add_threshold = float(self.ezafe_meta["add_threshold"])
        else:
            self.ezafe_add_threshold = base_thr
        if ezafe_remove_threshold is not None:
            self.ezafe_remove_threshold = float(ezafe_remove_threshold)
        elif ezafe_threshold is None and "remove_threshold" in self.ezafe_meta:
            self.ezafe_remove_threshold = float(self.ezafe_meta["remove_threshold"])
        else:
            self.ezafe_remove_threshold = base_thr

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.checkpoint_dir, local_files_only=True
        ).to(self.device).eval()

        # Load official v7.1 exact-match repair overlay
        self.overlay_rules: Dict[Tuple[str, str], str] = {}
        overlay_path = self.checkpoint_dir / "overlay.json"
        if overlay_path.exists():
            data = json.loads(overlay_path.read_text(encoding="utf-8"))
            self.overlay_rules = {
                (row["surface"], row["raw"]): row["target"] for row in data.get("rules", [])
            }

    def _apply_overlay(self, persian_chunk: str, raw_phones: str) -> str:
        phone_words = raw_phones.split()
        surfaces = aligned_words(persian_chunk)
        # Negara sometimes fuses Ezafe and the next indefinite article into
        # one token. Restore the word boundary only for this known alignment.
        if len(phone_words) + 1 == len(surfaces):
            for i, word in enumerate(phone_words):
                if word == "darbAreyeye" and surfaces[i:i+2] == ["درباره", "یه"]:
                    phone_words[i:i+1] = ["darbAreye", "ye"]
                    break
        # Only collapse a trailing echo when word counts and source agree.
        if (len(phone_words) == len(surfaces) + 1 and len(surfaces) >= 2
                and phone_words[-1] == phone_words[-2] and surfaces[-1] != surfaces[-2]):
            phone_words.pop()
        if len(phone_words) != len(surfaces):
            return raw_phones
        # Equal counts can hide substitutions at the beginning and end of a
        # span. Never stamp a known verb onto an unrelated phone word.
        repaired: List[str] = []
        for i, (surf, phone) in enumerate(zip(surfaces, phone_words)):
            value = self.overlay_rules.get((surf, phone), phone)
            if surf in VERBS and not phone.startswith(("mi", "ne", "mI")):
                repaired.append(value)
                continue
            if surf in self.custom_overrides:
                base = self.custom_overrides[surf]
                # Keep an existing Ezafe on brand names when it is the only difference.
                repaired.append(value if surf in {"پشمک", "نیمروز"} and value == base + "e" else base)
            else:
                repaired.append(contextual(surfaces, i, value))
        return " ".join(repaired)

    def _apply_ezafe(
        self,
        persian_chunk: str,
        repaired_phones: str,
        encoder_hidden: Optional[torch.Tensor] = None,
    ) -> str:
        mode = getattr(self, "ezafe_mode", "off")
        if mode == "off":
            return repaired_phones
        phone_words = repaired_phones.split()
        spans = word_byte_spans(persian_chunk)
        if len(phone_words) != len(spans) or len(spans) < 2:
            return repaired_phones
        words = [w for w, _, _ in spans]
        cand_indices: List[int] = []
        cand_pairs: List[Tuple[str, str, bool]] = []
        for i in range(len(words) - 1):
            if is_protected_boundary(persian_chunk, spans, i):
                continue
            cand = ezafe_candidates(words[i], phone_words[i])
            if cand is not None:
                cand_indices.append(i)
                cand_pairs.append(cand)
        if not cand_indices:
            return repaired_phones

        if mode == "simple_rule":
            for idx, (no_ez, with_ez, _) in zip(cand_indices, cand_pairs):
                pred = simple_ezafe_rule(words, idx)
                if pred is True:
                    phone_words[idx] = with_ez
                elif pred is False:
                    phone_words[idx] = no_ez
            return " ".join(phone_words)

        head = getattr(self, "ezafe_head", None)
        if mode == "head" and head is not None and encoder_hidden is not None:
            if isinstance(head, EzafeSentenceHead):
                w_states = pool_word_states(encoder_hidden, spans).unsqueeze(0)
                s_feats = build_structural_features(
                    persian_chunk,
                    spans,
                    v3_phones=phone_words,
                    device=encoder_hidden.device,
                    dtype=encoder_hidden.dtype,
                ).unsqueeze(0)
                all_probs = torch.softmax(head(w_states, s_feats)[0], dim=-1)[:, 1].tolist()
                probs = [all_probs[idx] for idx in cand_indices]
            else:
                feats = pool_boundary_features(
                    encoder_hidden, spans, cand_indices, window_size=head.window_size
                )
                probs = torch.softmax(head(feats), dim=-1)[:, 1].tolist()
            add_thr = float(getattr(self, "ezafe_add_threshold", getattr(self, "ezafe_threshold", 0.65)))
            rem_thr = float(getattr(self, "ezafe_remove_threshold", getattr(self, "ezafe_threshold", 0.65)))
            lo_thr = 1.0 - rem_thr
            for idx, (no_ez, with_ez, v3_has_ez), p in zip(cand_indices, cand_pairs, probs):
                if not v3_has_ez and p >= add_thr:
                    phone_words[idx] = with_ez
                elif v3_has_ez and p <= lo_thr:
                    phone_words[idx] = no_ez
            return " ".join(phone_words)

        return repaired_phones

    @torch.inference_mode()
    def _decode(self, spans, batch_size, beams):
        ordered = sorted(dict.fromkeys(spans), key=lambda s: len(s.encode()))
        use_parsbert = getattr(self, "ezafe_mode", "off") == "parsbert" and getattr(self, "parsbert_tagger", None) is not None
        use_head = (not use_parsbert) and getattr(self, "ezafe_mode", "off") == "head" and getattr(self, "ezafe_head", None) is not None
        use_rule = (not use_parsbert) and getattr(self, "ezafe_mode", "off") == "simple_rule"
        for start in range(0, len(ordered), batch_size):
            texts = ordered[start:start + batch_size]
            encoded = self.tokenizer(texts, return_tensors="pt", padding=True,
                                     add_special_tokens=False).to(self.device)
            limit = min(512, max(32, int(encoded.input_ids.shape[1] * 1.4) + 16))
            kwargs = {"early_stopping": True} if beams > 1 else {}
            enc_hidden = None
            if use_head:
                # Single encoder pass shared between ByT5 decoding and the 32.8k-param Ezafe head
                encoder_outputs = self.model.get_encoder()(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    return_dict=True,
                )
                enc_hidden = encoder_outputs.last_hidden_state
                ids = self.model.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=encoded["attention_mask"],
                    max_new_tokens=limit,
                    num_beams=beams,
                    **kwargs,
                )
            else:
                ids = self.model.generate(**encoded, max_new_tokens=limit, num_beams=beams, **kwargs)
            decoded = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
            pb_probs = None
            if use_parsbert:
                word_lists = [[w for w, _, _ in word_byte_spans(t)] for t in texts]
                pb_probs = self.parsbert_tagger.predict_probs_batch(word_lists, batch_size=batch_size)
            for row_i, (text, raw) in enumerate(zip(texts, decoded)):
                repaired = self._apply_overlay(text, raw.strip())
                if use_parsbert and pb_probs is not None:
                    repaired = self.parsbert_tagger.apply_to_clause(text, repaired, pb_probs[row_i])
                elif use_head or use_rule:
                    h = enc_hidden[row_i] if enc_hidden is not None else None
                    repaired = self._apply_ezafe(text, repaired, encoder_hidden=h)
                yield text, repaired

    def phonemize_persian_spans(self, spans: Sequence[str], batch_size: int = 64) -> List[str]:
        """Retry suspect alignments, then split only unresolved clauses at word boundaries."""
        isolated = {"او": "ou", "با": "bA", "از": "az", "به": "be", "روی": "ruye", "برای": "barAye",
                    "در": "dar", "و": "o", **VERBS, **VOCALIZED, **self.custom_overrides}
        cache = {s: isolated[s] for s in spans if s in isolated}
        pending = list(dict.fromkeys(s for s in spans if s not in cache))
        # Very long text can exceed the 512-byte decoder limit even without a loop.
        pieces = {}
        while pending:
            todo = [s for s in pending if (len(s.encode()) <= 440 and len(s.split()) <= 24) or len(s.split()) == 1]
            cache.update(self._decode(todo, batch_size, self.num_beams))
            retry = [s for s in todo if suspect(s, cache[s])]
            if self.num_beams < 5:
                for s, phones in self._decode(retry, max(1, batch_size // 5), 5):
                    n = len(aligned_words(s))
                    if not suspect(s, phones) or abs(len(phones.split()) - n) < abs(len(cache[s].split()) - n):
                        cache[s] = phones
            children = {}
            for s in pending:
                if s in cache and not suspect(s, cache[s]):
                    continue
                words = s.split()
                if len(words) < 2:
                    continue
                mid = len(words) // 2
                cuts = range(max(1, mid-3), min(len(words), mid+4))
                cut = min(cuts, key=lambda i: (words[i] not in {"و", "اما", "که", "ولی", "چون"}, abs(i-mid)))
                pair = (" ".join(words[:cut]), " ".join(words[cut:]))
                pieces[s] = pair
                for part in pair:
                    if part in isolated:
                        cache[part] = isolated[part]
                    elif part not in cache:
                        children[part] = None
            pending = list(children)

        def rebuild(s):
            if s not in pieces:
                return cache[s]
            joined = " ".join(map(rebuild, pieces[s]))
            return self._apply_overlay(s, joined)

        return [finish_clause(aligned_words(s), rebuild(s)) for s in spans]

    def convert_batch(
        self,
        texts: Sequence[str],
        normalize: bool = True,
        batch_size: int = 64,
        phonemize_latin: bool = False,
        tag_latin: bool = False,
    ) -> List[str]:
        """Convert Persian (or mixed FA-EN) sentences into phonemic ASCII with preserved prosody.

        - When ``phonemize_latin=True`` and a sentence contains Persian text, inline Latin/English
          spans are mapped to collision-free Negara phonemes while pure-English inputs pass through untouched.
        - When ``tag_latin=True`` (mutually exclusive with ``phonemize_latin``) and a sentence contains
          Persian text, inline Latin/English spans with letters are wrapped directly at the source segment
          boundary as ``<en>...</en>`` before joining, eliminating false matches on Persian homographs
          like ``من`` (``man``) or ``بد`` (``bad``).
        """
        if phonemize_latin and tag_latin:
            raise ValueError("phonemize_latin=True and tag_latin=True cannot be enabled together.")
        all_segments: List[List[Tuple[str, str]]] = []
        persian_spans: List[str] = []
        is_persian_row: List[bool] = []

        for raw in texts:
            row_has_fa = has_persian(raw)
            is_persian_row.append(row_has_fa)
            norm = normalize_mixed_text(raw) if normalize else raw
            segs = split_preserving_segments(norm)
            expanded_segs: List[Tuple[str, str]] = []
            for kind, val in segs:
                if kind == "latin_fa" and not (row_has_fa and phonemize_latin):
                    # Preserve legacy split behavior for tag_latin=True and raw sidecars
                    pair = split_latin_fa_suffix(val)
                    assert pair is not None
                    expanded_segs.append(("latin", pair[0]))
                    expanded_segs.append(("persian", pair[1]))
                    persian_spans.append(pair[1])
                else:
                    expanded_segs.append((kind, val))
                    if kind == "persian":
                        persian_spans.append(val)
            all_segments.append(expanded_segs)

        phonemized = self.phonemize_persian_spans(persian_spans, batch_size=batch_size)
        it = iter(phonemized)

        results: List[str] = []
        for segs, row_has_fa in zip(all_segments, is_persian_row):
            rebuilt = []
            for idx, (kind, val) in enumerate(segs):
                if kind == "persian":
                    ph = next(it)
                    if idx + 1 < len(segs) and segs[idx + 1][0] in {"latin", "latin_fa"}:
                        ph = _repair_pre_latin_boundary(val, ph)
                    rebuilt.append(("persian", ph))
                elif kind == "latin_fa" and row_has_fa and phonemize_latin:
                    rebuilt.append(("latin", latin_to_negara_phonemes(val)))
                elif kind == "latin" and row_has_fa:
                    if phonemize_latin:
                        rebuilt.append(("latin", latin_to_negara_phonemes(val)))
                    elif tag_latin and re.search(r"[A-Za-z]", val):
                        rebuilt.append(("latin", f"<en>{val}</en>"))
                    else:
                        rebuilt.append((kind, val))
                else:
                    rebuilt.append((kind, val))
            if (
                row_has_fa
                and getattr(self, "parsbert_tagger", None) is not None
                and any(k in {"latin", "latin_fa"} for k, _ in segs)
            ):
                rebuilt = self._apply_codeswitch_ezafe(segs, rebuilt, phonemize_latin=phonemize_latin)
            results.append(join_segments(rebuilt))
        return results

    def _apply_codeswitch_ezafe(
        self,
        raw_segs: Sequence[Tuple[str, str]],
        rebuilt: List[Tuple[str, str]],
        phonemize_latin: bool = True,
    ) -> List[Tuple[str, str]]:
        """Run ParsBERT across Persian<->Latin boundaries using a Persian noun placeholder.

        Without this pass, splitting a clause at Latin tokens blinds ParsBERT to the word
        following a Persian span (e.g. `کل تیم Backend` -> `tim` instead of `time`) and
        prevents Latin->Persian construct Ezafe (`Latency سرور` -> `leytensiye server`).
        """
        from nimruz_tts.ezafe_head import HARD_NO_EZAFE_NEXT, NON_EZAFE_HEADS
        from nimruz_tts.parsbert_ezafe import BUILTIN_YE_WORDS, RE_SUPERLATIVE

        tagger = self.parsbert_tagger
        if tagger is None:
            return rebuilt

        # Group segments into punctuation/pause-delimited clauses
        clauses: List[List[int]] = []
        cur: List[int] = []
        for idx, (kind, _val) in enumerate(raw_segs):
            if kind in {"punct", "pause"}:
                if cur:
                    clauses.append(cur)
                    cur = []
            else:
                cur.append(idx)
        if cur:
            clauses.append(cur)

        out = list(rebuilt)
        clause_word_lists: List[List[str]] = []
        clause_meta: List[Tuple[List[int], List[Tuple[int, int, str]]]] = []

        for seg_indices in clauses:
            kinds = {raw_segs[i][0] for i in seg_indices}
            if "persian" not in kinds or not (kinds & {"latin", "latin_fa"}):
                continue
            words: List[str] = []
            # Map each segment in this clause -> (seg_idx, word_start_idx, seg_kind)
            seg_word_pos: List[Tuple[int, int, str]] = []
            for s_idx in seg_indices:
                kind, raw_val = raw_segs[s_idx]
                start_w = len(words)
                if kind == "persian":
                    ws = [w for w, _, _ in word_byte_spans(raw_val)]
                    words.extend(ws)
                elif kind == "latin_fa":
                    pair = split_latin_fa_suffix(raw_val)
                    suffix = pair[1] if pair else ""
                    words.append(f"سیستم{suffix}")
                else:  # latin
                    words.append("سیستم")
                seg_word_pos.append((s_idx, start_w, kind))
            if len(words) >= 2:
                clause_word_lists.append(words)
                clause_meta.append((seg_indices, seg_word_pos))

        if not clause_word_lists:
            return out

        probs_batch = tagger.predict_probs_batch(clause_word_lists, batch_size=len(clause_word_lists))
        latin_ez_thr = max(0.55, float(tagger.threshold))

        for words, probs, (_seg_indices, seg_word_pos) in zip(clause_word_lists, probs_batch, clause_meta):
            for pos_i, (s_idx, w_start, kind) in enumerate(seg_word_pos):
                if pos_i + 1 >= len(seg_word_pos):
                    continue
                nxt_s_idx, nxt_w_start, nxt_kind = seg_word_pos[pos_i + 1]

                # Case 1: Persian segment ending immediately before a Latin / Latin+FA segment
                if kind == "persian" and nxt_kind in {"latin", "latin_fa"}:
                    raw_fa = raw_segs[s_idx][1]
                    fa_words = [w for w, _, _ in word_byte_spans(raw_fa)]
                    ph_toks = out[s_idx][1].split()
                    if not fa_words or len(fa_words) != len(ph_toks):
                        continue
                    last_w = fa_words[-1]
                    last_w_idx = w_start + len(fa_words) - 1
                    clean_w = last_w.replace("\u064e", "").replace("\u0650", "").replace("\u064f", "").replace("\u0651", "")
                    if clean_w in BUILTIN_YE_WORDS or clean_w in NON_EZAFE_HEADS or RE_SUPERLATIVE.search(clean_w):
                        continue
                    cand = ezafe_candidates(last_w, ph_toks[-1])
                    if cand is None:
                        continue
                    no_ez, with_ez, _ = cand
                    want_ez = float(probs[last_w_idx]) >= float(tagger.threshold)
                    ph_toks[-1] = with_ez if want_ez else no_ez
                    out[s_idx] = ("persian", " ".join(ph_toks))

                # Case 2: Phonemized Latin segment immediately before a Persian segment (e.g. `Latency سرور`)
                elif kind == "latin" and nxt_kind == "persian" and phonemize_latin:
                    raw_lat = raw_segs[s_idx][1].strip()
                    if not re.search(r"[A-Za-z]", raw_lat) or len(raw_lat.split()) > 3:
                        continue
                    nxt_w = words[nxt_w_start] if nxt_w_start < len(words) else ""
                    clean_nxt = nxt_w.replace("\u064e", "").replace("\u0650", "").replace("\u064f", "").replace("\u0651", "")
                    if clean_nxt in HARD_NO_EZAFE_NEXT or clean_nxt.endswith("\u064b"):
                        continue
                    if float(probs[w_start]) >= latin_ez_thr:
                        lat_toks = out[s_idx][1].split()
                        if lat_toks and lat_toks[-1].isalpha():
                            tail = lat_toks[-1]
                            if not tail.endswith(("ye",)):
                                lat_toks[-1] = tail + ("ye" if tail[-1] in "Aiuoe" else "e")
                                out[s_idx] = ("latin", " ".join(lat_toks))
        return out

    def convert(
        self,
        text: str,
        normalize: bool = True,
        phonemize_latin: bool = False,
        tag_latin: bool = False,
    ) -> str:
        return self.convert_batch(
            [text],
            normalize=normalize,
            batch_size=1,
            phonemize_latin=phonemize_latin,
            tag_latin=tag_latin,
        )[0]


def has_persian(text: str) -> bool:
    return bool(_HAS_PERSIAN_RE.search(text))
