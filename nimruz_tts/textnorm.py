"""Persian (Farsi) text normalization for Nimruz Caramel-2 TTS.

Ported and extended from stt-nimruz/nimruz/textnorm.py:
- Standardizes Arabic/Persian glyphs (ي->ی, ك->ک, presentation forms, ZWNJ).
- PRESERVES optional Harakat (َ ِ ُ ّ ْ ً ٍ ٌ) and Caramel-2 pause tags (<p:200/500/900>)
  and expressive punctuation (، . ؟ ! ...).
- Expands Persian/Arabic/ASCII numbers, decimals, percentages, times, Jalali/Gregorian
  dates, currency (تومان / ریال / دلار / یورو), and common ordinals into spoken Persian.
- Also provides `normalize_for_scoring` for Whisper WER/CER evaluation.
"""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"
HARAKAT = "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652"  # tanvin, fatha, damma, kasra, shadda, sukun
PAUSE_RE = re.compile(r"(<p:(?:200|500|900)>)")

_ONES = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")
_SCALES = ("", "هزار", "میلیون", "میلیارد", "تریلیون")
_ZERO = "صفر"
_NEG = "منفی"
_POINT = "ممیز"
_PERCENT = "درصد"
_AND = " و "
_DIGIT_WORDS = (_ZERO,) + _ONES[1:]
_MAX_SPELL_DIGITS = 15

_JALALI_MONTHS = (
    "",
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
)

_GREGORIAN_MONTHS_FA = (
    "",
    "ژانویه",
    "فوریه",
    "مارس",
    "آوریل",
    "مه",
    "ژوئن",
    "ژوئیه",
    "اوت",
    "سپتامبر",
    "اکتبر",
    "نوامبر",
    "دسامبر",
)

_PRES_RE = re.compile("[\ufb50-\ufdff\ufe70-\ufefc]+")
_COMPOSE_MAP = {
    "\u064a\u0654": "\u0626",
    "\u06cc\u0654": "\u0626",
    "\u0649\u0654": "\u0626",
    "\u0648\u0654": "\u0624",
    "\u0627\u0653": "\u0622",
    "\u0627\u0654": "\u0623",
    "\u0627\u0655": "\u0625",
    "\u0647\u0654": "\u0647\u0654",  # keep heh-hamza (ezafe on silent heh) in TTS
    "\u06d5\u0654": "\u0647\u0654",
}
_COMPOSE_RE = re.compile("|".join(_COMPOSE_MAP))

_TTS_BASE_TABLE: dict[int, str | None] = {
    0x064A: "\u06cc",  # ARABIC YEH -> PERSIAN YEH
    0x0649: "\u06cc",  # ALEF MAKSURA -> PERSIAN YEH
    0x0643: "\u06a9",  # ARABIC KAF -> PERSIAN KEHEH
    0x06D5: "\u0647",  # ARABIC AE -> HEH
    0x06C0: "\u0647\u0654",  # HEH WITH YEH ABOVE -> HEH + HAMZA ABOVE (ezafe)
    0x0640: None,  # TATWEEL
    0x0670: None,  # SUPERSCRIPT ALEF
    0x00AC: ZWNJ,
    0x00AD: None,
    0x061C: None,
    0x200B: None,
    0x200D: None,
    0x200E: None,
    0x200F: None,
    0x2060: None,
    0xFEFF: None,
}
for _cp in (*range(0x202A, 0x202F), *range(0x2066, 0x206A)):
    _TTS_BASE_TABLE[_cp] = None
for _i in range(10):
    _TTS_BASE_TABLE[0x0660 + _i] = str(_i)
    _TTS_BASE_TABLE[0x06F0 + _i] = str(_i)
for _cp in range(0x3001):
    _ch = chr(_cp)
    if _ch.isspace() and _ch not in " \t\n\r\x0b\x0c":
        _TTS_BASE_TABLE[_cp] = " "


def _three(n: int) -> str:
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= r < 20:
        parts.append(_TEENS[r - 10])
    else:
        t, o = divmod(r, 10)
        if t:
            parts.append(_TENS[t])
        if o:
            parts.append(_ONES[o])
    return _AND.join(parts)


def int_to_fa_words(n: int) -> str:
    """Convert integer (-10^15 < n < 10^15) to spoken Persian words."""
    if n < 0:
        return f"{_NEG} {int_to_fa_words(-n)}"
    if n >= 10**_MAX_SPELL_DIGITS:
        return " ".join(_DIGIT_WORDS[int(c)] for c in str(n))
    if n == 0:
        return _ZERO
    parts = []
    idx = 0
    while n:
        n, g = divmod(n, 1000)
        if g:
            if idx == 1 and g == 1:
                parts.append(_SCALES[1])
            elif idx:
                parts.append(f"{_three(g)} {_SCALES[idx]}")
            else:
                parts.append(_three(g))
        idx += 1
    return _AND.join(reversed(parts))


def ordinal_to_fa_words(n: int) -> str:
    """Convert positive integer to Persian ordinal (اول، دوم، سوم، بیست‌ویکم...)."""
    if n == 1:
        return "اول"
    if n == 3:
        return "سوم"
    w = int_to_fa_words(n)
    if w.endswith("سه"):
        return w[:-2] + "سوم"
    if w.endswith("سی"):
        return w + "‌ام"
    return w + "م"


# Regexes for structured expressions (applied after ASCII digit folding)
_DATE_YMD_RE = re.compile(r"(?<![0-9])(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?![0-9])")
_TIME_RE = re.compile(r"(?<![0-9])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![0-9])")
_PERCENT_BEFORE_RE = re.compile(r"[%٪]\s*(\d+(?:[.,٫]\d+)?)")
_PERCENT_AFTER_RE = re.compile(r"(\d+(?:[.,٫]\d+)?)\s*[%٪]")
_THOUSANDS_SEPS = ",\u066c"
_DECIMAL_SEPS = ".\u066b"
_NUM_CHAIN_RE = re.compile(
    rf"(?<![A-Za-z0-9-])(?:(?:(?<=^)|(?<=\s))-)?\d+(?:[{_THOUSANDS_SEPS}{_DECIMAL_SEPS}]\d+)*(?![A-Za-z0-9])"
)
_NUM_SPLIT_RE = re.compile(rf"([{_THOUSANDS_SEPS}{_DECIMAL_SEPS}])")

_PER_PERIOD_FA = {
    "month": "در ماه",
    "mo": "در ماه",
    "year": "در سال",
    "yr": "در سال",
    "week": "در هفته",
    "wk": "در هفته",
    "day": "در روز",
    "hour": "در ساعت",
    "hr": "در ساعت",
    "h": "در ساعت",
    "min": "در دقیقه",
    "sec": "در ثانیه",
    "s": "در ثانیه",
}
_CURRENCY_INFO = {
    "$": ("دلار", "سنت"),
    "€": ("یورو", "سنت"),
    "£": ("پوند", "پنس"),
}
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9][A-Za-z0-9._+-]*)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![A-Za-z0-9._+-])"
)
_CURRENCY_PREFIX_RE = re.compile(
    rf"([$€£])\s*(\d+(?:[{_THOUSANDS_SEPS}]\d{{3}})*|\d+)(?:[{_DECIMAL_SEPS}](\d{{1,2}}))?"
    r"(?:\s*/\s*(month|mo|year|yr|week|wk|day|hour|hr|min|sec)\b)?",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?<![A-Za-z0-9])(\d+(?:[{_THOUSANDS_SEPS}]\d{{3}})*|\d+)(?:[{_DECIMAL_SEPS}](\d{{1,2}}))?\s*([$€£])"
    r"(?:\s*/\s*(month|mo|year|yr|week|wk|day|hour|hr|min|sec)\b)?",
    re.IGNORECASE,
)
_UNIT_MAP_FA = {
    "tbps": "ترابیت بر ثانیه",
    "gbps": "گیگابیت بر ثانیه",
    "mbps": "مگابیت بر ثانیه",
    "kbps": "کیلوبیت بر ثانیه",
    "gb/s": "گیگابایت بر ثانیه",
    "mb/s": "مگابایت بر ثانیه",
    "kb/s": "کیلوبایت بر ثانیه",
    "tb": "ترابایت",
    "gb": "گیگابایت",
    "mb": "مگابایت",
    "kb": "کیلوبایت",
    "ghz": "گیگاهرتز",
    "mhz": "مگاهرتز",
    "khz": "کیلوهرتز",
    "hz": "هرتز",
    "ms": "میلی‌ثانیه",
    "km/h": "کیلومتر بر ساعت",
    "km": "کیلومتر",
    "cm": "سانتی‌متر",
    "mm": "میلی‌متر",
    "kg": "کیلوگرم",
    "mg": "میلی‌گرم",
}
_UNIT_ALT = "|".join(re.escape(k) for k in sorted(_UNIT_MAP_FA, key=len, reverse=True))
_NUM_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(\d+(?:[{_THOUSANDS_SEPS}{_DECIMAL_SEPS}]\d+)*)\s*({_UNIT_ALT})(?![A-Za-z0-9/])",
    re.IGNORECASE,
)
_TEMP_C_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?\d+(?:[.,٫]\d+)?)\s*°\s*[Cc](?![A-Za-z0-9])"
)
_IPV4_RE = re.compile(
    r"(?<![0-9A-Za-z.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![0-9A-Za-z.])"
)
_MATH_VAR_FA = {
    "a": "ای", "b": "بی", "c": "سی", "d": "دی", "f": "اف", "g": "جی",
    "h": "اچ", "i": "آی", "j": "جی", "k": "کی", "m": "ام", "n": "ان",
    "p": "پی", "q": "کیو", "r": "آر", "s": "اس", "t": "تی", "u": "یو",
    "v": "وی", "w": "دبلیو", "x": "ایکس", "y": "وای", "z": "زد",
}
_MATH_OP_FA = {
    "+": "به علاوه",
    "=": "مساوی",
    "×": "ضربدر",
    "÷": "تقسیم بر",
    "−": "منهای",
}
_MATH_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z]|\d+(?:[.,٫]\d+)?)(?:\s*([+=×÷−])\s*([A-Za-z]|\d+(?:[.,٫]\d+)?))+(?![A-Za-z0-9_+])"
)
_MATH_TOKEN_RE = re.compile(r"[+=×÷−]|[A-Za-z]|\d+(?:[.,٫]\d+)?")
_ASCII_DIGIT_TABLE = {0x0660 + _i: str(_i) for _i in range(10)}
_ASCII_DIGIT_TABLE.update({0x06F0 + _i: str(_i) for _i in range(10)})


def _sub_email(m: re.Match) -> str:
    local = m.group(1).replace(".", " دات ")
    domain = m.group(2).replace(".", " دات ")
    return f"{local} اَت {domain}"


def _sub_ipv4(m: re.Match) -> str:
    vals = [int(g) for g in m.groups()]
    if any(v > 255 for v in vals):
        return m.group(0)
    return " نقطه ".join(int_to_fa_words(v) for v in vals)


def _format_currency(sym: str, int_part: str, frac_part: str | None, period: str | None) -> str:
    major, minor = _CURRENCY_INFO[sym]
    clean_int = re.sub(rf"[{_THOUSANDS_SEPS}]", "", int_part)
    int_val = int(clean_int)
    cents_val = 0
    if frac_part is not None:
        cents_val = int(frac_part.ljust(2, "0") if len(frac_part) == 1 else frac_part)
    parts: list[str] = []
    if int_val == 0 and cents_val > 0:
        parts.append(f"{int_to_fa_words(cents_val)} {minor}")
    else:
        parts.append(f"{_read_digits(clean_int)} {major}")
        if cents_val > 0:
            parts.append(f"و {int_to_fa_words(cents_val)} {minor}")
    if period:
        per_fa = _PER_PERIOD_FA.get(period.lower())
        if per_fa:
            parts.append(per_fa)
    return " ".join(parts)


def _sub_math_expr(m: re.Match) -> str:
    tokens = _MATH_TOKEN_RE.findall(m.group(0))
    out: list[str] = []
    for tok in tokens:
        if tok in _MATH_OP_FA:
            out.append(_MATH_OP_FA[tok])
        elif len(tok) == 1 and tok.lower() in _MATH_VAR_FA:
            out.append(_MATH_VAR_FA[tok.lower()])
        else:
            out.append(_spell_num_token(tok))
    return " ".join(out)


def expand_structured_text(text: str) -> str:
    """Expand emails, symbol currencies ($19.99/month), temperatures (°C), IPv4, number+units (500 Mbps, 2.5 GB), and math."""
    if not text:
        return ""
    text = text.translate(_ASCII_DIGIT_TABLE)
    text = _EMAIL_RE.sub(_sub_email, text)
    text = _IPV4_RE.sub(_sub_ipv4, text)
    text = _TEMP_C_RE.sub(lambda m: f"{_spell_num_token(m.group(1))} درجه سانتی‌گراد", text)
    text = _CURRENCY_PREFIX_RE.sub(
        lambda m: _format_currency(m.group(1), m.group(2), m.group(3), m.group(4)), text
    )
    text = _CURRENCY_SUFFIX_RE.sub(
        lambda m: _format_currency(m.group(3), m.group(1), m.group(2), m.group(4)), text
    )
    text = _NUM_UNIT_RE.sub(
        lambda m: f"{_spell_num_token(m.group(1))} {_UNIT_MAP_FA[m.group(2).lower()]}", text
    )
    text = _MATH_EXPR_RE.sub(_sub_math_expr, text)
    return text


def _sub_date(m: re.Match) -> str:
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return m.group(0)
    if 1200 <= y <= 1500:
        month_name = _JALALI_MONTHS[mo]
    elif 1800 <= y <= 2200:
        month_name = _GREGORIAN_MONTHS_FA[mo]
    else:
        return m.group(0)
    return f"{ordinal_to_fa_words(d)} {month_name} {int_to_fa_words(y)}"


def _sub_time(m: re.Match) -> str:
    hh, mm = int(m.group(1)), int(m.group(2))
    ss = int(m.group(3)) if m.group(3) is not None else None
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and (ss is None or 0 <= ss <= 59)):
        return m.group(0)
    parts = [int_to_fa_words(hh)]
    if mm == 15 and ss is None:
        return f"{int_to_fa_words(hh)} و ربع"
    if mm == 30 and ss is None:
        return f"{int_to_fa_words(hh)} و نیم"
    if mm > 0:
        parts.append(f"و {int_to_fa_words(mm)} دقیقه")
    if ss is not None and ss > 0:
        parts.append(f"و {int_to_fa_words(ss)} ثانیه")
    return " ".join(parts)


def _read_digits(s: str) -> str:
    if len(s) > _MAX_SPELL_DIGITS or (len(s) > 1 and s[0] == "0"):
        return " ".join(_DIGIT_WORDS[ord(c) - 48] for c in s)
    return int_to_fa_words(int(s))


def _spell_num_token(raw: str) -> str:
    neg = raw.startswith("-")
    s = raw[1:] if neg else raw
    prefix = f"{_NEG} " if neg else ""
    if s.isdigit():
        return prefix + _read_digits(s)
    parts = _NUM_SPLIT_RE.split(s)
    groups, seps = parts[0::2], parts[1::2]
    # Check if comma is a thousands separator vs decimal
    if all(sep in _THOUSANDS_SEPS for sep in seps) and len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:]):
        return prefix + _read_digits("".join(groups))
    has_dec = seps[-1] in _DECIMAL_SEPS
    int_seps = seps[:-1] if has_dec else seps
    n_int = len(int_seps) + 1
    if all(sep in _THOUSANDS_SEPS for sep in int_seps) and (
        not int_seps or (len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:n_int]))
    ):
        words = _read_digits("".join(groups[:n_int]))
        if has_dec:
            frac = groups[-1]
            frac_words = " ".join(_DIGIT_WORDS[ord(c) - 48] for c in frac) if frac.startswith("0") else _read_digits(frac)
            words = f"{words} {_POINT} {frac_words}"
        return prefix + words
    return prefix + " ".join(_read_digits(g) for g in groups)


def _normalize_chunk(text: str, expand_numbers: bool = True, keep_harakat: bool = True) -> str:
    text = _PRES_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = _COMPOSE_RE.sub(lambda m: _COMPOSE_MAP[m.group()], text)
    text = text.translate(_TTS_BASE_TABLE)

    if not keep_harakat:
        for ch in HARAKAT + "\u0654":
            text = text.replace(ch, "")

    if expand_numbers:
        text = expand_structured_text(text)
        text = _DATE_YMD_RE.sub(_sub_date, text)
        text = _TIME_RE.sub(_sub_time, text)
        text = _PERCENT_BEFORE_RE.sub(lambda m: f"{_spell_num_token(m.group(1))} {_PERCENT}", text)
        text = _PERCENT_AFTER_RE.sub(lambda m: f"{_spell_num_token(m.group(1))} {_PERCENT}", text)
        text = _NUM_CHAIN_RE.sub(lambda m: _spell_num_token(m.group(0)), text)

    # Collapse spaces while preserving ZWNJ and expressive punctuation
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?([،؛؟!.])", r"\1", text)
    text = re.sub(r"([،؛؟!])([^\s.،؛؟!])", r"\1 \2", text)
    return text.strip()


def normalize_for_tts(text: str, expand_numbers: bool = True, keep_harakat: bool = True) -> str:
    """Normalize Persian text for Caramel-2 TTS while preserving <p:...> pause tags."""
    if not text:
        return ""
    out = []
    for part in PAUSE_RE.split(text):
        if PAUSE_RE.fullmatch(part):
            out.append(part)
        elif part.strip():
            norm = _normalize_chunk(part, expand_numbers=expand_numbers, keep_harakat=keep_harakat)
            if norm:
                out.append(norm)
    return " ".join(out)


_SCORING_DROP_RE = re.compile(r"[^A-Za-z\u0620-\u063f\u0641-\u064a\u0671-\u06d3 ]+")


def normalize_for_scoring(text: str) -> str:
    """Aggressive normalization for WER/CER evaluation (strips Harakat, pause tags, punctuation)."""
    if not text:
        return ""
    text = PAUSE_RE.sub(" ", text)
    text = _normalize_chunk(text, expand_numbers=True, keep_harakat=False)
    for src, dst in (("\u0623", "ا"), ("\u0625", "ا"), ("\u0622", "آ"), ("\u0624", "و"), ("\u0626", "ی"), ("\u0629", "ه"), ("\u0621", ""), (ZWNJ, " ")):
        text = text.replace(src, dst)
    text = text.lower()
    text = _SCORING_DROP_RE.sub(" ", text)
    return " ".join(text.split())
