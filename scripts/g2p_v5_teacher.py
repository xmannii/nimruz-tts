"""Tars API teacher client & smoke tester for Nimruz G2P-v5 (ParsBERT-ZWNJ + Verified Stem Lexicon).

Usage:
  1. Store your Tars API key locally in gitignored `.env` (chmod 600):
       TARS_API_KEY=your_key_here
     (or export TARS_API_KEY in your shell).
  2. Free connection & model check:
       .venv/bin/python scripts/g2p_v5_teacher.py --check
  3. 20-sentence Persian G2P smoke test (p1 + p2 + colloquial podcast + Ezafe/homograph traps):
       .venv/bin/python scripts/g2p_v5_teacher.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://api.tars.chat/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"

# Exact Caramel-2 / Negara trained ASCII phoneme alphabet (NO sh/ch/zh, NO ?, NO hyphens)
NEGARA_ALLOWED = set("ACQSZabcdefghijklmnopqrstuvxyz")
FORBIDDEN_DIGRAPHS = ("sh", "ch", "zh")

SYSTEM_PROMPT = """You are an expert Iranian Persian (Teherani) linguist and TTS phonemizer.
Convert each numbered Persian sentence into word-aligned Negara ASCII phonemes AND explicit Ezafe tags.

NEGARA PHONEME ALPHABET (STRICT — ONLY THESE LETTERS, NO '?' GLOTTAL STOP, NO 'sh'/'ch'/'zh'):
- Vowels: A (آ/ا long ā), a (short æ/ـَ), e (short e/ـِ), o (short o/ـُ), i (ای), u (او)
- Consonants: p b t d k g q (ق/غ) f v s z S (ش) Z (ژ) x (خ) h C (چ) j m n l r y
- NEVER output 'sh', 'ch', 'zh', '?', or hyphens inside stems. Use S for ش, C for چ, Z for ژ, x for خ, q for ق/غ.
- Examples of exact stems (Iranian Persian):
  برسد -> beresad (NOT berasad), گوشه‌ای -> guSeyi (NOT gusheyi),
  چالش‌های -> CAleShAye (keep h!), گفت‌وگو -> goftogu (NOT goftogo),
  می‌خوام -> mixAm (colloquial, NOT mixvAm), می‌دونستم -> midunestam,
  پژوهشگران -> paZuheSgarAn, استودیویی -> estudiyoyi, فوق‌العاده‌ای -> foqolAdeyi.

EZAFE FIELD ("ez"): "none", "e", or "ye" (STRICT IRANIAN SYNTAX):
- "stem" must NOT include the trailing Ezafe; put Ezafe ONLY in "ez" ("e" after consonant, "ye" after vowel/silent-ه/ی, "none" if no Ezafe).
- NO Ezafe before a predicate adjective/noun: "این میز چوبی بود" -> میز ez="none"; "صدای گوینده خسته به نظر برسد" -> گوینده ez="none".
- NO Ezafe across clause/subject-verb/adverb boundaries:
  - "فناوری تبدیل متن به گفتار پیشرفت شگفت‌انگیزی کرده است" -> گفتار ez="none" (subject ends!), پیشرفت ez="e".
  - "مدل حال‌وهوای جمله‌ی قبلی را به خاطر بسپارد" -> مدل ez="none" (subject!), حال‌وهوای stem="hAlohavA" ez="ye".
  - "پردازش زبان گفت‌وگو می‌کنند" -> پردازش ez="e", زبان ez="none" (گفت‌وگو می‌کنند is compound verb!).
  - "ریتم خوانش ناگهان تغییر کند" -> خوانش ez="none" (ناگهان is adverb!).
  - "راستش دیروز ... تو کافه قهوه‌م رو می‌خوردم" -> راستش ez="none", کافه ez="none".
- NO Ezafe after indefinite "-i" nouns: "لحنی خشک" -> stem="lahni", ez="none" (NEVER "lahniye"!).
- Strip punctuation from each word token (keep exact Persian word order, one entry per whitespace-delimited word).

OUTPUT FORMAT (STRICT — NO MARKDOWN, NO COMMENTARY, ONE LINE PER SENTENCE):
<id>\t<stem1>:<ez1> <stem2>:<ez2> ...
where <ez> is ONLY: 0 (no Ezafe), e (consonant Ezafe), or ye (vowel/silent-ه/ی Ezafe).
The number of space-separated <stem>:<ez> tokens MUST EXACTLY EQUAL words(N).
Example:
99\tAn:0 miz:0 Cubi:0 bud:0 va:0 in:0 dAru:ye talx:0 moasser:0 bud:0"""

SMOKE_SENTENCES: List[Tuple[str, str]] = [
    ("p1_0", "امروز هوای تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک و گوش دادن به یک کتاب صوتی است."),
    ("p1_1", "در سال‌های اخیر، فناوری تبدیل متن به گفتار پیشرفت شگفت‌انگیزی کرده است."),
    ("p1_2", "مدل‌های قدیمی معمولاً لحنی خشک و تکراری داشتند و پس از چند جمله، شنونده خیلی زود خسته می‌شد."),
    ("p1_3", "اما امروز پژوهشگران روی حفظ پیوستگی صدا، تنفس طبیعی و تغییر درست آهنگ جمله تمرکز کرده‌اند."),
    ("p1_4", "هدف اصلی این است که روایت طولانی دقیقاً مانند یک گوینده‌ی واقعی در استودیو به گوش برسد."),
    ("p1_5", "یکی از چالش‌های مهم در زبان فارسی، تلفظ دقیق کسره‌ی اضافه، اعداد چندرقمی و واژه‌های علمی است."),
    ("p1_6", "وقتی کیفیت ضبط مرجع بالا باشد و مدل حال‌وهوای جمله‌ی قبلی را به خاطر بسپارد، پرش ناگهانی لحن از بین می‌رود."),
    ("p2_0", "کتابخانه‌ی مرکزی شهر هر صبح ساعت هشت درهایش را به روی پژوهشگران و دانشجویان باز می‌کند."),
    ("p2_1", "در طبقه‌ی دوم، قفسه‌های بلند تاریخ معاصر و ادبیات فارسی در سکوت کامل ردیف شده‌اند."),
    ("p2_2", "بسیاری از نویسندگان ترجیح می‌دهند پیش از شلوغی ظهر، یادداشت‌های روزانه‌ی خود را همین‌جا بنویسند."),
    ("p2_3", "نور ملایم آفتاب از پنجره‌های بزرگ شرقی می‌تابد و فضای سالن مطالعه را گرم و آرام نگه می‌دارد."),
    ("p2_4", "در گوشه‌ای دیگر، گروهی از مهندسان جوان درباره طراحی سامانه‌های صوتی و پردازش زبان گفت‌وگو می‌کنند."),
    ("p2_5", "آن‌ها می‌دانند که برای رسیدن به کیفیت استودیویی، باید هر جمله با تلفظ درست و لحنی پیوسته خوانده شود."),
    ("p2_6", "اگر ریتم خوانش ناگهان تغییر کند یا صدای گوینده خسته به نظر برسد، تمرکز شنونده خیلی سریع از بین می‌رود."),
    ("pod_0", "سلام بچه‌ها! خوش اومدید به قسمت جدید پادکستمون؛ امروز می‌خوایم درباره یه موضوع فوق‌العاده جذاب صحبت کنیم که احتمالاً خیلی‌هامون هر روز باهاش درگیریم."),
    ("pod_1", "راستش دیروز ساعت نوزده و نیم داشتم تو کافه قهوه‌م رو می‌خوردم و با خودم فکر می‌کردم چقدر خوبه وقتی یه سیستم هوشمند فارسی دقیقاً مثل یه آدم واقعی حرف می‌زنه."),
    ("pod_2", "بیا بریم یه قهوه بخوریم بعدش برمی‌گردیم خونه که کتابم رو بردارم."),
    ("trap_pred", "آن میز چوبی بود و این دارو خیلی تلخ است."),
    ("trap_attr", "آن میز چوبی قدیمی شکست و این داروی تلخ مؤثر بود."),
    ("trap_homo", "در باغ وحش یک ببر دیدیم و نامه بدون مهر رسمی بود و مادربزرگ در ده قدیمی زندگی می‌کند."),
]


def load_api_key() -> str:
    key = os.environ.get("TARS_API_KEY", "").strip()
    if key:
        return key
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "TARS_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise SystemExit(
        "TARS_API_KEY not found. Set it via `export TARS_API_KEY=...` or put `TARS_API_KEY=...` in gitignored `.env`."
    )


def http_json(
    url: str,
    api_key: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 120,
    max_retries: int = 4,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "User-Agent": "nimruz-tts-g2p/1.0",
    }
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            retry_after = e.headers.get("Retry-After")
            if e.code in (429, 502, 503, 504) and attempt < max_retries - 1:
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else (2.0 * (attempt + 1))
                print(f"[retry {attempt+1}/{max_retries}] HTTP {e.code}, waiting {wait:.1f}s...", file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {body[:600]}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < max_retries - 1:
                wait = 2.0 * (attempt + 1)
                print(f"[retry {attempt+1}/{max_retries}] network error {e}, waiting {wait:.1f}s...", file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Exhausted retries for {url}")


def split_surface_words(text: str) -> List[str]:
    clean = re.sub(r"[،؛؟.,!?;:«»\"'()]+", " ", text)
    return [w for w in clean.split() if w]


def validate_item(surface_text: str, words_obj: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    expected = split_surface_words(surface_text)
    issues: List[str] = []
    if len(words_obj) != len(expected):
        issues.append(f"word_count {len(words_obj)} != {len(expected)}")
    rendered: List[str] = []
    for idx, entry in enumerate(words_obj):
        stem = str(entry.get("stem", "")).strip()
        ez = str(entry.get("ez", "none")).strip()
        if ez not in ("none", "e", "ye"):
            issues.append(f"w[{idx}] bad ez={ez!r}")
            ez = "none"
        bad_chars = [c for c in stem if c not in NEGARA_ALLOWED]
        if bad_chars:
            issues.append(f"w[{idx}] illegal chars {''.join(sorted(set(bad_chars)))!r} in {stem!r}")
        for dg in FORBIDDEN_DIGRAPHS:
            if dg in stem.lower():
                issues.append(f"w[{idx}] digraph {dg!r} in {stem!r}")
        # Prevent double-ezafe suffixing if teacher already appended it
        tok = stem if ez == "none" else (stem + ez)
        rendered.append(tok)
    return " ".join(rendered), issues


def call_teacher(base_url: str, api_key: str, model: str, batch: List[Tuple[int, str]]) -> Tuple[Dict[int, List[Dict[str, str]]], Dict[str, Any]]:
    user_lines = []
    for sid, sent in batch:
        words = split_surface_words(sent)
        user_lines.append(f"{sid}. {sent}\n   words({len(words)}): {' | '.join(words)}")
    user_msg = "Annotate these Persian sentences:\n\n" + "\n".join(user_lines)

    resp = http_json(
        f"{base_url.rstrip('/')}/chat/completions",
        api_key,
        payload={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 16384,
        },
    )
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    usage = resp.get("usage", {})
    if not content:
        raise RuntimeError(f"Empty content from API! Full response: {json.dumps(resp)[:600]}")

    raw = re.sub(r"^```[a-zA-Z]*\s*", "", content)
    raw = re.sub(r"\s*```$", "", raw)
    by_id: Dict[int, List[Dict[str, str]]] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)[\t:\s]+(.+)$", line)
        if not m:
            continue
        sid = int(m.group(1))
        toks = m.group(2).strip().split()
        words_obj: List[Dict[str, str]] = []
        for t in toks:
            if ":" in t:
                stem, ez = t.rsplit(":", 1)
            else:
                stem, ez = t, "0"
            ez_norm = "none" if ez in ("0", "none", "") else ez
            words_obj.append({"stem": stem, "ez": ez_norm})
        by_id[sid] = words_obj
    return by_id, usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--check", action="store_true", help="Free /v1/models connectivity & model availability check")
    ap.add_argument("--smoke", action="store_true", help="Run 20-sentence Persian G2P-v5 teacher smoke test")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/g2p_v5/smoke_tars.json")
    args = ap.parse_args()

    api_key = load_api_key()

    if args.check:
        data = http_json(f"{args.base_url.rstrip('/')}/models", api_key)
        ids = sorted(m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m)
        print(f"Connected! {len(ids)} models available on this key.")
        matches = [m for m in ids if "deepseek" in m.lower() or args.model.lower() in m.lower()]
        print("Matching deepseek/target models:", matches)
        print("Exact target present:", args.model in ids)
        if not args.smoke:
            return

    if args.smoke:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        all_results = []
        total_in = total_out = 0
        t0 = time.perf_counter()

        for start in range(0, len(SMOKE_SENTENCES), args.batch_size):
            chunk = SMOKE_SENTENCES[start : start + args.batch_size]
            batch_in = [(start + i, sent) for i, (_, sent) in enumerate(chunk)]
            by_id, usage = call_teacher(args.base_url, api_key, args.model, batch_in)
            total_in += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            total_out += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            for i, (tag, sent) in enumerate(chunk):
                sid = start + i
                words_obj = by_id.get(sid)
                if not words_obj:
                    print(f"[{tag}] MISSING FROM RESPONSE!")
                    continue
                rendered, issues = validate_item(sent, words_obj)
                all_results.append({
                    "tag": tag,
                    "raw": sent,
                    "rendered": rendered,
                    "words": words_obj,
                    "issues": issues,
                })
                flag = "OK" if not issues else f"WARN: {issues}"
                print(f"[{tag:9s}] {flag}")
                print(f"  RAW: {sent}")
                print(f"  PH : {rendered}")

        wall = time.perf_counter() - t0
        clean_cnt = sum(1 for r in all_results if not r["issues"])
        print(f"\nSmoke complete in {wall:.1f}s | clean={clean_cnt}/{len(all_results)} | tokens in={total_in} out={total_out}")
        args.out.write_text(
            json.dumps(
                {"model": args.model, "wall_s": round(wall, 2), "usage": {"in": total_in, "out": total_out}, "results": all_results},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
