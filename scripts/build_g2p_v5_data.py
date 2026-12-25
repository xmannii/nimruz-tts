"""Build clean Nimruz G2P-v5 training data via Tars API (`deepseek-v4.1-flash-1214`):
  1) `--build-corpus`: Sample 25,000 unique pure-studio Iranian Persian sentences
     (podcast_studio + mana + neyshekar) with strict ZERO overlap against frozen
     `eval/g2p_v4_blind_test.jsonl`.
  2) `--label-ezafe`: Resumable parallel inline-'+' Ezafe tagging via Tars API with
     100% word-for-word alignment verification + closed-class false-Ezafe guard.
  3) `--audit-lexicon`: Extract top 15,000 corpus words, baseline-phonemize with
     local `nimruz-g2p-v3`, deterministically catch illegal digraphs/dropped-h,
     and audit broken stems via Tars API with strict Negara-alphabet verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nimruz_tts.textnorm import normalize_for_tts
from scripts.g2p_v5_teacher import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    FORBIDDEN_DIGRAPHS,
    NEGARA_ALLOWED,
    http_json,
    load_api_key,
    split_surface_words,
)

BLIND_TEST_PATH = REPO_ROOT / "eval/g2p_v4_blind_test.jsonl"
OUT_ROOT = REPO_ROOT / "outputs/g2p_v5"

# Words that NEVER take a spoken Ezafe in Iranian Persian (deterministic safety guard)
NO_EZAFE_CLOSED = {
    "و", "یا", "که", "را", "رو", "در", "به", "از", "با", "تا", "تو", "بر", "بی",
    "برای", "روی", "است", "هست", "نیست", "بود", "شد", "می‌شود", "می‌شد", "شده",
    "کرد", "کرده", "می‌کند", "دارد", "داشت", "باید", "نباید", "شاید", "اگر", "وقتی",
    "چون", "اما", "ولی", "بلکه", "پس", "هم", "نیز", "حتی", "فقط", "تنها",
    "این", "آن", "اون", "همین", "همان", "همون", "یک", "یه", "دو", "سه", "چهار",
    "پنج", "شش", "هفت", "هشت", "نه", "ده", "چند", "هر", "هیچ", "همه", "خیلی",
    "بسیار", "زیاد", "کم", "کاملاً", "دقیقاً", "واقعاً", "معمولاً", "احتمالاً",
    "ناگهان", "امروز", "دیروز", "فردا", "الان", "حالا", "همیشه", "هرگز", "هنوز",
    "راستش", "اصلاً", "مثلاً", "حتماً", "البته", "بله", "آره", "خیر", "سلام",
    "من", "ما", "شما", "او", "آن‌ها", "اون‌ها", "ایشان", "خودش", "خودم", "خودت",
}

# Superlative pattern (بهترین، بزرگ‌ترین، مهم‌ترین...) never takes Ezafe in Persian
RE_SUPERLATIVE = re.compile(r"(?:ترین|‌ترین)$")
RE_PERSIAN_WORD = re.compile(r"^[\u0600-\u06FF\u200c]+$")

EZAFE_INLINE_SYSTEM = """You are an expert native Iranian Persian linguist marking Ezafe (کسره اضافه) for TTS.
Repeat each numbered Persian sentence word-for-word, appending a single '+' immediately to the end of every word that takes an Ezafe (-e or -ye) when spoken naturally in Iranian Persian. Do NOT change, add, or drop any Persian words.

STRICT IRANIAN PERSIAN RULES:
1. Attributive noun+adj or noun+noun chains: mark EVERY head except the last (سیستم+ هوشمند+ فارسی، مهر+ رسمی، کتابخانه‌ی+ مرکزی+ شهر).
2. NO '+' before predicate adjectives/nouns (آن میز چوبی بود -> NO '+'; صدای+ گوینده خسته به نظر برسد -> only صدای+, NOT گوینده).
3. NO '+' across subject-verb, object, clause, or adverb boundaries (فناوری+ تبدیل+ متن به گفتار پیشرفت+ شگفت‌انگیزی کرده است -> NOT گفتار; مدل حال‌وهوای+ جمله‌ی+ قبلی را -> NOT مدل; پردازش+ زبان گفت‌وگو می‌کنند -> NOT زبان; ریتم+ خوانش ناگهان تغییر کند -> NOT خوانش; راستش دیروز تو کافه قهوه‌م رو -> NOT راستش, NOT کافه).
4. NO '+' on superlatives (بهترین زمان), quantifiers/numbers (یک کتاب، چند جمله، دو سیر), simple prepositions (در، به، از، با، تا، تو، برای، روی، پیش از، پس از), adverbs (امروز، دیروز، ناگهان، معمولاً), or indefinite -i nouns (لحنی خشک، گوشه‌ای دیگر).
5. DO mark prepositions that take Ezafe: درباره+ / درباره‌ی+، مانند+، بدون+، مثل+، کنار+، زیر+، بالای+، جلوی+، میان+، بین+.

EXAMPLES:
101\tامروز هوای تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک و گوش دادن به یک کتاب صوتی است
->
101\tامروز هوای+ تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک و گوش دادن به یک کتاب+ صوتی است

102\tآن میز چوبی بود ولی آن میز چوبی قدیمی در گوشه‌ای دیگر شکست
->
102\tآن میز چوبی بود ولی آن میز+ چوبی+ قدیمی در گوشه‌ای دیگر شکست

Think very briefly. Output ONLY one line per sentence:
<id>\t<marked sentence>
No markdown, no commentary."""

LEXICON_AUDIT_SYSTEM = """You are an expert Iranian Persian TTS phonemizer auditing a word->Negara stem dictionary.
NEGARA ALPHABET (ONLY THESE LETTERS, NO '?', NO 'sh'/'ch'/'zh', NO hyphens):
Vowels: A (آ/ا long ā), a (short æ), e (short e), o (short o), i (ای), u (او)
Consonants: p b t d k g q (ق/غ) f v s z S (ش) Z (ژ) x (خ) h C (چ) j m n l r y

Each input line is: <id>\t<persian_word>\t<current_stem>
Most entries are ALREADY CORRECT (do NOT touch valid stems!).
Output ONLY lines where current_stem has a CLEAR pronunciation error (illegal 'sh'/'ch'/'zh', dropped 'h' in plural -hA/-hAye, wrong short/long vowel like berasad->beresad or goftogo->goftogu, archaic mixvAm->mixAm, clearly garbled word).
NEVER shorten valid words (e.g. Senavande is CORRECT, do NOT change to Senande). Keep Iranian Tehran pronunciation.

Think very briefly. Output ONLY lines of the form:
<id>\t<fixed_stem>
If all entries in the batch are acceptable, output NONE. No markdown, no commentary."""


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[،؛؟.,!?;:«»\"'()]+", " ", text)).strip()


def infer_ezafe_kind(word: str) -> str:
    """Deterministic -e vs -ye from Persian orthography (exact Iranian rule)."""
    w = word.strip()
    if w.endswith(("ه‌ی", "ۀ", "ای", "وی", "ایی", "ویی")):
        return "ye"
    if w.endswith(("ا", "آ", "و", "ی", "ه")):
        # Note: words ending in silent ه (خانه, کافه, جمله, قصه) or vowels take -ye;
        # consonant-ه (ماه, راه, شاه, ده, کوه, صبح-no) take -e.
        if w.endswith(("اه", "وه", "یه", "ده", "ره", "ته", "جه", "چه", "مه", "نه", "شه", "به", "په", "که", "گه", "له", "سه", "زه", "فه", "قه", "خه")):
            # Common consonant-h words vs silent-h
            if w in {"ماه", "راه", "شاه", "کوه", "چاه", "گاه", "آه", "ده", "مه", "نه", "به", "زه", "پناه", "گناه", "نگاه", "سپاه", "سیاه", "کوتاه", "دلخواه", "دانشگاه", "کارگاه", "پژوهشگاه", "فرودگاه", "ایستگاه", "دادگاه", "نمایشگاه", "آزمایشگاه", "بیمارستان"}:
                return "e"
        if w.endswith("ه"):
            return "ye"
        if w.endswith("و") and w in {"نو", "جو", "دو", "رو", "سو", "پرتو", "خسرو"}:
            return "ye"
        return "ye"
    return "e"


def load_blind_keys() -> Set[str]:
    keys: Set[str] = set()
    if BLIND_TEST_PATH.exists():
        for line in BLIND_TEST_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = str(r.get("sentence") or r.get("surface") or "")
            if s:
                keys.add(norm_key(s))
    return keys


def build_corpus(out_path: Path, n_podcast: int = 10000, n_mana: int = 8000, n_neyshekar: int = 7000, seed: int = 42) -> None:
    rng = random.Random(seed)
    blind_keys = load_blind_keys()
    seen: Set[str] = set(blind_keys)

    quotas = [
        ("podcast_studio", "manifest_podcast_studio.jsonl", n_podcast),
        ("mana", "manifest_mana.jsonl", n_mana),
        ("neyshekar", "manifest_neyshekar.jsonl", n_neyshekar),
    ]
    selected: List[Dict[str, Any]] = []
    for src, fn, quota in quotas:
        mp = Path(hf_hub_download("xmanii/nimruz-caramel2-latents", fn, repo_type="dataset", local_files_only=True))
        pool: List[str] = []
        for line in mp.open(encoding="utf-8"):
            r = json.loads(line)
            raw = str(r.get("text") or "").strip()
            if not raw:
                continue
            # Normalize digits/symbols so every word is clean Persian
            norm = normalize_for_tts(raw)
            ws = split_surface_words(norm)
            if not (5 <= len(ws) <= 36):
                continue
            # Keep clean Persian sentences (allow at most 1 non-Persian token? No, pure Persian for Ezafe training)
            if not all(RE_PERSIAN_WORD.match(w) for w in ws):
                continue
            key = " ".join(ws)
            if key in seen:
                continue
            seen.add(key)
            pool.append(key)
        rng.shuffle(pool)
        picked = pool[:quota]
        print(f"[{src:16s}] eligible_unique={len(pool):6d} -> picked={len(picked):5d}", flush=True)
        for text in picked:
            selected.append({"source": src, "text": text})

    rng.shuffle(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(selected):
            row["id"] = idx
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(selected)} unique pure-studio sentences (0 blind overlap) -> {out_path}", flush=True)


def parse_inline_marked(ws: List[str], out_line: str) -> Optional[List[int]]:
    out_ws = [w for w in re.sub(r"[،؛؟.,!?;:«»\"'()]+", " ", out_line).split() if w]
    stripped = [w.rstrip("+") for w in out_ws]
    if stripped != ws:
        return None
    tags: List[int] = []
    for w_orig, w_mark in zip(ws, out_ws):
        has_ez = w_mark.endswith("+")
        if has_ez and (w_orig in NO_EZAFE_CLOSED or RE_SUPERLATIVE.search(w_orig)):
            has_ez = False
        tags.append(1 if has_ez else 0)
    # Final word of a sentence never takes Ezafe
    if tags:
        tags[-1] = 0
    return tags


def label_ezafe(
    corpus_path: Path,
    out_path: Path,
    base_url: str,
    model: str,
    batch_size: int = 12,
    workers: int = 6,
    limit: int = 0,
) -> None:
    api_key = load_api_key()
    rows = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]

    done_ids: Set[int] = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    done_ids.add(int(json.loads(l)["id"]))
                except Exception:
                    pass
    todo = [r for r in rows if int(r["id"]) not in done_ids]
    print(f"Ezafe labeling: total={len(rows)} | already_done={len(done_ids)} | remaining={len(todo)} | workers={workers} | batch={batch_size}", flush=True)
    if not todo:
        return

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    stats = {"ok": 0, "miss": 0, "in_tok": 0, "out_tok": 0, "batches_done": 0}
    t0 = time.perf_counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_f = out_path.open("a", encoding="utf-8")

    def process_batch(chunk: List[Dict[str, Any]]) -> None:
        lines = [f"{r['id']}\t{r['text']}" for r in chunk]
        resp = http_json(
            f"{base_url.rstrip('/')}/chat/completions",
            api_key,
            payload={
                "model": model,
                "messages": [
                    {"role": "system", "content": EZAFE_INLINE_SYSTEM},
                    {"role": "user", "content": "\n".join(lines)},
                ],
                "temperature": 0.0,
                "max_tokens": 8192,
            },
            timeout=150,
            max_retries=5,
        )
        u = resp.get("usage", {})
        txt = (resp["choices"][0]["message"].get("content") or "").strip()
        by_id: Dict[int, str] = {}
        for l in txt.splitlines():
            m = re.match(r"^(\d+)[\t:\s]+(.+)$", l.strip())
            if m:
                by_id[int(m.group(1))] = m.group(2).strip()

        results: List[str] = []
        ok_local = miss_local = 0
        for r in chunk:
            sid = int(r["id"])
            ws = r["text"].split()
            marked = by_id.get(sid)
            tags = parse_inline_marked(ws, marked) if marked else None
            if tags is None:
                miss_local += 1
                continue
            ok_local += 1
            ez_kinds = [infer_ezafe_kind(w) if t else "none" for w, t in zip(ws, tags)]
            results.append(json.dumps({
                "id": sid,
                "source": r["source"],
                "words": ws,
                "ezafe": tags,
                "ezafe_kind": ez_kinds,
            }, ensure_ascii=False))

        with lock:
            for line in results:
                out_f.write(line + "\n")
            out_f.flush()
            stats["ok"] += ok_local
            stats["miss"] += miss_local
            stats["in_tok"] += int(u.get("prompt_tokens", 0))
            stats["out_tok"] += int(u.get("completion_tokens", 0))
            stats["batches_done"] += 1
            if stats["batches_done"] % 10 == 0 or stats["batches_done"] == len(batches):
                elapsed = time.perf_counter() - t0
                cost = (stats["in_tok"] * 0.075 + stats["out_tok"] * 0.30) / 1e6
                rate = (stats["ok"] + stats["miss"]) / max(1e-6, elapsed)
                rem = len(todo) - (stats["ok"] + stats["miss"])
                eta_m = (rem / max(1e-6, rate)) / 60.0
                print(
                    f"[batch {stats['batches_done']:4d}/{len(batches)}] ok={stats['ok']:5d} miss={stats['miss']:3d} "
                    f"({100*stats['ok']/max(1,stats['ok']+stats['miss']):.1f}%) | {rate:.1f} sent/s | "
                    f"cost=${cost:.3f} | ETA={eta_m:.1f}m",
                    flush=True,
                )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[BATCH ERROR] {e}", file=sys.stderr, flush=True)
    finally:
        out_f.close()

    cost = (stats["in_tok"] * 0.075 + stats["out_tok"] * 0.30) / 1e6
    print(f"DONE Ezafe labeling: ok={stats['ok']} miss={stats['miss']} | in={stats['in_tok']} out={stats['out_tok']} | total_cost=${cost:.3f}", flush=True)


def audit_lexicon(
    out_path: Path,
    base_url: str,
    model: str,
    top_k: int = 15000,
    batch_size: int = 80,
    workers: int = 6,
) -> None:
    from nimruz_tts.g2p_negara import NegaraG2P

    api_key = load_api_key()
    # 1. Count word frequencies across all 3 pure-studio manifests
    counts: Counter[str] = Counter()
    for fn in ("manifest_podcast_studio.jsonl", "manifest_mana.jsonl", "manifest_neyshekar.jsonl"):
        mp = Path(hf_hub_download("xmanii/nimruz-caramel2-latents", fn, repo_type="dataset", local_files_only=True))
        for line in mp.open(encoding="utf-8"):
            raw = str(json.loads(line).get("text") or "").strip()
            if not raw:
                continue
            for w in split_surface_words(normalize_for_tts(raw)):
                if RE_PERSIAN_WORD.match(w) and len(w) >= 2:
                    counts[w] += 1
    top_words = [w for w, _ in counts.most_common(top_k)]
    print(f"Top {len(top_words)} Persian words extracted (min_freq={counts[top_words[-1]]}). Phonemizing baseline stems with nimruz-g2p-v3...", flush=True)

    # 2. Baseline stems with nimruz-g2p-v3 (no ezafe head)
    g2p = NegaraG2P(checkpoint_dir=REPO_ROOT / "weights/nimruz-g2p-v3", device="cpu", num_beams=1)
    base_stems = g2p.convert_batch(top_words, normalize=False, batch_size=256, phonemize_latin=False)
    del g2p

    # Clean single-token base stems + deterministic regex pre-fixes
    entries: List[Tuple[int, str, str]] = []
    lexicon: Dict[str, str] = {}
    det_fixes = 0
    for idx, (w, st) in enumerate(zip(top_words, base_stems)):
        st = st.strip().split()[0] if st.strip() else ""
        # Deterministic sh/ch/zh repair before LLM audit
        orig = st
        st = st.replace("sh", "S").replace("ch", "C").replace("zh", "Z")
        if st != orig:
            det_fixes += 1
        lexicon[w] = st
        entries.append((idx, w, st))
    print(f"Baseline stems ready ({det_fixes} deterministic sh/ch/zh pre-fixes). Auditing via Tars API...", flush=True)

    # Resume support via progress JSONL
    audit_log = out_path.with_suffix(".audit.jsonl")
    audited_batches: Set[int] = set()
    llm_fixes: Dict[str, str] = {}
    if audit_log.exists():
        for l in audit_log.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            rec = json.loads(l)
            audited_batches.add(int(rec["batch_idx"]))
            for k, v in rec.get("fixes", {}).items():
                llm_fixes[k] = v

    batches = [(bi, entries[i : i + batch_size]) for bi, i in enumerate(range(0, len(entries), batch_size))]
    todo_batches = [(bi, b) for bi, b in batches if bi not in audited_batches]
    print(f"Lexicon audit batches: total={len(batches)} | done={len(audited_batches)} | remaining={len(todo_batches)}", flush=True)

    lock = threading.Lock()
    stats = {"in_tok": 0, "out_tok": 0, "done": 0, "accepted_fixes": 0, "rejected_fixes": 0}
    log_f = audit_log.open("a", encoding="utf-8")

    def run_audit_batch(bi: int, chunk: List[Tuple[int, str, str]]) -> None:
        id_to_word = {idx: (w, st) for idx, w, st in chunk}
        prompt_lines = [f"{idx}\t{w}\t{st}" for idx, w, st in chunk]
        resp = http_json(
            f"{base_url.rstrip('/')}/chat/completions",
            api_key,
            payload={
                "model": model,
                "messages": [
                    {"role": "system", "content": LEXICON_AUDIT_SYSTEM},
                    {"role": "user", "content": "\n".join(prompt_lines)},
                ],
                "temperature": 0.0,
                "max_tokens": 4096,
            },
            timeout=120,
            max_retries=5,
        )
        u = resp.get("usage", {})
        txt = (resp["choices"][0]["message"].get("content") or "").strip()
        fixes_local: Dict[str, str] = {}
        rej_local = 0
        if txt.upper() != "NONE":
            for l in txt.splitlines():
                m = re.match(r"^(\d+)\s+([A-Za-z]+)$", l.strip())
                if not m:
                    continue
                idx = int(m.group(1))
                fixed = m.group(2).strip()
                if idx not in id_to_word:
                    continue
                w, old_st = id_to_word[idx]
                # Strict Negara alphabet & sanity guards (prevent truncation bugs like Senavande->Senande)
                if not fixed or any(c not in NEGARA_ALLOWED for c in fixed):
                    rej_local += 1
                    continue
                if any(dg in fixed.lower() for dg in FORBIDDEN_DIGRAPHS):
                    rej_local += 1
                    continue
                if old_st and abs(len(fixed) - len(old_st)) > max(3, int(0.45 * len(old_st))):
                    rej_local += 1
                    continue
                if fixed != old_st:
                    fixes_local[w] = fixed

        with lock:
            log_f.write(json.dumps({"batch_idx": bi, "fixes": fixes_local}, ensure_ascii=False) + "\n")
            log_f.flush()
            llm_fixes.update(fixes_local)
            stats["in_tok"] += int(u.get("prompt_tokens", 0))
            stats["out_tok"] += int(u.get("completion_tokens", 0))
            stats["done"] += 1
            stats["accepted_fixes"] += len(fixes_local)
            stats["rejected_fixes"] += rej_local
            if stats["done"] % 20 == 0 or stats["done"] == len(todo_batches):
                cost = (stats["in_tok"] * 0.075 + stats["out_tok"] * 0.30) / 1e6
                print(
                    f"[lex {stats['done']:3d}/{len(todo_batches)}] fixes={stats['accepted_fixes']} rej={stats['rejected_fixes']} cost=${cost:.3f}",
                    flush=True,
                )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_audit_batch, bi, b) for bi, b in todo_batches]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[LEX ERROR] {e}", file=sys.stderr, flush=True)
    finally:
        log_f.close()

    # Apply accepted fixes + save final verified lexicon
    for w, fixed in llm_fixes.items():
        if w in lexicon:
            lexicon[w] = fixed
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lexicon, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(lexicon)} verified stems ({len(llm_fixes)} LLM fixes + {det_fixes} deterministic fixes) -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--build-corpus", action="store_true")
    ap.add_argument("--label-ezafe", action="store_true")
    ap.add_argument("--audit-lexicon", action="store_true")
    ap.add_argument("--corpus-path", type=Path, default=OUT_ROOT / "corpus_25k.jsonl")
    ap.add_argument("--ezafe-out", type=Path, default=OUT_ROOT / "ezafe_25k.jsonl")
    ap.add_argument("--lexicon-out", type=Path, default=OUT_ROOT / "stem_lexicon_v5.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=15000)
    args = ap.parse_args()

    if args.build_corpus:
        build_corpus(args.corpus_path)
    if args.label_ezafe:
        label_ezafe(args.corpus_path, args.ezafe_out, args.base_url, args.model, batch_size=args.batch_size, workers=args.workers, limit=args.limit)
    if args.audit_lexicon:
        audit_lexicon(args.lexicon_out, args.base_url, args.model, top_k=args.top_k, workers=args.workers)


if __name__ == "__main__":
    main()
