"""Restore strictly word-exact Persian punctuation (، . ؟ !) on podcast_studio transcripts via Tars DeepSeek.

Used strictly in hybrid fusion with Wav2Vec2 acoustic pause alignment (``data/audio_pause_align.py``):
- DeepSeek supplies sentence-boundary & intonation types (``.``, ``؟``, ``!``) and grammatical clause commas (``،``).
- At extraction time, ``data/audio_pause_align.py`` verifies every comma/period against the actual FLAC silence
  duration so zero fake pauses are ever taught to the TTS model.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scripts.g2p_v5_teacher import DEFAULT_BASE_URL, http_json, load_api_key

ALLOWED_PUNCT = {"،", ".", "؟", "!"}
_STRIP_PUNCT_RE = re.compile(r"[،,؛;:.؟?!…«»\"'()\[\]—–\-]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،.؟!])")

SYSTEM_PROMPT = """شما یک ویراستار حرفه‌ای متن فارسی محاوره‌ای (پادکست) هستید.
وظیفه: فقط و فقط نشانه‌های سجاوندی استاندارد فارسی (، و . و ؟ و !) را به جمله‌های فارسی اضافه کنید.

قوانین بسیار سخت‌گیرانه:
1. هیچ کلمه‌ای را تغییر ندهید، حذف نکنید، اضافه نکنید، و املا یا نیم‌فاصله هیچ کلمه‌ای را عوض نکنید! کلمات باید ۱۰۰٪ عین ورودی باشند.
2. فقط از این ۴ نشانه استفاده کنید:
   - «.» در پایان جمله خبری (حتی اگر در وسط یک خط دو جمله باشد!)
   - «؟» در پایان جمله پرسشی (چه با کلمه پرسشی چه لحنی)
   - «!» در پایان جمله تعجبی/احساسی
   - «،» در مرز بندهای مهم یا پس از قیدهای شروع (مثل «راستش،»، «در واقع،»، «البته،»)
3. اگر جمله در پایان خط ناتمام است (مثلاً به «و»، «که»، «اما»، «ولی»، «به» ختم می‌شود)، در پایانش نقطه نگذارید.
4. خروجی را دقیقاً با همان شماره‌گذاری (1|متن) و بدون هیچ توضیح اضافه برگردانید."""


def _clean_words(text: str) -> List[str]:
    cleaned = _STRIP_PUNCT_RE.sub("", text)
    return [w for w in cleaned.split() if w]


def extract_punct_after_word(raw_text: str, punct_text: str) -> Optional[Dict[str, str]]:
    """Verify 100% exact word match and return ``{str(word_idx): punct_char}``."""
    raw_words = raw_text.strip().split()
    norm_punct = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", punct_text.strip())
    norm_punct = norm_punct.replace(",", "،").replace("?", "؟").replace("؛", "،")
    p_tokens = norm_punct.split()

    raw_clean = _clean_words(raw_text)
    p_clean = _clean_words(norm_punct)
    if len(raw_words) != len(p_tokens) or raw_clean != p_clean:
        return None

    marks: Dict[str, str] = {}
    for idx, (rw, pw) in enumerate(zip(raw_words, p_tokens)):
        # Verify base word identity after stripping trailing allowed punctuation
        base = pw.rstrip("،.؟!")
        if _STRIP_PUNCT_RE.sub("", rw) != _STRIP_PUNCT_RE.sub("", base):
            return None
        trail = pw[len(base) :]
        if trail:
            # Prefer terminal punctuation if multiple stacked (e.g. "؟!") -> "؟"
            chosen = None
            for ch in ("؟", "!", ".", "،"):
                if ch in trail:
                    chosen = ch
                    break
            if chosen is not None:
                marks[str(idx)] = chosen
    return marks


def punctuate_batch(
    batch: List[Tuple[str, str]],
    *,
    api_key: str,
    model: str = "deepseek-v4.1-flash-1214",
) -> Tuple[List[dict], dict]:
    lines = [f"{i + 1}|{txt}" for i, (_, txt) in enumerate(batch)]
    user_msg = "\n".join(lines)
    resp = http_json(
        f"{DEFAULT_BASE_URL}/chat/completions",
        api_key=api_key,
        payload={
            "model": model,
            "temperature": 0.0,
            "max_tokens": 12288,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=180,
    )
    content = str(resp["choices"][0]["message"].get("content") or "")
    usage = resp.get("usage") or {}
    parsed: Dict[int, str] = {}
    for ln in content.splitlines():
        ln = ln.strip()
        if not ln or "|" not in ln:
            continue
        left, right = ln.split("|", 1)
        left = left.strip().lstrip("-*•").strip()
        if left.isdigit():
            parsed[int(left) - 1] = right.strip()

    results: List[dict] = []
    for idx, (cid, raw) in enumerate(batch):
        cand = parsed.get(idx)
        marks = extract_punct_after_word(raw, cand) if cand else None
        if marks is not None:
            results.append({"id": cid, "text": raw, "punct_text": cand, "marks": marks, "ok": True})
        else:
            results.append({"id": cid, "text": raw, "punct_text": cand or "", "marks": {}, "ok": False})
    return results, usage


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore word-exact Persian punctuation on podcast_studio via Tars DeepSeek")
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest_podcast_studio.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke test")
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional private HF dataset repo to upload final JSONL")
    args = parser.parse_args()

    api_key = load_api_key()

    rows: List[Tuple[str, str]] = []
    with args.manifest.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = str(r.get("text") or "").strip()
            if txt:
                rows.append((str(r["id"]), txt))
    if args.limit > 0:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("ok"):
                        done_ids.add(rec["id"])

    todo = [(cid, txt) for cid, txt in rows if cid not in done_ids]
    print(f"[punct] Total={len(rows):,} | already_ok={len(done_ids):,} | todo={len(todo):,}", flush=True)
    if not todo:
        return

    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    t0 = time.monotonic()
    in_tok = 0
    out_tok = 0
    ok_cnt = 0
    fail_cnt = 0
    completed = 0

    with args.out.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(punctuate_batch, b, api_key=api_key, model=args.model) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    res_list, usage = fut.result()
                except Exception as exc:
                    print(f"[punct] batch error: {exc}", flush=True)
                    continue
                in_tok += int(usage.get("prompt_tokens", 0))
                out_tok += int(usage.get("completion_tokens", 0))
                for rec in res_list:
                    if rec["ok"]:
                        ok_cnt += 1
                    else:
                        fail_cnt += 1
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(batches):
                    cost = (in_tok * 0.075 + out_tok * 0.30) / 1e6
                    elapsed = time.monotonic() - t0
                    rate = (ok_cnt + fail_cnt) / max(elapsed, 1e-6)
                    print(
                        f"  [{completed:4d}/{len(batches)}] ok={ok_cnt:,} fail={fail_cnt:,} "
                        f"({100 * ok_cnt / max(ok_cnt + fail_cnt, 1):.1f}%) | {rate:.1f} rows/s | est=${cost:.3f}",
                        flush=True,
                    )

    cost = (in_tok * 0.075 + out_tok * 0.30) / 1e6
    print(f"[punct] Finished: ok={ok_cnt:,}, fail={fail_cnt:,}, in={in_tok:,}, out={out_tok:,}, est=${cost:.3f}", flush=True)

    if args.push_to_hub and args.limit == 0:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        if not api.dataset_info(args.push_to_hub).private:
            raise RuntimeError("Refusing to push podcast transcripts to a public repo")
        api.upload_file(
            path_or_fileobj=str(args.out),
            path_in_repo=args.out.name,
            repo_id=args.push_to_hub,
            repo_type="dataset",
            commit_message=f"Upload DeepSeek word-exact punctuation map ({ok_cnt + len(done_ids)} ok)",
        )
        print(f"[hub] Uploaded {args.out.name} to {args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
