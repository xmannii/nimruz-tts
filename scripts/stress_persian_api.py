"""Render the 57-prompt Persian stress set on a local server, with resumable WAVs.

Run from the repo root. Use a new destination for each checkpoint or server
configuration. The server model name alone does not identify the weights.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

SUITE = Path(__file__).resolve().parents[1] / "eval/prompts_fa_stress_57.jsonl"


def controls(rows: list[dict], seed: int) -> list[dict]:
    """Reproduce the long-form, seed and spoken-input controls separately."""
    sys.path.insert(0, str(SUITE.parents[1]))
    from nimruz_tts.api.frontend import split_text_chunks

    passage = next(row["text"] for row in rows if row["id"] == "long")
    parts = split_text_chunks(passage, 135)
    if len(parts) != 6 or "لپ‌تاپم" not in parts[4]:
        raise ValueError("Chunking changed. Review the control boundaries before comparing.")
    anchor = "امروز صبح وقتی از خواب بیدار شدم، پنجره را باز کردم و به صدای باران گوش دادم."
    repeat = " ".join([anchor, parts[1], parts[2], anchor])
    cases = [(f"part{i}", t, seed + i) for i, t in enumerate(parts)]
    cases.extend([
        ("part4_seed42", parts[4], 42),
        ("repeat42", repeat, 42),
        ("repeat97", repeat, 97),
        ("spoken_homograph_07", "عِلمِ پزشکی با عَلَمِ عزاداری تفاوت دارد.", seed),
        ("spoken_symbols_04", "هزینه اشتراک Pro برابر با نوزده دلار و نود و نه سنت در ماه است.", seed),
        ("spoken_symbols_07", "عبارت ایکس به علاوه‌ی وای مساوی با ده را در نظر بگیرید.", seed),
    ])
    return [dict(id=n, category="control", text=t, tone="normal", seed=s) for n, t, s in cases]


def render(url: str, out: Path, body: dict) -> dict:
    wav = out.with_suffix(".wav")
    metadata = out.with_suffix(".json")
    if wav.exists():
        data = json.loads(metadata.read_text())
        if data["request"] != body:
            raise ValueError(f"Different request at {out}. Choose a new output folder.")
        raw = wav.read_bytes()
    else:
        request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(request, timeout=600) as response:
            raw = response.read()
            headers = {k.lower(): v for k, v in response.headers.items() if k.lower().startswith("x-")}
        data = dict(request=body, headers=headers, elapsed=time.monotonic() - start)
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if sr != 48000 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or not audio.any():
        raise ValueError(f"Invalid 48 kHz mono response for {out}")
    if not wav.exists():
        metadata.write_text(json.dumps(data, ensure_ascii=False))
        tmp = wav.with_suffix(".wav.partial")
        tmp.write_bytes(raw)
        tmp.replace(wav)
    return dict(duration_s=len(audio) / sr, peak=float(np.abs(audio).max()), **data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--voice", default="mana")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--best-of", type=int, default=2)
    parser.add_argument("--ids", nargs="+", help="Only render these prompt IDs")
    parser.add_argument("--controls", action="store_true", help="Run the 12 controls instead of the main set")
    parser.add_argument("--offline", action="store_true", help="Validate cached files only")
    args = parser.parse_args()
    rows = [json.loads(line) for line in SUITE.read_text().splitlines()]
    if args.controls:
        rows = controls(rows, args.seed)
    unknown = set(args.ids or []) - {row["id"] for row in rows}
    if unknown:
        parser.error(f"Unknown IDs {unknown}")
    rows = [row for row in rows if not args.ids or row["id"] in args.ids]
    args.output.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    if not args.offline:
        with urlopen(base + "/health", timeout=10) as response:
            health = json.load(response)
        if not health.get("ready") or health.get("backend") == "mock":
            raise RuntimeError(health)
        health_path = args.output / "health.json"
        if health_path.exists() and json.loads(health_path.read_text()) != health:
            raise ValueError("Server health metadata changed. Choose a new output folder.")
        health_path.write_text(json.dumps(health))
    results = []
    for row in rows:
        target = args.output / row["id"]
        if args.offline and not target.with_suffix(".wav").exists():
            raise FileNotFoundError(target)
        body = dict(input=row["text"], voice=args.voice, seed=row.get("seed", args.seed), tone=row["tone"],
                    steps=args.steps, best_of=args.best_of, response_format="wav")
        result = render(base + "/v1/audio/speech", target, body)
        print(row["id"], round(result["duration_s"], 2), flush=True)
        results.append({**row, **result})
    if not args.ids:
        filename = "controls.jsonl" if args.controls else "renders.jsonl"
        (args.output / filename).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
        )


if __name__ == "__main__":
    main()
