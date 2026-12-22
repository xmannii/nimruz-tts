"""Build self-contained Kaggle and pod packages for the same pinned Mana selection."""
import argparse
import ast
import base64
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_recovery_notebook import helpers
from data import recover_mana as mana
from data.recover_neyshekar import SOURCES, entries, fingerprint

DEPENDENCIES = ["transformers==4.57.6", "tokenizers==0.22.2", "huggingface_hub==0.36.2",
                "scipy>=1.16.0", "soundfile>=0.13", "pyarrow>=15", "safetensors"]
ENV = dict(HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
           HF_XET_CHUNK_CACHE_SIZE_BYTES="0", TOKENIZERS_PARALLELISM="false",
           USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def text_key(t):
    return "".join(ch for ch in t.translate(str.maketrans("يىك", "ییک")).lower() if ch.isalnum())


def selection(raw, existing, held, seen_text):
    """Apply the audit order first, then examine the unprocessed tail of part 17."""
    if raw[17][866]["file name"] != "335-31.wav":
        raise ValueError("Unexpected part 17 boundary")
    counts = Counter(row["file name"] for part in raw.values() for row in part)
    chosen = {p: [] for p in range(17, 70)}
    for parts in (range(18, 70), [17]):
        for quality in ("HIGH", "MIDDLE"):
            for p in parts:
                for i, r in enumerate(raw[p]):
                    if (p == 17 and i < 867) or r["match quality"] != quality:
                        continue
                    if not r["transcript"] or counts[r["file name"]] != 1 or not 1.5 <= r["duration"] <= 18:
                        continue
                    row = mana.candidate(i, r)
                    t = row["text"]
                    if len(t) < 4 or not 2 <= len(t.replace(" ", "")) / row["source_seconds"] <= 28:
                        continue
                    key = text_key(t)
                    if row["id"] in existing or row["text_hash"] in held or key in seen_text:
                        continue
                    seen_text.add(key)
                    chosen[p].append(row)
    return chosen


def part_spec(rows, chosen):
    chosen = sorted(chosen, key=lambda r: r["offset"])
    bits = bytearray((len(rows) + 7) // 8)
    for row in chosen:
        i = row["offset"]
        bits[i // 8] |= 1 << (7 - i % 8)
    return dict(rows=len(rows), count=len(chosen), digest=mana.digest(chosen),
                mask=base64.b64encode(zlib.compress(bits, 9)).decode())


def refresh(folder):
    raw = {p: json.loads((folder / "parts" / f"{p:03d}.json").read_text()) for p in range(1, 70)}
    existing, seen_text = set(), set()
    for source in SOURCES:
        for r in entries(folder / "input" / f"manifest_{source}.jsonl"):
            existing.add(r["id"])
            seen_text.add(text_key(r["text"]))
    held = {r["text_hash"] for r in entries(folder / "validation_frozen.jsonl")}
    if (len(existing), len(held)) != (129116, 96):
        raise ValueError("Wrong training snapshot or validation set")
    chosen = selection(raw, existing, held, seen_text)
    audit = {(r["part"], r["id"], r["text_hash"], r["source_quality"])
             for r in entries(folder / "mana_18_69_candidates.jsonl")}
    check = {(p, r["id"], r["text_hash"], r["source_quality"])
             for p, rows in chosen.items() if p > 17 for r in rows}
    if check != audit or len(check) != 58545:
        raise ValueError("Different from the original 18–69 audit")
    specs = {str(p): part_spec(raw[p], rows) for p, rows in chosen.items()}
    counts = {}
    for q in ("HIGH", "MIDDLE"):
        rows = [r for group in chosen.values() for r in group if r["source_quality"] == q]
        counts[q] = dict(n=len(rows), hours=round(sum(r["source_seconds"] for r in rows) / 3600, 5))
    plan = dict(source=mana.REV, baseline=mana.SNAPSHOT, counts=counts, parts=specs)
    mana.PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print("Verified original candidates. Added from part 17:", len(chosen[17]), counts)


def sources():
    return {
        "data/__init__.py": "",
        "nimruz_tts/__init__.py": "",
        "nimruz_tts/textnorm.py": (ROOT / "nimruz_tts/textnorm.py").read_text(),
        "nimruz_tts/vae_encoder.py": (ROOT / "nimruz_tts/vae_encoder.py").read_text(),
        "nimruz_tts/eval_bench.py": helpers("nimruz_tts/eval_bench.py",
            "from typing import List, Tuple\nfrom nimruz_tts.textnorm import normalize_for_scoring",
            ["_edit_distance", "wer_cer"]),
        "data/extract_latents.py": helpers("data/extract_latents.py",
            "from math import gcd\nfrom typing import Dict\nimport numpy as np\nfrom scipy import signal",
            ["resample_16k", "trim_silence", "acoustic_metrics", "classify_speed"]),
        "data/recover_neyshekar.py": helpers("data/recover_neyshekar.py",
            "import json, hashlib\nimport numpy as np\nfrom scipy import signal, fft\n"
            f"ASR = 'Nimruz/Nava'\nASR_REV = {mana.ASR_REV!r}\nSNAPSHOT = {mana.SNAPSHOT!r}",
            ["fingerprint", "entries", "write_rows", "acoustics", "classify", "make_recognizer"]),
        "data/recover_mana.py": (ROOT / "data/recover_mana.py").read_text(),
        "data/mana09_plan.json": mana.PLAN.read_text(),
    }


def build():
    cells = []
    def cell(name, body, kind="code"):
        item = dict(cell_type=kind, id=name, metadata={}, source=body.strip().splitlines(keepends=True))
        if kind == "code":
            ast.parse(body)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    counts = json.loads(mana.PLAN.read_text())["counts"]
    total = sum(v["n"] for v in counts.values())
    cell("intro", f"""# Pashmak · 09 · Missing Mana narration

Run privately with **Internet on** and **one CUDA GPU**. Select **Save Version → Save & Run All**.
No Git checkout or secret is needed. This job is independent of Notebook 08.

It checks {total:,} candidates from the end of part 17 and parts 18–69 of the CC0 Mana-TTS release.
It skips parts 70–77, existing IDs, duplicate texts, frozen validation, ambiguous IDs and REJECT labels.
Both HIGH and MIDDLE are scored in a single pass. The report keeps them separate.
The source rating describes transcript alignment. Nava rechecks the words. The audio screen uses
the same pitch-independent thresholds as Notebook 08. Original HNR is diagnostic.
The VAE encodes passing candidates. Staging files are private, unapproved and excluded from training.

Each completed part has its own receipt. To resume in another session attach the previous private
output as input and set RESUME to its mana09 directory below. Keep the same notebook version.
On completion, download **pashmak_mana_09.zip** privately. No upload or paid rental is started here.""", "markdown")
    cell("settings", f'''import os, shutil, subprocess, sys, tempfile
from pathlib import Path

RESUME = None  # Optional path containing parts/ from an earlier private Notebook 09 output.
BATCH_SIZE = 16
WORKERS = 3
work = Path("/kaggle/working/mana09")
if RESUME and not work.exists():
    assert (Path(RESUME) / "parts").is_dir()
    shutil.copytree(Path(RESUME) / "parts", work / "parts")
root = Path(tempfile.mkdtemp(prefix="mana09_code_", dir="/tmp"))
assert sys.version_info >= (3, 11), "Use a Python 3.11+ GPU image"
subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Enable GPU'; print(torch.cuda.get_device_name(0))"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                *{DEPENDENCIES!r}], check=True)''')
    for name, code in sources().items():
        if name.endswith(".py"):
            ast.parse(code)
        if "'''" in code:
            raise ValueError(name)
        cell(name.replace("/", "-").replace(".", "-"),
             f"path = root / {name!r}\npath.parent.mkdir(exist_ok=True)\n"
             f"path.write_text(r'''{code}''', encoding='utf-8')")
    cell("stage", f'''env = dict(os.environ, **{ENV!r})
subprocess.run([sys.executable, "-u", "-m", "data.recover_mana", "--out", str(work),
                "--batch-size", str(BATCH_SIZE), "--workers", str(WORKERS)],
               cwd=root, env=env, check=True)''')
    cell("result", f'''import json
summary = json.loads((work / "summary.json").read_text())
assert summary["complete"] and summary["processed"] == {total} and summary["approved"] == 0
assert (work.parent / "pashmak_mana_09.zip").is_file()
print(json.dumps(summary["review_by_quality"], indent=2))
print("Download pashmak_mana_09.zip from private Outputs. Start with listening.csv. No clips were added to training.")''')
    return dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info={"name": "python"}))


def pod_files():
    exports = "\n".join(f"export {k}={v}" for k,v in ENV.items())
    return {**sources(), "requirements.txt": "\n".join(DEPENDENCIES) + "\n",
            "run.sh": f'''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
{exports}
python -c 'import sys,torch; assert sys.version_info >= (3,11) and torch.cuda.is_available(), "Use Python 3.11+ with CUDA PyTorch"; print(torch.cuda.get_device_name(0))'
python -m pip install -q --disable-pip-version-check -r requirements.txt
python -u -m data.recover_mana --out "$PWD/mana09" --batch-size "${{BATCH_SIZE:-24}}" --workers "${{WORKERS:-4}}" "$@"
''',
            "README.md": (ROOT / "scripts/mana09_pod.md").read_text()}


def package(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in pod_files().items():
            archive.writestr("mana09_runner/" + name, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-plan-from", type=Path, help="Local 08 audit folder, only for regenerating masks")
    args = parser.parse_args()
    if args.refresh_plan_from:
        refresh(args.refresh_plan_from)
    notebook = ROOT / "kaggle/09_recover_mana.ipynb"
    notebook.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    pod = ROOT / "outputs/mana09/mana09_runner.zip"
    package(pod)
    print(notebook, pod, sep="\n")
