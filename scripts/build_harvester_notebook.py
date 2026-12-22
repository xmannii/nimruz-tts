"""Build kaggle/10_studio_audio_harvester.ipynb for reusable studio-grade Persian ingestion."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEPENDENCIES = [
    "transformers==4.57.6",
    "tokenizers==0.22.2",
    "huggingface_hub==0.36.2",
    "datasets>=3.0.0",
    "scipy>=1.16.0",
    "soundfile>=0.13",
    "pyarrow>=15",
    "safetensors",
]


def build_notebook() -> dict:
    cells = []

    def add_cell(cid: str, body: str, kind: str = "code") -> None:
        item = {
            "cell_type": kind,
            "id": cid,
            "metadata": {},
            "source": body.strip().splitlines(keepends=True),
        }
        if kind == "code":
            ast.parse(body.replace("%cd ", "# %cd ").replace("!rm ", "# !rm "))
            item["execution_count"] = None
            item["outputs"] = []
        cells.append(item)

    add_cell(
        "intro",
        """# Pashmak-3 · 10 · Studio-Grade Persian Audio Harvester

Reusable Kaggle `2× T4` (or single CUDA GPU) ingestion, pitch-unbiased studio
acoustic filtering, **Nimruz/Nava** (plus optional dual-STT consensus), and
AudioVAE V2 latent staging pipeline.

- Strictly enforces `approved=False` quarantine on every output clip.
- Excludes frozen 96 validation texts and optional existing manifest duplicates.
- Outputs **`pashmak_harvester_10.zip`** containing `candidates.pt`,
  `review_queue.jsonl`, `blind/*.wav`, `listening.csv`, `listening_key.jsonl`,
  and `summary.json`.
- **Never** mix `candidates.pt` directly into training before human listening
  and license/provenance verification!""",
        kind="markdown",
    )

    add_cell(
        "config",
        '''# === USER CONFIGURATION ===
SOURCE_MODE = "fleurs_fa"   # "fleurs_fa" | "cv24_fa" | "hf_generic" | "local_dir" | "url_manifest"
MAX_HOURS = 15.0            # Stop after accumulating this many review-passed hours
BATCH_SIZE = 16
STUDIO_STRICT = True        # True = strict studio gate (SNR>=20dB, contrast>=22dB, CER<=0.08)
SECONDARY_ASR = ""          # Optional dual-STT model ID (e.g. "Reza2kn/shenava-..." or Whisper)
HF_REPO = ""                # Required only for SOURCE_MODE == "hf_generic"
HF_CONFIG = ""
HF_SPLIT = "train"
INPUT_DIR = ""              # Required only for SOURCE_MODE == "local_dir"
URL_MANIFEST = ""           # Required only for SOURCE_MODE == "url_manifest"
FROZEN_VALIDATION = ""      # Optional path to validation_frozen.jsonl
EXCLUDE_TEXTS = []          # Optional list of manifest paths to dedup against
REPO_URL = "https://github.com/xmannii/nimruz-tts.git"''',
    )

    add_cell(
        "setup",
        f'''%cd /kaggle/working
!rm -rf /kaggle/working/nimruz-tts
import os, subprocess, sys
assert sys.version_info >= (3, 11), "Use a Python 3.11+ GPU image"
subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/kaggle/working/nimruz-tts"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                *{DEPENDENCIES!r}], check=True)
subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Enable GPU!'; print(torch.cuda.get_device_name(0))"], check=True)''',
    )

    add_cell(
        "run_harvester",
        '''import os, subprocess, sys
from pathlib import Path

env = dict(
    os.environ,
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DOWNLOAD_TIMEOUT="180",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
)
out_dir = Path("/kaggle/working/harvester10")
cmd = [
    sys.executable, "-u", "-m", "data.studio_harvester",
    "--source", SOURCE_MODE,
    "--out", str(out_dir),
    "--max-hours", str(MAX_HOURS),
    "--batch-size", str(BATCH_SIZE),
    "--strict" if STUDIO_STRICT else "--no-strict",
]
if SECONDARY_ASR:
    cmd += ["--secondary-asr", SECONDARY_ASR]
if HF_REPO:
    cmd += ["--hf-repo", HF_REPO]
if HF_CONFIG:
    cmd += ["--hf-config", HF_CONFIG]
if HF_SPLIT:
    cmd += ["--hf-split", HF_SPLIT]
if INPUT_DIR:
    cmd += ["--input-dir", INPUT_DIR]
if URL_MANIFEST:
    cmd += ["--url-manifest", URL_MANIFEST]
if FROZEN_VALIDATION:
    cmd += ["--frozen-validation", FROZEN_VALIDATION]
if EXCLUDE_TEXTS:
    cmd += ["--exclude-texts", *EXCLUDE_TEXTS]

print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd="/kaggle/working/nimruz-tts", env=env, check=True)''',
    )

    add_cell(
        "verify_bundle",
        '''import json
from pathlib import Path

out_dir = Path("/kaggle/working/harvester10")
summary = json.loads((out_dir / "summary.json").read_text())
archive = out_dir.parent / "pashmak_harvester_10.zip"
assert summary["approved"] == 0, "Quarantine violation!"
assert archive.is_file(), "Missing pashmak_harvester_10.zip"
print(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"Ready for private download: {archive} ({archive.stat().st_size / 1e6:.2f} MB)")''',
    )

    return {
        "cells": cells,
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }


def main() -> None:
    out = ROOT / "kaggle/10_studio_audio_harvester.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
