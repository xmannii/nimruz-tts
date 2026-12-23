"""Build `kaggle/11_podcast_studio_ingest.ipynb` (Full-Speed Dual-T4 Parallel Studio Ingestion)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "11_podcast_studio_ingest.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def build() -> None:
    cells = [
        md_cell("""
# Pashmak Pure-Studio Podcast Ingestion — Kaggle `2× T4` Parallel Factory (`Notebook 11`)

Processes raw Persian studio podcasts at **full `2× T4` parallel speed (~20–30 hours of audio per hour)** right alongside your local RTX 3050 factory, and keeps both machines **100% synced via private Hugging Face (`xmanii/pashmak-podcast-studio`)**:
- **Zero denoising / zero source separation** (AST drops music + 70 storytelling SFX classes with `±1.5 s` guard).
- **Show-aware cross-batch speaker linking** — automatically pulls & updates `registry/speaker_registry.npz` on private HF so PC and Kaggle speaker IDs **never collide**.
- **Outputs:** Clean 48 kHz 24-bit FLACs + Nava transcripts uploaded to private HF **AND** a compact `<BATCH_NAME>_sync_pack.zip` (all CSVs + `dashboard.html` + 40 blind `listening/` clips) in `/kaggle/working/`.

### Before Running on Kaggle
1. **Accelerator:** Select **`GPU T4 x2`** (Settings → Accelerator).
2. **Internet:** Turn **ON**.
3. **Secret:** Attach your write-capable **`HF_TOKEN`** (Add-ons → Secrets → `HF_TOKEN`).
4. **Paste your URLs from Studio Scout** (click **`Queue for Kaggle` → `Copy KAGGLE_URLS`**) into **Cell 1** below, set a unique `BATCH_NAME`, and click **Run All**!
"""),
        code_cell("""
# =============================================================================
# CELL 1 — CONFIG (THE ONLY CELL YOU NEED TO EDIT!)
# =============================================================================
BATCH_NAME = "kaggle_batch01"               # Change per run: kaggle_batch01, kaggle_batch02, ...
HF_REPO = "xmanii/pashmak-podcast-studio"   # Private HF dataset repo (shared with your RTX 3050 PC)

# Paste the list copied from Studio Scout ("Kaggle Queue -> Copy KAGGLE_URLS"),
# OR add direct .mp3/.flac URLs, Archive.org item URLs (auto-expands max_files),
# or RSS feed URLs (auto-expands max_episodes):
KAGGLE_URLS = [
    # Example 1 — Studio Scout exported dict (recommended — keeps exact show/gender/license):
    # {
    #     "url": "https://archive.org/download/017_20250521/001.mp3",
    #     "show": "پادکست الف",
    #     "episode": "001",
    #     "gender": "M",
    #     "license_tier": "tier_a_owned_clean",
    #     "license_note": "https://archive.org/details/017_20250521",
    # },
    # Example 2 — Whole Archive.org item (automatically downloads up to `max_files` episodes):
    # {
    #     "url": "https://archive.org/details/017_20250521",
    #     "show": "پادکست الف",
    #     "gender": "M",
    #     "max_files": 4,
    #     "license_tier": "tier_a_owned_clean",
    # },
    # Example 3 — RSS feed (automatically downloads latest `max_episodes` episodes):
    # {
    #     "url": "https://example.com/feed.xml",
    #     "show": "my_show",
    #     "max_episodes": 3,
    #     "license_tier": "pending_review",
    # },
]

# Full-speed T4 16 GB batch sizes (zero --low-vram swapping needed on T4!)
ASR_BATCH = 16
AST_BATCH = 64
SV_BATCH = 32
MAX_CLIPS = 0           # Set to 24 for a 2-minute smoke test; 0 = full episodes
UPLOAD_TO_HF = True
"""),
        code_cell("""
# =============================================================================
# CELL 2 — SETUP REPO, PINNED DEPS, HF AUTH & FROZEN VALIDATION GUARD
# =============================================================================
import json, os, subprocess, sys
from pathlib import Path

assert KAGGLE_URLS, "Please paste at least 1 URL/item into KAGGLE_URLS in Cell 1!"

# Always reset cwd before wiping repo (Kaggle re-run invariant)
os.chdir("/kaggle/working")
!rm -rf /kaggle/working/nimruz-tts
!git clone --depth 1 https://github.com/xmannii/nimruz-tts.git /kaggle/working/nimruz-tts
os.chdir("/kaggle/working/nimruz-tts")

# Ensure ffmpeg + pinned Python packages (do NOT install macOS mlx)
!apt-get -qq update && apt-get -qq install -y ffmpeg libsndfile1 > /dev/null
!pip -q install --upgrade tokenizers==0.22.2 transformers==4.57.6 soundfile==0.13.1 "scipy>=1.16.0" huggingface-hub==0.36.2 cmudict

# Authenticate Hugging Face from Kaggle Secrets
from kaggle_secrets import UserSecretsClient
hf_token = UserSecretsClient().get_secret("HF_TOKEN").strip()
os.environ["HF_TOKEN"] = hf_token

from huggingface_hub import HfApi, login
login(token=hf_token, add_to_git_credential=False)
api = HfApi(token=hf_token)
who = api.whoami()
print("HF authenticated as:", who["name"])

# Verify GPUs
import torch
print(f"CUDA available: {torch.cuda.is_available()} | GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GiB)")

# Pull frozen 96-clip validation guard so no held-out text leaks into training
val_dir = Path("outputs/recovery_08")
val_dir.mkdir(parents=True, exist_ok=True)
api.hf_hub_download(
    repo_id="xmanii/nimruz-caramel2-latents",
    filename="validation_frozen.jsonl",
    repo_type="dataset",
    local_dir=str(val_dir),
)
print("Frozen validation guard synced:", val_dir / "validation_frozen.jsonl")

# Save queue JSON
queue_path = Path("/kaggle/working/kaggle_queue.json")
queue_path.write_text(json.dumps(KAGGLE_URLS, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved {len(KAGGLE_URLS)} queue entries -> {queue_path}")
"""),
        code_cell("""
# =============================================================================
# CELL 3 — FULL-SPEED 2x T4 PARALLEL INGESTION + PACK + PRIVATE HF SYNC
# =============================================================================
import subprocess, sys

cmd = [
    sys.executable, "-u", "scripts/kaggle_podcast_runner.py",
    "--queue", "/kaggle/working/kaggle_queue.json",
    "--batch-name", BATCH_NAME,
    "--hf-repo", HF_REPO,
    "--work-dir", "/kaggle/working/pashmak_ingest",
    "--zip-out", f"/kaggle/working/{BATCH_NAME}_sync_pack.zip",
    "--asr-batch", str(ASR_BATCH),
    "--ast-batch", str(AST_BATCH),
    "--sv-batch", str(SV_BATCH),
]
if MAX_CLIPS:
    cmd += ["--max-clips", str(MAX_CLIPS)]
if not UPLOAD_TO_HF:
    cmd += ["--no-upload"]

print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
"""),
        code_cell("""
# =============================================================================
# CELL 4 — SHOW BATCH SUMMARY & PC SYNC COMMAND
# =============================================================================
import json
from pathlib import Path

bdir = Path(f"/kaggle/working/pashmak_ingest/outputs/podcast_ingest/{BATCH_NAME}")
print("=== BATCH SUMMARY ===")
print((bdir / "summary.json").read_text(encoding="utf-8"))
print("\n=== SPEAKERS ===")
print((bdir / "speakers.json").read_text(encoding="utf-8"))
print("\n=== SYNC ON YOUR RTX 3050 PC IN 3 SECONDS ===")
print(f"python -m data.podcast_ingest sync --repo {HF_REPO} --root outputs/podcast_ingest")
print(f"\nCompact CSV + blind listening zip saved to: /kaggle/working/{BATCH_NAME}_sync_pack.zip")
"""),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
