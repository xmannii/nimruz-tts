# RTX 3050 PC Setup & Data-Prep Agent Runbook

> **Audience:** Coding agents (Codex / Antigravity / Claude Code) or Mani setting up a Windows or Linux/WSL2 PC with an **NVIDIA RTX 3050 (6 GB or 8 GB VRAM)** strictly for **pure-studio Persian data preparation** (`data/podcast_ingest.py` + `data/podcast_catalog.py`).
>
> Read [docs/DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md) and [docs/PODCAST_PIPELINE.md](PODCAST_PIPELINE.md) for the full quality rules and architecture.

---

## 0. Hard Rules (NEVER Violate)
1. **DO NOT run `uv sync` or `pip install -e .` on Windows/Linux:** `pyproject.toml` pins macOS-only `mlx==0.32.5` (for Mani's Apple M4). Use `scripts/pc_data_requirements.txt` + CUDA PyTorch instead (Step 2 below).
2. **ZERO denoising / ZERO source separation:** Never run Sidon, Demucs, RNNoise, Adobe Podcast Enhance, or spectral gating on audio. Music, jingles, SFX, and overlaps are detected by AST and dropped completely.
3. **Quarantine by default (`approved=false`):** Every processed clip starts as `status: "review" | "hold"` with `approved: false`. Never auto-promote clips to training without human ear-audit of `listening/`.
4. **Private Hugging Face repos ONLY:** Never upload raw audio or clips to a public repo. Target private repo: `xmanii/pashmak-podcast-studio` (or another explicitly private `xmanii/...` dataset; `podcast_ingest upload` refuses public repos).
5. **Commercial License Firewall (`license_tier`):** Never mix unverified web audio (`pending_review` / `tier_b_eval_or_research_only`) with `tier_a_owned_clean`. Forbidden sources: `ParsVoice`, `ShEMO`, `filimo`, `yt_persets`, `Thomcles/Persian-Farsi-Speech`, `Kamtera/ParsiGoo`.
6. **Do NOT commit audio or outputs to Git:** `podcast-data/`, `outputs/`, `recordings/`, `*.wav`, `*.flac` are gitignored.

---

## 1. Prerequisites Check (Agent Runs First)

Verify Python 3.12+, `git`, `ffmpeg` + `ffprobe`, and NVIDIA CUDA driver:

```bash
# Linux / WSL2 / Git Bash:
nvidia-smi
python3 --version          # need >= 3.12 (or `py -3.12 --version` on Windows PowerShell)
ffmpeg -version | head -n 1
ffprobe -version | head -n 1
git --version
```

If `ffmpeg` is missing:
- **Windows (PowerShell):** `winget install Gyan.FFmpeg` (then open a new terminal so `ffmpeg` & `ffprobe` are on `PATH`).
- **Ubuntu / WSL2:** `sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1`.

---

## 2. Clone & Install Environment (CUDA RTX 3050 — No `mlx`!)

```bash
git clone https://github.com/xmannii/nimruz-tts.git
cd nimruz-tts
```

### Option A — Windows PowerShell
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1. Install CUDA PyTorch (cu124 works on RTX 3050 with CUDA 12.x+ driver)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install exact pinned data-pipeline dependencies (no macOS mlx)
pip install -r scripts\pc_data_requirements.txt
```

### Option B — Linux / WSL2
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r scripts/pc_data_requirements.txt
```

### Verify Setup (Must ALL Pass Before Running Any Audio!)
```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2) if torch.cuda.is_available() else 0, 'GB')"
pytest tests/test_podcast_ingest.py -v
```
Expected: `cuda: True NVIDIA GeForce RTX 3050 ...` and **`12 passed`**.

---

## 3. Authenticate Hugging Face & Sync Frozen Validation Guard

Log in with Mani's `xmanii` Hugging Face token (write-capable for private uploads):

```bash
hf auth login
hf auth whoami   # verify: xmanii
```

Pull the `96`-clip frozen held-out validation list so `podcast_ingest pack` blocks any accidental text leak into training:

```bash
mkdir -p outputs/recovery_08
hf download xmanii/nimruz-caramel2-latents validation_frozen.jsonl \
  --repo-type dataset \
  --local-dir outputs/recovery_08
```

*(Optional, recommended before first batch):* Pre-cache the 3 pinned analysis models once (~4 GB total in `~/.cache/huggingface`):
- `MIT/ast-finetuned-audioset-10-10-0.4593` (`f826b80d`)
- `microsoft/wavlm-base-plus-sv` (`feb593a6`)
- `Nimruz/Nava` (`9be99ea1`)

They also auto-download automatically on the first `podcast_ingest run` (just omit `HF_HUB_OFFLINE=1` on the very first run, then use `HF_HUB_OFFLINE=1` afterward).

---

## 4. RTX 3050 VRAM Settings (`6 GB` vs `8 GB`)

`data/podcast_ingest.py` **automatically detects GPUs with `<= 8.5 GB` VRAM** and enables `--low-vram` mode:
- Only ONE model (`AST` → `WavLM-SV` → `Nava Whisper FP16`) sits on GPU at a time; the others offload to system RAM with `torch.cuda.empty_cache()` between stages (~0.3 s overhead/episode).
- Peak VRAM stays around **`~3.8 – 4.8 GB`** instead of `~6.8 GB`.

Recommended `--asr-batch` by RTX 3050 variant:
- **RTX 3050 8 GB (Desktop):** `--asr-batch 4`
- **RTX 3050 6 GB (Laptop / Desktop):** `--asr-batch 2` (or `--asr-batch 1` if other apps share VRAM)

---

## 5. Standard Batch Workflow (Repeat for Every Batch `batch01`, `batch02`, …)

0. **(Optional) Launch Interactive Studio Scout Web UI (`http://127.0.0.1:8787`):**
   ```bash
   python scripts/studio_scout_app.py
   ```
   Opens a local dark browser UI to scan Archive.org CC-BY/CC0/PD & Persian RSS feeds, paste any RSS/MP3 URL, auto-run a **20-second middle-sample Studio QA check** (48 kHz bandwidth, periodicity, HNR, SNR, M/F gender + inline `<audio>` player), suggest a small spec-sized set instead of the whole show, copy a Persian creator license outreach email, and **save chosen files into `podcast-data/scout/`** (auto-registering in `sources.csv`).

1. **Drop raw studio audio** (`>= 44.1 kHz`, `>= 128 kbps`, dry solo/clean podcasts or `48 kHz` WAV recordings) into `podcast-data/` (or `podcast-data/batch02/`).

2. **Initialize / update `sources.csv`:**
   ```bash
   python -m data.podcast_ingest init --input podcast-data
   ```
   Fill in `podcast-data/sources.csv` before packing:
   - `show`, `episode`, `style` (`conversational` / `narration` / `expressive` / `tech_numbers` / `assistant`)
   - `speakers`: leave blank for auto-clustering + cross-batch linking, OR set single name (`pegah`, holds all other clusters as `not_main_speaker`), OR semicolon-separated (`ali;sara`)
   - `gender`: blank = auto F0 (`< 165 Hz` M / `>= 165 Hz` F), or explicit `M` / `F` / `M;F`
   - `license_tier`: `tier_a_owned_clean` | `tier_b_eval_or_research_only` | `pending_review`
   - `license_note`: exact source/permission note

3. **Run full ingestion (resumable per recording via `done.json` + cached `timeline.jsonl`):**
   ```bash
   # Smoke test first (fast 24 clips on 1 episode):
   python -m data.podcast_ingest run \
     --input podcast-data \
     --out outputs/podcast_ingest/smoke01 \
     --files Episode-01-pi-number-podcast.mp3 \
     --asr-batch 4 \
     --max-clips 24

   # Full batch (use --asr-batch 2 on 6 GB RTX 3050, --asr-batch 4 on 8 GB):
   python -m data.podcast_ingest run \
     --input podcast-data \
     --out outputs/podcast_ingest/batch01 \
     --asr-batch 4
   ```

4. **Pack, link speakers across episodes & batches, generate blind `listening/` pack + HTML dashboard:**
   ```bash
   python -m data.podcast_ingest pack \
     --out outputs/podcast_ingest/batch01
   ```
   - Automatically updates `outputs/podcast_ingest/speaker_registry.npz` (cross-batch speaker IDs, zero collisions!), `outputs/podcast_ingest/catalog.json`, and `outputs/podcast_ingest/dashboard.html`.
   - **Important:** Delete any smoke-test folder (`outputs/podcast_ingest/smoke01`) before running `catalog --root outputs/podcast_ingest` so smoke clips aren't double-counted.

5. **Human Ear-Audit BEFORE Promoting:**
   - Open `outputs/podcast_ingest/dashboard.html` in a browser to check hours, M/F balance, length buckets (`15% / 65% / 20%`), hold reasons, and spot-check audio.
   - Listen blind to `outputs/podcast_ingest/batch01/listening/001.flac..040.flac` and fill `listening.csv` (`PASS / BORDER / REJECT`) before opening `listening_key.jsonl`.

6. **Upload Clean Review Clips to Private Hugging Face Dataset:**
   ```bash
   python -m data.podcast_ingest upload \
     --out outputs/podcast_ingest/batch01 \
     --repo xmanii/pashmak-podcast-studio
   ```
   - Uploads strictly to a **private** repo (aborts if public), writes `data/<batch>/metadata.jsonl` with POSIX paths, cleans `_hf_stage/` automatically, and marks the batch uploaded in `catalog.json` + `dashboard.html`.
   - Once verified on private HF, raw MP3s can be archived off disk.

---

## 6. Syncing Between the RTX 3050 PC and the Mac
- **Code & docs:** Sync via Git (`git pull` before starting; push only code/docs — never audio/outputs).
- **Audio & manifests:** Sync via private Hugging Face (`xmanii/pashmak-podcast-studio`).
- **Speaker continuity across machines:** If you ever move `pack` between Mac and PC, copy `outputs/podcast_ingest/speaker_registry.npz` (tiny, a few KB) so auto speaker IDs (`pod:spk_f01`, `pod:spk_m01`, …) stay globally consistent across all batches!
- **Next step after Tier-1 studio target (`25–40 h` across `15–30` speakers, blind-audited & rights-cleared):** Run `data/extract_latents.py` (AudioVAE V2) on GPU to produce clean `48 kHz` latent shards for Pashmak-4 (100% pure studio, zero Sidon/web audio, LoRA-only acoustic).
