# Pashmak Podcast Studio Ingestion Pipeline

> **Purpose:** Turn hand-picked, license-checked Persian podcast files (`>= 44.1 kHz`, `>= 128 kbps`) into clean, `48 kHz` mono 24-bit FLAC training clips + rich metadata + offline Nava Whisper transcripts + a private Hugging Face dataset, while strictly following [docs/DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md).

## Hard Invariants (For Future Agents)
1. **ZERO denoising / ZERO source separation:** Never run Sidon, Demucs, RNNoise, Adobe Podcast Enhance, or spectral gating. Music, jingles, sound effects, and overlap regions are **detected and dropped completely** — never "cleaned."
2. **Quarantine by default (`approved=false`):** Every processed clip starts with `approved: false` and `status: "review" | "hold"`. Only human ear-audit promotes clips into training manifests.
3. **Private HF datasets only:** `upload` explicitly checks `info.private == True` and refuses to push to any public repo.
4. **Keep local Mac disk lean:** `podcast-data/` and `outputs/` are gitignored. Once a batch is uploaded and verified on private HF, raw audio can be archived off the Mac.
5. **Preserve Spec §1A–§7 metadata:** Every clip keeps `speaker_id`, `gender`, `recording_id`, `clip_index`, `start_sec`, `end_sec`, `duration_sec`, `length_bucket`, `is_consecutive`, `prev_id`, `license_tier`, `denoised: false`, and full acoustic/text diagnostics.

---

## Stage-by-Stage Architecture (`data/podcast_ingest.py`)

```text
raw MP3/M4A/WAV (>=44.1kHz, >=128kbps)
  │
  ├─► 1. Decode (ffmpeg soxr precision=28 → 48 kHz mono float32; 16 kHz copy for analysis)
  │
  ├─► 2. Music & FX Gate (MIT/ast-finetuned-audioset-10-10-0.4593, 2-stage coarse→fine)
  │        • Coarse pass: 10 s windows, 8 s hop across full episode
  │        • Fine pass: 1 s grid (2 s windows) ±4 s around any suspect second
  │        • Drops music/jingles/singing plus storytelling SFX/ambience/noise (`fx >= 0.25`) with ±1.5 s guard
  │        • Cached to recordings/<slug>/timeline.jsonl (resumable!)
  │
  ├─► 3. Pause Slicing + Length-Bucket Balancing (Spec §1A)
  │        • 10 ms hop RMS + FFT-autocorrelation voicing on clean regions
  │        • Cuts strictly inside real >=250 ms silences (never mid-word)
  │        • Breath-guard: skips unvoiced leading inhales (>=180 ms) before speech onset
  │        • Dynamically targets 15% Short (1.2–3s) / 65% Core (3–11s) / 20% Long (11–18s)
  │
  ├─► 4. Speaker Identity & Purity (microsoft/wavlm-base-plus-sv)
  │        • Extracts 512-d L2-normalized speaker embedding per clip
  │        • Purity check (clips >=4s): cosine(first_half, second_half) >= 0.80
  │          → catches mid-clip speaker switches / guest jump-ins ("multi_speaker")
  │        • Hierarchical average-linkage cosine clustering per recording (thr=0.80)
  │        • Saves recordings/<slug>/centroids.npz for cross-episode speaker linking
  │
  ├─► 5. Offline Persian STT (Nimruz/Nava @ 9be99ea1, Apple MPS / CUDA)
  │        • Length-sorted batched Whisper transcription (no internet needed)
  │        • Mean token log-prob confidence + n-gram Whisper loop detector
  │        • Persian normalization (keep_harakat=True, expand_numbers=False)
  │        • Content diversity tags: word_count, has_numbers, has_question, has_latin
  │
  ├─► 6. Studio QA Gate + 48 kHz 24-bit FLAC Export
  │        • True spectral bandwidth >= 12 kHz (rejects fake upsampled 16 kHz audio)
  │        • Flat-top hard clipping check (ignores harmless MP3 MDCT float overs,
  │          which are safely attenuated to -1 dBFS on 24-bit FLAC export)
  │        • SNR proxy >= 20 dB, pitch-unbiased periodicity >= 0.78, HNR >= 0.55
  │          (safe for deep male voices, blocks echo/reverb/hiss), CPS 5.5–24.0,
  │          Persian share >= 50% (allows FA–EN code-switching!), zero frozen val leaks
  │
  └─► 7. Pack + Cross-Batch Speaker Registry + Universal Catalog & HTML Dashboard
           • Links same host across episodes AND across batches via persistent
             speaker_registry.npz (cosine >= 0.82) so unnamed speakers never collide
           • Supports single (`pegah`) or multi-speaker (`ali;sara`) manual names/genders
             in sources.csv; auto-infers M/F from median F0 (<165 Hz = M, >=165 Hz = F)
           • Recomputes verified same-speaker consecutive pairs (is_consecutive=True)
           • Generates stratified blind listening/ pack (30 review + 10 hold)
           • Auto-updates universal catalog.json + standalone dashboard.html
```

---

## How Multi-Speaker Podcasts & Guest Jump-Ins Are Handled

Multi-speaker episodes are handled at **four layers** so voices never bleed together:

1. **Within-clip speaker-switch guard (`purity < 0.80 → hold: multi_speaker`):**
   Every clip `>= 4.0 s` is split in half and embedded separately with `WavLM-SV`. If a guest jumps in mid-clip or two hosts trade lines inside one segment, the first-half vs. second-half cosine drops below `0.80` and the clip is automatically held.
2. **Per-recording speaker clustering (`cluster_speakers`, cosine `>= 0.80`):**
   Clips from Speaker A and Speaker B separate into distinct clusters (`cluster 0`, `cluster 1`, …). Clips that sit between clusters or contain brief crosstalk fail `spk_sim < 0.80` (`speaker_outlier`).
3. **Solo-host lock (`sources.csv` `speakers` column):**
   - If a recording is a **solo host** (or you only want the main host), set `speakers=pegah` (single name) in `sources.csv`. Cluster `0` gets `pod:pegah`, and any secondary cluster (guest clip, ad read, outro voice) is automatically held as `not_main_speaker`.
   - If a recording has **multiple clean speakers** (e.g. two hosts taking long solo turns), leave `speakers` blank (or semicolon-separated `host_a;host_b`). Each clean cluster becomes its own `speaker_id`, gets its own `M`/`F` gender tag, and is linked across episodes via `centroids.npz`!
4. **Honest boundary / best practice:**
   Rapid 1–2 second back-and-forth banter or simultaneous overlapping speech/laughter is **not** separated (per Spec §4, zero neural separation). Overlapping laughter is caught by AST (`fx >= 0.25`), and very short `< 4 s` clips don't run the half-split purity check — so for heavy crosstalk interviews, prefer solo monologues or long-turn podcasts and always spot-check `listening/` before approving.

---

## CLI Workflow

All commands run from the repo root using `.venv/bin/python`:

```bash
# 1. Scan a folder of raw podcasts & create/update <input>/sources.csv
#    (Optionally fill show, episode, speakers, gender, style, license_tier, license_note, skip_head_sec, skip_tail_sec)
.venv/bin/python -m data.podcast_ingest init --input podcast-data

# 2. Process episodes (resumable per recording — skips any recording with done.json)
#    Use --max-clips 24 for fast smoke tests; omit for full episodes
HF_HUB_OFFLINE=1 .venv/bin/python -m data.podcast_ingest run \
  --input podcast-data \
  --out outputs/podcast_ingest/batch01

# 3. Link speakers across episodes, infer M/F gender, check frozen val leaks,
#    build blind listening/ pack, and auto-update catalog.json + dashboard.html
HF_HUB_OFFLINE=1 .venv/bin/python -m data.podcast_ingest pack \
  --out outputs/podcast_ingest/batch01

# 4. Upload clean review clips + metadata to a PRIVATE Hugging Face dataset
.venv/bin/python -m data.podcast_ingest upload \
  --out outputs/podcast_ingest/batch01 \
  --repo xmanii/pashmak-podcast-studio

# Optional: rebuild universal catalog.json + dashboard.html from all batch dirs
.venv/bin/python -m data.podcast_ingest catalog --root outputs/podcast_ingest

# 5. Sync PC + Kaggle batches (pulls shared speaker_registry.npz, remote CSVs,
#    builds all_batches.csv / all_speakers.csv / all_clips.csv + unified dashboard.html
#    WITHOUT downloading multi-GB FLACs!)
.venv/bin/python -m data.podcast_ingest sync \
  --repo xmanii/pashmak-podcast-studio \
  --root outputs/podcast_ingest
```

---

## Parallel Kaggle `2× T4` Cloud Factory (`kaggle/11_podcast_studio_ingest.ipynb`)

Run **Kaggle `2× T4`** (~20–30 hours of raw podcasts per hour, `$0`) right alongside your RTX 3050 PC without speaker ID collisions:
1. In **Studio Scout** (`python scripts/studio_scout_app.py` → `http://127.0.0.1:8787`), select episodes and click **`Queue selected for Kaggle`** (or **`Queue suggested for Kaggle`**).
2. Click **`Kaggle Queue (N)` → `Copy KAGGLE_URLS for Cell 1`**.
3. Open [kaggle/11_podcast_studio_ingest.ipynb](../kaggle/11_podcast_studio_ingest.ipynb) on Kaggle (`GPU T4 x2`, Internet ON, Secret `HF_TOKEN`), paste `KAGGLE_URLS` into Cell 1, set a unique `BATCH_NAME` (e.g. `kaggle_batch01`), and click **Run All**.
4. Kaggle downloads directly on its gigabit link, balances files across both T4s in parallel (`--asr-batch 16 --ast-batch 64 --sv-batch 32`), pulls `registry/speaker_registry.npz` from private HF before `pack`, uploads FLACs + `clips.csv`/`speakers.csv`/`recordings.csv` + `listening/` + updated registry to private `xmanii/pashmak-podcast-studio`, and saves `/kaggle/working/<BATCH_NAME>_sync_pack.zip`.
5. Back on your RTX 3050 PC, run `python -m data.podcast_ingest sync --repo xmanii/pashmak-podcast-studio --root outputs/podcast_ingest` (3 seconds!) to merge Kaggle's registry + CSVs into your local `all_batches.csv`, `all_speakers.csv`, `all_clips.csv`, and `dashboard.html`.

---

## Output Layout & Universal Tracker

```text
outputs/podcast_ingest/
  catalog.json            # Universal ledger across ALL batches (hours, speakers, M/F, Tier-1 progress, HF status)
  dashboard.html          # Standalone offline HTML dashboard with progress bars, tables & <audio> players
  speaker_registry.npz    # Persistent cross-batch WavLM-SV speaker centroids (prevents cross-batch ID collisions)
  batch01/
    config.json           # Exact model revisions & QA thresholds used
    manifest.jsonl        # Full per-clip metadata (Spec §7 schema, approved=false)
    speakers.json         # Speaker roster for this batch (gender, median F0, sessions, share, HNR/SNR)
    summary.json          # Batch summary & Spec §1–§3 diversity audit
    listening/
      listening.csv       # Blind ear-audit sheet (30 review + 10 hold, stratified by speaker/recording)
      listening_key.jsonl # Ground-truth mapping (do not open until blind verdicts are filled)
      001.flac ...
    recordings/<slug>/
      timeline.jsonl      # Cached 1 s AST music/speech timeline
      centroids.npz       # Saved WavLM-SV cluster centroids for cross-episode linking
      clips.jsonl         # Per-recording clip diagnostics
      done.json           # Completion marker for resumability
      audio/00001.flac... # 48 kHz mono 24-bit FLAC clips (attenuated to <= -1 dBFS, zero denoising)
```

## Key Files & Tests
- **RTX 3050 PC Setup & Agent Runbook (Windows / Linux CUDA):** [docs/PC_RTX3050_DATA_AGENT.md](PC_RTX3050_DATA_AGENT.md) · [scripts/pc_data_requirements.txt](../scripts/pc_data_requirements.txt)
- Pipeline: [data/podcast_ingest.py](../data/podcast_ingest.py)
- Universal catalog & HTML dashboard: [data/podcast_catalog.py](../data/podcast_catalog.py)
- Unit tests (`12/12` passing): [tests/test_podcast_ingest.py](../tests/test_podcast_ingest.py)
- Data specification: [docs/DATA_COLLECTION_SPEC.md](DATA_COLLECTION_SPEC.md)
