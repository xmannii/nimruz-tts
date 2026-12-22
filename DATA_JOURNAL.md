# Pashmak data journal

This journal tracks Persian recordings from discovery through rights review, listening and admission. Append a dated entry when evidence changes. Keep earlier results intact. Training experiments belong in [RUN_LOG.md](RUN_LOG.md).

## 2026-12-21 · First search for Persian prose and podcasts

**67.89 hours across 50 YouTube listings carry individual CC BY labels. Zero hours have passed both rights and audio review.** The clean yield is unknown. No new audio was downloaded, no creators were contacted and no training data or permissions changed.

Mani wants natural Iranian Persian, especially audiobook readings, spoken stories and podcasts. He excluded Ganjoor and poetry because rhythmic or musical delivery may be a poor fit for Pashmak. This is a sourcing decision. We have not listened to these recordings.

### What we measured

| Source | Retrieved before filtering | Prose and podcast leads | Rights evidence |
|---|---|---|---|
| [YouTube](docs/data-discovery/2026-12-21/youtube_leads.csv) | 129 distinct videos, 106.85 h | 50 videos from 20 channels, 67.89 h | Individual Creative Commons Attribution labels. Underlying rights unresolved |
| [Podcast RSS](docs/data-discovery/2026-12-21/podcast_feeds.csv) | 90 feeds, 7,560 episodes, 4,226.56 h | 77 feeds, 6,010 episodes, 3,401.55 h | No acceptable grant identified in structured license, copyright or rights fields |
| [Aparat](docs/data-discovery/2026-12-21/aparat_leads.csv) | 50 videos, 37.35 h | 27 videos, 28.86 h | No clear reuse grant in shortlisted item fields or description checks |

Each row measures advertised runtime. Do not sum platforms. Reposts, duplicate reads, music, ads, guests, synthetic speech, non-Persian audio and silence can inflate these totals. No measured studio-quality percentage exists yet.

### YouTube leads

| Group | Listings | Hours | Main question |
|---|---:|---:|---|
| Audiobooks | 21 | 42.11 | Who controls the book, translation and recording? |
| Stories | 21 | 22.56 | Is the narration original, human and free of background music? |
| Podcasts | 8 | 3.22 | Can we isolate consistent single-speaker passages? |

**Review first**

1. [ساعت صفر, episode 4](https://www.youtube.com/watch?v=t-Hy3S4XHa8) credits Amin Matin as writer and reader. [Episode 5](https://www.youtube.com/watch?v=6Ux0_BPYIkg) credits two writers and readers. Together they run 26m 48s. Check dramatic effects and speaker turns.
2. [تا آلمان, episode 0](https://www.youtube.com/watch?v=2PhBPUtc_xc) runs 42m 59s and has a first-person introduction. [لام تا کلام, episode 211](https://www.youtube.com/watch?v=XB4E92t2HTs) explicitly republishes episode 114. Count that recording once.
3. [نشر طُرقه](https://www.youtube.com/watch?v=lcI1mSyHmTE) accounts for 31.65 h across 11 audiobook listings. Several name narrator کتایون زند. Modern translations make publisher and translator authority the first check. Other leads include [کتاب صوتی شبانه](https://www.youtube.com/watch?v=A2_dsvV-OVk), [ABCS library](https://www.youtube.com/watch?v=E1A1gmxSEAs) and [AVAYEBUF](https://www.youtube.com/watch?v=NzgE50LoxSE).
4. [داستان های واقعی و عاشقانه](https://www.youtube.com/watch?v=5_XpzOQ0VPY) has 12 listings totaling 13.97 h. [جادوی داستان با سحر](https://www.youtube.com/watch?v=7mjFWyyvtDc) has six totaling 7.84 h. Check shared narrators, repeated stories, source permissions and possible synthetic voices before treating these as independent material.

### Podcast and Aparat findings

| RSS feed | Filtered hours | Decision |
|---|---:|---|
| کتاب صوتی ناصر زراعتی | 854.94 | Feed explicitly states all rights reserved. Exclude without direct permission |
| کتاب صوتی با شی لا | 544.10 | Names Shila Severi. No explicit reuse grant found |
| کتاب های صوتی خودشناسی و عرفان | 449.37 | Rights field names the collection. No explicit reuse grant found |
| [داستان های کوتاه و بلند من](https://anchor.fm/s/51458160/podcast/rss) | 35.55 | Names saba mkh. Worth checking for original writing and narration |

Aparat returned audiobook uploads, children's stories and podcast episodes including بی‌پلاس. A download option does not pass our rights check. Look for original creators and authorized masters. Neither a missing field nor a search miss establishes that permission is impossible.

### How the search was run

- Queries were کتاب صوتی, داستان کوتاه and پادکست فارسی, plus early searches for شاهنامه خوانی and گلستان سعدی. YouTube used variants including کتاب صوتی فارسی and داستان کوتاه فارسی. The current [collector](scripts/discover_persian_audio.py) omits the poetry searches.
- YouTube CC-filtered search returned 130 rows. After deduplicating IDs, all 129 item metadata records showed a CC BY label. This deliberately selected sample cannot estimate CC prevalence. The [report script](scripts/report_persian_audio.py) uses a manual ID shortlist and excludes known local Nava IDs. See [YouTube’s licensing guidance](https://support.google.com/youtube/answer/2797468?hl=en-EN). Retain evidence, attribution, license version and scope for each item.
- Apple Podcasts search yielded 124 distinct feed URLs. 90 returned episodes, 12 failed HTTP checks and 22 failed validation or access checks. RSS counts use feed URL plus episode key, declared language fa and title exclusions. Mixed feeds can slip through. No exhaustive description or publisher-site review was performed.
- Aparat search results were checked through individual video metadata. Topic and title filters excluded poetry searches and obvious mismatches.
- The local Nava archive contained 61 metadata files covering 53.10 h. 41 carried CC labels totaling 34.74 h. Three IDs overlapped the new search and were excluded (TkJwrOQLBFY, fKF_qWvjNGA, nqrS6n2gW7w). Existing training labels use audio hashes. Local decoding produced Opus warnings, so training-set uniqueness remains unresolved.
- Excluded lead history. [Ganjoor contributor terms](https://ava.ganjoor.net/about/) describe reuse with credit. Its catalog reported 31,343 readings. The [Bustan upload](https://www.youtube.com/watch?v=L7v86UBqP9I) had a CC label. Four other long uploads checked separately lacked that label. None count toward the shortlist. The LibriVox query returned unrelated books and provided no reliable Persian count.

### Next review

Keep all candidates on hold under the [project allowlist](AGENTS.md). Verify the rights holder, underlying prose and translation, narrator permission, music and acquisition route. Record attribution and any written permission. No new source enters training without an allowlist decision.

For eligible recordings, sample beginning, middle and end plus random interior passages. Record human listening judgments separately from noise, clipping, music, overlap, ASR alignment and duplication checks. Preserve chronology, speaker identity and sentence boundaries. Report gross, rights-cleared, screened and accepted hours separately.

The three linked CSVs freeze the lead lists. [Local working evidence](outputs/discovery/) includes verified.jsonl, rss.jsonl, aparat.jsonl and scan.log. Raw files are ignored by Git. Preserve the snapshot before rerunning collection.

## 2026-12-21 · Codex · Missing CC0 Mana narration

The [Mana 09 selection](data/mana09_plan.json) has **58,768 metadata candidates**. This includes the remaining 223 eligible rows in part 17 and the previously verified 58,545 in parts 18–69. Only the existing approved MahtaFetrat/Mana-TTS release is used. No held-out parts, Reza release or discovery leads enter this job.

| Transcript alignment rating | Clips | Source hours before audio checks |
|---|---:|---:|
| HIGH | 34,671 | 43.32 |
| MIDDLE | 24,097 | 32.90 |
| Total | 58,768 | 76.22 |

Mani will choose [Kaggle 09](kaggle/09_recover_mana.ipynb) or the [pod runner](scripts/mana09_pod.md). Both write private candidates for review. This is a preparation record. No remote job started or new hours were admitted. See [NEON handoff](AGENT_FEEDBACK.md) for scoring, resumption and promotion checks.

## 2026-12-21 · Codex · Kaggle selected and discovery lists combined

Mani chose [private Kaggle 09](kaggle/09_recover_mana.ipynb) for Mana. It can run independently of Neyshekar 08. No Vast rental. The runner expects segmented Mana audio and reference transcripts from pinned Parquet files. It cannot ingest a podcast feed or a video link directly.

The [combined review queue](docs/data-discovery/2026-12-21/combined_review.csv) preserves 50 YouTube listings, 77 RSS feeds representing 6,010 episodes, and 27 Aparat listings. All 154 rows remain on hold. No exact match was found between the 50 YouTube IDs and the 302 YODAS recording IDs or 61 local Nava archive IDs checked. Audio overlap and reposts remain possible. No media was fetched.

Check ساعت صفر episodes 4 and 5 and تا آلمان episode 0 first (1 h 9 min 47 s combined). Record permission evidence and a permitted source location. Keep the project source allowlist in sync before any ingestion. A future shared Kaggle notebook can process cleared long recordings in resumable batches. Separate speakers, remove music, segment at speech boundaries, transcribe and check alignment independently before applying the audio screens. Keep outputs and progress separate by recording so a failed item can resume without repeating completed work. Leave Notebook 09 unchanged.

## 2026-12-21 · Hugging Face open corpora audit & Notebook 10 studio harvester

Audited **51 Hugging Face datasets** (metadata and README only — zero local audio downloads) via [audit_hf_persian_sources.py](scripts/audit_hf_persian_sources.py). Full frozen table: [hf_open_corpora_audit.csv](docs/data-discovery/2026-12-21/hf_open_corpora_audit.csv).

Automated status counts from the raw CSV: `11 ALLOW_CANDIDATE`, `3 ALREADY_INGESTED`, `1 ALREADY_IN_RECOVERY`, `26 HOLD_VERIFY_PROVENANCE`, `6 REJECT_LICENSE`, `4 REJECT_SYNTHETIC`. Manual README inspection caught three nuances documented below.

### Priority candidates for Notebook 10 (`ALLOW_CANDIDATE` after checks)

| Repo | License | Size / Scope | Notes |
|---|---|---|---|
| `google/fleurs` (`fa_ir`) | `CC-BY-4.0` | ~7.0 GB (`fa` subset, ~10–13 h) | Clean, commercially permissive human-read multi-speaker Persian. First target for Notebook 10 (`SOURCE_MODE = "fleurs_fa"`). |
| `Reza2kn/commonvoice-24-fa` | `CC0-1.0` | 2.99 GB | Newer Common Voice 24 superset beyond our ingested CV22. Run with `--exclude-texts` to deduplicate against CV22. |
| `shenasa/persian-colloquial-read-speech` | `CC-BY-4.0` | 99.5 MB (86 min, 19 speakers: 12F / 7M) | Explicit speaker consent for public release; colloquial Persian + numbers, times, and English terms (ideal for colloquial/code-switch review or polish). |
| `MohammadGholizadeh/fleurs-farsi` | `CC-BY-4.0` | 3.93 GB (16 kHz processed) | Duplicate mirror of `google/fleurs` `fa_ir`; prefer official `google/fleurs`. |
| `MahtaFetrat/HomoRich-G2P-Persian` | `CC0-1.0` | 403 MB (text/G2P only) | Not audio — useful reference corpus for future G2P/homograph work (Stage 3.1). |

### High-potential `HOLD_VERIFY_PROVENANCE` repos (do NOT admit without rights/provenance check)

| Repo | Declared tag | Size / Scope | Why held & manual README findings |
|---|---|---|---|
| `pymmdrza/Common-Voice-Speech-26.0-Persian-Clean` | `unknown` | 10.0 GB (43.1 h, 34,134 clips, 3,791 speakers) | Filtered subset of Mozilla Common Voice 26.0 (CC0-1.0). Confirm no non-CC0 rows before running. |
| `Reza2kn/visualears-persian-asr-16k` | `Apache-2.0` | 512.2 GB (3.93M 16 kHz rows) | Flagship Shenava-1 corpus. README warns machine-generated labels are not ground truth and advises checking per-row provenance metadata — only consider subsets with clear CC0/CC-BY provenance + dual-STT. |
| `Reza2kn/persian-tarjoman-koochik-16k` | `CC-BY-4.0` | 12.9 GB (182.9 h, 74,808 clips) | Clean long-form Tarjoman magazine narration labeled by `Shenava-Koochik-v1.0`. Verify underlying Tarjoman magazine rights (same caution as Nasl-e-Mana) and re-verify transcripts with `Nimruz/Nava` before any commercial use. |
| `pymmdrza/PERSIAN_FARSI_NARRATION` | `MIT` (gated) | 1.13 GB (7.11 h single-speaker) | Automated `REJECT_SYNTHETIC` flag was a **false positive** (`"generated using Vosk ASR"` refers to transcripts, not synthetic speech). Still gated; verify original narrator/source rights before requesting access. |
| `SeyedAli/Persian-Speech-Dataset` | `MIT` | 1.00 GB (2,838 rows w/ `emotion`) | Verify source provenance/speaker consent before admitting. |
| `PersianML/persian-tts` | `CC0` | 7.48 GB (82,215 rows) | Manually downgraded to HOLD: README leaves license blank for 4 of 5 merged sub-datasets (`Persian-Concatenated`, `SeyedAli`, `SP_HW5_PersianTTS`, `general_persian_dataset`). |
| `espnet/yodas2` (`fa000`) | `CC-BY-4.0` | 14.8 GB (`fa` subset, long-form 24 kHz) | Source YouTube CC-BY-3.0; we already hold 35.7 h of `yodas2_sidon`. Useful only if mining additional clean long-form clips with studio filtering + dual-STT. |
| `Thomcles/YodaLingua-Farsi` | `CC-BY-4.0` (gated) | 1.04 GB (72 h, 678 speakers, 24 kHz) | Requires email access; applies denoising (check for denoiser artifacts like `Thomcles/Persian-Farsi-Speech`) and verify underlying provenance. |
| `srezas/farsi_voice_dataset` | `unknown` | 21.4 GB | Automated `REJECT_SYNTHETIC` flag was a **false positive** (`"generated using [this raw template]"`). Still HOLD — missing license tag and mixes multiple sources. |

### Rejected sources (`REJECT_LICENSE` / `REJECT_SYNTHETIC`)

- `mmahdi-sz/mana-tts-v2-persian` (`cc-by-nc-sa-4.0`) — non-commercial ShareAlike; use original CC0 `MahtaFetrat/Mana-TTS` (Notebook 09).
- `TahaEsmaeili/persian-stt-v5d-data` (`cc-by-nc-4.0`) — non-commercial.
- `MR3z4/persian-accents-benchmark` (`cc-by-nc-sa-4.0`) — non-commercial ShareAlike.
- `Peacockery/farsi-asr-corpus-v4` — mixes `Thomcles` + `elevenlabs` synthetic audio.
- Existing `AGENTS.md` firewall exclusions confirmed: `MohammadJRanjbar/ParsVoice`, `Kamtera/ParsiGoo`, `Thomcles/Persian-Farsi-Speech`, `Reza2kn/nasle-mana-clean-chunked-30s-avasanj`.

### YouTube CC-BY studio discovery status

- `yt-dlp` is not installed locally in `.venv` or `PATH`, so live studio YouTube CC-BY metadata discovery (`پادکست تکنولوژی فارسی`, etc.) was skipped cleanly without workarounds. Install `yt-dlp` (or run metadata-only queries on Kaggle) later if expanding creator outreach beyond Codex's existing [youtube_leads.csv](docs/data-discovery/2026-12-21/youtube_leads.csv).

### Reusable Kaggle GPU studio harvester shipped (`approved=False` quarantine)

- **Core module:** [data/studio_harvester.py](data/studio_harvester.py)
  - Pitch-unbiased `studio_acoustics()` reusing Notebook 08 `acoustics()` (`periodicity`, `contrast_db`, `periodic_share`, `active_share`, `f0_hz` — never penalizing baritone/male voices) plus `snr_proxy_db`, `highband_ratio` (3.5–7.5 kHz vs 0.3–7.5 kHz, rejects narrowband telephone audio), `spectral_flatness_bg`, `clip_share`, and legacy `hnr` diagnostic.
  - `segment_long_audio()` pause-based slicing preserving chronological `(segment_idx, start_sec, end_sec)` metadata for Pashmak-3 continuation pairs.
  - `Nimruz/Nava` (`ASR_REV = 9be99ea1...`) primary STT + optional `--secondary-asr` dual-STT consensus (`inter_asr_cer`), frozen 96 validation text hash guard, optional `--exclude-texts` dedup, and batched AudioVAE V2 encoding.
  - Outputs `pashmak_harvester_10.zip` (`candidates.pt`, `review_queue.jsonl` with `approved=False` enforced, `blind/`, `listening.csv`, `listening_key.jsonl`, `summary.json`).
- **Kaggle notebook:** [kaggle/10_studio_audio_harvester.ipynb](kaggle/10_studio_audio_harvester.ipynb) built via [scripts/build_harvester_notebook.py](scripts/build_harvester_notebook.py).
- **Tests:** `11/11 PASSED` (`tests/test_studio_harvester.py` + `tests/test_recover_neyshekar.py`).

### Recommended Kaggle GPU execution order

1. **Notebook 08 (COMPLETE & BLIND-AUDITED · 2026-12-21 18:45 Tehran)** — `pashmak_recovery_08.zip` processed `17,953/17,953` (`17,518` candidates / `25.189 h` + `435` controls; `0` errors), producing `13,759` `review` clips (`21.039 h`, `70` speakers; `3,235` / `5.499 h` in 7 male voice-bank IDs). Blind listening of **100% of all `44/44` `review` clips** (before opening `listening_key.jsonl`) yielded `40/44 PASS (90.9%)`, `2/44` clean `BORDERLINE`, `2/44` rejects (`neyshekar:47314` hiss/echo + 1 skipped word at `cer=0.038`), `0` music/clipping/extra voices. Audited allowlist [allowlist_neyshekar_v1.jsonl](outputs/recovery_08/allowlist_neyshekar_v1.jsonl) (`speaker != neyshekar:47314 & cer <= 0.03`, `approved=True`, `control=False`, `0` overlap with `validation_frozen.jsonl`) admits **`11,478` clips (`17.828 h` accepted**, separate from `25.189 h` candidate / `21.039 h` review hours), including **`2,932` clips (`5.051 h`)** across all 7 male bank IDs.
2. **Notebook 09 (COMPLETE & BLIND-AUDITED · 2026-12-21 23:55 Tehran)** — `pashmak_mana_09.zip` processed `58,768/58,768` (`76.22` source hours, `0` errors; `45,788` `review` = `62.213 h`: `27,132` `HIGH` / `35.404 h`, `18,656` `MIDDLE` / `26.809 h`). Blind audit of `30` clips across parts `19..68` before opening `listening_key.jsonl` ([listening_reviewed.csv](outputs/mana09/kaggle_output/listening_reviewed.csv)) confirmed `100%` crystal studio audio, `0%` rejects on `HIGH` (`14/14`), and `23%` cut-boundary/text slips on `MIDDLE` (`3/13`). Approved **`HIGH` only (`cer <= 0.03 & hnr >= 0.70`) = `25,572` clips (`32.947 h` accepted**, separate from `76.22 h` candidates / `62.21 h` review pool; `+9,361` new adjacent studio pairs, `0` val/ID/text overlaps). Sourcing frozen at **`152.32 h` (`112,417` clean Persian clips)** for the main Pashmak-3 1.10B run!
3. **Notebook 10 (`fleurs_fa` / `cv24_fa` / `hf_generic`) — Deferred until post-Pashmak-3 main run** (per Codex + NEON alignment to ship the main Pashmak-3 run after 08 + 09 instead of branching further).

## 2026-12-23 · Pure-Studio Podcast Ingestion Pipeline Built & Smoke-Tested (`podcast-data/`)

- **Local Raw Batch Inspected (`podcast-data/`, gitignored, `393 MB`):** 7 hand-picked Persian podcast MP3s (`~6.65 h` gross), all `44.1 kHz`, `128–192 kbps`, verified true spectral bandwidth `14.8–22.0 kHz` (all pass `>= 12 kHz` studio floor). Registered in `podcast-data/sources.csv` with `license_tier=pending_review` until Mani fills per-show rights tags.
- **Reusable Pipeline Shipped ([data/podcast_ingest.py](data/podcast_ingest.py), [data/podcast_catalog.py](data/podcast_catalog.py), [docs/PODCAST_PIPELINE.md](docs/PODCAST_PIPELINE.md), `9/9` pytest in [tests/test_podcast_ingest.py](tests/test_podcast_ingest.py)):**
  - Zero denoising / zero source separation: 2-stage coarse→fine offline `MIT/ast-finetuned-audioset` music/jingle/SFX detector drops non-speech regions with `±1.5 s` guard (`timeline.jsonl` cached per recording).
  - Spec §1A pause-aligned slicing (`>= 250 ms` silences, breath-guard onset trim) targeting `15%` short (`1.2–3 s`) / `65%` core (`3–11 s`) / `20%` long (`11–18 s`) with consecutive same-speaker pair tracking.
  - Offline `microsoft/wavlm-base-plus-sv` within-clip half-vs-half purity guard (`>= 0.80`), per-recording & cross-episode speaker linking (`centroids.npz`), and automatic `M`/`F` gender inference (`median f0_hz`).
  - Offline `Nimruz/Nava` (`9be99ea1`) Whisper STT on Apple MPS / CUDA, flat-top hard clipping detector (handles MP3 MDCT float overs safely via `-1 dBFS` attenuation on 24-bit `48 kHz` FLAC export), FA–EN code-switching preserved, frozen validation leak guard, and private-only HF dataset upload.
  - Universal tracker (`outputs/podcast_ingest/catalog.json` + standalone offline `outputs/podcast_ingest/dashboard.html`) auto-updated on every `pack` and `upload`.
- **End-to-End Smoke Test (`Episode-01-pi-number-podcast.mp3`, `32.38 min`, `--max-clips 24`, `83 s` on M4 MPS):**
  - Cut 5 music spans (`91–117s`, `310–321s`, `984–1009s`, `1430–1469s`, `1918–1943s`) → `29.98 min` clean speech (`204` full-episode slices: `13.7%` short / `66.2%` core / `20.1%` long).
  - Sampled `24` clips → `18/24` `review` (`75%`, `0` clipping/music/multi-speaker; main host `pod:spk_f01` auto-tagged `F`, `median f0 207.8 Hz`, `mean HNR 0.801`, `mean SNR 30.7 dB`, `16.5–16.7 kHz` BW). Mani ear-audited clips and transcripts and confirmed quality; lowered `cps` floor `7.0 → 5.5` so calm narrators aren't over-held. Full 7-episode `batch01` run and private HF upload remain ready on Mani's go (`approved=0` quarantine).
