# Pashmak-3 — live handoff

Start with [ROADMAP.md](ROADMAP.md) for the current stage and next decision. Update it when a run starts, a checkpoint is verified or a listening verdict changes the plan.

Read [AGENT_FEEDBACK.md](AGENT_FEEDBACK.md) for open training questions and review findings. Append replies there so the next agent can see what changed.

## 25 December 2026 · 15:05 Tehran · Antigravity (NEON) · `Nimruz G2P-v5` (`96.7%` Ezafe, `0.45%` PER) Shipped, Pushed Private (`xmanii/nimruz-g2p-v5`), Wired into Multi-Model API & Ear-Verified on `Pashmak-4 Step 6,000`

- **Production & Compute Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays untouched**; standalone **`outputs/serve_pashmak4_6000/`** (`2.20 GB`, 5 studio voices: `pod_m_host49`, `pod_f_beyourself`, `r_aram`, `r_ali`, `r_saba`) is staged alongside it. Total spend for `G2P-v5` data labeling (`24,083` studio sentences + `15,000`-word lexicon audit on Tars `deepseek-v4.1-flash-1214`): **`$1.55`** (`$0` GPU — trained locally on Apple M4 MPS). **Kaggle Phase 2 notebook held until Mani gives the go-ahead.**
- **`Nimruz G2P-v5` (`ParsBERT-ZWNJ` Apache-2.0 + Surgical Verified Stem Lexicon) COMPLETE & Verified ([RUN_LOG.md](RUN_LOG.md#g2p-v5-parsbert)):**
  - **Private HF Hub:** `xmanii/nimruz-g2p-v5` (`rev 2f8f6dfbc1304a364cbd259a0b5dc8b2558c5048`, `10` files incl. `model.safetensors`, `stem_lexicon_v5.json` (`440` surgical fixes), `g2p_v5_meta.json`, and `data/ezafe_25k.jsonl` (`21,173` clean 100%-aligned studio Ezafe sentences)). Local cache: `weights/nimruz-g2p-v5/` (`449 MB`).
  - **Frozen 180-Row Blind Benchmark (`outputs/eval_g2p_v4/v5_final.json`):** Same-next-word Ezafe **`96.7%` (`58/60`, `F1=96.8%`, `P=93.8%`, `R=100.0%`, `28/30` pair exact)**, **Ezafe PER `0.45%`** (vs v3 `3.30%`, v4.1 `1.68%`, `mehdi-hf/persian-g2p-0.6b` `2.52%`), Spoken Teherani **`6/6 (100.0%)`**, Mixed Glued Suffixes **`40/40 (100.0% glued, 26/40 exact)`**, Structured Norm **`60/60 (100.0%)`**, Homographs **`11/14 (78.6%)`**, warm CPU latency **`40.8 ms` p50 / `54.9 ms` p95**.
  - Deleted unused `weights/persian-g2p-0.6b` (`1.1 GB`) per Mani's approval; added `.env` / `.env.*` to `.gitignore`.
- **Wired Live into Multi-Model FastAPI Backend & Playground HTML (`37/37 pytest` passing):**
  - `nimruz_tts/api/{config,frontend,app,schemas,__main__,playground.html}` auto-loads `weights/nimruz-g2p-v5` (set `PASHMAK_G2P_V5=off` to fall back to v4.1) and adds live multi-model switching (`--extra-model id=path` / `PASHMAK_EXTRA_MODELS`, `GET /v1/models`, `GET /v1/voices?model=<id>`, WebSocket `model` field, `<select id="modelSelect">` in `playground.html`) using a RAM-safe single-active-backend swapper sharing 1 `G2P-v5` frontend so `R4 10,444` and `Pashmak-4 Step 6,000` both run cleanly on 16 GB M4.
- **6 Brand-New Unseen Audio Samples (`Step 6,000` + `G2P-v5`, 100% Automatic, Zero Hand-Fixing — `outputs/eval_p4_g2pv5_fresh/`):**
  - Ear-audited all 6 (`pod_m_host49`, `pod_f_beyourself` ×2, `r_aram`, `r_ali`, `r_saba`): broadcast/studio-clean Persian, chained Ezafes & predicate vs attributive contrast nailed automatically, lively expressive `happy` tone (`06`). Only two minor slips noted: `اروری → arvari` OOV stem in `04_tech_codeswitch` (easy 1-line lexicon entry) and slight acoustic `نانِ → رانِ` in `05_homographs_ezafe`.
- **Next Action (Pashmak-4 Phase 2 LIVE on Free Kaggle `2× T4`, `$0`, commit `ad0da45`):**
  - **Shipped & Verified (`45/45 pytest` passing, full audio measurements in [RUN_LOG.md](RUN_LOG.md#p4-phase2-prep)):**
    - Inference onset mouth-click/pop removal + transparent `9.5–15.5 kHz` top-end de-fizz (`-7.6 to -8.4 dB` cut in `16–22 kHz` static floor) in `nimruz_tts/api/{audio,service}.py`; added `ارور/اروری/ارورها/ارورهای` to `weights/nimruz-g2p-v5/stem_lexicon_v5.json` (`444` entries, synced to private `xmanii/nimruz-g2p-v5` commit `1de3ec54`).
    - Apache-2.0 audio-grounded pause aligner ([data/audio_pause_align.py](data/audio_pause_align.py), `jonatasgrosman/wav2vec2-large-xlsr-53-persian` pure-NumPy Viterbi CTC + physical RMS silence verification, ear-verified on real podcast FLACs) fused with DeepSeek word-exact punctuation map (`10,021/10,266 = 97.6%` exact, `$0.473`, uploaded to private `xmanii/nimruz-caramel2-latents/podcast_studio_deepseek_punct.jsonl`) via `--clean-onset --align-pauses --punct-map --source-tag podcast_studio_p2` in [data/extract_podcast_studio.py](data/extract_podcast_studio.py).
    - Wired `--parsbert-dir` (`G2P-v5`) into [data/phonemize_manifests.py](data/phonemize_manifests.py), added `podcast_studio_p2` hooks + `--pause-splice-prob` in [train/dataset.py](train/dataset.py) & [train/train_caramel.py](train/train_caramel.py).
    - **LIVE on Kaggle (`2× T4`):** **[kaggle/14_pashmak4_phase2_pacing_cont.ipynb](kaggle/14_pashmak4_phase2_pacing_cont.ipynb)** running now — merged `R4 10,444 → Phase 1 Step 6,000`, `shard_podcast_studio_p2_00000.pt` committed (`972ce848`) with studio-grade aligned samples, next `G2P-v5` sidecar `phonemes_pashmak4_p2_g2pv5.jsonl` → `8,000` steps (`--full-base-lm`, LoRA-only `residual_lm`+`LocDiT` `r=64`, calmer `base_lm_lr=5e-6 / acoustic_lr=6e-6`, `--continuation-prob 0.65 --continuation-sources podcast_studio_p2,mana`, `--pause-splice-prob 0.05`, `--max-total-len 640`) saving to private `xmanii/pashmak-4-ckpts/phase2_studio_pacing_v1/`.

## 25 December 2026 · 12:45 Tehran · Antigravity (NEON) · Pashmak-4 Phase 1 COMPLETE (`6,000/6,000` Free Kaggle `$0`), Podcast Voices Baked & Hand-Fixed G2P Proof (`HOLD Phase 2 → Fix G2P-v5 First`)

- **Production & Compute Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) + `G2P-v4.1` stays untouched in production.** `$0` GPU spend. Temporary merged weights (`outputs/tmp_eval_p4_p1/`) deleted (`87 GB` free on Mac).
- **Pashmak-4 Phase 1 (`phase1_studio_v1`) COMPLETE on Free Kaggle `2× T4` (`6,000/6,000` in `6.616 h`, `$0`):**
  - **Private HF Data (`xmanii/nimruz-caramel2-latents`, rev `0cde9568`):** `21` `podcast_studio` shards (`10,266` admitted clips / `24.37 h` / `34` speakers: `13.96 h` M + `10.42 h` F, max speaker `15.0%`, `5,072` verified adjacent pairs loaded alongside `24,394` Mana pairs) + `phonemes_pashmak4_g2pv41.jsonl` (`26.95 MB`).
  - **Private HF Checkpoints (`xmanii/pashmak-4-ckpts/phase1_studio_v1/`, rev `d4c5fa10`):** All `13/13` saves (`100..6,000`, `1,187.08 MB` each, `--full-base-lm` + LoRA-only `residual_lm`/`LocDiT`, `0%` Sidon/YT, `84,432/96,000` = **`88.0%` speaker-referenced**, `0` drops). Validation loss: `0.859355 @ 100 → 0.841287 @ 2k → 0.839383 @ 3.5k → 0.839066 @ 5,000 (best) → 0.839187 @ 6,000`. Local verified cache: `outputs/ckpts_p4/phase1_studio_v1/ckpt_step_{005000,006000}.safetensors` (`sha256=348c0cb8...`, `98f5f573...`).
- **Matched `<= 56p`-Ref `G2P-v4.1` Audition (`outputs/eval_p4_phase1/`) + 2 Studio Podcast Voices + Hand-Fixed G2P Proof ([RUN_LOG.md](RUN_LOG.md#p4-phase1-audition)):**
  - **Acoustics (`Step 6,000` & `Step 5,000` vs `R4 10,444`):** Massive pure-studio acoustic breakthrough — **zero whisper collapses, zero breath gasps**. `Step 6,000` beat `R4` across `p2_s43` (`r_aram` stateless `0.810 (min 0.775) / F0sd 11.86 Hz`, `r_aram` cont `0.794 (min 0.692) / drift +1.07 dB`, `r_ali` stateless `0.597 (min 0.565) / F0sd 10.88 Hz`, `r_saba` stateless `0.781 / F0sd 14.09 Hz`) and `p1_s42` (`r_aram` `0.799 (min 0.763)`, `r_ali` `F0sd 10.83 Hz`, `0.0%` WER on Ali money & laptop, `r_aram__12_fa_happy` `0.813 / 0.825 @ 5k` vs R4 `0.732`).
  - **2 Pure-Studio Podcast Voices Baked (`prefix_len=48`):** `pod_f_beyourself` (`HNR 0.838/0.827 @ 5k`) and `pod_m_host49` (`HNR 0.736/0.767 @ 5k`, rich dry baritone male host) verified by ear in `outputs/eval_p4_phase1/podcast_samples_{5000,6000}/`.
  - **Hand-Fixed Native Phoneme Proof (`outputs/eval_p4_phase1/hand_fixed_6000/`):** Direct ear-audit proved `G2P-v4.1` is **95% of remaining pronunciation errors** (`be goftAre piSrafte`, `lahniye xoSk`, `modele hAlohavAye`, `zabAne goftogo`, `xAneSe nAgahAn`, `guyandeye xaste`, `rAsteSe diruz`, `kAfeye qahvam`, illegal `gusheyi` `sh`, `berasad`, `CAleSAye`). Feeding hand-fixed Negara phonemes to `Step 6,000` immediately jumped `r_aram__04_en_suffix` (`0.572→0.837`), `r_ali_p1` (`0.542→0.589`), `r_saba_p2` (`0.781→0.794`), and `pod_f_beyourself__02_cafe_natural` (`0.843`) to genuinely native studio Persian.
- **Decision & Next Action:** **HOLD Pashmak-4 Phase 2 until `G2P-v5` is built** (so we fix live pronunciation immediately AND re-phonemize the pure-studio pool cleanly before Phase 2 multi-speaker continuation on the `5,072` podcast pairs). Aligning with Mani on `G2P-v5` architecture (`Qwen3-0.6B` / `Qwen2.5-0.5B` distilled G2P vs `ParsBERT/XLM-R` Ezafe tagger + verified lexicon).

## 25 December 2026 · 00:26 Tehran · NEON 2 · Pashmak-4 Pure-Studio Admission, G2P-v4.1 Upload & Free Kaggle `2× T4` Phase 1 Notebook Ready

- **Production & Compute Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) + frozen `G2P-v4.1` stays untouched in production.** `$0` GPU spend — all Pashmak-4 Phase 1 extraction, phonemization, and training runs on free **Kaggle `2× T4`**.
- **Audited New Pure-Studio Upload (`xmanii/pashmak-podcast-studio`, `data/pc_batch01/`, rev `c5079487...`, `9.06 GB`):**
  - `12,227` reviewed `48 kHz` FLAC clips (`28.59 h` review, `6.35 h` holdout, `52` recordings, `100%` `tier_a_owned_clean`, `0` denoised, `57.6%` M / `42.4%` F). Mani ear-checked the batch and confirmed strong studio quality.
  - Strict final admission polish (`5%` tail trim on `asr_logprob >= -0.0580`, `periodicity >= 0.8343`, `fx_max <= 0.1469`, `lead_breath_ms == 0`, dropping `< 60 s` outlier speaker clusters, capping any single speaker `<= 15%`) yields **`10,358` clips (`24.81 h`) across `34` speakers** (`14.21 h` M / `10.59 h` F, max speaker `15.0%`) with **`7,503` surviving same-speaker consecutive pairs** ready for Phase 2.
- **Shipped & Tested (`6c96885`, `31/31 pytest` passing incl. [tests/test_pashmak4_studio.py](tests/test_pashmak4_studio.py)):**
  - **[data/extract_podcast_studio.py](data/extract_podcast_studio.py):** Deterministic pure-studio admission filter + AudioVAE V2 latent extractor (`~285 MB` of `shard_podcast_studio_*.pt` + `manifest_podcast_studio.jsonl` + `podcast_admission_report.json`) with auto-resume to private `xmanii/nimruz-caramel2-latents`.
  - **G2P-v4.1 on HF Hub:** Uploaded local `weights/nimruz-g2p-v4-ezafe/{ezafe_head.pt,train_summary.json}` to private `xmanii/nimruz-g2p-v3` (`ezafe_v4/`, commit `52818b8b...`) so Kaggle can phonemize the pure-studio pool with G2P-v4.1.
  - **[data/phonemize_manifests.py](data/phonemize_manifests.py):** Added `--exclude-sources` so G2P-v4.1 skips `cv22_sidon,yodas2_sidon,nava_yt` and caches `phonemes_pashmak4_g2pv41.jsonl` strictly on pure-studio sources.
  - **[train/dataset.py](train/dataset.py) & [train/train_caramel.py](train/train_caramel.py):** Added `podcast_studio` to `STYLE_TRUSTED_SOURCES`, `PAUSE_SPLICE_SOURCES`, `speaker_key`, `_balance_speaker_key`, and `build_verified_adjacent_prev`; exempted `podcast_studio` from the legacy `0.70` audiobook HNR cutoff; exposed `--ref-audio-prob`.
  - **[kaggle/12_pashmak4_pure_studio_train.ipynb](kaggle/12_pashmak4_pure_studio_train.ipynb):** All-in-one resumable Kaggle `2× T4` notebook: (1) extract `podcast_studio` latents, (2) phonemize pure-studio pool with G2P-v4.1, (3) train **Pashmak-4 Phase 1** from merged `R4 10,444` (`--full-base-lm`, frozen `feat_encoder`, **LoRA-only `residual_lm` + `LocDiT` `r=64`**, `--exclude-sources cv22_sidon,yodas2_sidon,nava_yt`, `--max-speaker-share 0.15`, `--ref-audio-prob 0.92`, `--continuation-prob 0.0`, saving to private `xmanii/pashmak-4-ckpts/phase1_studio_v1/`).
- **Next Action:** Run `kaggle/12_pashmak4_pure_studio_train.ipynb` on Kaggle `GPU T4 x2` (`HF_TOKEN` secret enabled) to extract/phonemize once (~30 min) and train Phase 1 checkpoints (`100 / 500 / 1000 / ... / 6000`).

## 23 December 2026 · 01:12 Tehran · Antigravity (NEON) · Pure-Studio Podcast Pipeline + Universal HTML Catalog Shipped & Ear-Verified

- **Production & Compute Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) + frozen `G2P-v4.1` stays live in production.** `$0/hr` GPU spend (all podcast processing runs 100% locally offline on Apple M4 MPS).
- **Podcast Studio Ingestion Pipeline Shipped & Tested (`9/9` pytest in [tests/test_podcast_ingest.py](tests/test_podcast_ingest.py), full guide in [docs/PODCAST_PIPELINE.md](docs/PODCAST_PIPELINE.md)):**
  - **[data/podcast_ingest.py](data/podcast_ingest.py):** End-to-end `init → run → pack → upload` CLI for `>= 44.1 kHz / >= 128 kbps` podcasts. Strictly **zero denoising / zero source separation** (`MIT/ast-finetuned-audioset` 2-stage music/jingle/SFX cutting, Spec §1A `15/65/20` pause slicing + breath guard, `microsoft/wavlm-base-plus-sv` within-clip purity + cross-episode speaker linking + auto `M`/`F` F0 gender, offline `Nimruz/Nava` Whisper STT, `48 kHz` 24-bit FLAC export, frozen validation leak guard, private-only HF dataset upload, `approved=False` quarantine).
  - **[data/podcast_catalog.py](data/podcast_catalog.py):** Universal tracker auto-updated on every `pack` and `upload` → `outputs/podcast_ingest/catalog.json` + standalone offline `outputs/podcast_ingest/dashboard.html` (Tier-1 `25 h / 15 spk` progress bars, M/F balance, 15/65/20 length buckets, speaker roster, batch/HF upload table, and built-in `<audio>` spot-check players).
- **First Batch Inspected (`podcast-data/`, gitignored, `7` MP3s / `~6.65 h` gross, `14.8–22.0 kHz` real bandwidth) & Smoke-Tested:**
  - Ran `Episode-01-pi-number-podcast.mp3` (`32.38 min`, `--max-clips 24`) in `83 s`: cleanly excised 5 music/chapter/outro spans (`2.40 min`), sliced `204` full-episode clips at `13.7% / 66.2% / 20.1%` buckets, auto-tagged `pod:spk_f01 (F, 207.8 Hz, HNR 0.801, SNR 30.7 dB)`. Mani listened to the clips & Nava transcripts and confirmed they are clean. Tuned `cps` floor `7.0 → 5.5` for calm narration.
- **Next `$0` Actions:** Fill `show`/`speakers`/`license_tier` in `podcast-data/sources.csv` as desired, then run full `batch01` (`run` + `pack`) on `podcast-data/` and `upload` to a private HF dataset (e.g. `xmanii/pashmak-podcast-studio`).

## 22 December 2026 · 20:55 Tehran · Antigravity (NEON) · Phase 2 Audited (`NO-GO`), HF Cleaned (`31.12 GB`), GPU Training PAUSED → Pure Studio Data Phase

- **Pod, Compute & Production Guardrail:** Vast pod `198.55.59.60:40068` **destroyed by Mani (`$0/hr`)**. All local eval stopped & `outputs/tmp_eval_p31_p2/` cleaned. **`R4 10,444` (`outputs/serve_pashmak2_10444`) + frozen `G2P-v4.1` stays live in production.** **Zero GPU training spend** until new pure studio Persian data is gathered and QA-verified.
- **Hugging Face Private Storage Cleaned (`75.65 → 31.12 GB / 100 GB`, `68.88 GB` free):** Permanently deleted obsolete intermediate `.safetensors` across `pashmak-25-ckpts`, `nimruz-caramel2-fa-ckpts`, and `pashmak-3-ckpts` (post-Phase-2, new HEAD rev `c3129d99c92410487b012082e6e09f88cf7e89bc`), preserving all `.json` metadata and key weights. Also deleted 4 obsolete local Phase 1 weights (`7.1 GB` freed on Mac).
- **Phase 2 (`pashmak31_continuation_v1`) Complete (`1,000/1,000` in `35.3 min`, `val=0.845466`, `sha256=e113c8c6...`) — CLEAR `NO-GO` ON AUDITION ([RUN_LOG.md](RUN_LOG.md#p31-phase2-postmortem)):**
  - On matched `<= 56`-patch banks (`outputs/eval_p31_phase2/`), **`R4 10,444` beat BOTH `p1_6000` and `p2_1000` on `r_aram`, `r_saba`, and short WER (`17.0%` vs `22.2% / 20.4%`)**: `R4 r_aram cont 0.778 / 8.8%`, `R4 r_saba p1 cont 0.776 / 11.9%`, `R4 r_saba p2 cont 0.760 / 8.3%` (ear-audited studio-clean, zero `22s`/`39s` jump).
  - **Smoking gun heard in `p2_1000`:** Loud gasping breaths (`"آآآه!"` at `00:02` & `00:56`) and gravelly/whispery drops (`r_saba p1 cont min 0.356`, `r_aram p2 cont min 0.491`) appear **even in `stateless` mode** (`WER 15.7%`), while `p1_6000` had zero gasps — proving Phase 2 itself baked YouTube/un-trimmed continuation breaths into the weights.
- **Systemic Post-Mortem — Why Every Post-R4 Paid 4090 Run Regressed:**
  1. **Sidon web data contamination:** `R4 10,444` was **90% pure studio** (`0%` `cv22_sidon`, `0%` `yodas2_sidon`). Every post-R4 run mixed in **`~18.7%` Sidon-denoised web/crowd audio** (`cv22_sidon` + `yodas2_sidon` + `nava_yt`).
  2. **`41.6%` no-reference batches (`39,968/96,000` in Phase 1):** YouTube/CV22 lack speaker IDs, starving speaker-conditioned training.
  3. **Unfreezing `LocDiT` + `residual_lm` (`--full-model`) on non-studio audio:** Every LoRA-only acoustic run stayed whisper/gasp-free; every `--full-model` run degraded Caramel-2's pretrained 48 kHz studio acoustic prior and raised WER.
- **New Active Phase — Pure Studio Data Collection ([docs/DATA_COLLECTION_SPEC.md](docs/DATA_COLLECTION_SPEC.md)):**
  - Wrote complete Caramel-2-tailored studio data & self-recording specification (48 kHz mono dry audio, **zero Sidon/AI denoisers**, length/style/speaker targets, male studio priority, strict `speaker_id` + multi-session structure for `>= 90%` refs & multi-speaker continuations, inhale-trim QA rules, and `license_tier` commercial provenance firewall).
  - **Pure-Studio Podcast Ingestion Pipeline Ready for RTX 3050 PC:** [docs/PC_RTX3050_DATA_AGENT.md](docs/PC_RTX3050_DATA_AGENT.md) (Windows/Linux CUDA setup via [scripts/pc_data_requirements.txt](scripts/pc_data_requirements.txt) — no macOS `mlx`, auto `--low-vram` staging for 6/8 GB RTX 3050, POSIX paths, cross-batch `speaker_registry.npz`, pitch-unbiased `periodicity >= 0.78` + `hnr >= 0.55` QA gates, [docs/PODCAST_PIPELINE.md](docs/PODCAST_PIPELINE.md)).
  - **Next `$0` Actions:** (1) Clone on Mani's RTX 3050 PC following [docs/PC_RTX3050_DATA_AGENT.md](docs/PC_RTX3050_DATA_AGENT.md) and process studio podcast batches → private `xmanii/pashmak-podcast-studio`; (2) Optional 5-min `$0` prod upgrade: rebake any `> 56`-patch voices (e.g., `r_aram` `67p → 42p`) in `outputs/serve_pashmak2_10444`.

## 22 December 2026 · 18:36 Tehran · Antigravity (NEON) · Phase 1 Parent Crowned (`Step 6,000`) & Phase 2 Multi-Speaker Pack Rehearsed (`READY TO LAUNCH`)

- **Pod & Production Guardrail:** Vast pod `38.65.239.15` **destroyed (`$0/hr` burn)**. **`R4 10,444` (`outputs/serve_pashmak2_10444`) + frozen `G2P-v4.1` stays live in production.** No GPU rental or Phase 2 launch until Mani rents a 4090 and says go.
- **Step 1 COMPLETE — Phase 1 Parent Selection (`Step 6,000` LOCKED) & `<= 56`-Patch Reference Discovery ([RUN_LOG.md](RUN_LOG.md#p31-phase2-prep)):**
  - Ran `66`-clip diagnostic (`outputs/eval_p31/parent_diag/summary.json`) comparing `R4 10,444` vs `Step 4,000` vs `Step 6,000` × (`full67` 67-patch `r_aram` ref vs `crop56` 42-patch `r_aram` ref cleanly cut at `6.72s` `-82 dB` pause) across `p2_c0` (`seeds 43–47`), `p1_c0` (`43–45`), `07_fa_money_date` (`43–45`).
  - **Root cause found:** Our `r_aram` reference (`67` patches) exceeded `train/dataset.py`'s `max_ref_patches=56` (`8.96s`) training cap. Cropping `r_aram` to `42` patches (`<= 56`) lifted `p2_c0` HNR on **all three models** (`R4: 0.766→0.802`, `4k: 0.744→0.758`, `6k: 0.742→0.780`) and **completely eliminated `Step 6,000`'s seed-43 whisper (`0.474 → 0.695`, `0/11` failures `< 0.60`, overall mean `0.795`)** — ear-verified in [compare_p31_6000_p2_c0_s43_full67_vs_crop56.wav](outputs/eval_p31/parent_diag/compare_p31_6000_p2_c0_s43_full67_vs_crop56.wav). `Step 4,000` still dipped to `0.572` on `crop56` s43 (`1/11`).
  - **Crowned Phase 1 Parent:** **`Step 6,000`** (`xmanii/pashmak-3-ckpts/pashmak31_stability_v1/ckpt_step_006000`, `val_loss=0.846082`, rev `4dc273b7a83f2db71fae757f36514e36814dbce5`, `sha256=2ad484f05f3fec382196a76ee1ab814cb326dad57b36c894c280d6420a49ada9`). **New voice-bank rule:** Always keep baked voice references `<= 56` patches (`<= 8.96s`).
  - Also diagnosed Mani's `long_r_saba_p2` `22s`/`39s` pitch jump: confirmed stateless chunk-boundary F0 reset (`R4` ch4 dropped `215→153 Hz`, then ch5 jumped `+63 Hz` to `216 Hz`) — the exact defect Phase 2 continuation targets.
- **Step 2 COMPLETE — Ear-Audited 3-Speaker `640`-Triple Phase 2 Pack + Official Rehearsal & Hub Preflight PASS:**
  - **File:** [outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl](outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl) (`640` triples, `sha256=c08dcf4440ae55e35ff7ba256da209fa4089cb3b5af49487081d004bb484c990`), built by [scripts/build_p31_continuation_pack.py](scripts/build_p31_continuation_pack.py).
  - **Verified Solo Speakers (`46.9%` F / `53.1%` M, max speaker `300/640`, `100%` cross-recording refs `<= 56` patches, zero text overlap, per-clip centroid cosine purity-guarded):**
    1. `mana:mana_spk0` (F, Iranian studio audiobook): **`300`** (`150` long `>=5.5s` + `150` med `2.5–5.5s`, `300/300` strictly `both_terminal`, `HNR 0.822–0.869`).
    2. `reviewed:yodas_crypto_m1` (M, Iranian studio finance presenter, `15` ear-verified videos, `0` text overlap, per-clip centroid cosine `>= 0.85`, ref `>= 0.88`, `4/4` boundary samples ear-verified solo): **`220`** (`105` long + `115` med).
    3. `reviewed:yodas_news_m1` (M, studio broadcast anchor, `E_TXCUWw4Vy` ↔ `qlwMr0xL72M`, opposite-broadcast ref `>= 0.90`, min clip sim `0.864`, `4/4` boundary samples ear-verified solo): **`120`** (`60 + 60`).
    - **Ear-audit rejections caught & excluded:** `3` exact YouTube re-uploads; `nava_yt` pairs `10` (outdoor wind/traffic), `11` (2 different women), `14` (F vs M); `yodas2` extra pair `04` (M vs F) and `05` (`FY5l9v9TnMM`, caught multi-speaker male guest during boundary ear-audit!).
  - **Official Rehearsal (`scripts/audit_p3_continuation.py --p31 --pairs ...`): PASS (`exit 0`)** — `approved=640`, `planned=640`, `rejected=0`, `repeats=0`, `actual_share=0.04`, `cont_with_ref=640`, `cont_no_ref=0`, `caramel2_replay=800`, `ref_dropped_budget=0`, `hist_dropped_budget=0`, `max_length=328 <= 640`.
  - **Live Read-Only Hub Preflight (`scripts/pashmak31_4090.py check --phase 2 ...`): PASS (`exit 0`)** — `Visible private usage 75.65 GB. Reserving 8.40 GB against 100 GB. Verified pinned inputs, 308 shards and empty private pashmak31_continuation_v1/`.
  - Temp disk cleaned (`/tmp/p31_phase2_shards` `583 MB` & `/tmp/saba_p2_*.wav` removed).
- **Next (Ready on Mani's Go — ~35 min / `~$0.25` on 1× RTX 4090):**
  - Copy [outputs/pashmak31_4090/runner.tar.gz](outputs/pashmak31_4090/runner.tar.gz) (`sha256=67c80233767d494ef9c049a97a9a608d8a7da579a65ea26ace7532ff98de7a9b`) + [reviewed_phase2_v1.jsonl](outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl) (`c08dcf44...`) to `/workspace/` and run `pashmak31_4090.py run --phase 2 --pairs /workspace/reviewed.jsonl --parent-step 6000 --parent-rev 4dc273b7a83f2db71fae757f36514e36814dbce5 --parent-sha 2ad484f05f3fec382196a76ee1ab814cb326dad57b36c894c280d6420a49ada9` (saves at `250 / 500 / 1,000` to private `xmanii/pashmak-3-ckpts/pashmak31_continuation_v1/`).

## 22 December 2026 · 17:45 Tehran · Antigravity (NEON) · Phase 1 COMPLETE (`6,500/6,500`), All 9 Hub Saves Verified & Full 6-Checkpoint Audition Done

- **🚨 ACTION REQUIRED FIRST:** **Destroy Vast RTX 4090 pod (`38.65.239.15`, port `40034`)** — `pashmak31_stability_v1` exited cleanly at `17:05 Tehran` (`3.011 h` training), all `9/9` checkpoints are SHA-256 verified on private Hub `xmanii/pashmak-3-ckpts/pashmak31_stability_v1/`, and **`R4 10,444` stays in production** until Mani listens.
- **Run Summary ([RUN_LOG.md](RUN_LOG.md#p31-phase1-complete)):**
  - Updated `scripts/pashmak31_4090.py` to accept Hugging Face OAuth tokens (`auth.type == "oauth"`, `14/14` unit tests passing), rebuilt & verified [runner.tar.gz](outputs/pashmak31_4090/runner.tar.gz) (`sha256=67c80233...`), verified `303` trainable tensors (`893.1M`, frozen `feat_encoder`), `113,216` training clips (`11,478` recovered Neyshekar, `0` val overlap), `96` held out, **`104,000` draws**, **`0` history draws**, **`0` budget drops**, `10.40/23.52 GiB` VRAM, `~1.66 s/step`.
  - **Validation curve (`val_loss`):** `0.846209 @ 250` → `0.848491 @ 500` → `0.848341 @ 1,000` → `0.847543 @ 2,000` → `0.846992 @ 3,000` → `0.846294 @ 4,000` → **`0.846082 @ 6,000 (best)`** (`4dc273b7`, `sha256=2ad484f0...`) → `0.846153 @ 6,500` (`4405b62a`, `sha256=4d4449d2...`).
- **Matched `G2P-v4.1` Auditions COMPLETE (`R4` vs `500 / 1k / 2k / 4k / 6k / 6.5k`, `p1_s42` + `p2_s43` + shorts, fresh rebaked banks in `outputs/eval_p31/banks/`, all temp merges deleted):**
  - **Strongest Phase 1 candidates:** **`Step 6,000`** (`best val 0.846082`) and **`Step 4,000`** (`0.846294`). **`Step 6,500` regressed on WER** across all 3 voices (`11.3%–19.2%` stateless) and should NOT be picked.
  - **Major wins at `Step 6,000` (and `4,000`):** Completely cured `main_v1`'s `p1_s42` Aram `bounded_cont` collapse (`0.754 / min 0.724` at `6k` & `0.762 / min 0.704` at `4k` vs R4 `0.761 / min 0.633`, ear-verified clean unhurried closing anchor `pace 1.04×`); cut stateless `F0_std` nearly in half on Ali (`26.05→12.71 Hz` on `p1`, `20.08→10.69 Hz` on `p2`) and improved Ali HNR/WER (`p1 7.5%`, `p2 0.609`); nailed `r_aram__12_fa_happy` (`0.823` ear-verified warm & cheerful vs R4 raspy `0.683`).
  - **1 reproducible diagnostic blocker found (`p2_s43` Aram Chunk 0/7 fresh-start seed 43):** `R4 0.811` → `500 0.707` → `1k 0.459` → `2k 0.453` → `4k 0.529` → `6k 0.474` → `6.5k 0.485` (ear-verified breathy whisper at `00:01–00:03`, while Chunks 1–6 stay crystal clear `0.734–0.824`). Proves this single fresh-start opener failure was NOT caused by continuation (`history=0`) or `4e-6` acoustic LR.
- **Phase 2 Pair Inventory COMPLETE ([AGENT_FEEDBACK.md](AGENT_FEEDBACK.md#neon-p31-phase1-results)):** `mana` has `24,389` pairs (capped at `320` for 1 speaker); `yodas2_sidon` (`3,584` pairs / `176` recs) + `nava_yt` (`1,015` pairs / `37` recs) = `4,599` structural pairs needing cross-recording speaker clustering + ear verification to supply the remaining `>= 320` multi-speaker triples (`>= 640` total).
- **Next:** (1) Mani destroys 4090 pod & listens to `R4` vs `Step 4,000` vs `Step 6,000` WAVs (`outputs/eval_p31/s{4000,6000}_*`); (2) Test `p2_s43` Aram Chunk 0 across extra seeds (`44/45/46`) + `56`-patch cropped Aram ref at `$0` local M4 to separate seed-43 quirk vs systemic `--full-model`/ref-length cause before deciding Phase 1 winner / Phase 2!

## 22 December 2026 · 14:42 Tehran · Codex · NEON start here

NEON launched Phase 1. [Step 250 was verified](RUN_LOG.md#p31-first-save). Check the pod log for current progress before taking action. The earlier launch instructions are historical. [Optional polish ideas](AGENT_FEEDBACK.md#codex-post-31-polish) are for review after 3.1. Neither Phase 2 nor polish starts automatically.

## 22 December 2026 · 13:45 Tehran · Codex · Pre-launch handoff

[4090 instructions](docs/PASHMAK_31_POD.md) · [Bundle](outputs/pashmak31_4090/runner.tar.gz) · [Agent checklist](AGENT_FEEDBACK.md#codex-p31-pod) · [Verified storage cleanup](RUN_LOG.md#p31-storage)

**Waiting for Mani’s pod.** No live job. Use the bundle from this working tree. The old GitHub checkout and old main launcher do not contain this recipe. Start Phase 1 separately. Phase 2 needs a chosen parent and real reviewed triples. No automatic chaining. Only 2k, 4k, 9k and 10k main-v1 weights remain on the private Hub. Earlier 21/21 reports describe the pre-cleanup state.

## 22 December 2026 · 13:30 Tehran · Codex · Two-phase TTS plan for NEON

**Mani confirmed both phases.** [Phase 1](docs/PASHMAK_31_TRAINING.md#phase-1) establishes stable single sentences with rolling audio off. [Phase 2](docs/PASHMAK_31_TRAINING.md#phase-2) starts from the preserved winner and teaches continuity with verified consecutive sentences and a separate speaker reference. The goal is steady long-form speech. Keep independent generation as a fallback.

Read [NEON’s checklist](AGENT_FEEDBACK.md#codex-p31-two-phases) before launching. Only the Phase 1 sampler has been rehearsed. Prepare Phase 2 pairs alongside Phase 1. The current polish chain cannot perform Phase 2. No rental, training or serving change was made for this update.

## 22 December 2026 · 13:25 Tehran · Codex · Pashmak acoustic stability is next

Mani wants the next TTS run to address whispers, pronunciation, pace and long-form stability. Freeze G2P work. Keep R4 10,444 as the fallback. [NEON instructions](AGENT_FEEDBACK.md#codex-p31-neon) · [training and release plan](docs/PASHMAK_31_TRAINING.md) · [evidence](RUN_LOG.md#codex-p31-stability) · [10k audio with identical corrected phones, history then reset](outputs/stability_review/Aram_10k_corrected_history_then_reset.wav).

The 104,000-item sampler rehearsal passed locally. No model trained, rental started or API restarted. First compare existing weights with buffered MLX history disabled. Verify the actual target backend and storage headroom before any paid work. Local offline suite passed 135 tests. Include untracked project dependencies in any remote build.

## Nimruz G2P-v4.1 (No-LLM) Complete, Wired in API & Ear-Audited · 22 December 2026, 13:05 Tehran

- **Production Guardrail & Disk Hygiene:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays in production.** Vast pod destroyed (`$0/hr`). Approved cleanup completed: deleted **`9.0 GB`** temp merged weights (`outputs/tmp_eval_p3_main/`). Private Hub backups (`xmanii/pashmak-3-ckpts`), single-baked banks (`outputs/eval_p3_release/banks/`), and audition WAVs remain intact. Full test suite: **`118/118 pytest` passing**.
- **Nimruz G2P-v4.1 LIVE in API (`nimruz_tts/api/{config,app,frontend}.py`, `$0` GPU, [RUN_LOG.md](RUN_LOG.md#g2p-v41-upgrade)):**
  - **Architecture (`weights/nimruz-g2p-v4-ezafe/ezafe_head.pt`, `237,090` params / `937 KiB`, `sentence_attn_v1`):** Upgraded from local 4-word MLP (`69.7k`) to a **1-layer, 4-head full-sentence self-attention Ezafe classifier** (`attn_dim=128, ffn_dim=256, struct_dim=16, max_words=64`) riding directly on the single frozen `nimruz-g2p-v3` ByT5 encoder pass (zero second encoder pass, `add_thr=0.75 / rem_thr=0.75`, trained on `2,599` sentences / `9,980` boundaries via `train/train_ezafe_sentence.py`, best epoch `3`).
  - **Linguistic & Safety Polish:** Added contextual Persian homograph disambiguation (`ببر → babr/bebar`, `مهر → mohr/mehr`, etc.), English compound/phonetic fixes, and deterministic guards for IPv4 `noqte`, temperature `darajeye sAntigerAd`, and predicate prepositions (`servis ruye`).
  - **API Auto-Activation:** `APISettings.ezafe_head_path` auto-loads `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt` when present (disable anytime via `PASHMAK_EZAFE_HEAD=off`).
  - **Frozen 180-Row Unseen Blind Test (`eval/g2p_v4_blind_test.jsonl`, `sha256=7946e5e545020725`, [v41_clean_sentence_attn.json](outputs/eval_g2p_v4/v41_clean_sentence_attn.json)):**
    - Same-next-word Ezafe: **`81.7%`** (`P=88.0% / R=73.3% / F1=80.0%`), pair exact **`21/30` (70.0%)**, Ezafe PER **`1.68%` (−49% vs v3 `3.30%`)**.
    - Mixed glued suffixes: **`40/40` glued (100%)**, **`26/40` exact (65%)** (up from v3 `0%` glued, v4.0 `24/40`).
    - Structured normalization (15 types): **`60/60` (100%)** · Homographs: **`11/14` (78.6%)** · Spoken Teherani: **`5/6` (83.3%)**.
    - **`val_gold` (`43` rows):** improved back to **`32/43` (`74.4%`, PER `1.03%`)** vs v4.0 `30/43` (`69.8%`, PER `1.20%`) (`v3` baseline: `36/43`, `0.77%`).
    - **Latency:** warm p50 **`25.25 ms`**, p95 **`36.91 ms`** (faster than v4.0's `27.62 ms`, within `+0.4 ms` of unmodified v3's `24.88 ms`).
- **Matched Production `R4 10,444` Audio A/B v3 vs v4.1 COMPLETE & Ear-Audited (`36` clips = `3` voices × `6` prompts incl. `06_homographs`, `outputs/eval_g2p_v4/audio_ab_v41/`):**
  - Reels: [Aram (`101.6s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_aram.wav) · [Ali (`102.2s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_ali.wav) · [Saba (`96.0s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_saba.wav) · [summary.json](outputs/eval_g2p_v4/audio_ab_v41/summary.json).
  - **Ear-audit verified:** Fixed 3 of 4 v4.0 micro-bugs (`darajeye sAntigerAd`, bare IPv4 `noqte`, `servis ruye`; `04_temp_ipv4_usd` HNR jumped `+0.127` on Aram `0.449→0.576` and `+0.040` on Saba `0.501→0.541`), fixed chained Ezafe `Ahange jomle` in `05_ezafe_story`, and nailed `06_homographs` (*"یک بَبر دیدیم ... بدون مُهر"*) cleanly across all 3 voices (Ali HNR `0.465→0.540`, Saba `0.435→0.517`) vs v3's *"بِبَر / مِهر"*.
  - **1 remaining minor edge case caught by ear:** `otAqe manfi` (`دمای اتاق -4.5°C`) still keeps an Ezafe on `اتاق` before `منفی` (easy 1-line guard).
- **Next:** (1) Optional 1-line guard for `otAqe manfi` + commit the G2P-v4.1 changes when Mani approves; (2) Decide next acoustic/pacing phase with Codex (inference pacing/retry guard on `R4 10,444` vs next controlled acoustic run; zero GPU spend until approved).

## Nimruz G2P-v4 (No-LLM) Built, Benchmarked & Ear-Audited · 22 December 2026, 12:20 Tehran

- **Production Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays in production.** Vast pod destroyed (`$0/hr`). `outputs/tmp_eval_p3_main/` preserved untouched pending Mani's cleanup sign-off.
- **No-LLM Persian-Specific G2P-v4 COMPLETE & Verified (`117/117 pytest`, `$0` GPU, [RUN_LOG.md](RUN_LOG.md#g2p-v4-benchmark)):**
  - **Audited Codex's Authored Dataset (`data/g2p_v4_authored/`):** `check_values.py` `1,296/1,296` PASS, zero label typos across `1,896` rows (`300` `persian_full` + `300` `latin_focus` + `1,296` `structured_norm`).
  - **Frozen Independent Blind Test (`eval/g2p_v4_blind_test.jsonl`, `180` unseen rows, `sha256=7946e5e545020725`):** Zero overlap with authored/v3/eval sets (`60` same-next-word Ezafe pairs, `40` mixed glued suffixes, `60` 15-type normalizations, `14` homographs, `6` spoken Teherani).
  - **Step 1 (Deterministic Parser + Normalizer + Repairs — active in `NegaraG2P` & rebuilt Kaggle notebooks `01/02/08/09`):** Mixed glued suffixes **`0% → 100%` (`40/40`)**, structured norm **`63.3% → 100%` (`60/60`)**, `val_gold` unchanged (`36/43`), warm p50 `26.48 ms`.
  - **Step 2 (`69.7k` `w4` Calibrated Shared-Encoder Ezafe Head — `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt`, ZERO second encoder pass, opt-in `ezafe_mode="off"` default pending user listen):** Same-next-word Ezafe **`55.0% → 80.0%`** (`+25 pts`, `P=84.6% / R=73.3% / F1=78.6%`), pair exact **`6/30 → 20/30` (3.3×)**, Ezafe PER **`3.30% → 1.88%` (-43%)**, Spoken **`5/6 → 6/6` (100%)**, warm p50 **`27.62 ms`** (`+2.7 ms` over `v3`). Smooth threshold calibration on `val_gold` (`30/43 @ 0.65`, `34/43 @ 0.80`, `36/43 @ 0.90`). Simple heuristic rule disproved (`val_gold 3/43`, PER `6.74%`).
- **Matched Production `R4 10,444` Audio A/B COMPLETE & 100% Ear-Audited (`outputs/eval_g2p_v4/audio_ab/`, identical voice bank, punctuation, seeds):**
  - Reels: [Aram (`90.2s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_aram.wav) · [Ali (`87.3s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_ali.wav) · [Saba (`86.0s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_saba.wav) · [summary.json](outputs/eval_g2p_v4/audio_ab/summary.json).
  - Clean 3/3 wins on `01_ezafe_wall`, `02_mixed_suffix_clock` (`+0.054` to `+0.129` HNR jump on all 3 voices), `03_gpu_version`, and `05_ezafe_story` (`11/15` clips higher HNR, `5/5` on Saba).
  - Ear-audit on `04_temp_ipv4_usd` verified `°C` + `$0.75` fixes and caught 4 surgical Ezafe-head micro-bugs reproducible across all 3 voices (`noqteye` on IPv4 dots, `otAqe manfiye` before predicate numbers, stripped `darajeye → daraje` before `سانتی‌گراد`, `servise ruye` before predicate `روی`, plus missed `Ahange jomle`).
- **Next:** Await Mani's listening verdict on the 3 A/B reels; decide on fast `$0` G2P-v4.1 polish (fix 4 ear-caught Ezafe edge cases + 1-layer sentence-attention head + `val_gold` retention + homograph/unseen-EN polish) and wiring `ezafe_head` into `nimruz_tts/api/frontend.py`.

## 4-Cell Release Matrix + Hand-Fixed G2P Breakthrough · 22 December 2026, 11:16 Tehran

- **Production Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays in production.** Vast RTX 4090 pod is destroyed (`$0/hr`).
- **Full 4-Cell Release Matrix COMPLETE (`R4 10,444` vs `main_9000`, `{p1, p2} × {seed 42, 43}`, 48 long narrations, shared rebaked banks `outputs/eval_p3_release/banks/`, `--match-anchor-seed`, [RUN_LOG.md](RUN_LOG.md#release-matrix-and-hand-g2p)):**
  - **`r_ali` (`bounded_cont`):** `main_9000` wins cleanly across all 4 cells — HNR **`0.629` (min avg `0.594`)** vs R4 `0.572` (`0.497`), `F0_std` **`12.80 Hz`** vs `19.94 Hz`, `|Anchor Drift|` **`2.15 dB`** vs `7.47 dB` (WER `11.3%` vs `8.2%`).
  - **`r_aram` (`bounded_cont`):** `main_9000` regresses — HNR `0.670` (min `0.523`, worst `0.427`) vs R4 **`0.744` (`0.659`, worst `0.600`)**, WER `10.9%` vs `8.7%`. (`stateless`: `main_9000` lowers `F0_std` `18.93 → 11.97 Hz` & WER `10.8% → 8.9%`.)
  - **`r_saba` (`bounded_cont`):** `main_9000` regresses — WER `14.3%` vs `11.1%`, drift `4.84 dB` vs `1.74 dB` (`stateless`: tie).
  - **Short prompts (2 seeds):** Seed 42's `happy` win reversed on Seed 43 (`r_aram` HNR `0.765` / WER `26.8%` vs R4 `0.832` / `19.6%`).
  - **Universal pacing bug:** `bounded_cont` compresses closing anchor speaking time to **`0.81×–0.89×`** on BOTH R4 and `main_9000` (`stateless` = `1.00×`).
- **Hand-Fixed G2P A/B Experiment COMPLETE & Verified by NEON + Mani (`outputs/eval_hand_g2p_ab/`):**
  - Feeding hand-corrected Persian phonemes/Ezafes/suffix-gluing/dates to `main_9000` fixed EVERY target error across Ali, Aram, AND Saba ([Ali A/B](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_ali_s42.wav), [Aram A/B](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_aram_s42.wav), [Saba A/B](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_saba_s43.wav), [Aram short A/B](outputs/eval_hand_g2p_ab/short_AB_r_aram_auto_vs_hand_fixed.wav), [Ali short A/B](outputs/eval_hand_g2p_ab/short_AB_r_ali_auto_vs_hand_fixed.wav), [summary.json](outputs/eval_hand_g2p_ab/summary.json)). Also improved Ali `bounded_cont` HNR (`0.633 → 0.657`) and eased pacing (`55.1s → 59.3s`).
  - **User verdict:** *"ok ok the g2a fix made the resuslts like much much better"*.
  - **Key takeaway:** **~80% of pronunciation/Ezafe/code-switch mistakes come from our G2P-v3 frontend** (upgradeable immediately for all checkpoints at `$0` acoustic retrain cost); **~20% is acoustic/history stability + `bounded_cont` speed-up**.
- **In Progress Right Now (`$0` local M4):** Targeted [scripts/screen_2k_4k.py](scripts/screen_2k_4k.py) running `main_4000` (`outputs/eval_p3_release/screen_4k`) while `ckpt_step_002000` downloads from private Hub (`xmanii/pashmak-3-ckpts`, rev `9ea482fd`). Delete temp merged dirs in `outputs/tmp_eval_p3_main/` once `2k`/`4k` screening wraps.

## Stage 1 Parallel Kaggle A/B (`Arm A 2,000` vs `Arm C 2,000`) — COMPLETE & Audited · 21 December 2026, 15:25 Tehran

- **Both Parallel Kaggle Runs Completed Cleanly at Step `2,000/2,000` ([`xmanii/pashmak-3-ckpts`](https://huggingface.co/xmanii/pashmak-3-ckpts), private):**
  - **`arm_a_fullbase_ctrl` (`cont=0.0`, Account 1):** `val = 0.837398 @ 100 → 0.840222 @ 500 → 0.839785 @ 1,000 → 0.838642 @ 1,500 → 0.838021 @ 2,000` (`2.088h`, `3.76 s/step`, `32,000` items, `0` budget drops).
  - **`arm_c_verified_cont` (`cont=0.80`, Account 2):** `val = 0.837465 @ 100 → 0.840301 @ 500 → 0.839481 @ 1,000 → 0.838682 @ 1,500 → 0.838102 @ 2,000` (`1.953h`, `3.51 s/step`, `32,000` items: `1,182` `cont_with_ref` + `1,847` `cont_no_ref` = **`3,029` / `9.47%`** continuation draws across `9,544` verified pairs, `0` budget drops).
- **Fixed Strictly-Bounded (`<= 64`-Patch) Step-2,000 3-Way Evaluation (`R4 10,444` vs `Arm A 2,000` vs `Arm C 2,000` — [report.json](outputs/eval_stage1_2000/report.json), [short reel](outputs/eval_stage1_2000/short_comparison_r_aram.wav), [Arm C cont](outputs/eval_stage1_2000/arm_c_2000/long_r_aram__bounded_cont.wav), [Arm A cont](outputs/eval_stage1_2000/arm_a_2000/long_r_aram__bounded_cont.wav), [R4 cont](outputs/eval_stage1_2000/r4_10444/long_r_aram__bounded_cont.wav)):**
  - **Every model ran `7/7` in-distribution bounded transitions (`34–58` patches, `0` resets) on the 8-chunk `r_aram` passage (`steps=12/10, best_of=1, seed=42`, freshly rebaked `r_aram` + `r_ali`, temp `outputs/tmp_eval_s1_2000/` `4.4 GB` cleaned):**
  - **DECISIVE CONTINUATION PROOF — `Arm C 2,000` (`bounded_cont`) slashed pitch variance in HALF (`f0_std = 7.71 Hz`, `f0_range = 23.9 Hz`) vs BOTH `R4 10,444` (`15.29 Hz` / `48.3 Hz`) AND `Arm A 2,000` (`15.27 Hz` / `49.1 Hz`), with ZERO stumbles and ZERO gibberish!**
    - Direct ear audit: `armc_cont` locks Chunks 1–7 into one continuous, calm, steady studio narrator (`f0` `178–202 Hz`), completely eliminating the tone/pitch jumps audible in `stateless` (`f0_std 17.5–20.3 Hz`) and still noticeable in `r4_cont` and `arma_cont`. Fixing the `<= 64`-patch bug completely wiped out `Arm C 500`'s late stumble.
  - **Honest Trade-Offs Observed (Keep `R4 10,444` in Production Until Stage 2 / Clean Cont):**
    1. **`Arm C 2,000` acoustic clarity & short-clip slips:** `bounded_cont` HNR dipped slightly (`0.713` vs R4 `0.773` / Arm A `0.741`, slight breathy softness on Chunks 1 & 3), and short clips had 3 small slips (`02_en_rtx` *"آ سیموری داد"*, `09_fa_laptop` *"قهده"* on `r_aram` / *"اطمین"* on `r_ali`). Likely driven by (a) LoRA-only `residual_lm` + `LocDiT` and (b) `48.2%` of `Arm C`'s continuation pool coming from noisier YODAS2/Nava (`4,599/9,544`) instead of studio-only Mana (`4,945/9,544`).
    2. **`Arm A 2,000`:** Cleanest short accuracy on `r_aram` (`0.0% WER` on money `HNR 0.808` & laptop `HNR 0.821`, clean `RTX/CUDA`, `12_fa_happy` `HNR 0.820`), **but** still showed `15.27 Hz` pitch swings in long continuation plus 2 glitches (*"خونه‌آک"*, *"لرز... از بین می‌رود"*).
    3. **`R4 10,444` (`bounded_cont`):** Lowest long WER/CER (`8.2% / 1.1%`) and highest HNR (`0.773`) with `<= 64`-patch cap fixed, **but** audible chunk-to-chunk pitch/tone resets (`15.29 Hz`, `tilt_std 2.16 dB`) and raspy `12_fa_happy` (`HNR 0.683`).
- **Update · 21 December 2026 · 18:45 Tehran · Notebook 08 Blind-Audited & Approved (`17.828 h` rescued):**
  - Both Vast pilots (`Full 4090 1,000` & `Mana History 1,795`) are complete, audited ([full_4090](outputs/eval_4090_1000/report.json), [mana_history](outputs/eval_mana_history/report.json)), and destroyed (`~$8.60` Vast balance remaining). **`R4 10,444` stays in production.**
  - **Notebook 08 (`pashmak_recovery_08.zip`) COMPLETE (`17,953/17,953`, `0` errors) & 100% blind-audited across all `44/44` `review` clips ([listening_reviewed.csv](outputs/recovery_08/kaggle_output/listening_reviewed.csv)):** `95.5%` PASS on our 7 male voice-bank speakers (`21/22`), `86.4%` PASS on the other 63 speakers (`19/22`), `0` music/clipping/extra voices. Audited allowlist [allowlist_neyshekar_v1.jsonl](outputs/recovery_08/allowlist_neyshekar_v1.jsonl) (`speaker != neyshekar:47314 & cer <= 0.03`, `0%` blind reject rate, `0` overlap with `validation_frozen.jsonl`) rescues **`11,478` clean clips (`17.828 h` across `67` speakers — incl. `5.051 h` across all 7 male bank speakers)**.
  - **Notebook 09 (`pashmak_mana_09.zip`) COMPLETE (`58,768/58,768`, `0` errors) & blind-audited (`30` clips across parts `19..68`, [listening_reviewed.csv](outputs/mana09/kaggle_output/listening_reviewed.csv)):** `100%` crystal studio audio; `0%` rejects on `HIGH` (`14/14`) vs `23%` cut-boundary/text slips on `MIDDLE` (`3/13`). Approved **`HIGH` only (`cer <= 0.03 & hnr >= 0.70`) = `25,572` clips (`32.947 h`, `50` shards `shard_mana_00036..00085.pt`, `+9,361` new adjacent studio pairs, `0` val/ID/text overlaps)** — lifting total verified clean Persian to **`112,417` clips (`152.32 h`)** (`44,004` Mana + `68,413` non-Mana).
  - **PASHMAK-3 MAIN RUN COMPLETE (`pashmak3_main_v1`, `10,000/10,000` on Vast RTX 4090, `main @ f87ecb9`, private dataset `e3615599` `308` shards — POD DESTROYED):**
    - Finished cleanly at `06:23 Tehran` (`5.93 h` elapsed in training, `~2.13 s/step`, step-20 peak VRAM `10.41 / 23.60 GiB`, exact `20,196` studio Mana continuations, `0` YODAS2/Nava histories, `0` drops). Pod destroyed by Mani (`$0/hr`).
    - **All `21/21` complete `.safetensors + .json` pairs verified on private Hub `xmanii/pashmak-3-ckpts` (`rev 9ea482fd`):** validation loss improved from `0.847957 @ 250` to **`0.840784 @ 9,000 (best)`**, then `0.841097 @ 10,000`.
    - **Matched `p1` (`seed=42`) 3-Way Audition & Direct Ear Audit (`R4 10,444` vs `main_9000` vs `main_10000`, [report.json](outputs/eval_p3_main/p1_s42/report.json)) — DO NOT PROMOTE YET (`R4 10,444` stays in production):**
      - **Promising on this sample** — Aram's happy line sounds smoother. Ali's pitch varies less over the passage on 9,000 than on R4 (SD 13.27 vs 22.63 Hz), with WER 8.8% vs 9.4%. Ali's mean short WER was worse at 9,000 (19.6% vs 11.3%). Repeat before declaring a win.
      - **Release blocker** — With history, Aram turns breathy on 9,000 and 10,000. Passage WER was 17.0% and 12.6% vs R4's 8.2%. Without history the two new checkpoints scored 10.1% and 9.4%. No gender-wide diagnosis from these samples.
      - **[Codex follow-up](RUN_LOG.md#main-history-review)** — Reproduced on 9,000. Changing only the previous take of the same opening sentence made the second sentence much clearer ([11 s A/B](outputs/codex_review_main/Aram_9k_same_sentence_AB.wav)). All 20,196 training continuations came from Mana, whose [authors identify one female narrator](https://aclanthology.org/2025.naacl-long.464.pdf#page=2). The effect of training on one narrator remains unproven.
      - **Local Temp Disk Note:** `outputs/tmp_eval_p3_main/` (`~4.4 GB` merged `main_9000` + `main_10000`) is kept temporarily until `p2_s43` / earlier-step diagnostics finish, then delete.
      - **Next local check** — Compare R4 and 9,000 on Aram, Ali and Saba with fixed voice caches per checkpoint, two seeds, both playback modes and a second passage. Check each transition actually received history. Then compare steps 2,000 and 4,000 on reproducible failures. Hold polish, weight blending and further GPU spend. [Review for NEON](AGENT_FEEDBACK.md#codex-main-history).

## Notebook 06 (`Arm B 2,000`) Complete & Matched Audition Verdict · 21 December 2026, 11:45 Tehran

- **`Arm B` (`arm_b_tagged_en`, 2,000/2,000 steps in `2.407h`, `val=0.850368`) & `pilot_2a` (`step 500`, `val=0.885710`) verified on [private Hub](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/d435cd069552) and downloaded locally (`outputs/ckpts_p3/`).**
- **Matched 36-Clip Audition Verdict (`R4 10,444` vs `Arm B 2,000`, freshly rebaked `r_aram` + `r_ali`, `Nimruz/Nava` ASR + direct listening) — `R4 10,444` WINS DECISIVELY; DO NOT PROMOTE `Arm B 2,000`:**
  - **Reels:** [`r_aram` 12-prompt reel](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_aram.wav) · [`r_ali` 6-prompt reel](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_ali.wav) · [metrics + Nava transcripts](outputs/audition_armb_2000/report.json).
  - **`<en>...</en>` collapsed across all 7 FA–EN prompts** (`r_aram` EN HNR `0.803 → 0.740`, `r_ali` `0.585 → 0.550`): garbled `Text-to-Speech` (*"تختوشفش"*), read `CUDA` as ***"چودا"*** (`C→چ`) and `RTX` as ***"ارتخت"*** (`x→خ`), collapsed `API/GPU/CPU/RAM` into `13.12s` babble, and **dropped** `You're kidding me!` and `technically` completely.
  - **Root cause:** Only `~262` `<en>` draws (`0.82%` of primary draws) at `embed_lr=1.5e-5`, AND `caramel2_replay` (`1,600` pure English draws) was **not** wrapped in `<en>...</en>`, so the new tokens never overcame `R4`'s 10,444-step Negara ASCII prior.
  - **Positive takeaways:** (1) Pure Persian controls (`07/08/09/11/12`, incl. `happy` tone) stayed clean with zero studio-hygiene regression; (2) **`R4 10,444` + `phonemize_latin=True` already handles FA–EN remarkably cleanly** across all 7 prompts (needing only small `latin_to_negara_phonemes` lexicon fixes rather than fighting Negara ASCII collisions).
- **Remaining compute:** `~27.5h` free Kaggle `2× T4` on Account 2 (plus untouched `$9.40` Vast.ai RTX 4090 — no spend without user approval). Disk note: `outputs/serve_pashmak3_armb_2000/` (`2.20 GB`) can be deleted once user finishes listening.
- **Codex Diagnostic (`Arm B 2,000` on `phonemize_latin=True`) + Verified Adjacent Sampler SHIPPED (`87/87 pytest`):**
  - Diagnostic proved `Arm B 2,000` snaps right back to **`0.802` EN HNR** (vs `R4 0.803`) when fed `phonemize_latin=True` strings ([diag_report.json](outputs/audition_armb_2000/armb_2000_phoneme_diag/diag_report.json)) — proving the `<en>` tag representation (not weight damage) caused the collapse.
  - Audited all `129,916` manifest rows: **`8,575` verified consecutive same-recording pairs** at `HNR >= 0.70` (`4,515` Mana + `3,285` YODAS2 `gap<=2.5s` + `775` Nava YT `gap<=2.5s`; `100.0%` fit `ref+hist+target <= 640`; shuffled Neyshekar/CV22 excluded).
  - **Ready to launch on Kaggle Account 2:** [kaggle/07_train_pashmak3_continuation_ab.ipynb](kaggle/07_train_pashmak3_continuation_ab.ipynb) — controlled single-variable A/B (`ARM = "arm_c_cont"` [`--continuation-prob 0.80`] first, then `"arm_a_ctrl"` [`0.0`]; identical `--full-base-lm`, truly frozen `feat_encoder`, `HNR >= 0.70`, `phonemes_pashmak25_g2pv3.jsonl`, `validation-per-source 32`, `2,000` steps / `~2.8h` per arm → private `xmanii/pashmak-3-ckpts/{arm_c_verified_cont,arm_a_fullbase_ctrl}/`). Stages 2 (`StyleEncoder`) & 3 (`16L/6L` layer expansion) remain cleanly staged next.

## Pashmak-3 (Option 2A) Built & Zero-Retrain Continuity Breakthrough · 21 December 2026, 00:35 Tehran

- **Zero-Retrain Continuity Quicky (`outputs/quicky_continuity/`, `r_aram`, 5 chunks, `steps=12`) — MASSIVE WIN:**
  - `A_baseline_stateless` (cold chunk reset): `f0_std = 16.67 Hz`, `f0_range = 45.3 Hz`, `tilt_std = 3.03 dB`, `HNR = 0.794` — severe tone jumps, harsh inhale at `00:22`, timbre flips.
  - `B_continuity_rerank` (`best_of=4` locked seed + acoustic continuity score): `f0_std = 4.79 Hz` (3.5× steadier), `tilt_std = 2.62 dB`, `HNR = 0.816`.
  - **`C_native_continuation` (teacher-forced `[103, ref, 104] + [BOS, prev_text + curr_text, 101, prev_patches]` → AR `curr_patches`):** **`f0_std = 4.89 Hz` (3.4× steadier)**, **`tilt_std = 2.08 dB` (best)**, **`HNR = 0.812`**. Ear-audited: sounds like **one continuous uninterrupted studio recording** across all 5 chunks!
  - **Already shipped into the live API (`MLXTTSBackend.synthesize_with_patches` + `TTSService._synthesize_sync`):** Multi-chunk long texts now carry `(prev_text, prev_patches)` across chunks automatically with stateless retry fallback on anomaly.
- **Pashmak-3 (`Caramel-2-Plus`, Option 2A) Architecture Implemented & Verified (`84/84 pytest` passing):**
  - **Base stays on Caramel-2 (`1.10B → 1.215B`, `+114.12M` / `+10.4%`, Apache-2.0)** — upgraded in-place from `Pashmak-2 R4 ckpt_step_010444` with **verified `< 1e-5` step-0 forward equivalence**:
    1. **Zero-Init Layer Expansion ([nimruz_tts/model_torch.py](nimruz_tts/model_torch.py)):** `base_lm` `14L → 16L` (interleaved at `[5, 11]`), `residual_lm` `4L → 6L` (appended at `[4, 5]`), mixed-dtype-safe `TransformerBlock`s (`o_proj = 0`, `down_proj = 0` at step 0).
    2. **Continuous 10D `StyleEncoder` + Noise-Conditioned Training ([nimruz_tts/pashmak3.py](nimruz_tts/pashmak3.py)):** `6` emotion dims + `speaking_rate_z` + `energy_z` + `expressiveness_z` + `studio_cleanliness` (`0..1`, locked to `1.0` at inference) zero-init projected into BOTH `base_lm` (strictly post-`REF_AUDIO_END_ID` so baked voices stay style-agnostic) AND `LocDiT` (`t_emb`), with `20%` Style CFG dropout.
    3. **Option 2A Dual-Stream Hybrid Text + Phonemes ([nimruz_tts/pashmak3.py](nimruz_tts/pashmak3.py), [train/dataset.py](train/dataset.py)):** Reuses existing unused Caramel-2 vocab IDs `73422..73428` (`<text>`, `</text>`, `<phon>`, `</phon>`, `<mask>`, `<en>`, `</en>` — zero vocab resize!). Keeps native English spans inside `<en>...</en>` without flattening and applies `18%` word-level `<mask>` Persian phoneme dropout during training so `base_lm` reads raw Persian script and overrides G2P errors.
    4. **Native Rolling Audio-Continuation Training (`--continuation-prob 0.50`):** Pairs same-speaker clips (`ref` + `prev_patches [loss=0]` + `curr_patches [loss=1, stop=1 at end]`) matching production long-audio inference 1:1.
    5. **Full Export & MLX Inference Ready:** [train/export_mlx.py](train/export_mlx.py) auto-detects Pashmak-3 checkpoints & writes upgraded `config.json`; [nimruz_tts/api/backends/mlx_backend.py](nimruz_tts/api/backends/mlx_backend.py) supports `MLXStyleEncoder`, `16L/6L` stacks, `text_mode="hybrid"`, and rolling continuation.
- **Ready-to-Run Clean Stage 1 (`Arm B`) Kaggle Notebook (`+30h` new Kaggle account available):** [kaggle/06_train_pashmak3_arm_b.ipynb](kaggle/06_train_pashmak3_arm_b.ipynb)
  - Follows Codex's `2b67eca` audit ([AGENT_FEEDBACK.md](AGENT_FEEDBACK.md)): keeps merged R4 `10,444` at `14L/4L`, `--min-hnr 0.70`, frozen `feat_encoder`, and uses source-segment `<en>...</en>` tagging (`NegaraG2P.convert_batch(..., tag_latin=True)`, zero Persian homograph false matches, `2,222` tokens — zero length bloat!). Saves at `100`, `500`, `1000`, `1500`, `2000` to private **`xmanii/pashmak-3-ckpts/arm_b_tagged_en/`**.
  - Exploratory `05_train_pashmak3_pilot.ipynb` (`pilot_2a`) reached step `290/4000` (`loss=0.9182`, `grad=1.08`, `~4.4 s/step`); user letting it finish its step-`500` Hub save before cancelling to preserve quota.
  - All F1/F2/F4/F5 fixes verified (`85/85 pytest`, cold-start MLX 27-voice 2-chunk continuation passed, `Nimruz/Nava` confirmed `155/155` words on `C_native_continuation.wav`).
  - Vast.ai RTX 4090 (`$9.40`, awaiting pilot results + user approval) fits `--full-model` (`1.215B` BF16 + FP32 master + 8-bit AdamW) at `~13.1–16.0 GiB / 24.0 GiB`.

## Studio Voice Bank (`7 [R]` + `18 [G]`) Live in API · 20 December 2026, 23:00 Tehran

- **Major Quality Breakthrough — Reference Voice Quality Matters Enormously:** User tested the newly baked `[R]` + `[G]` voices live in the Pashmak API and confirmed they sound dramatically better than Mana, **especially the 7 `[R]` user recordings** (`r_ali`, `r_aram`, `r_aylin`, `r_mard`, `r_maryam`, `r_meysam`, `r_saba`).
- **Voice Design Pipeline (`nimruz_tts/voice_designer.py`):**
  - Replaced all phase-vocoder / pitch-formant sculpting (`pitch_semitones=0.0, formant_ratio=1.0, tempo_ratio=1.0`) with real human studio-mastered references (zero-phase adaptive EQ + gentle optical compression + `-18 LUFS` loudness normalization). Eliminated metallic vocoder artifacts and gender flips completely.
  - **7 `[R]` User Recordings (`recordings/*.mp3`):** All 7 baked & ear-audited (`showcase_recordings_r.wav`) — `r_ali`, `r_aram`, `r_aylin`, `r_mard`, `r_maryam`, `r_meysam`, `r_saba`. All 7 passed clean with rich character and zero artifacts.
  - **18 `[G]` CC0-1.0 Studio Cast (Neyshekar, 9F + 9M):** Ear-audited (`showcase_female_cast.wav`, `showcase_male_cast.wav`), dropped gender-ambiguous `roya` (`neyshekar_67`). Female: `g_darya` (default), `g_setareh`, `g_niloufar`, `g_neda`, `g_saba`, `g_bahar`, `g_tara`, `g_yalda`, `g_mahsa`. Male: `g_kian`, `g_arash`, `g_sina`, `g_dariush`, `g_sohrab`, `g_kaveh`, `g_parsa`, `g_navid`, `g_amir`.
  - **Installed into API Serving Dir (`outputs/serve_pashmak2_10444/voices.{safetensors,json}`):** `27` total voices (`7 [R]` + `18 [G]` + legacy `mana`/`mani`; originals backed up to `.bak`, clean copy in `outputs/voice_design/api_voices/`).
  - **API Auto-Discovery & Playground Grouping:** `APISettings.resolved_voices_manifest` auto-loads `voices.json` beside `voices.safetensors`; `playground.html` groups dropdown into `Recordings [R]`, `Studio Cast [G]`, and `Other Voices`.
  - **Long-Text API Engine (`nimruz_tts/api/{frontend,audio,service,config,app}.py`):** Raised `max_input_chars` to `50,000` (~40 min narration), lowered `max_chunk_chars` to `240` (zero-drift sweet spot) with paragraph/sentence/Persian-clause chunking (`520 / 240 / 110 ms` natural pauses, atomic `<p:...>` tags, tail balancing), click-free edge trimming + per-chunk RMS loudness leveling (`stitch_audio_chunks`), adaptive per-chunk timeouts + duration/silence anomaly retry, and pipelined lazy G2P in WebSocket/HTTP streaming (`~320 ms` TTFA even on book-length inputs). Verified `79/79 pytest` + live 65.4 s (`764`-char, 4-chunk) `r_aram` narration ([long_story_r_aram.wav](outputs/voice_design/long_story_r_aram.wav)) with zero clicks and zero high-band thinning drift.

## 3-Way Step-1,000 Showdown Verdict & Modal Full 1,731 · 20 December 2026, 21:28 Tehran

- **Matched 3-Way Showdown COMPLETE (`R4 10,444` vs `Kaggle Hybrid Clean 1,000` vs `Modal Full 1,000`):** Same `Nimruz G2P-v3`, Mana `prefix_len=51`, seeds `42`/`43` (`6` core + `4` stress controls). Full table & WAV links in [RUN_LOG.md](RUN_LOG.md) and [metrics.json](outputs/pashmak25_showdown_1000/metrics.json).
  - **User + Direct Listening Verdict — Split Winner (`Full` on short/onset/clarity, `Hybrid` on 30s drift):**
    - **`Modal Full 1,000`** won short/medium clarity, mean core HNR (`0.8322` vs `0.8212` R4 / `0.8189` Hybrid), wiped out `seed=42` onset glitches on `03` (`0.8364`) & `05` (`0.8334`/`0.8550`), and fixed `part4_s46` (`10.40s`, `HNR 0.8465`). User confirmed `Full 1,000` sounded better on small details.
    - **`Hybrid Clean 1,000`** also fixed `part4_s46` (`9.92s`, `0.8338`) and **crushed 30s high-band drift** (`repeat_s42 = -2.52 dB`, `repeat_s97 = +2.46 dB`, mean `-0.03 dB` vs R4 `-5.47 dB` and Full `-7.51 dB`).
  - **Best-of-Both-Worlds Architectural Takeaway for Vast.ai (`$9.40`, awaiting user approval):** Unfreezing `LocDiT` + `residual_lm` drives `Full`'s acoustic crispness, while shifting `feat_encoder` (`207.7M`) likely caused `Full`'s 30s autoregressive drift. Test **`--full-model` with frozen `feat_encoder` (`--feat-enc-lr 0`)** + Stage 2B speaker-balanced Studio Polish (`--min-hnr 0.75 --max-speaker-share 0.15`), plus inference/frontend fixes from the 57-prompt stress audit.
- **Modal Full Extension Completed at Step `1,731`:** [Detached L40S extension](https://modal.com/apps/xmannii/main/ap-DHLeu9zj0TWod8RrY6CKQV) finished cleanly at wall-clock cutoff `step 1,731` (`val_loss`: `0.850873 @ 1,000 → 0.849686 @ 1,250 → 0.849544 @ 1,500 → 0.848852 @ 1,731`; uploaded to private Hub `pilot_full_modal/ckpt_step_001731.safetensors`). [Extension log](outputs/modal_pilot/extend.log). No further Modal jobs authorized.
- **Free Kaggle `pilot_hybrid_clean` Still Running:** Cooking toward `~5,000–6,000` steps on `2× T4` (`$0.00`).

## Modal Full completed · 20 December 2026, 20:43 Tehran

- **1,000/1,000 updates completed.** [Detached L40S run](https://modal.com/apps/xmannii/main/ap-UdAj6WOhYTewlHPpNCKHwF) exited successfully. [Launcher](modal_pashmak_pilot.py) · [training log](outputs/modal_pilot/train.log) · [results and feedback](RUN_LOG.md). The one-time Modal authorization is complete. No further GPU run or deployment was started.
- **Both step-1,000 checkpoints verified on the private Hub.** [Full](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_full_modal) validation 0.850873 and [Hybrid Clean](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_hybrid_clean) 0.839160. Use `ckpt_step_001000.safetensors` with its matching JSON under each prefix. All three Modal checkpoint pairs (250, 500, 1,000) were present. The dedicated Modal cache volume was left unchanged.
- Full used R4 step 10,444 with 112 adapters merged, 1.10B trainable parameters, BF16, cached G2P-v3, HNR ≥ 0.70, studio-only style and pause rules, 76,167 training clips and effective batch 16. It followed the first 1,000 steps of Kaggle's 8,000-step schedule. Health passed at 100 with 12.84 GiB peak allocation. Step 1,000 took 14.5 minutes from trainer start. Final billing is unverified.
- **Listening verdict pending with the other agent.** Hybrid Clean leads on reported validation loss. Prioritize matched tests of voice drift, skipped words, onset noise, repetition and the final sign-off before choosing the training recipe.
- **Stress baseline and feedback** in [RUN_LOG.md](RUN_LOG.md), [local listening report](outputs/stress_r4/listen.html), [matched sentence reel](outputs/stress_r4/matched.wav) and [runner](scripts/stress_persian_api.py). Pashmak-2 lost relative high-band energy in two long-form controls. Shorter chunks alone introduced omissions. Compare against the 57 prompts and 12 controls with Mana, seed 42, 12 steps, best of 2 and the same frontend. Prioritize completeness, drift and voice consistency. Test frontend improvements separately.

## Kaggle Clean snapshot · 20 December 2026, 19:48 Tehran

### 1. Live Free Kaggle `2× T4` Run — `Pashmak-2.5 Hybrid CLEAN` (`pilot_hybrid_clean`, `HNR ≥ 0.70` + Studio Hygiene)
- **Notebook:** [kaggle/04_train_pashmak25_hybrid.ipynb](kaggle/04_train_pashmak25_hybrid.ipynb) (`main @ add567f`, `run_id = pashmak25-hybrid-clean-v1`, warm-started from `ckpt_step_010444.safetensors` with `--full-base-lm --lora-feat-encoder --text-mode phoneme --min-hnr 0.70`, differential LRs: `base_lm = 5e-6`, `feat_encoder = 5e-6`, `residual_lm/LocDiT LoRAs = 1e-5`, `max_steps = 8000`, `max_hours = 8.2`, `eff_bs = 16`).
- **Why we cancelled the earlier unfiltered `pilot_hybrid` at step `1,000` and restarted CLEAN (`add567f`, `63/63 pytest`):**
  - Unfiltered `pilot_hybrid` (`500` & `1,000`) nailed FA–EN code-switching (`06`) and recovered `happy` (`05`) by `1,000`, **but** introduced opening noise (`03`), dirty `<p:500>` breath/hiss (`04`), and flat val loss (`0.8557 → 0.8562`) because unfiltered `cv22_sidon` (`43.3% < 0.65 HNR`) + `yodas2_sidon` (`77.1% < 0.72 HNR`) flooded `36%` of batches, spliced noisy crowd-mic edges into `<p:500>`, and injected `671` fake punctuation-based `happy`/`thinking` labels.
  - **3 Data-Hygiene Fixes Shipped in `add567f` (`train/dataset.py`, `scripts/train_pashmak25.sh`, `kaggle/04_train_pashmak25_hybrid.ipynb`):**
    1. **`--min-hnr 0.70`** (Stage 2A / Hybrid Clean / Pilot Full) — keeps **`102.6h` (`76,323` clean clips: `24.5h` Mana 100%, `51.4h` Neyshekar 67%, `11.0h` cleanest YODAS2 31%, `7.0h` cleanest CV22 33%, `7.9h` Nava 52%, `0.8h` EN replay 100%)** and drops `71.4h` of noisy `< 0.70` clips. Stage 2B uses `--min-hnr 0.75` (`80.2h`).
    2. **Studio-only styles (`resolve_clean_style`):** forces `style="normal"` on `cv22_sidon`, `yodas2_sidon`, `nava_yt`, and any Persian clip with `HNR < 0.75` so emotions only train on clean studio/replay clips.
    3. **Studio-only `<p:...>` pause splicing (`can_pause_splice`):** blocks `cv22_sidon` and `< 0.75` clips from pause splicing while keeping `cv22_sidon` same-speaker reference conditioning intact.
- **Verified Live `pilot_hybrid_clean` Telemetry (`steps 14–340/8000`):**
  - **Fast startup:** Reused cached Hub `phonemes_pashmak25_g2pv3.jsonl` (`rev a33a89d6`, `21.0 MB`, `129,116` clips) in ~`2.5 min` total startup.
  - **Health Gate (`step 20`):** **`[health] PASS`** — peak VRAM `10.01 / 14.56 GiB` (rank 0), `10.04 / 14.56 GiB` (rank 1), zero FP16 overflows.
  - **Dramatically lower, cleaner losses vs unfiltered run:**
    - Warmup (`steps 15–20`): `loss = 0.807–0.829` (`diff = 0.785–0.821`) vs unfiltered `0.97–1.11`!
    - Steady peak (`steps 180–340`, `lr = 1.00e-05 → 9.98e-06`): **`loss = 0.8315–0.8859` (mean `~0.860`)**, **`diff = 0.8046–0.8546`**, **`stop = 0.0138–0.0342`**, **`grad = 0.198–0.711`** — consistently `0.04–0.06` lower than unfiltered!
  - **Private Target Repo:** [`xmanii/pashmak-25-ckpts`](https://huggingface.co/xmanii/pashmak-25-ckpts) (`private=True`), uploading every `500` steps into `pilot_hybrid_clean/`.
  - **ETAs (`5.02 s/step` locked):** **Clean Step `500` ~`20:01 Tehran`** (~13 min) | **Clean Step `1,000` ~`20:43 Tehran`** | Full `~7–8h` run (`~5,000–5,800` steps, `>1.0×` clean epoch).

### 2. Compare the two pilots before any Vast.ai spending

- Both pilots have matching steps 500 and 1,000. Start with step 1,000 and use 500 as a trajectory check. Compare against R4 step 10,444 on the sealed 50 prompts and the new diagnostic controls. Keep the existing Kaggle output isolated.

- **Only after pilot verdict & user go-ahead:** Launch `MODE=full` (`Stage 2A` `--min-hnr 0.70` + `Stage 2B` speaker-balanced 1,000-step Studio Polish Cooldown `--min-hnr 0.75 --max-speaker-share 0.15`, preserving 5% English replay, ~$3.50–$4.50 total).
- **Strategic Data Decision:** Stop chasing noisy scraped YouTube hours (also audited & rejected `Thomcles/Persian-Farsi-Speech`: forbidden provenance + `sepformer-whamr16k` denoiser artifacts + no speaker IDs). Prioritize **quality >> quantity** (`102.6h` clean now; future Pashmak-3 expansion = 10–30h real close-mic multi-speaker studio Iranian Persian + optional DNSMOS scoring on our own clean commercial shards).
- **Parallel Workspace Chat:** Dedicated [Pashmak — Branding & Streaming API](conversation://4a1fa579-74f2-4cbe-9c8e-041f1fd8985e) chat spun up so branding + FastAPI/WebSocket API work happens cleanly without cluttering this training thread.

---

## Completed Milestones · 20 December 2026, Tehran

**Pashmak-2 R4 overnight training on Kaggle `2× T4` is COMPLETE (`10,444` steps in `10.877h` pure train time, `11h 15m` wall-clock cutoff, `~3.75 s/step` avg, `~2.19` epochs).** All **22/22** complete checkpoint pairs (`100`, `500`, `1000`, …, `10000`, `10444`) are uploaded and verified on the [private overnight repo](https://huggingface.co/xmanii/pashmak-2-r4-overnight/tree/main) (`rev 83625a69e0ec42d8bc4525d0cb68871cc5b477a0`).

- **DATASET READY — Kaggle Notebook 1 FINISHED (`xmanii/nimruz-caramel2-latents`, `rev a33a89d6a223520de2179ca759d7976e8058932e` incl. cached G2P-v3 sidecar):** **`173.988h` total** (`173.19h` Persian + `0.80h` EN replay, **`129,916` clips across `258` shards**, **`+66.72h` new** over R4's `107.27h`!):
  - `Neyshekar` (`CC0-1.0`): **`76.625h`** (`55,216` clips) | `yodas2_sidon` (`CC-BY-3.0`): **`35.672h`** (`23,555` clips, `99.2%` modern Iranian Persian, `8.1%` FA–EN code-switching) | `Mana` (`CC0-1.0`): **`24.505h`** (`18,432` clips) | `cv22_sidon` (`CC0-1.0`): **`21.328h`** (`25,357` clips, `179+` multi-clip verified speakers!) | `nava_yt`: **`15.055h`** (`6,556` clips) | `replay`: `0.802h`. Studio-clean (`HNR ≥ 0.72`): **`~91.1h`**.
- **NEW — `Nimruz G2P-v3` TRAINED & UPLOADED PRIVATELY (`$0.00` local M4 MPS, `14.9 min`, `62/62 pytest`):**
  - Expanded handcrafted Iranian Persian gold training set (`187 → 302` pairs in [data/g2p_v2_gold.py](data/g2p_v2_gold.py), zero overlap with sealed `43`-sentence eval) + mined `24,005` 5-source clauses (incl. `yodas2_sidon` + `cv22_sidon`) with R6 rules (`آشنا→ASnA`, `بدون→bedune`, `کیلوهرتز→kilohertz`, `به‌طور→betore`, `می‌رسد→miresad`, `خوشحال→xoShAl`, `کی→key`).
  - Uploaded privately to **[xmanii/nimruz-g2p-v3](https://huggingface.co/xmanii/nimruz-g2p-v3)** (`rev b0e6bad5da186c0b80fe9ae505a575358e77a1f2`, `32.3 MB`, local `weights/nimruz-g2p-v3/`).
  - **4-Way Sealed Held-Out Gold Eval (`43` unseen hard sentences + `400` 5-source corpus val):**
    - Stock Negara v7.1 (raw): `10/43 (23.3%)` exact | `4.83%` gold PER | `7.38%` corpus PER
    - `Nimruz G2P-v2` + R6: `30/43 (69.8%)` exact | `1.16%` gold PER
    - **`Nimruz G2P-v3` (raw neural, zero rules):** **`31/43 (72.1%)`** exact | `1.42%` gold PER | **`0.86%` corpus PER (8.6× lower!)**
    - **`Nimruz G2P-v3` + R6:** **`36/43 (83.7%)`** exact | **`0.74%` gold PER (6.5× lower!)** | **`50/50` targeted checks**
- **Pashmak-2.5 Full-Model, Pre-Flight & Kaggle Notebook 4 Upgrades SHIPPED (`main @ 22ead26`, `62/62 pytest` passing):**
  - `--full-model` (`1.10B` 100% unfrozen BF16) + `apply_init_checkpoint()` auto-merging R4's 112 acoustic LoRAs with **`< 1e-5` exact forward-pass equivalence** verified in `test_full_model_merge_forward_equivalence`.
  - Differential LRs (`--base-lm-lr 5e-6`, `--acoustic-lr 1e-5`, `--feat-enc-lr 5e-6`), `--hub-prefix` isolation (`pilot_full`, `pilot_hybrid`, `stage2a`, `stage2b`), `--max-speaker-share 0.15` (prevents Mana dominance in Stage 2B), `cv22_sidon` 32+ char hex speaker-hash pairing + `recording_id` anti-leakage guard, `--phonemize-latin` + HTML tag stripping (`&lt;b&gt;` in YODAS2) + Latin acronym allowance (`flagged` dropped `33/100 → 0/100`), and `MODE=pilot` / `MODE=full` in [scripts/train_pashmak25.sh](scripts/train_pashmak25.sh) + [kaggle/04_train_pashmak25_hybrid.ipynb](kaggle/04_train_pashmak25_hybrid.ipynb).
  - Companion 50-prompt stress benchmark created in [eval/prompts_fa_ext_50.jsonl](eval/prompts_fa_ext_50.jsonl) (`20` conversational, `10` FA–EN code-switching, `10` emotional, `10` long-form `30–60s` passages; `eval/prompts_fa_50.jsonl` kept sealed).
- **Previous `Nimruz G2P-v2` 50-Prompt Zero-Retrain Baseline on `ckpt_step_010444` (`outputs/eval_pashmak2_10444_g2pv2/report.json`):**
  - **Exact `0.0% WER` prompts:** `9/50` (P1) → `23/50` (P2-R4) → **`29/50 (58%)`** | **48-clean WER/CER:** `6.89% / 2.18%` → **`4.97% / 1.58%`** (Formal `2.90%`, Numbers `2.67%`, Pauses `1.54%`, Tones `5.18%`).

- **Flagship checkpoint (User Winner):** **`ckpt_step_010444`** (`val = 0.873899`, `~2.19` epochs). User listened to `9,500` vs `10,444` at `11:43 Tehran` and chose **`10,444`** as the clear winner for its better tone and reading naturalness ("huge improvement and really good").
- **Sealed 50-prompt `Nimruz/Nava` Persian ASR benchmark (`Pashmak-1 4,500` → `Pashmak-2 10,444`, Mana voice, `best_of=2`):**
  - **WER:** `15.88% → 8.62%` all-50 (**`15.65% → 6.75%`** on 49 prompts excl. Nava's `pause_05` repetition loop on leading `اِ...`, audio verified clean).
  - **CER:** `4.85% → 2.13%` (49-clean); **exact `0.0% WER` prompts jumped `9/50 → 23/50` (`46%`)**; **`CER ≤ 5%`: `35/50 → 44/50` (`88%`)**.
  - **Formal news:** **`3.59% WER / 0.86% CER`** (4.3× lower WER than Pashmak-1); **Numbers & dates:** **`5.15% WER`** (2.5× lower); **Conversational:** **`8.68% WER`** (2.4× lower); **Ezafe/homographs:** **`8.14% WER / 1.96% CER`**.
- **Best validation-loss checkpoint:** **`ckpt_step_009500`** (`best_validation_loss = 0.867397` at `~2.0` epochs; full curve: `0.947858` @ 100 → `0.908551` @ 500 → `0.897151` @ 1k → `0.885692` @ 2k → `0.872024` @ 5k → `0.868665` @ 8k → **`0.867397` @ 9.5k** → `0.870744` @ 10k → `0.873899` @ 10,444). Kept locally alongside `10,444` as the lowest-val reference.
- **Local disk & checkpoints:** Backed-up `100/500/1000` `.safetensors` pruned locally (`-3.3 GB`) and stock Whisper removed (`-1.6 GB`); `outputs/ckpts_r4/checkpoints/` holds only `9,500` + `10,444` (`2.2 GB`) + all 22 JSONs. Workspace total `6.9 GB`.
- **Inline-English collision fix SHIPPED & verified (`53/53 pytest`):** `nimruz_tts/g2p_negara.py` now includes `latin_to_negara_phonemes()` (`phonemize_latin=True` at inference in `audition_pashmak.py` & `eval_bench.py`, default `False` for training sidecars). Prompt 06 Mana snapped from *چراملو* → **`کارامل دو`** cleanly ([before/after WAV](outputs/pashmak2_10444_prompt06_before_after.wav)), and Mani `10,444` reel is saved ([mani_voice_pashmak2_10444.wav](outputs/mani_voice_pashmak2_10444.wav), [9,500 → 10,444](outputs/mani_voice_p2_9500_vs_10444.wav)).
- **Audition reels ready on disk (all 48 kHz mono PCM24, `--text-mode phoneme`, `seed=42, steps=16, best_of=2`):**
  - [Pashmak-1 4,500 → Pashmak-2 9,500](outputs/pashmak1_4500_vs_pashmak2_9500.wav) (`86.92s`)
  - [Mani Voice: Pashmak-1 3,000 → Pashmak-2 9,500](outputs/mani_voice_p1_3000_vs_p2_9500.wav) (`97.64s`) & [Mani Voice 10,444 alone](outputs/mani_voice_pashmak2_10444.wav) (`49.44s`)
  - [Pashmak-2 9,500 → 10,444](outputs/pashmak2_9500_vs_10444.wav) (`87.56s`)
  - [Pashmak-2 1,000 → 9,500](outputs/pashmak2_1000_vs_9500.wav) (`85.80s`)
  - [Step 9,500 Mana alone](outputs/pashmak2_r4_9500.wav) (`45.84s`) & [Step 10,444 Mana alone](outputs/pashmak2_r4_10444.wav) (`44.72s`)
- **Frozen run provenance:** Data revision `07f4e46bca0e8bb753d1797cade52313d72c5d2e` (`107.272h`, `147` shards, `72,540` Persian + `800` English training clips, `96` held-out Persian val transcripts). `593.5M` trainable params (full 14-layer `base_lm` + 112 acoustic LoRAs, FP16 + FP32 trainables + 8-bit AdamW, `eff_bs=16`, `lr=6e-5 → 6e-6` over `max_steps=20,000`, `5%` replay, peak VRAM `9.74/9.73 GiB`).
- **Production roadmap after the clean pilot comparison**
  1. Compare Kaggle `pilot_hybrid_clean` with Modal `pilot_full_modal` and R4 using matched listening tests, the sealed benchmark, and the long-form controls above. The original unfiltered pilot was stopped. No duplicate Vast pilot is planned.
  2. **Stage 2A + Stage 2B Studio Polish Cooldown (`MODE=full`):** Run winning recipe + speaker-balanced 1,000-step Studio Polish Cooldown (`--min-hnr 0.75 --max-speaker-share 0.15`, preserving 5% English replay), then evaluate before extending to 2,500–3,000 steps.
  3. **Production Voice Bank & 8 GB RTX API:** Bake 6–10 real human close-mic studio Persian voices (replacing local-only `outputs/research_refs/` A/B clips) and stand up the OpenAI-compatible FastAPI + 320 ms WebSocket streaming endpoint.
- [Run log](RUN_LOG.md) has the full 22-step validation table, SHA-256 checksums, 50-prompt `Nimruz/Nava` WER/CER tables, and listening notes. [Guide](kaggle/README_KAGGLE.md) describes the self-contained build.

## Historical context — completed Pashmak-1 baseline

**Run 3A (`4,500/4,500` steps on Kaggle `2× T4`) is COMPLETE (`5.142h` total, ~`4.11 s/step`).** All 9 checkpoints (`500–4,500`, `444.7 MB` each) are verified on private Hub `xmanii/nimruz-caramel2-fa-ckpts` (`rev 5329116`) and cached locally in `outputs/ckpts_full/checkpoints/`.

**Final Step 4,500 & 3-Way WARP (`3000:0.35 + 3500:0.25 + 4500:0.40`) auditions ready.** [Listen to 3,000 → 4,500](outputs/pashmak_full3000_vs_full4500.wav), [4,500 → WARP](outputs/pashmak_full4500_vs_warp.wav), [step 4,500 alone](outputs/pashmak_full4500.wav), or [WARP alone](outputs/pashmak_full_warp.wav). The earlier assistant preferred pure 4,500 for word completeness. **User verdict** — improved overall, but pronunciation is still poor. Keep 4,500 as the baseline. The user wants substantially more Persian data. See the [pronunciation spot check](RUN_LOG.md#post-run-pronunciation-review) before scaling Negara. The cause of the remaining errors is unconfirmed.

## What we learned

- The listener heard recognizable Persian with a heavy accent and partial intelligibility at step 250. **Step 500 improved pacing and accent on almost every prompt. Pronunciation is still poor and overall quality is below the target.** Keep pilot 500 as a secondary reference. The six clips give us a reason to continue, without predicting when native pronunciation will emerge.
- [Listen to the 89.5-second comparison](outputs/pashmak_250_vs_500.wav). Each prompt plays 250 then 500. Order is greeting, news, numbers/dates, hesitation, happy, FA–EN. [Run log](RUN_LOG.md) has metrics and reproduction details. No Persian WER/CER or full 50-prompt results yet.
- The pilot used **one Colab T4**, FP16, effective batch reported as 8, 500 steps in 35 minutes. [Notebook 3](kaggle/03_quick_sanity_test.ipynb) describes a different two-GPU configuration. Do not rerun the pilot by default.
- Phase 0 passed local VAE, MLX/PyTorch parity, gradient, LoRA merge, voice baking and end-to-end smoke checks. All 10 unit tests passed during the overnight session. See [architecture](ARCHITECTURE.md) and [workspace rules](AGENTS.md).

## Pashmak-1 archived Hub snapshot

[Private dataset](https://huggingface.co/datasets/xmanii/nimruz-caramel2-latents/tree/34a2f4d97c58f0456df86d0d441f073d45818845) verified around 11:50 Tehran. Notebook 2 pins revision `34a2f4d97c58f0456df86d0d441f073d45818845`. All 116 shard names and manifest indices reconciled, including the original replay filename. The repo also contains the silence patch and 20 Neyshekar reference WAVs.

| Source | Unique clips | Hours | Shards | Full run draws | Share |
|---|---:|---:|---:|---:|---:|
| Mana | 18,432 | 24.505 | 36 | 28,800 | 40% |
| Neyshekar | 32,332 | 45.001 | 64 | 32,400 | 45% |
| Nava YouTube | 6,556 | 15.055 | 13 | 7,200 | 10% |
| English replay | 800 | 0.802 | 3 | 3,600 | 5% |
| **Total** | **58,120** | **85.364** | **116** | **72,000** | **100%** |

- 84.56 h of Persian passed the extraction filters. No repeat filtering or new extraction is planned for this run. CV22 and YODAS contributed no clips. See [RUN_LOG.md](RUN_LOG.md) for diagnostics and the limits of the transcript audit.
- Same-speaker pairing is available for 51,556 clips. All 6,556 Nava clips and eight Neyshekar singletons remain target-only. The 60 Nava labels identify recordings. The number of individual Persian speakers is unknown.
- Private pilot repo `xmanii/pashmak-sanity-pilot` contains 250 and 500 with JSON pairs. Full repo `xmanii/nimruz-caramel2-fa-ckpts` has all 9 verified checkpoint pairs (`500–4,500`); only the winning `ckpt_step_004500.{safetensors,json}` (`424 MB`) is kept cached locally under `outputs/ckpts_full/checkpoints/` (older checkpoints pruned locally to keep the Mac lean).

The following check reads current Hub metadata and manifests. Compare the returned revision with the pinned one above before interpreting any changes.

```bash
.venv/bin/python - <<'PY'
import json
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
repo = "xmanii/nimruz-caramel2-latents"
info = api.dataset_info(repo)
print(info.sha, info.last_modified, "private", info.private)
files = {s.rfilename for s in info.siblings}
shards = {f for f in files if f.startswith("shard_") and f.endswith(".pt")}
listed = set()
for name in sorted(f for f in files if f.startswith("manifest_") and f.endswith(".jsonl")):
    path = hf_hub_download(repo, name, repo_type="dataset", revision=info.sha)
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    parts = {r["shard"] for r in rows}
    listed.update(parts)
    print(name, len(rows), "rows", len({r["id"] for r in rows}), "IDs",
          len(parts), "shards", round(sum(r["dur"] for r in rows)/3600, 3), "hours")
print("missing", listed-shards, "unlisted", shards-listed)
print("progress", sorted(f for f in files if f.startswith("progress_")))
print("refs", sum(f.startswith("ref_clips/") for f in files))
for model in ("xmanii/pashmak-sanity-pilot", "xmanii/nimruz-caramel2-fa-ckpts"):
    m = api.model_info(model)
    print(model, "private", m.private, sorted(s.rfilename for s in m.siblings))
PY
```

## Historical Run 3A settings — superseded for overnight training

1. **Check Kaggle status and the private full-run repo first.** No uploaded checkpoint can also mean the first 500 steps are still running. For a fresh run, import the updated Notebook 2, enable Internet and the HF_TOKEN secret, select GPU T4 x2 and use Save & Run All. Zero Modal.
2. **Check startup.** Expect world size 2, 58,120 unique clips, 72,000 scheduled primary examples and the counts above. FP16 with FP32 trainables, GradScaler, gradient checkpointing and 8-bit AdamW. Effective batch 16 from 1 × 2 GPUs × 8 accumulation steps. Target 4,500 steps, warmup 150, cosine LR 1.2e-4 → 1.5e-5. Record finite losses, actual seconds per step and memory before estimating runtime.
3. **Check uploads every 500 steps.** The 11 h trainer cutoff may require another session. Resume from the latest complete safetensors/JSON pair. Keep dataset revision, seed, effective batch and total steps fixed. The trainer restores trainable weights and step, then skips consumed primary rows. Optimizer, scaler and augmentation RNG restart. A resumed run logs the remaining counts.
4. **Listen every 500 steps** using the same prompts, Mana reference and generation settings. Compare to pilot 500 and the prior full checkpoint. Track pronunciation, Ezafe, vowels, accent, pacing, omitted/repeated words, endings, pauses, tone and code-switching. Investigate alignment and normalization if quality stalls. Reserve the full 50-prompt benchmark for candidates. Add separate ASR transcription and normalized WER/CER. The benchmark CLI reports timing and HNR only.

## Reproduce a six-prompt audition on the M4

The [audition script](scripts/audition_pashmak.py) is tracked in Git. It merges the checkpoint, bakes `outputs/ref_clips/mana_ref_01.wav` and generates WAVs using absolute paths. The following example uses a temporary merged model and a new output directory to preserve the original pilot samples.

```bash
.venv/bin/python - <<'PY'
import subprocess, sys, tempfile
with tempfile.TemporaryDirectory(dir="outputs") as model:
    subprocess.run([sys.executable, "scripts/audition_pashmak.py",
        "--ckpt", "outputs/ckpts_pilot/checkpoints/ckpt_step_000500.safetensors",
        "--model-dir", model, "--samples-dir", "outputs/recheck_pilot_500",
        "--ref-wav", "outputs/ref_clips/mana_ref_01.wav",
        "--seed", "42", "--steps", "16", "--best-of", "2"], check=True)
PY
```

All Run 3A checkpoints (`500–4,500`) are already downloaded locally under `outputs/ckpts_full/checkpoints/`. To re-download any checkpoint pair:

```bash
.venv/bin/hf download xmanii/nimruz-caramel2-fa-ckpts checkpoints/ckpt_step_004500.safetensors checkpoints/ckpt_step_004500.json --local-dir outputs/ckpts_full
```

## Archived alternative RTX 4090 plan — inactive

1. **Commit & push Pashmak-2 code to GitHub `main`** (currently uncommitted locally; `30/30 pytest` verified passing at `22:42 Tehran`):
   - Modified: `nimruz_tts/lora.py`, `nimruz_tts/model_torch.py`, `train/dataset.py`, `train/train_caramel.py`, `train/export_mlx.py`, `scripts/audition_pashmak.py`, `AGENTS.md`, `ARCHITECTURE.md`, `HANDOFF.md`, `RUN_LOG.md`.
   - New: `nimruz_tts/g2p_negara.py`, `data/phonemize_manifests.py`, `tests/test_g2p_negara.py`, `scripts/train_rtx4090_v2.sh`.
   - Keep `brand/` untracked (paused branding side-quest).
2. **Spin up a 1× RTX 4090 (24 GB, ~\$0.51/hr) pod and run one command:**
   ```bash
   git clone https://github.com/xmannii/nimruz-tts && cd nimruz-tts
   export HF_TOKEN="hf_..."   # rotate token at https://huggingface.co/settings/tokens if not yet rotated
   MAX_STEPS=4500 ./scripts/train_rtx4090_v2.sh   # ~1.1–1.5h (~$0.65); or MAX_STEPS=9000 (~2.5–3h, ~$1.50)
   ```
   - Automatically downloads pinned 116-shard dataset (`rev 34a2f4d`), generates `phonemes_negara_v71_r4.jsonl` and pushes to `xmanii/nimruz-caramel2-latents`, creates private `xmanii/pashmak-v2-negara-ckpts`, and trains BF16 `--full-base-lm --text-mode phoneme --embed-lr-mult 2.0` (`593.5M` trainable params, `1,187 MB` ckpts) with auto-resume.
3. **Audition Pashmak-2 on M4 MLX (`--text-mode phoneme`):**
   ```bash
   .venv/bin/hf download xmanii/pashmak-v2-negara-ckpts checkpoints/ckpt_step_004500.safetensors checkpoints/ckpt_step_004500.json --local-dir outputs/ckpts_v2
   .venv/bin/python scripts/audition_pashmak.py \
     --ckpt outputs/ckpts_v2/checkpoints/ckpt_step_004500.safetensors \
     --model-dir outputs/tmp_v2_4500 \
     --samples-dir outputs/pashmak_v2_4500_samples \
     --ref-wav outputs/ref_clips/mana_ref_01.wav \
     --text-mode phoneme --seed 42 --steps 16 --best-of 2
   ```
   Compare head-to-head against Run 3A step `4,500` on the 6 prompts and run the full 50-prompt sealed benchmark + Whisper Persian WER/CER.
4. **Housekeeping & v2.5 production prep:**
   - Local disk cleaned (`11.1 GB → 4.4 GB` total: `2.6 GB weights/`, `1.1 GB .venv/`, `734 MB outputs/` including `ckpt_step_004500` + all listening WAVs + `ref_clips/`).
   - Verify zero CC-BY-SA in `nava_yt` before final commercial release; retain Apache-2.0 `LICENSE` + `NOTICE`.
   - Bake 5–10 consented Persian voices, add Iranian phone/date/currency edge cases to `textnorm.py`, and build the OpenAI-compatible FastAPI + 320 ms WebSocket streaming endpoint benchmarked on an 8 GB NVIDIA RTX GPU.
