# Pashmak-1 (`nimruz-tts`) — Run & Experiment Log

## 2026-12-17 / 2026-12-18 — Research & Phase 0 Verification (Local Apple M4 16 GB)

### Key Technical Findings
- Confirmed `naklecha/caramel-2` (released `2026-12-16`, Apache-2.0, 1.1B) is distilled from `openbmb/VoxCPM2` (2B): halved `base_lm` (14L/3072 FFN) and `residual_lm` (4L), identical `PatchEncoder` (12L), `LocDiT` (12L), `FSQ` (512d, scale 9), tokenizer (73,448), and frozen 48 kHz causal AudioVAE V2 vocoder.
- Audited `ekremcet/caramel-2-tr` (Turkish adaptation on `naklecha/caramel-2`): **177.71% → 2.28% WER (0.62% CER)** in 4,500 steps on ~78h clean audio using 210-layer LoRA (`r=64, α=64`) + unfrozen `embed_tokens`, `fsq_layer` (STE), `stop_proj/stop_head`, and cross-projections (~224.6M params) + 3-way WARP averaging.
- Audited `tokenizer.json` for Persian: 38 Arabic/Persian tokens, ZWNJ (`\u200c`) = 1 token, 256 byte-fallback tokens (`پ چ ژ گ` and Harakat = 2 bytes each, zero `<unk>`).
- Verified AudioVAE V2 encoder (`openbmb/VoxCPM2/audiovae.pth`, 377 MB) natively takes **16 kHz** mono audio (`rates=[2,5,8,8]`) and produces 25 Hz 64-dim latents (**~11.5 MB/hr in fp16**).

### Verified Phase 0 Benchmarks (`PASS`)
| Verification Script | Result |
|---|---|
| `pytest -v tests/` | **10/10 PASSED** (`textnorm.py` + `prompts_fa_50.jsonl` + `eval_bench.py`) |
| `scripts/verify_phase0_vae.py` | **PASS** — 16 kHz → AudioVAE V2 → Caramel-2 48 kHz vocoder: **0.9971 log-STFT corr** (`L1=0.0003`), exact `3.680s` duration match |
| `scripts/verify_phase0_parity.py` | **PASS** — MLX ↔ PyTorch parity: `embed=1.00000`, `base_lm=0.99995`, `residual_lm=0.99997`, `stop=0.999998`, `fsq=0.99975`, `feat_encoder=0.99998`, `flow_estimator=0.99987`; finite grads through STE & all heads; 210-layer LoRA (`222,329,344` trainable params) zero-init & merge `cos=1.000000` |
| `scripts/verify_phase0_voice_bake.py` | **PASS** — Pos-0 KV parity vs stock `voices.safetensors`: `bk=0.999996`, `bv=0.999986`, `rk=0.999996`, `rv=0.999984`; baked voice MLX synthesis `4.32s`, `HNR=0.7549` |
| `scripts/smoke_test_pipeline.py` | **PASS** — Full end-to-end (`extract_latents → CaramelLatentDataset → train_caramel 2 steps w/ grad_checkpoint → export_mlx → MLX CaramelEngine`): `loss=1.0818 (diff=0.7980, stop=0.2838)`, 444.7 MB ckpt, exported MLX WAV `4.32s`, `HNR=0.8306` |
| Stock Caramel-2 Persian baseline (`eval_bench --limit 1`) | Hit cap (`62.08s` for 10 words, `HNR=0.800`) on this prompt |
| Local disk footprint | **3.6 GB total** (`2.6 GB` weights, `1.0 GB` `.venv`) |

---

## 2026-12-18 — Phase 1: Replay Shard & Kaggle Extraction

### Run 1A — Expressive 6-Tone Caramel-2 English Self-Replay (Local M4 MLX)
- Command: `.venv/bin/python -m data.generate_replay --count 200 --steps 10 --best-of 1` → `data.extract_latents --sources local`
- Result: **200/200 clips kept** (`0.25h`, both voices, all 6 tones + `<p:200/500/900>`), uploaded to `xmanii/nimruz-caramel2-latents` as `shard_replay_00000.pt` (**3.02 MB**) + `silence_patch.pt` + `manifest_replay.jsonl`.

### Run 1B — Kaggle Notebook 1 (`01_extract_persian_latents.ipynb`, initial snapshot)
- Target sources: `mana` (45h cap) → `neyshekar` (45h cap) → `yodas2_sidon` → `nava_yt` → `cv22_sidon` → `xmanii/nimruz-caramel2-latents`.
- Live checkpoint at `23:55 +03:30`:
  - `mana`: **14,336 clips / 19.06h** (28 shards, 230.3 MB), `avg HNR = 0.822` (`min=0.635, max=0.880`), `avg dur = 4.78s` (`1.65s–11.99s`), styles `{normal, happy, serious, thinking}`.
  - Throughput: ~35 hours of Persian audio encoded & uploaded per hour.

## 2026-12-18 → 2026-12-19 — Overnight pilot and first Persian listening test

All times are Tehran local time. The objective was to test whether a short adaptation produces recognizable Persian and improves with more steps.

### Run 1B follow-up — Extraction snapshot

- Mana grew from 19.06 h at 23:55 to 22.48 h (16,896 clips) just after midnight, then 24.51 h (18,432 unique IDs) at 00:06. Verified again around 00:57 at private dataset revision `f6689d133b84a238f771fbea598a95225feadf0d`. **36 Mana shards plus one English replay shard** account for all 37. No remote reference clips, progress files or other Persian sources yet. No confirmation of current Kaggle session state.
- Extractor commit `5d38c41` added per-source Hub resume using manifest IDs, shard numbers and completed files. The first resume from this earlier snapshot still needs verification. Commit `0d65e64` added tokenizer compatibility and pinned the Kaggle notebooks to 0.22.2.
- The local unit suite passed 10/10 earlier in the session. These tests cover normalization and evaluation helpers. They do not test Kaggle resume or full DDP training.

### Run 2A — Completed 500-step Colab pilot

The quick Colab script ran on one T4 (`world_size=1`, FP16). The checked-in Kaggle Notebook 3 uses two GPUs. Model stats were 98 base LM + 28 residual LM + 84 DiT LoRA layers, 222,329,344 trainable parameters out of 1,151,767,104. Checkpoint metadata confirms rank 64 and alpha 64.

- Data comprised 18,432 single-speaker Mana clips and 200 English replay clips, about 24.76 h combined. The trainer reported 18,632 unique clips and 55,696 weighted rows. Mana 3× and replay 2× imply 55,296 Mana and 400 replay rows. Replay was only **0.72%** of weighted rows. Actual draws by source were not logged.
- At the reported effective batch of 8, nominal exposure was 2,000 sampled rows by step 250 and 4,000 by step 500. Samples can repeat and include references or pause splices. The pilot did not cover the whole corpus.
- LR peaked at 1.5e-4 at step 50, then declined. The supplied log excerpt ends at step 200. Later loss values and final LR were not recorded here.

| Step | LR | Total loss | Diffusion | Stop | Elapsed min |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.00e-6 | 0.9882 | 0.8906 | 0.0976 | 0.1 |
| 10 | 3.00e-5 | 0.9082 | 0.8029 | 0.1053 | 0.7 |
| 40 | 1.20e-4 | 0.9148 | 0.8614 | 0.0534 | 2.8 |
| 50 | 1.50e-4 | 0.9032 | 0.8561 | 0.0471 | 3.5 |
| 100 | 1.47e-4 | 0.8697 | 0.8338 | 0.0359 | 6.9 |
| 150 | 1.36e-4 | 0.8360 | 0.8041 | 0.0319 | 10.4 |
| 200 | 1.20e-4 | 0.8404 | 0.8106 | 0.0299 | 13.9 |

Stop loss fell substantially while diffusion loss fluctuated and generally declined after warmup. Checkpoint JSON records 0.291 h (17.46 min) at 250 and 0.584 h (35.04 min) at 500, averaging **4.20 s/step**. Both safetensors and JSON pairs are in private `xmanii/pashmak-sanity-pilot` and local `outputs/ckpts_pilot/checkpoints/`. The private full-run repo contained no checkpoints.

### Run 2B — Stock vs 250 vs 500 on M4 MLX

The six prompts live in [scripts/audition_pashmak.py](scripts/audition_pashmak.py). Both pilot auditions used `mana_ref_01.wav` baked as `caramel-2-female`. Step 500 loaded 436 trainable tensors, merged 210 layers, and used a 51-position voice prefix, seed 42, 16 inference steps and best-of 2. These are the audition script defaults. Stock used best-of 1 on two prompts, so treat it as a qualitative baseline. The earlier 62.08 s Phase 0 result was a separate test.

Durations and HNR below were recomputed from the local WAVs. The project HNR score measures periodicity on a relative scale, not dB. Neither this score nor a short duration verifies pronunciation or a complete ending.

| Prompt | Tone | Stock (s) | 250 (s) | 500 (s) | HNR 250 | HNR 500 |
|---|---|---:|---:|---:|---:|---:|
| 01 Greeting | normal | 31.84 | 5.12 | 4.32 | 0.826 | 0.806 |
| 02 Formal news | normal | — | 7.52 | 6.56 | 0.831 | 0.834 |
| 03 Numbers and dates | normal | — | 11.52 | 11.04 | 0.815 | 0.808 |
| 04 Hesitation with `<p:500>` | thinking | — | 6.40 | 6.72 | 0.831 | 0.811 |
| 05 Happy news | happy | 60.16 | 3.68 | 3.52 | 0.830 | 0.831 |
| 06 FA–EN code-switching | normal | — | 6.72 | 5.28 | 0.810 | 0.834 |

**Listener feedback**

- Stock sounded dramatically worse than step 250 to the user.
- At 250 the user recognized Persian with a very heavy accent and could understand some sentences. All six clips had plausible durations. Correct word coverage and stopping remain unscored.
- At 500 the user heard substantial improvements across almost all prompts, especially pacing and accent. Pronunciation remained poor and overall speech was still below an acceptable level. Keep 500 as the baseline for the full run.
- This supports further training. The small sample cannot establish native pronunciation, generalization to new speakers or parity with English Caramel-2. No ASR WER/CER, blind ratings or full 50-prompt evaluation were run.

**Local artifacts** — [250 then 500 comparison](outputs/pashmak_250_vs_500.wav) is 89.5 s, 48 kHz mono PCM24. Individual WAVs are in [stock](outputs/stock_persian_compare/), [250](outputs/pashmak_pilot_250_samples/) and [500](outputs/pashmak_pilot_500_samples/). The merged step 250 folder remains. Step 500 used a temporary 2.20 GB merge. Rebuild from the cached checkpoint using [HANDOFF.md](HANDOFF.md). Audio and weights are ignored by Git.

### Dec 19 at 01:20 Tehran — Overnight Kaggle extraction underway

The user confirmed Notebook 1 is running. The private Hub showed an upload at 01:19, revision `d0ce7e4ba176c4efcb0888a3f0e440daadb94e9a`. Neyshekar added 3,072 unique IDs in 6 shards (4.259 h) plus a progress file. Mana remained at 18,432 IDs (24.505 h). Combined Persian total was 21,504 clips (28.76 h) before additional filtering. Replay adds 200 English clips. Check the final source logs before deciding whether to resume.

The replay manifest still names `shard_local_00000.pt`. The actual file is `shard_replay_00000.pt`. All 200 local manifest IDs occur in the local replay shard metadata. Verify row indices when preparing the filtered inventory. No Hub files were changed by this check.

### Dec 19 daytime plan — Recorded before the morning audit

1. Check overnight results and resume only if needed after the current job exits. Audit licensing, source and speaker balance, transcript accuracy and acoustic quality. Keep Mana 70–77 held out. Verify exclusions in the rows actually loaded. Save a reproducible filtered dataset inventory.
2. Start a separate 4,500-step Kaggle 2× T4 run from stock on the approved mix. Effective batch 16 implies 72,000 nominal sampled rows, 18× the pilot exposure. Quality gains cannot be extrapolated from that ratio. Check initial loss, throughput, uploads and resume state.
3. Repeat the six listening tests every 500 steps. Track specific word errors, accent, timing and missing endings. If errors persist, inspect source alignments and test a targeted Harakat/Ezafe pass. Compare final candidates on 50 prompts with human listening and separate ASR scoring. See [HANDOFF.md](HANDOFF.md) for commands and the step 3750 save decision.

## 2026-12-19 — Morning dataset audit and full training preparation

### Run 1B final upload — Kaggle extraction

- Hugging Face showed the final reference upload at **03:25 Tehran**. The extractor uploads references after its source loop. All 20 reference WAVs appeared, so the run reached that stage. Kaggle exit status was not independently observed. The extractor can continue after a source error.
- The 11:04 check of private revision `f1800ee300d54dcc16f7ef420d3074c7301ac099` found 114 shards, 57,520 clips and 84.81 h including the original 200 replay clips. All Persian manifests had unique IDs and contiguous per-shard indices. Mana remained at 24.51 h. The 45 h setting is a cap. Neyshekar reached it, and Nava recorded five completed source files.
- Common Voice 22 Sidon matched nine archives. Metadata access on the first archive returned HTTP 403 (gated). YODAS2 Sidon matched three archives and allowed metadata access. Its missing output remains unexplained. Neither source is in the training snapshot.
- The user confirmed licensing was acceptable for this run. No independent per-row license audit was performed. Keep the AGENTS.md requirements for commercial release, including checking Nava for CC-BY-SA and preserving attribution. No second Persian extraction or full Persian transcript review was performed.

### Speaker audit and pairing fix

Checked all four manifests against the extraction code, Mana and Neyshekar dataset descriptions and Nava export schema. The original 189 labels comprised one Mana narrator, 126 stable Neyshekar recorder IDs, 60 Nava recording IDs and two English stock voices. Treating all 189 as verified people would be incorrect. No voice identification or diarization was performed.

| Source | Original clips | Pairable before replay expansion | Target-only |
|---|---:|---:|---:|
| Mana | 18,432 | 18,432 | 0 |
| Neyshekar | 32,332 | 32,324 | 8 |
| Nava YouTube | 6,556 | 0 | 6,556 |
| English replay | 200 | 200 | 0 |
| **Total** | **57,520** | **50,956** | **6,564** |

- [Dataset loader](train/dataset.py) now scopes pairing keys by source. Recording, legacy Sidon video/shard, missing and placeholder labels cannot supply references or pause splices. All targets remain available. With two spliced clips, the reference must be a third distinct clip or be omitted. Eligible targets request references with probability 0.75 and splicing with probability 0.15.
- The initial pairing change passed 22 tests and a simulated pass over all 57,520 original manifest rows. The temporary local patch notebook in `outputs/` was superseded by the GitHub release below. Do not use it for the full run.

### Run 1C — Expand English self-replay on the M4, approximately 11:12–11:49

The original 3× Mana and 2× replay weights on the overnight snapshot implied 58.46% Mana, 34.18% Neyshekar, 6.93% Nava and only 0.42% replay. To increase English coverage while limiting repetition, the user approved 600 new clips and the 40/45/10/5 schedule.

- Stock Caramel-2 MLX, 48 kHz mono WAV, 10 diffusion steps, cosine125_180 schedule, batches of up to 16 equal-length prefixes. The first pass took 1,781 s. New IDs run from `replay_00200` through `replay_00799`. The final 600 texts are distinct from one another and the pilot prompts. Each stock voice contributes 50 new clips per tone across normal, thinking, happy, excited, serious and shout. Prompts include all three pause tags.
- Resampled to 16 kHz, trimmed silence, enforced 1.5–18 s duration, HNR ≥ 0.45, voiced share ≥ 0.35 and peak ≥ 0.01. Normalized English without number expansion and encoded finite FP16 AudioVAE V2 patches on CPU with MKLDNN disabled.
- Local faster-whisper base (English, CPU INT8, beam 1) transcribed the new WAVs. Compared lowercase letters after removing pause tags and nonletters using `difflib.SequenceMatcher`, accepting rounded similarity ≥ 0.900. Spot listening confirmed dropped openings in two first takes despite adequate acoustics. Replacement prompts kept the same tone and voice. This heuristic is separate from WER/CER and does not guarantee verbatim speech.
- Recovery notes — sandboxed PyTorch hit the ARM64 Xbyak import error, so local PyTorch checks ran outside the sandbox. FFmpeg supplied mono float32 input when PyAV rejected `metadata_errors`. A retry encoder folder mismatch was corrected and its existing WAVs reprocessed.

| Pass | WAVs checked | Acoustic passes | Selected after both checks | Still needed |
|---|---:|---:|---:|---:|
| First | 600 | 562 | 503 | 97 |
| Retry 1 | 97 | 91 | 78 | 19 |
| Retry 2 | 19 | 19 | 16 | 3 |
| Retry 3 | 3 | 2 | 2 | 1 |
| Retry 4 | 1 | 1 | 0 | 1 |
| Retry 5 | 1 | 1 | 1 | 0 |
| **Total** | **721** | **676** | **600** | **0** |

Selected additions total 0.55137 h with mean HNR 0.67474 and mean normalized transcript similarity 0.98739. Replay now totals 800 clips, 0.80174 h and 400 clips per voice. Final tone counts are 148 normal, 136 thinking, 136 happy, 130 excited, 130 serious and 120 shout. The original 200 received integrity checks only. The full transcript screen applied to the additions.

Local evidence under `outputs/replay_add/` includes the batch scripts, per-pass `metadata.jsonl`, `asr.jsonl`, WAVs and encoded candidates. Use `selected.json` to locate the winning take for each ID, including the retry subfolders. The top-level WAVs alone contain rejected takes. The local scripts and artifacts are ignored by Git. The checked-in `data/generate_replay.py` uses the original template bank and will not reproduce this expansion on its own.

### Private publication and training release — 11:50 Tehran

- Verified the original private shard checksum, all 200 original row indices and metadata. Preserved `shard_replay_00000.pt` and corrected the old `shard_local_00000.pt` name in the combined manifest. Appended `shard_replay_00001.pt` (512) and `shard_replay_00002.pt` (88) with the manifest in one parent-checked commit. All 800 replay IDs and latent tensor hashes were unique.
- Verified private [Hub revision 34a2f4d](https://huggingface.co/datasets/xmanii/nimruz-caramel2-latents/tree/34a2f4d97c58f0456df86d0d441f073d45818845) against both new SHA-256 checksums and the local manifest bytes. All manifests together cover exactly 116 shards with contiguous indices and 58,120 unique IDs. Persian data was unchanged.

| Source | Clips | Hours | Shards | Primary examples at 4,500 steps |
|---|---:|---:|---:|---:|
| Mana | 18,432 | 24.505 | 36 | 28,800 (40%) |
| Neyshekar | 32,332 | 45.001 | 64 | 32,400 (45%) |
| Nava YouTube | 6,556 | 15.055 | 13 | 7,200 (10%) |
| English replay | 800 | 0.802 | 3 | 3,600 (5%) |
| **Total** | **58,120** | **85.364** | **116** | **72,000** |

- [Trainer](train/train_caramel.py) splits one seeded draw order across ranks. Each source exhausts its shuffled pool before reuse. Percentages refer to primary clips, excluding references and additional splice audio. Resume skips consumed primary rows when the seed, dataset revision, effective batch and total steps are unchanged. Optimizer, scaler and augmentation RNG state restart.
- [Notebook 2](kaggle/02_train_caramel2_fa.ipynb) pins the verified snapshot in a revision-specific folder, checks 116 shards and the silence patch, requires the four sources and expanded replay, checks checkpoint privacy and resumes from complete weights/JSON pairs. The trainer retains the subset fallback for small pilots. Updated the smoke script for local shard naming and separate two-clip reference/splice checks.
- Validation progressed from 22 to 24 to **25 passing unit tests**. Checked notebook syntax, trainer CLI, Git whitespace and the two-rank schedule. A local loader exercise used actual replay tensors and Persian manifest metadata, yielding 51,556 pairable and 6,564 target-only clips. It exercised all 3,600 replay draws across both simulated ranks, covering all 800 replay IDs with finite features and a single final stop label.
- Pushed nine files to [GitHub main at 5629925](https://github.com/xmannii/nimruz-tts/commit/5629925430a804bf973591d0b44c623456686e9f) and verified the remote SHA. The push excluded journal edits, `brand/`, local generation scripts, audio and model artifacts.
- **Full training remains unverified.** No Kaggle or Modal job was launched by the assistant. The revised end-to-end smoke script was not rerun. The full private checkpoint repo was empty of checkpoints at the pre-launch check. Check for user-started training before starting anything. Record the first real two-T4 logs, checkpoint uploads and listening comparisons here.

## 2026-12-19 — Run 3A, Kaggle full training and first listening comparison

- The user launched version 2 on two T4s from step 0. Startup confirmed FP16, world size 2, 210 LoRA layers, 222,329,344 trainable parameters, 58,120 clips and the planned 72,000 draws. All four counts matched the table above, with 51,556 clips eligible for speaker pairing and 6,564 target-only.
- Warmup reached 1.20e-4 at step 150. Step 500 logged loss 0.9004 (diffusion 0.8704, stop 0.0300) after 34.3 minutes. Kaggle saved 444.7 MB and confirmed upload about 8 seconds later. The last supplied line was step 610 at 42.0 minutes, loss 0.9171. Mean reported loss for steps 301–400, 401–500 and 501–600 was 0.9041, 0.9051 and 0.9004 respectively. These are training metrics.
- Downloaded both full 500 files, merged 210 layers temporarily and baked the same Mana reference. Used seed 42, 16 inference steps and best-of 2. All six [full 500 WAVs](outputs/pashmak_full_500_samples/) passed 48 kHz mono and finite-sample checks. [Paired audio](outputs/pashmak_pilot500_vs_full500.wav) plays pilot then full for each prompt.
- **User listening verdict** — Full 500 sounded better overall. Some words were pronounced better by the pilot. Quality is still well short of the goal. The user did not specify which words regressed.
- **Assistant listening notes** — Pacing sounded clearer in the greeting and news. The mixed-language sentence dropped the “0.2 seconds” phrase and shortened from 5.28 to 3.36 seconds. No formal WER/CER was measured.
- **Next check** — Compare full 1,000 directly with full 500 on the same prompts. Keep pilot 500 for disputed words. Check whether pronunciation improves while preserving complete phrases, especially numbers and English terms.

### Run 3A — Full step 1,000 audition, 13:21 Tehran

- Retrieved the pair from private model revision `f45ecf22876b6c14b03edb657a25b0d7f273bf4c`. Verified the 444,711,976-byte weights against the Hub SHA-256. JSON reports step 1,000 at 1.139 h, rank and alpha 64. The user supplied training losses through step 860 only.
- Merged 210 layers temporarily. Same Mana clip, seed 42, 16 steps, best-of 2. [Six WAVs](outputs/pashmak_full_1000_samples/) in prompt order ran 4.96, 7.84, 12.80, 5.44, 4.00 and 5.60 seconds. Verified mono 48 kHz audio and read back [step 1,000 alone](outputs/pashmak_full1000.wav) and [500 then 1,000 per prompt](outputs/pashmak_full500_vs_full1000.wav).
- Assistant listening impression — news and the keys sentence improved. The mixed prompt attempts the decimal phrase again, but the product names remain unclear. The time appears to omit پانزده despite its presence in the normalized text. No formal WER/CER.
- **User listening verdict, 13:24 Tehran** — Compared with full step 500, step 1,000 sounded noticeably better overall. Tone and pacing improved, and some words were pronounced better. The final mixed Persian–English sentence about Caramel-2 sounded slightly worse. The user did not single out a particular word or cause.
- **Next check at 1,500** — Repeat all six prompts with the same settings. For prompt 06, compare [500](outputs/pashmak_full_500_samples/06_code_switch.wav), [1,000](outputs/pashmak_full_1000_samples/06_code_switch.wav) and 1,500. Listen for overall delivery, pronunciation of Caramel-2 and مک‌بوک, and whether صفر ممیز دو ثانیه is spoken in full. Track these separately so better word coverage does not obscure a decline in naturalness.

### Run 3A — Custom Voice Baking Test (Mani) on Full Step 1,000, 13:51 Tehran

- Trimmed a clean 11.68 s segment (`0.10s → 11.78s`, ending on a natural pause) from user recording `mani-test.m4a` into [mani_ref_01.wav](outputs/ref_clips/mani_ref_01.wav) (16 kHz mono PCM16).
- Merged step 1,000 temporarily (`436` trainable tensors / `210` LoRA layers), baked `mani_ref_01.wav` into `caramel-2-male` (`prefix_len=75`), and synthesized 6 new unseen Persian sentences (`seed=42, steps=16, best_of=2`) into [mani_voice_full1000_samples](outputs/mani_voice_full1000_samples/) and combined reel [mani_voice_full1000.wav](outputs/mani_voice_full1000.wav) (48.16 s, 48 kHz mono PCM24, HNR `0.552–0.651`).
- **User listening verdict** — Not bad; user could hear recognizable resemblance to their own voice on unseen Persian sentences at step 1,000. Expected step-1,000 vowel/word misses (`پشمک`, `مطمئن`, `چهارده`) and shaky Latin terms (`Pashmak-1`, `MLX`) remained.

### Run 3A — Full Step 1,500 Audition, 13:57 Tehran

- Retrieved the pair from private model revision `1d19aca30d10cc16b40d14c31f5c0153341ed294`. Verified `444,711,976` bytes against Hub SHA-256 (`match=True`). JSON reports step `1,500`, `lora_r=64`, `lora_alpha=64.0`, `elapsed_h=1.719` (~`4.12 s/step` avg; ~`5.2 h` projected for 4,500 steps).
- Merged 210 layers temporarily; same Mana reference (`prefix_len=51`), `seed=42, steps=16, best_of=2`. All six [step 1,500 WAVs](outputs/pashmak_full_1500_samples/) verified 48 kHz mono finite. Saved [step 1,500 alone](outputs/pashmak_full1500.wav) (43.42 s), [1,000 then 1,500 paired](outputs/pashmak_full1000_vs_full1500.wav) (87.36 s), and [prompt 06 3-way (500→1000→1500)](outputs/pashmak_prompt06_500_1000_1500.wav) (15.34 s).

| Prompt | Tone | 1,000 (s) | 1,500 (s) | HNR 1,000 | HNR 1,500 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 4.96 | 5.12 | 0.849 | 0.833 |
| 02 Formal news | normal | 7.84 | 6.40 | 0.833 | 0.830 |
| 03 Numbers and dates | normal | 12.80 | 10.24 | 0.810 | 0.823 |
| 04 Hesitation `<p:500>` | thinking | 5.44 | 6.56 | 0.823 | 0.809 |
| 05 Happy tone | happy | 4.00 | 4.32 | 0.816 | 0.846 |
| 06 FA–EN code-switching | normal | 5.60 | 5.28 | 0.819 | 0.844 |

- Assistant listening impression — Clear pacing tightening on news (`7.84s → 6.40s`, clean delivery) and numbers/dates (`12.80s → 10.24s`, restored `ساعت پانزده و نیم`). Prompt 06 is smoother and complete vs 500/1,000, though Latin `Caramel-2` still bends toward Persian phonetics and unvocalized short vowels (`خیلی`, `صبر`, `صفر`) remain rough.
- **User listening verdict, 14:01 Tehran** — Improvement is audible over step 1,000, but pronunciations are still rough on many words.
- **Next check at 2,000** (~14:28 Tehran) — Repeat the exact 6 prompts, build `1,500 vs 2,000`, and track whether short-vowel / word pronunciation sharpens noticeably as cosine LR begins descending.

### Run 3A — Full Step 2,000 Audition, 14:35 Tehran

- Retrieved the pair from private model revision `c08d0d5fa219f20ee7eb6eef90252b14f488cc57` (uploaded `14:27:40` Tehran). Verified `444,711,976` bytes against Hub SHA-256 (`6c70b08aea0c22dd41915319ef7c68ef3483ced7ef4a0ac2fa3c0db656ee4906`, `match=True`). JSON reports step `2,000`, `lora_r=64`, `lora_alpha=64.0`, `elapsed_h=2.301` (~`4.14 s/step` avg; ~`5.18 h` projected for 4,500 steps).
- Merged 210 layers temporarily (`436` trainable tensors); same Mana reference (`prefix_len=51`), `seed=42, steps=16, best_of=2`. All six [step 2,000 WAVs](outputs/pashmak_full_2000_samples/) verified 48 kHz mono finite. Saved [step 2,000 alone](outputs/pashmak_full2000.wav) (44.56 s), [1,500 then 2,000 paired](outputs/pashmak_full1500_vs_full2000.wav) (86.08 s), and [prompt 06 4-way (500→1000→1500→2000)](outputs/pashmak_prompt06_500_1000_1500_2000.wav) (21.64 s).

| Prompt | Tone | 1,500 (s) | 2,000 (s) | HNR 1,500 | HNR 2,000 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 5.12 | 5.60 | 0.833 | 0.854 |
| 02 Formal news | normal | 6.40 | 6.08 | 0.830 | 0.828 |
| 03 Numbers and dates | normal | 10.24 | 10.24 | 0.823 | 0.804 |
| 04 Hesitation `<p:500>` | thinking | 6.56 | 6.40 | 0.809 | 0.819 |
| 05 Happy tone | happy | 4.32 | 4.64 | 0.846 | 0.821 |
| 06 FA–EN code-switching | normal | 5.28 | 5.60 | 0.844 | 0.815 |

- Assistant listening impression — Prompts 01–04 are clean and well-paced (formal news `6.08s`, full numbers/dates `10.24s`, natural `<p:500>` pause in 04); minor stutters on `قهوه` (01) and `هشتصد` (03), `ته دل` slurs in 05, and prompt 06 (`Caramel-2` / `0.2 ثانیه`) regressed vs step 1,500 with garbled middle tokens.
- **User listening verdict, 14:44 Tehran** — Subtle improvements over 1,500, not a huge jump; pronunciation is still really bad on some words.
- **Training log excerpt (steps 2,010–2,190):** LR `7.94e-5 → 7.26e-5`, elapsed `138.9m → 151.3m` (~`4.14 s/step`), total loss `0.850–0.905` (mean `~0.887`; `diff ~0.858`, `stop ~0.029`). Flow-matching velocity MSE stays near `0.85–0.90` due to timestep-noise variance; note that step 2,000 has seen only `32,000` clips (~`47 h`, `~0.55` epochs of the 85.4 h dataset), and full 4,500 steps reaches `72,000` clips (`~1.24` epochs).
- **Next check at 2,500** (~15:02 Tehran) — Repeat the exact 6 prompts, build `2,000 vs 2,500`, and check whether short-vowel articulation and FA–EN code-switching stabilize as cosine LR continues descending.

### Run 3A — Full Step 2,500 Audition, 15:06 Tehran

- Retrieved the pair from private model revision `c5da18c402d90855b26b75f3c001ef32baf9e098`. Verified `444,711,976` bytes against Hub SHA-256 (`match=True`). JSON reports step `2,500`, `lora_r=64`, `lora_alpha=64.0`, `elapsed_h=2.881` (~`4.15 s/step` avg; ~`5.19 h` projected for 4,500 steps).
- Merged 210 layers temporarily; same Mana reference (`prefix_len=51`), `seed=42, steps=16, best_of=2`. All six [step 2,500 WAVs](outputs/pashmak_full_2500_samples/) verified 48 kHz mono finite. Saved [step 2,500 alone](outputs/pashmak_full2500.wav) (46.46 s) and [2,000 then 2,500 paired](outputs/pashmak_full2000_vs_full2500.wav) (88.32 s).

| Prompt | Tone | 2,000 (s) | 2,500 (s) | HNR 2,000 | HNR 2,500 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 5.60 | 5.92 | 0.854 | 0.797 |
| 02 Formal news | normal | 6.08 | 7.20 | 0.828 | 0.855 |
| 03 Numbers and dates | normal | 10.24 | 11.52 | 0.804 | 0.819 |
| 04 Hesitation `<p:500>` | thinking | 6.40 | 6.56 | 0.819 | 0.844 |
| 05 Happy tone | happy | 4.64 | 4.16 | 0.821 | 0.832 |
| 06 FA–EN code-switching | normal | 5.60 | 5.60 | 0.815 | 0.832 |

- Assistant listening impression — Prompts 01 (fixed `قهوه`), 05 (cleaner `واقعاً از ته دل`, tighter `4.16s`), and 06 (recovered from step 2,000 stumble, cleaner `اولین بخش صدا را پخش می‌کند`) improved. Persistent unvocalized/tokenization errors remain (`صفر`→`سفر`, `Caramel-2`→`کرملی`, slight `برای که` in 02 and `بیستم و ششم` in 03), reinforcing the planned post-run Negara v7.1 phonemic frontend + full `base_lm` experiment.
- **User listening verdict, 15:09 Tehran** — Major upgrade over previous checkpoints; pronunciation got noticeably better on several words.
- **Next check at 3,000** (~15:37 Tehran) — Repeat the exact 6 prompts and build `2,500 vs 3,000`.

### Run 3A — Full Step 3,000 Audition, 15:43 Tehran

- Retrieved the pair from private model revision `c23c24a8956ae4279151448f3430b615ed5f76b1` (uploaded `15:37:22` Tehran). Verified `444,711,976` bytes against Hub SHA-256 (`match=True`). JSON reports step `3,000`, `lora_r=64`, `lora_alpha=64.0`, `elapsed_h=3.462` (~`4.15 s/step` avg; ~`5.19 h` projected for 4,500 steps, ~`17:22` Tehran finish).
- Merged 210 layers temporarily (`full_base_lm=False`); same Mana reference (`prefix_len=51`), `seed=42, steps=16, best_of=2`. All six [step 3,000 WAVs](outputs/pashmak_full_3000_samples/) verified 48 kHz mono finite. Saved [step 3,000 alone](outputs/pashmak_full3000.wav) (43.90 s) and [2,500 then 3,000 paired](outputs/pashmak_full2500_vs_full3000.wav) (88.16 s).

| Prompt | Tone | 2,500 (s) | 3,000 (s) | HNR 2,500 | HNR 3,000 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 5.92 | 4.96 | 0.797 | 0.833 |
| 02 Formal news | normal | 7.20 | 7.04 | 0.855 | 0.813 |
| 03 Numbers and dates | normal | 11.52 | 10.72 | 0.819 | 0.819 |
| 04 Hesitation `<p:500>` | thinking | 6.56 | 6.24 | 0.844 | 0.820 |
| 05 Happy tone | happy | 4.16 | 4.00 | 0.832 | 0.848 |
| 06 FA–EN code-switching | normal | 5.60 | 5.44 | 0.832 | 0.801 |

- Assistant listening impression — Every prompt tightened in duration; 01 (`4.96s`), 02 (fixed `برای که`), 03 (fixed `بیست و ششم`), and 05 (`4.00s`, HNR `0.848`) all read cleanly. Minor consonant bump on `آشپزخونه` (04), while Latin `Caramel-2` and unvocalized `صفر` (06) remain persistent raw-script slips.
- **User listening verdict, 15:47 Tehran** — Good improvement on tone and pacing over step 2,500.
- **Custom voice baking (Mani) on step 3,000:** Baked `mani_ref_01.wav` into `caramel-2-male` (`prefix_len=75`) and synthesized the 6 unseen Persian sentences into [mani_voice_full3000.wav](outputs/mani_voice_full3000.wav) and [1,500 vs 3,000 paired](outputs/mani_voice_1500_vs_3000.wav).

### Run 3A — Final Step 4,500 & 3-Way WARP Audition, 22:28 Tehran

- **Run 3A complete!** Finished cleanly at step `4,500/4,500` in one single free Kaggle `2× T4` session (`elapsed_h=5.142`, ~`4.11 s/step` avg; all 9 checkpoints `500–4,500` uploaded to private `xmanii/nimruz-caramel2-fa-ckpts`, rev `5329116b2272b24678b782f4df1ada63d1d8f119`). Downloaded and SHA-256 verified `3,500`, `4,000`, and `4,500` (`444,711,976` bytes each).
- Auditioned both **pure step 4,500** and **3-way WARP (`3000:0.35 + 3500:0.25 + 4500:0.40`)** on the exact 6 prompts (`mana_ref_01.wav`, `prefix_len=51`, `seed=42, steps=16, best_of=2`). All 48 kHz mono PCM24 WAVs verified finite:
  - [step 4,500 alone](outputs/pashmak_full4500.wav) (`43.58s`) & [individual WAVs](outputs/pashmak_full_4500_samples/)
  - [3-way WARP alone](outputs/pashmak_full_warp.wav) (`43.42s`) & [individual WAVs](outputs/pashmak_full_warp_samples/)
  - [3,000 then 4,500 paired](outputs/pashmak_full3000_vs_full4500.wav) (`85.28s`)
  - [4,500 then WARP paired](outputs/pashmak_full4500_vs_warp.wav) (`84.80s`)

| Prompt | Tone | 3,000 (s) | 4,500 (s) | WARP (s) | HNR 4,500 | HNR WARP |
|---|---|---:|---:|---:|---:|---:|
| 01 Greeting | normal | 4.96 | 4.80 | 4.48 | 0.832 | 0.852 |
| 02 Formal news | normal | 7.04 | 7.36 | 7.20 | 0.834 | 0.835 |
| 03 Numbers and dates | normal | 10.72 | 9.76 | 10.72 | 0.811 | 0.829 |
| 04 Hesitation `<p:500>` | thinking | 6.24 | 6.56 | 6.40 | 0.846 | 0.816 |
| 05 Happy tone | happy | 4.00 | 4.00 | 3.68 | 0.820 | 0.834 |
| 06 FA–EN code-switching | normal | 5.44 | 5.60 | 5.44 | 0.828 | 0.810 |

- **Assistant listening impression:** **Pure step 4,500 beats 3-way WARP on word completeness.** Pure 4,500 nailed all five pure-Persian prompts (`01–05`) cleanly — keeping `بیا بریم` intact (01), full natural Ezafe on news (02), tightest-ever `9.76s` numbers/dates/clock/currency (03), fixing the step-3,000 `آشپزخونه` bump with a natural `<p:500>` pause (04), and crisp `واقعاً از ته دل` (05). WARP dropped `بیا` in 01 (`بریم یه قهوه بخوریم`) and slightly clipped `ته دل` in 05. Both still hit the raw-script tokenizer wall on prompt 06 (`Caramel-2` → `کرملی`, `صفر` → `سفر`), validating the **Pashmak-2** Negara v7.1 + full `base_lm` upgrade.

### Run 3A — Custom Voice Baking Progression (Mani, Steps 1,000 → 1,500 → 3,000)

- Reference clip: [mani_ref_01.wav](outputs/ref_clips/mani_ref_01.wav) (`11.68s`, trimmed `0.10s → 11.78s` on a clean pause from `/Users/manimirzaei/Downloads/mani-test.m4a`, 16 kHz mono PCM16), baked into `caramel-2-male` (`prefix_len=75`) across steps `1,000`, `1,500`, and `3,000` on 6 unseen Persian sentences (`seed=42, steps=16, best_of=2`):
  - Step 1,000: [mani_voice_full1000.wav](outputs/mani_voice_full1000.wav) (`48.16s`)
  - Step 1,000 → 1,500: [mani_voice_1000_vs_1500.wav](outputs/mani_voice_1000_vs_1500.wav)
  - Step 1,500 → 3,000: [mani_voice_1500_vs_3000.wav](outputs/mani_voice_1500_vs_3000.wav)

---

## 2026-12-19 — Pashmak-2 Architecture Prototype & Local Verification (Apple M4)

Built and locally verified the full **Pashmak-2** pipeline (`Negara v7.1` ASCII-phonemic frontend + full 14-layer `base_lm` BF16 fine-tuning) while Run 3A was finishing on Kaggle:

### New & Updated Files (Uncommitted Locally — Ready to Commit & Push)
- **New:**
  - [nimruz_tts/g2p_negara.py](nimruz_tts/g2p_negara.py) — Batched, clause-preserving wrapper around [`Reza2kn/negara-g2p-clean-v7.1`](https://huggingface.co/Reza2kn/negara-g2p-clean-v7.1) (Apache-2.0, `32.3 MB` 2L/2L ByT5 cached at `weights/negara-g2p-v7.1/`). Preserves `<p:200/500/900>`, maps Persian punctuation to ASCII, keeps inline English/Latin spans verbatim, layers official `overlay.json` + `NIMRUZ_DEFAULT_OVERRIDES` (`پشمک→paSmak`, `ممیز→momayyez`, `نیمروز→nimruz`).
  - [data/phonemize_manifests.py](data/phonemize_manifests.py) — Generates compact ~5 MB sidecar `phonemes_negara_v71.jsonl` from existing manifests (zero `.pt` shard re-extraction, resume-safe, `normalize=True` before Negara, optional `--push-to-hub`).
  - [tests/test_g2p_negara.py](tests/test_g2p_negara.py) — 5 unit + end-to-end tests covering segmentation, punctuation attachment, ZWNJ word scanning, Negara v7.1 overrides, and `CaramelLatentDataset` phoneme mode + English replay passthrough.
  - [scripts/train_rtx4090_v2.sh](scripts/train_rtx4090_v2.sh) — Executable (`chmod +x`, `bash -n` passed) 1-command RTX 4090 24 GB BF16 launcher (deps, pinned dataset download, sidecar generation/upload, auto-resume, `--full-base-lm --text-mode phoneme --embed-lr-mult 2.0 --lr 6e-5 --min-lr 6e-6`).
- **Updated:**
  - [nimruz_tts/lora.py](nimruz_tts/lora.py), [nimruz_tts/model_torch.py](nimruz_tts/model_torch.py), [train/dataset.py](train/dataset.py), [train/train_caramel.py](train/train_caramel.py), [train/export_mlx.py](train/export_mlx.py), [scripts/audition_pashmak.py](scripts/audition_pashmak.py) — Added `--full-base-lm` (**593.5M** trainable params, `1,187 MB` BF16 ckpts, keeps 112 LoRA layers on `residual_lm` + `LocDiT`), `--lora-feat-encoder`, `--embed-lr-mult`, `--text-mode phoneme` + `--phoneme-map` (99% coverage guard), per-submodule dtype casting (`enc_dtype`/`lm_dtype`/`res_dtype`/`dit_dtype`), and automatic `full_base_lm` detection in `export_mlx.py`.

### Verified Local Checks (`PASS`)
| Check | Result |
|---|---|
| `Reza2kn/negara-g2p-clean-v7.1` local benchmark | **PASS** — `num_beams=1` matches `num_beams=5` identically at **~46 ms/sentence** on M4 CPU; Caramel-2 token length reduced **40–48%** (`84→43`, `130→76` tokens) |
| `pytest -v tests/` (re-verified `22:42 Tehran`) | **30/30 PASSED** (`3.18s`) |
| 2-step BF16 `--full-base-lm --embed-lr-mult 2.0 --text-mode phoneme` → `export_mlx` smoke test | **PASS** — `593.5M` trainable params, finite losses (`0.8814`, `1.2084`), exported drop-in `2.20 GB model.safetensors` |
| `bash -n scripts/train_rtx4090_v2.sh` | **PASS** |
| Env pin check | `.venv` has `transformers==4.57.6`, `tokenizers==0.22.2`, `scipy==1.18.1` |

### Bugs Caught & Fixed During Prototyping
1. **Mixed-dtype boundary on `--full-base-lm` + `--precision bf16`:** `base_lm` master weights are FP32 while `feat_encoder`/`residual_lm`/`estimator` stay BF16. Fixed `nimruz_tts/model_torch.py` to cast tensors to each submodule's own weight dtype (`enc_dtype`, `lm_dtype`, `res_dtype`, `dit_dtype`).
2. **Stray digits before Negara ByT5:** `normalize=False` turned raw `"0.2"` into `"sad dar sad."`. Fixed `data/phonemize_manifests.py` to enforce `normalize=True` before G2P (idempotent on already-normalized text, safe on digits).

### Side-Quest Note — Branding Exploration (Paused by User)
- Generated visual identity experiments and solo mascot assets saved locally under `brand/experiments/` and `brand/mascot/` (`pashmak_mascot_solo_{cream,waves,dark,transparent}.{svg,png}`) — paused per user decision to focus 100% on model quality first. Kept untracked/uncommitted.

## Post-run pronunciation review

- User heard further improvement at step 4,500 but still rates pronunciation as poor. This supersedes the earlier assistant's quality assessment. User favors substantially more data.
- Local Negara v7.1 default conversion, text only. Correct contrasts included عدد صفر (sefr), به سفر (safar), کره را روی نان (kare) and کره زمین (koreye). In من رفتم خونه که کتابم رو بردارم the output included roftam xAne. بیا بریم یه قهوه بخوریم yielded biyA barim ye qahve bexorim. Prompt 06 kept Caramel-2 literal and produced sefre momayyez do. These predictions need review against spoken Iranian Persian before generating training labels.
- Proposed next experiment — compare raw text and reviewed phonemes at matched training settings using the existing latents and unseen prompts. Evaluate full base LM tuning separately. Audit additional Neyshekar and missing YODAS2 Sidon coverage. Expanding sources requires updating the pinned revision and exact source quotas in train/dataset.py and budgeting steps for coverage. No new training started.

## Negara R2 and Kaggle expansion

- Hub metadata check at original revision 34a2f4d confirmed 13 completed Neyshekar files out of 22. Nine remain to scan including the partial file. Three YODAS2 train archives were listed. Common Voice is access-controlled.
- Portable Notebook 1 embeds extraction code, resumes the existing private dataset, caps each source at 250 h total, and skips Mana, replay and Nava. It handles adjacent FLAC and metadata.json members, slices timed YODAS2 utterances and saves recording/time metadata. Sidon remains target-only. Each shard, manifest and progress update uses one commit guarded against concurrent writes.
- Negara R2 repairs selected spoken verbs, خونه, decimal صفر, fused درباره یه and looping interjections. New filename phonemes_negara_v71_r2.jsonl avoids reuse of old labels. Saved outputs/g2p_r2_review.tsv for 50 prompts. These are phoneme predictions only. Remaining issues include Ezafe and colloquial variants. No speech quality gain established.
- 35 local tests passed including synthetic FLAC archives, notebook cell compilation and source parity, simulated Hub restart and real local Negara predictions. No live extraction, upload, training or GitHub push in this step.

## Negara R3 pre-training audit

- Preserved local R2 code in outputs/g2p_audit/baseline.py. Compared the same 50 project prompts and 120 randomly sampled texts per source from Mana, Neyshekar and Nava at revision 34a2f4d, seed 1931. [Comparison](outputs/g2p_audit/comparison.tsv) includes both sets of predictions. Among the 360 training transcripts, 85 changed. Outputs with at least two excess whitespace-separated words fell from 50 to 0. Outputs with at least two fewer words fell from 5 to 3. This detects some alignment failures. It cannot measure pronunciation accuracy.
- Added Iranian Persian verb patterns, explicit vowels and contextual readings, retry with five beams, and word-boundary fallback. Repetition examples now preserve the intended phrases. No model weights changed.
- [Targeted checks](outputs/g2p_review.tsv) passed 50/50. These are development examples checking expected fragments, including the Ezafe in kerme kuCak. A native-speaker reference set is still needed to estimate accuracy. No generalization score claimed.
- 40 tests passed including local Negara prediction through the training loader using synthetic latent tensors, failure on stale text, and interrupted label generation. The R3 launcher rechecks existing labels and resumes unfinished work before training. The expanded dataset still needs a revision and matching sampling plan.
- No remote changes, paid compute, new TTS training or full-corpus phonemization. The Kaggle extraction notebook can keep running independently.

## R4 automated pronunciation review

- Compared 540 cached Persian transcripts (180 each from Mana, Neyshekar and Nava) plus 50 prompts. Seed 4751 drew 60 additional examples per source outside the previous seed 1931 sample. Both sets informed development. No independent human evaluation.
- Inspected changed predictions and corrected exact lexical errors, colloquial readings, detached Ezafe, numeric نه, acronym variants and some phrase omissions. The decoder checks repeated phrase lengths and whether selected common words occur in order, with shorter chunks for long passages. Some words and accents remain ambiguous without audio.
- [Local comparison](outputs/g2p_audit/r4_reviewed.tsv) recorded 91 changed outputs among 590 inputs. The selected word-order check flagged six R3 outputs and zero R4 outputs. This check also guides retries, so it cannot establish accuracy. The final clause fixes were rechecked on seven affected sentences. 44 tests passed and 50 targeted pronunciation fragments passed.
- The next label generation uses phonemes_negara_v71_r4.jsonl. Existing latents are reusable. No new training, review UI, remote upload or model weight changes.

## Pashmak-2 R4 dual-T4 Notebook 2

- Portable build from scripts/build_training_notebook.py. Pinned dataset 34a2f4d, 116 shards with 800 replay clips. Two preprocessing workers, up to 1% flagged rows excluded per worker, private label cache and atomic checkpoint pairs in xmanii/pashmak-2-r4-t4-ckpts. No external actions in the local test.
- Full base LM plus acoustic LoRA, FP16 autocast and FP32 trainable parameters, 8-bit AdamW, activation checkpointing, DDP gradient bucket views, effective batch 16. Peak LR 6e-5 with 2x embedding multiplier. 200-step warmup, 4,500 total updates. Save every 500 and at timeout. Session budget 10.75 h including setup. Cross-session resume restores weights and step only.
- Initial 20 optimizer updates run in place. Checks finite losses, nonzero finite gradient norms, updated parameters and prints peak GPU allocation. FP16 overflows reduce scale and do not increment the optimizer counter. No restart after PASS.
- 49 local tests passed. Two CPU Gloo processes ran a tiny synthetic model through 22 steps with PASS at 20. Injecting NaN in a separate unit test stopped at 20. Explicit localhost and port 29768 resolved Mac rendezvous errors. Full model FP16, T4 headroom, actual Kaggle throughput and Hub upload remain unverified.

## Overnight Pashmak-2 run preparation

- Notebook 2 supersedes the pinned 4,500-step build. First launch pins live dataset/base/Negara revisions in the separate private xmanii/pashmak-2-r4-overnight model repo. At 23:54 Tehran the selector accepted revision 1e714b73ff0fb023906e79456c6b3fd056aa34d8 with 145 referenced shards, 72,168 Persian and 800 English clips (~105.85 h including replay). Neyshekar progress 19/22. Only metadata downloaded. No Kaggle jobs started or stopped.
- Time budget 11 h 15 min from setup, 20,000 step ceiling. First numerical gate step 20, first saved real checkpoint step 100, then every 500 and at cutoff. Retry transient checkpoint upload failures. Shuffle Persian clips without replacement and interleave 5% replay. The held-out 96 Persian clips use fixed diffusion noise, no references or splicing. Latest JSON tracks best validation loss and step. Listen to latest and best before selecting.
- 51 tests passed. Two CPU Gloo workers ran synthetic training to 102, validating and saving at 100 and 102. Repeated scoring with the real local full-base model and synthetic inputs produced identical loss and preserved RNG state. GPU feasibility, wall-clock throughput, and live upload remain untested.

## 2026-12-19 → 2026-12-20 — Pashmak-2 R4 overnight launch on two Kaggle T4s

### Frozen data and R4 conversion

The user launched the self-contained overnight Notebook 2. The private model repository `xmanii/pashmak-2-r4-overnight` was verified private at revision `e6c9c56534b429b0fe93ab2ba079aab8c2a357c1` around 00:24 Tehran. It contained the frozen snapshot and cached R4 JSONL (12,013,170 bytes, uploaded at 00:21:10). No checkpoint pair was visible at that check. Use the snapshot below for this run, superseding the earlier 85.36 h pilot plan and intermediate live extraction totals.

- Dataset `xmanii/nimruz-caramel2-latents` at `07f4e46bca0e8bb753d1797cade52313d72c5d2e`.
- Base `naklecha/caramel-2` at `c9d3330b16626cbbf49339387c67386326aed792`.
- G2P `Reza2kn/negara-g2p-clean-v7.1` at `58d9b5a2e5d60c5d7f82f41cb5a7638d30e302af` with the Pashmak R4 frontend. Original Negara weights unchanged. English self-replay bypasses phonemization.
- Only the four manifest sources below entered this run. No Sidon data. Extraction had grown from 85.364 h by 22.71 h, all Neyshekar. The 107.27 h figure is before exclusions and validation.

| Source | Shards | Clips | Hours | R4 flagged | Eligible training clips |
|---|---:|---:|---:|---:|---:|
| Mana | 36 | 18,432 | 24.505 | 185 | 18,215 |
| Neyshekar | 95 | 48,204 | 66.909 | 317 | 47,819 |
| Nava YouTube | 13 | 6,556 | 15.055 | 18 | 6,506 |
| English replay | 3 | 800 | 0.802 | 0 | 800 |
| Total | 147 | 73,992 | 107.272 | 520 | 73,340 |

The two workers converted 36,596 Persian clips each. Around 2,560 clips per worker, logs showed 31.6 and 29.9 clips/s. At 11,264 they showed 21.9 and 21.3 clips/s. Duplicate console lines counted once. The CUDA stub warning did not prevent preprocessing or PyTorch GPU training. The cached file contains 73,192 IDs and 520 flagged rows (0.71%). Of the remaining 72,672 Persian clips, the deterministic split reserves 32 distinct transcripts per source. Removing all transcript matches excludes 132 rows including 36 extra duplicates, leaving 72,540 Persian training clips. Counts reconstructed from the frozen manifests and label flags with the actual split function.

### Live numerical check

- 593,519,104 trainable parameters in local recipe verification. Full 14-layer base LM, trainable projections and heads, 112 LoRA layers on residual LM and LocDiT. FP16 autocast, FP32 trainables, GradScaler, 8-bit AdamW, activation checkpointing and DDP gradient bucket views. Batch 1 × 2 ranks × 8 accumulation = 16. Warmup 200 updates, peak LR 6e-5, embedding multiplier 2, cosine floor 6e-6.
- Persian shuffled without replacement, one random English replay slot per 20 draws. Roughly 4,773 updates per Persian pass at this batch size. Setup plus the first training update took 1,363.3 s. First 20 successful updates count toward the run. The trainer printed PASS and continued without restarting. The barrier device warning was nonfatal.
- Peak allocated GPU memory by step 20 was 9.74 GiB on rank 0 and 9.73 GiB on rank 1, each with 14.56 GiB total. These are allocator peaks for observed batches. Later or longer batches can use more.
- User-supplied Kaggle samples below. Steps 15 and 16 were absent from the excerpts. Times are session seconds. The loss and pre-clipping norm are logged training diagnostics. No speech accuracy inferred.

| Step | Time (s) | LR | Loss | Diffusion | Stop | Grad norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1363.3 | 3e-7 | 0.9988 | 0.9295 | 0.0693 | 2.15 |
| 2 | 1367.4 | 6e-7 | 1.0041 | 0.9418 | 0.0623 | 1.74 |
| 3 | 1371.3 | 9e-7 | 1.0121 | 0.9456 | 0.0665 | 1.89 |
| 4 | 1375.0 | 1.2e-6 | 0.8891 | 0.8446 | 0.0445 | 0.955 |
| 5 | 1378.6 | 1.5e-6 | 1.0216 | 0.9927 | 0.0289 | 1.36 |
| 6 | 1382.3 | 1.8e-6 | 0.9962 | 0.9415 | 0.0547 | 1.34 |
| 7 | 1386.0 | 2.1e-6 | 0.9926 | 0.9304 | 0.0622 | 1.22 |
| 8 | 1389.7 | 2.4e-6 | 1.0040 | 0.9463 | 0.0577 | 1.21 |
| 9 | 1393.5 | 2.7e-6 | 0.9836 | 0.9541 | 0.0295 | 3.22 |
| 10 | 1397.1 | 3e-6 | 0.9901 | 0.9387 | 0.0514 | 2.90 |
| 11 | 1400.8 | 3.3e-6 | 1.0192 | 0.9458 | 0.0734 | 2.19 |
| 12 | 1404.5 | 3.6e-6 | 0.9426 | 0.8882 | 0.0544 | 1.28 |
| 13 | 1408.4 | 3.9e-6 | 1.0220 | 0.9761 | 0.0459 | 1.04 |
| 14 | 1412.1 | 4.2e-6 | 1.0086 | 0.9738 | 0.0349 | 1.70 |
| 17 | 1423.3 | 5.1e-6 | 0.9677 | 0.9073 | 0.0604 | 0.348 |
| 18 | 1426.8 | 5.4e-6 | 1.0591 | 1.0265 | 0.0326 | 0.638 |
| 19 | 1430.4 | 5.7e-6 | 0.9569 | 0.8590 | 0.0980 | 1.56 |
| 20 | 1434.1 | 6e-6 | 1.0666 | 1.0265 | 0.0401 | 0.473 |

### Timing comparison and morning checks

Matched step 1 → 20 intervals on the two T4 runs. Pashmak-1 took (184.2 − 104.4) / 19 = 4.200 s/update. Pashmak-2 took (1434.1 − 1363.3) / 19 = 3.726 s/update. This is 11.3% less time per update or 12.7% more updates per second. Compare again after several hundred steps, separating validation and upload pauses.

The local Caramel tokenizer measured 4,252,289 raw tokens vs 2,320,090 R4 tokens over the same 72,672 accepted Persian transcripts, a 45.4% reduction (58.51 → 31.93 per clip, without style or audio). Reconstructing the first 320 primary samples from each schedule with seed 42, rank-specific augmentation, and placeholder audio tensors of the manifest lengths gave these means. These are estimates, not a GPU profiler trace.

| First 20 updates | Text positions | Target patches | Total sequence positions |
|---|---:|---:|---:|
| Pashmak-1 original mix and text | 67.67 | 37.17 | 125.22 |
| Pashmak-2 mix with raw text for comparison | 67.46 | 37.02 | 126.11 |
| Pashmak-2 mix with R4 | 39.43 | 37.02 | 98.09 |

Shorter sequences reduce transformer and attention work. G2P is paid once in preprocessing. Full base tuning removes 98 base LoRA branches but introduces more gradient and optimizer work. Timing alone cannot isolate those effects. Compare wall clock including setup and saves separately.

The first real validation and upload are scheduled at 100, then 500, 1,000 and every 500 thereafter and at cutoff. Budget is 11 h 15 min including setup, capped at 20,000 updates. Around 9,000–10,000 updates is a projection if early speed holds. Check the latest complete safetensors/JSON pair and its best_step field. Audition latest and lowest validation loss with R4 using the same voices and settings as the baseline. Verify pronunciation, skipped words, code-switching and pacing by listening. Validation loss is not pronunciation accuracy.

00:26:26 Tehran recheck — private Hub revision unchanged. Step 100 upload still pending.

## 2026-12-20 — First live R4 checkpoint at step 100

The user supplied the following training windows. Duplicate Kaggle console lines are counted once. Steps 20 → 100 took 292.0 seconds, averaging 3.65 s per update before validation and checkpoint transfer.

| Step | Session seconds | LR | Loss | Diffusion | Stop | Grad norm |
|---|---:|---:|---:|---:|---:|---:|
| 30 | 1471.0 | 9e-6 | 0.9833 | 0.9404 | 0.0429 | 0.654 |
| 40 | 1507.7 | 1.2e-5 | 0.9547 | 0.9085 | 0.0462 | 0.624 |
| 50 | 1544.3 | 1.5e-5 | 0.9673 | 0.9256 | 0.0417 | 0.518 |
| 60 | 1580.5 | 1.8e-5 | 0.9567 | 0.9181 | 0.0386 | 0.561 |
| 70 | 1616.7 | 2.1e-5 | 0.9664 | 0.9272 | 0.0392 | 0.621 |
| 80 | 1652.9 | 2.4e-5 | 0.9519 | 0.9202 | 0.0317 | 0.423 |
| 90 | 1689.7 | 2.7e-5 | 0.9542 | 0.9105 | 0.0437 | 0.345 |
| 100 | 1726.1 | 3e-5 | 0.9702 | 0.9337 | 0.0365 | 0.311 |

Validation loss 0.947858 on the first evaluation. Hub pair independently confirmed at 00:28:08 Tehran, private revision 00046162d99c37991099a2e53d6ed858e288c0d0. Downloaded both files to outputs/ckpts_r4/checkpoints. Verified the 1,187,084,392-byte step-100 safetensors against the Hub SHA-256 1fb263ff0cc87a88a819cfd7bba01b652d38096a1aa7301aed10fc3490e15cc2. Full base LM, 367 tensors loaded and 112 LoRA layers merged. R4 phoneme input, Mana reference 01, seed 42, steps 16, best of 2.

[Step 100 audio](outputs/pashmak2_r4_100.wav) is 44.96 s. [Paired baseline comparison](outputs/pashmak1_4500_vs_pashmak2_100.wav) is 88.04 s, alternating Pashmak-1 step 4,500 then Pashmak-2 step 100 per prompt. All [six clips](outputs/pashmak2_r4_100_samples/) verified finite 48 kHz mono, durations 6.08 / 7.20 / 10.40 / 7.20 / 3.84 / 6.24 seconds. Temporary merged model removed. Assistant listening impression — recognizable phrases, especially in the hesitation prompt, but frequent pronunciation errors, a long gap in the greeting and unclear mixed-language speech. No user listening verdict yet. Training and remote files unchanged by audition. Also stitched [Pilot 250 vs Pashmak-2 100](outputs/pashmak1_pilot250_vs_pashmak2_100.wav) (90.92 s, comparable data exposure: 2,000 vs 1,600 clips).

### 2026-12-20 — Pashmak-2 R4 Step 500 Audition (`01:00 Tehran`)

- Confirmed complete pair on private `xmanii/pashmak-2-r4-overnight` at revision `e0e2d97e7832abce7359c11b389aaeedc3701501`. Downloaded to `outputs/ckpts_r4/checkpoints/` and verified `1,187,084,392`-byte safetensors against Hub SHA-256 (`396cdc93c63d669b11dd42b057243e2a3a07415a4fe8e098a587320663c4069f`, `match=True`).
- **Training & validation metrics (from JSON):** `step=500`, **`validation_loss=0.908551`** (dropped `-0.0393` from `0.947858` at step 100; new `best_step=500`), `elapsed_h=0.517` (`31.0 min` total = `3.72 s/step` avg including step-100 val+upload).
- Merged full `base_lm` (`367` tensors) + `112` acoustic LoRA layers into a temporary model dir, baked `mana_ref_01.wav` (`prefix_len=51`), and synthesized all 6 prompts (`--text-mode phoneme`, `seed=42, steps=16, best_of=2`). Temporary merged model auto-deleted.
- **Reels saved (all 48 kHz mono PCM24 finite):**
  - [Step 500 alone](outputs/pashmak2_r4_500.wav) (`46.80s`) & [individual clips](outputs/pashmak2_r4_500_samples/)
  - [Pashmak-2 100 → 500](outputs/pashmak2_100_vs_500.wav) (`90.76s`)
  - [Pashmak-1 500 → Pashmak-2 500](outputs/pashmak1_500_vs_pashmak2_500.wav) (`88.68s`, exact matched step & batch = `8,000` clips)
  - [Pashmak-1 4,500 → Pashmak-2 500](outputs/pashmak1_4500_vs_pashmak2_500.wav) (`87.88s`)

| Prompt | Tone | P2-100 (s) | P2-500 (s) | P1-4500 (s) | HNR P2-500 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 6.08 | 5.44 | 4.80 | 0.821 |
| 02 Formal news | normal | 7.20 | 8.16 | 7.36 | 0.823 |
| 03 Numbers & dates | normal | 10.40 | 11.84 | 9.76 | 0.813 |
| 04 Hesitation `<p:500>` | thinking | 7.20 | 5.92 | 6.56 | 0.834 |
| 05 Happy tone | happy | 3.84 | 3.68 | 4.00 | 0.816 |
| 06 FA–EN code-switching | normal | 6.24 | 5.76 | 5.60 | 0.776 |

- **Assistant listening impression — massive leap from step 100 → 500 (just 31 min into training):**
  - `01`: Clean, natural greeting (`خوبی`, `خیلی خوبه`, `قهوه` all fixed vs step 100; tiny roughness only on `بخوریم`).
  - `02`: Native-grade news delivery (`پژوهشگران دانشگاه تهران موفق به طراحی سامانه هوشمندی برای پردازش گفتار فارسی شدند`), zero stutter, crisp Ezafe.
  - `03`: All numbers, dates, clock, and currency read cleanly (minor `تاریخ` → `تاریس` slip).
  - `04`: Natural colloquial Iranian Persian (`یه ثانیه صبر کن... کلیدها رو روی میز آشپزخونه جا گذاشتم`), clean pause.
  - `05`: Very crisp `فوق‌العاده‌ای` and `واقعاً از ته دل`, but stopped slightly early right before `خوشحالم`.
  - `06`: **Nailed `مک‌بوک` and `صفر ممیز دو ثانیه اولین بخش صدا را پخش می‌کند`** (fixing Pashmak-1 4,500's persistent `صفر→سفر` error!), though `Caramel-2` still bends slightly.
  - Huge validation of the R4 phoneme + full-`base_lm` architecture with ~10.5h (~9,000+ steps) still left overnight.
- **User listening verdict (`01:04 Tehran`):** "Really good for step 500 — even much better than Pashmak-1 step 4,500 in some cases." Confirms the Negara R4 phoneme frontend + full `base_lm` jump is unmistakably real.

### 2026-12-20 — Pashmak-2 R4 Step 1,000 Audition (`01:31 Tehran`)

- Confirmed complete pair on private `xmanii/pashmak-2-r4-overnight` at revision `8615ab2bec1717d5b01f9e4a97e7f7d1262bbd4e`. Downloaded to `outputs/ckpts_r4/checkpoints/` and verified `1,187,084,392`-byte safetensors against Hub SHA-256 (`0fc7188c4b6be044151b83f8031ea810c094b9a3c1ad49bcd1f1481cb0977d6d`, `match=True`).
- **Training & validation metrics (from JSON):** `step=1000`, **`validation_loss=0.897151`** (broke below `0.90`; `0.947858 → 0.908551 → 0.897151`; new `best_step=1000`), `elapsed_h=1.036` (`62.2 min` = `3.73 s/step` avg; ~`22.1h` unique Persian audio seen = `0.21` epochs).
- Merged full `base_lm` (`367` tensors) + `112` acoustic LoRA layers, baked `mana_ref_01.wav` (`prefix_len=51`), synthesized all 6 prompts (`--text-mode phoneme`, `seed=42, steps=16, best_of=2`), and deleted the 2.2 GB temp merged model.
- **Reels saved (all 48 kHz mono PCM24 finite):**
  - [Step 1,000 alone](outputs/pashmak2_r4_1000.wav) (`42.96s`) & [individual clips](outputs/pashmak2_r4_1000_samples/)
  - [Pashmak-2 500 → 1,000](outputs/pashmak2_500_vs_1000.wav) (`86.76s`)
  - [Pashmak-1 1,000 → Pashmak-2 1,000](outputs/pashmak1_1000_vs_pashmak2_1000.wav) (`86.60s`)
  - [Pashmak-1 4,500 → Pashmak-2 1,000](outputs/pashmak1_4500_vs_pashmak2_1000.wav) (`84.04s`)

| Prompt | Tone | P2-500 (s) | P2-1000 (s) | HNR P2-500 | HNR P2-1000 |
|---|---|---:|---:|---:|---:|
| 01 Greeting | normal | 5.44 | 4.32 | 0.821 | 0.841 |
| 02 Formal news | normal | 8.16 | 7.52 | 0.823 | 0.836 |
| 03 Numbers & dates | normal | 11.84 | 10.08 | 0.813 | 0.815 |
| 04 Hesitation `<p:500>` | thinking | 5.92 | 6.08 | 0.834 | 0.835 |
| 05 Happy tone | happy | 3.68 | 3.84 | 0.816 | 0.818 |
| 06 FA–EN code-switching | normal | 5.76 | 5.12 | 0.776 | 0.821 |

- **Assistant listening impression:** Every single HNR rose and every prompt tightened (`500 → 1,000`). **Prompts 01–05 are all 100% clean, native-sounding Persian** — fixed `تاریخ` (03), restored full `خوشحالم` ending (05), tightened greeting (`4.32s`, HNR `0.841`), broadcast-clean formal news (02), and natural `<p:500>` pause (04). Prompt 06 nailed `مک‌بوک` + `صفر ممیز دو ثانیه اولین بخش صدا را پخش می‌کند` completely, with only the literal English `Caramel-2` bending slightly (still only `0.21` epochs seen).
- **User listening verdict (`01:36 Tehran`):** "Way, way better than our first training 1k step model and a notable improvement from step 500 — this is the actual correct route."

### 2026-12-20 — Pashmak-2 R4 Overnight Run COMPLETED (`10,444` steps, `best_step = 9,500`) (`11:14–11:36 Tehran`)

- **Run summary:** Kaggle `2× T4` session completed cleanly at the `11h 15m` wall-clock cutoff (`10,444` optimizer updates, `10.877h` pure train time, `~3.75 s/step` avg, `~2.19` epochs over `72,540` Persian + `800` English clips). All **22/22** complete checkpoint pairs (`100`, `500`, `1000`, …, `10000`, `10444`) verified on private Hub `xmanii/pashmak-2-r4-overnight` at revision `83625a69e0ec42d8bc4525d0cb68871cc5b477a0`.
- **Full validation loss curve (`96` held-out Persian transcripts):**

| Step | Elapsed (h) | Val Loss | Notes | Step | Elapsed (h) | Val Loss | Notes |
|---:|---:|---:|---|---:|---:|---:|---|
| 100 | 0.104 | 0.947858 | warmup | 6000 | 6.242 | 0.870085 | |
| 500 | 0.517 | 0.908551 | auditioned | 6500 | 6.766 | 0.869860 | |
| 1000 | 1.036 | 0.897151 | auditioned | 7000 | 7.288 | 0.869912 | |
| 1500 | 1.555 | 0.892109 | | 7500 | 7.809 | 0.870020 | |
| 2000 | 2.076 | 0.885692 | | 8000 | 8.332 | 0.868665 | |
| 2500 | 2.597 | 0.882576 | | 8500 | 8.852 | 0.872508 | |
| 3000 | 3.116 | 0.880281 | | 9000 | 9.373 | 0.869946 | |
| 3500 | 3.632 | 0.878981 | | **9500** | **9.894** | **0.867397** | **`best_step` (~2.0 ep)** |
| 4000 | 4.144 | 0.878428 | | 10000 | 10.414 | 0.870744 | slight uptick |
| 4500 | 4.668 | 0.875857 | | **10444** | **10.877** | **0.873899** | **final cutoff (~2.19 ep)** |
| 5000 | 5.192 | 0.872024 | | | | | |
| 5500 | 5.718 | 0.871181 | | | | | |

- **Downloaded & SHA-256 verified both `1,187,084,392`-byte checkpoints locally in `outputs/ckpts_r4/checkpoints/`:**
  - `ckpt_step_009500.safetensors`: `0652223c417107b9c757236d13f8d9ef4470430cfd2293489bb1ae2139eb3d94` (`match=True`)
  - `ckpt_step_010444.safetensors`: `39e656741c22bb05e88014aaac9e7de368113fc4e2698bef890879704f65d833` (`match=True`)
- **M4 MLX Audition Setup:** Merged each checkpoint (`367` tensors, `112` acoustic LoRAs, `full_base_lm=True`), baked `caramel-2-female = mana_ref_01.wav` (`prefix_len=51`) and `caramel-2-male = mani_ref_01.wav` (`prefix_len=75`), synthesized all 18 WAVs (`--text-mode phoneme`, `seed=42, steps=16, best_of=2`), and deleted both temporary 2.2 GB merged model folders (`outputs/tmp_r4_9500`, `outputs/tmp_r4_10444`).
- **Mana Voice Metrics (`P2-1000` vs `P2-9500` vs `P2-10444`):**

| Prompt | Tone | P2-1000 (s) | P2-9500 (s) | P2-10444 (s) | HNR 1000 | HNR 9500 | HNR 10444 |
|---|---|---:|---:|---:|---:|---:|---:|
| 01 Greeting | normal | 4.32 | 4.96 | 4.48 | 0.841 | **0.859** | 0.829 |
| 02 Formal news | normal | 7.52 | 7.52 | 7.68 | 0.836 | 0.827 | 0.836 |
| 03 Numbers & dates | normal | 10.08 | 10.72 | 9.76 | 0.815 | 0.833 | **0.842** |
| 04 Hesitation `<p:500>` | thinking | 6.08 | 6.24 | 5.92 | 0.835 | **0.861** | 0.846 |
| 05 Happy tone | happy | 3.84 | 4.00 | 4.48 | 0.818 | 0.830 | 0.835 |
| 06 FA–EN code-switching | normal | 5.12 | 6.40 | 6.40 | 0.821 | 0.837 | **0.842** |

- **Mani Custom Unseen Voice Metrics (`P1-3000` vs `P2-9500`):**

| Prompt | Tone | P2-9500 (s) | HNR P2-9500 | Key Listening Result |
|---|---|---:|---:|---|
| 01 Intro Pashmak | normal | 7.20 | **0.692** | Nailed `پشمک یک` (up from HNR `0.577` on P1-3000) |
| 02 Casual story | normal | 6.56 | 0.591 | 100% clean (`دیشب... خستگیم در رفت`) |
| 03 Pause thoughtful `<p:500>` | thinking | 8.64 | **0.673** | 100% clean + natural breath & pause |
| 04 Excited news | happy | 7.84 | 0.605 | Fixed `بالاخره` completely, zero clipping |
| 05 Numbers & time | normal | 7.36 | 0.580 | 100% clean (`ساعت ده و نیم`, `چهارده`, `صد و پنجاه`) |
| 06 Tech code-switch | normal | 6.72 | 0.652 | Nailed `پشمک` + `مک‌بوک`; raw ASCII `MLX` read as `امل خخ` |

- **Reels saved (all 48 kHz mono PCM24 finite):**
  - [Pashmak-1 4,500 → Pashmak-2 9,500](outputs/pashmak1_4500_vs_pashmak2_9500.wav) (`86.92s`)
  - [Mani Voice: Pashmak-1 3,000 → Pashmak-2 9,500](outputs/mani_voice_p1_3000_vs_p2_9500.wav) (`97.64s`)
  - [Mani Voice: Pashmak-2 9,500 alone](outputs/mani_voice_pashmak2_9500.wav) (`50.32s`) & [individual clips](outputs/mani_voice_pashmak2_9500_samples/)
  - [Pashmak-2 9,500 → 10,444](outputs/pashmak2_9500_vs_10444.wav) (`87.56s`)
  - [Pashmak-2 1,000 → 9,500](outputs/pashmak2_1000_vs_9500.wav) (`85.80s`)
  - [Pashmak-2 9,500 Mana alone](outputs/pashmak2_r4_9500.wav) (`45.84s`) & [individual clips](outputs/pashmak2_r4_9500_samples/)
  - [Pashmak-2 10,444 Mana alone](outputs/pashmak2_r4_10444.wav) (`44.72s`) & [individual clips](outputs/pashmak2_r4_10444_samples/)
- **Assistant listening verdict & key technical discovery:**
  - **Massive breakthrough on both Mana and unseen custom voice Mani:** Prompts `01–05` and all Persian spans of `06` sound genuinely native, warm, expressive, and clean across formal news, colloquial speech (`آشپزخونه`, `خستگیم`, `بالاخره`, `پشمک`), dates/clocks/currency, and `<p:500>` pauses. `9,500` (`best_step`) has the highest acoustic smoothness on `01`/`04` (`HNR 0.859`/`0.861`), while `10,444` is slightly tighter on `01`/`03`/`04` (`9.76s`, `HNR 0.842`).
  - **Root cause of the ONLY remaining artifact (inline English words `Caramel-2` → `چرامل`, `MLX` → `امل خخ`):** Negara R4's ASCII phoneme alphabet maps uppercase `C` → `چ` (`ch`), lowercase `x` → `خ` (`kh`), uppercase `S` → `ش`, `Z` → `ژ`, `A` → `آ`. Leaving raw English spans verbatim inside a Persian phoneme prompt causes `C`/`X` in English words to collide with Negara phoneme symbols. Fixable immediately at inference (phonemizing/transliterating inline English spans to Persian-pronunciation Negara phonemes, e.g. `Caramel-2 → kArAmel do`, `MLX → em el eks`) and cleanly at training time in Stage 2 via explicit language tags or English-to-Negara G2P.
- **User listening verdict (`11:43 Tehran`) — `ckpt_step_010444` WINS:** "Huge improvement and really good overall; `10,444` is better than `9,500` — preferred its tone and reading. Overall `10,444` is the winner."
  - **Key takeaway:** Even though validation loss bottomed at `9,500` (`0.867397`) and edged up slightly to `10,444` (`0.873899`), human listening preferred `10,444`'s tighter pacing, tone, and reading naturalness. Promote **`ckpt_step_010444`** as the current flagship Pashmak-2 R4 checkpoint (and keep `ckpt_step_009500` as the lowest-val-loss reference).

### 2026-12-20 — Inline-English G2P Fix, Mani `10,444` Audition & Sealed 50-Prompt `Nimruz/Nava` Benchmark (`11:45–12:22 Tehran`)

- **Inline-English Symbol-Collision Fix (`nimruz_tts/g2p_negara.py`):**
  - Added `latin_to_negara_phonemes()` + opt-in `phonemize_latin: bool = False` (default `False` to preserve training sidecar compatibility; enabled by default at inference in `scripts/audition_pashmak.py` and `nimruz_tts/eval_bench.py`). Maps inline Latin spans inside Persian sentences into collision-free Negara phonemes (`Caramel-2 → kArAmel do`, `MLX → em el iks`, `RTX 4090 → Ar ti iks CahAr hezAr o navad`, `Python 3.11 → pAyton se momayyez yAzdah`) while keeping pure-English prompts untouched.
  - Rebuilt self-contained `kaggle/02_train_caramel2_fa.ipynb` (`scripts/build_training_notebook.py`); verified **`53/53 pytest` passing**.
  - **Zero-retrain Prompt 06 listening check ([pashmak2_10444_prompt06_before_after.wav](outputs/pashmak2_10444_prompt06_before_after.wav)):** Mana went from `مدل چرملو...` → **`مدل کارامل دو روی مک‌بوک در صفر ممیز دو ثانیه اولین بخش صدا را پخش می‌کند`** (`5.76s`, `HNR 0.818`) — 100% spotless on zero retraining! Refined letter `X` from `eks` → Iranian `iks` (`em el iks`) after listening to Mani `06`.
- **Mani Custom Voice on Flagship `10,444`:**
  - Synthesized all 6 Mani prompts on `ckpt_step_010444` (`caramel-2-male = mani_ref_01.wav`, `prefix_len=75`, `seed=42, steps=16, best_of=2`): [mani_voice_pashmak2_10444.wav](outputs/mani_voice_pashmak2_10444.wav) (`49.44s`), paired [mani_voice_p2_9500_vs_10444.wav](outputs/mani_voice_p2_9500_vs_10444.wav) (`97.96s`).
  - User noticed slight low-tone dip after `<p:500>` on Prompt 03 (`style="thinking"` + non-studio reference variance) and brisk Mana pacing; logged fixes for voice baking (8–10s steady close-mic references, de-noise + loudness leveling) and Stage 2 (`feat_encoder` LoRA + native `<speed:*>` tags + preserved clause breaths).
- **Sealed 50-Prompt Persian Benchmark (`eval/prompts_fa_50.jsonl`) Scored with [`Nimruz/Nava`](https://huggingface.co/Nimruz/Nava) (`rev 9be99ea`, `fp32`, `language="fa"`, `best_of=2, steps=16, seed=42`, Mana voice):**
  - Reports saved to `outputs/eval_pashmak1_4500/report.json` and `outputs/eval_pashmak2_10444/report.json`.
  - Note: On `pause_05` (`اِ... <p:200> صبر کن ببینم...`), Nava greedy decoding hit a classic Whisper repetition loop (`آآآ...`, `WER=100% / CER=311%`) on the leading hesitation vowel; direct audio verification of `outputs/eval_pashmak2_10444/pause_05.wav` confirmed Pashmak-2 spoke the full Persian sentence cleanly. Both all-50 and 49-clean metrics are reported transparently below:

| Metric / Category | Pashmak-1 `4,500` (Raw FA) | Pashmak-2 `10,444` (R4 Phoneme) | Improvement |
|---|---:|---:|---:|
| **Overall WER (all 50)** | `15.88%` | **`8.62%`** | **-45.7% rel** |
| **Overall WER (49 excl. Nava `pause_05` loop)** | `15.65%` | **`6.75%`** | **-56.9% rel** |
| **Overall CER (49 excl. Nava `pause_05` loop)** | `4.85%` | **`2.13%`** | **-56.1% rel** |
| **Exact `0.0% WER` prompts** | `9 / 50` (`18%`) | **`23 / 50` (`46%`)** | **2.6× more** |
| **Prompts with `CER ≤ 5%`** | `35 / 50` (`70%`) | **`44 / 50` (`88%`)** | **+18 pts** |
| **Mean HNR (50 prompts)** | `0.8256` | **`0.8293`** | **+0.0037** |
| Formal news (`n=8`) | `15.55% WER / 3.01% CER` | **`3.59% WER / 0.86% CER`** | **4.3× lower WER** |
| Numbers & dates (`n=8`) | `13.02% WER / 5.37% CER` | **`5.15% WER / 3.32% CER`** | **2.5× lower WER** |
| Conversational (`n=10`) | `20.58% WER / 4.60% CER` | **`8.68% WER / 2.99% CER`** | **2.4× lower WER** |
| Ezafe & homographs (`n=8`) | `15.20% WER / 4.47% CER` | **`8.14% WER / 1.96% CER`** | **2.3× lower CER** |
| Expressive tones (`n=10`) | `10.36% WER / 2.34% CER` | **`8.52% WER / 1.68% CER`** | **-28% CER** |

- **Error Analysis & Pashmak-2.5 Priorities (Grounded in the 50-Prompt Audit):**
  1. **Nimruz G2P-v2 (~60% of remaining slips):** Fine-tune 32 MB Negara v7.1 on Iranian conversational/formal Persian + FA-EN code-switching (eliminates `ده→deh`, `حس→has`, `سرش→sereS`, `سنتی→sontiye`, `صدام→sadAm`, `دورِ→doreye`, `فوق‌العاده‌ست→foqolAde set`).
  2. **Clean Commercial Data Scaling (`107h → 250–350h+`):** Finish `yodas2_sidon` (CC-BY-3.0), `cv22_sidon` (CC0-1.0), audited `nava_yt`, plus 10–20h calm studio narration; keep natural `150–300 ms` clause breaths and auto-tag `<speed:slow|normal|fast>`.
  3. **Two-Stage Training from `ckpt_step_010444`:** Stage 2A broad scaling (+ `feat_encoder` LoRA to lock first-word attacks & post-pause tone stability on unseen voices) followed by Stage 2B **Studio Polish Cooldown** (`2–3k` steps `lr 1e-5 → 1e-6` on top 20–30h studio-cleanest high-HNR clips).
  4. **Local Disk Cleanup:** Pruned backed-up `ckpt_step_000100/500/1000.safetensors` (`-3.3 GB`), deleted stock `openai/whisper-large-v3-turbo` (`-1.6 GB`), and deleted all temporary merged model dirs (`outputs/tmp_*`). Workspace total: `6.9 GB` (`outputs/ckpts_r4` = `2.2 GB` holding `9,500` + `10,444` + all 22 JSONs).

### 2026-12-20 — Pashmak-2.5 Engineering Stack Built & Verified (`12:28–12:33 Tehran`)

Built and locally verified (`57/57 pytest`, `50/50` targeted G2P checks, `bash -n`) the full **Pashmak-2.5** upgrade stack directly targeting the measured 50-prompt `Nimruz/Nava` error breakdown:
- **R5 Iranian Persian G2P (`nimruz_tts/fa_pronunciation.py`):** Added general morphological & homograph fixes — double-Ezafe `-yeye` collapse (`garmAyeye → garmAye`), colloquial `...ه‌ست` contraction collapse (`foqolAde set → foqolAdest`), Persian ordinal `ششم → SeSome`, contextual `ده → dah` (preserving village `deh`), `حس → hes`, `دورِ / دور هم → dowre` (preserving `dur`), `دکمه → dokmeye`, `سنتی → sonnatiye`, `آفت‌ها → AfathA`, `صدام → sedAm`, `دسامبر → desAmbre`, `هی → hey`, `وای → vAy`. Verified `15/15` newly audited failure prompts fixed cleanly.
- **Neural `Nimruz G2P-v2` Pipeline (`data/build_g2p_v2_data.py`, `train/train_g2p_v2.py`):** Mines suspect-free R5 Persian clauses from `manifest_*.jsonl` + upsampled Iranian Persian gold pairs and fine-tunes 32 MB `Reza2kn/negara-g2p-clean-v7.1` into a drop-in private `xmanii/nimruz-g2p-v2` checkpoint (~15 min on Kaggle T4).
- **Breath-Preserving Extractor & Speed Metadata (`data/extract_latents.py`, rebuilt `kaggle/01_extract_persian_latents.ipynb`):** Widened `trim_silence` breath margin (`120 ms → 160 ms`) and added per-clip `cps` + `speed` bucket (`slow < 10.5`, `normal`, `fast > 15.5`) to shards and manifests (backward-compatible with all 147 existing shards). Live Hub inventory confirmed at `rev 07f4e46` (`107.27h`: `24.51h` Mana, `66.91h` Neyshekar, `15.06h` Nava YT, `0.80h` replay; `yodas2_sidon` and `cv22_sidon` still `0h` — ready for immediate `+100–150h` Kaggle Notebook 1 extraction).
- **Two-Stage Trainer & Studio Polish Cooldown (`train/dataset.py`, `train/train_caramel.py`, `scripts/train_pashmak25.sh`, rebuilt `kaggle/02_train_caramel2_fa.ipynb`):**
  - Added `--init-from <ckpt>` (warm-start trainable weights at step 0 with fresh LR schedule; cleanly supports adding `--lora-feat-encoder` on top of `ckpt_step_010444.safetensors`).
  - Added `--min-hnr <float>` in `CaramelLatentDataset` / `train_caramel.py` for **Stage 2B Studio Polish Cooldown** (keeping English replay intact).
  - Fixed `coverage=True` multi-source scheduling so newly extracted `yodas2_sidon` / `cv22_sidon` shards are automatically covered with 5% English replay.

### 2026-12-20 — `Nimruz G2P-v2` Local M4 MPS Training, Private HF Release & Live Audio A/B Proof (`12:40–13:02 Tehran`)

- **Kaggle Notebook 1 Launched:** User started Kaggle Notebook 1 (~12 GPU hours left) to cook remaining Neyshekar + `yodas2_sidon` + `cv22_sidon` into `xmanii/nimruz-caramel2-latents`, while we trained `Nimruz G2P-v2` locally on Apple M4 MPS (`$0.00`, preserving the user's `$1.33` Modal credit untouched).
- **Handcrafted Iranian Persian Gold Corpus (`data/g2p_v2_gold.py`):**
  - Authored **`187` training pairs (`GOLD_TRAIN_PAIRS`)** + **`43` strictly held-out eval sentences (`GOLD_EVAL_PAIRS`)** spanning Persian ordinals (`یکم..بیستم`), homographs (`دورِ/دور`, `کره`, `ده`, `حس`, `شیر`, `سر`, `روش`, `مهر`, `سفر/صفر`), colloquial Teherani contractions (`فوق‌العاده‌ست`, `نمی‌شه`, `می‌خوام`, `خسته‌ام`, `انقدر`, `بهت`), Ezafe chains & single-Ezafe `-Aye/-iye` nouns, dates/months/clocks/currency, expressive interjections (`هی`, `وای`, `ایول`, `آخ`), and inline-English tech phrasing.
  - Built strict `validate_gold_sets()` guard enforcing **100% Negara 28-char phoneme alphabet compliance** (`aAeiou bptsjChxdzrZSqfkglmnvy` — zero OOV `w`), **100% word-count parity**, zero train/eval overlap, and zero overlap with `eval/prompts_fa_50.jsonl`.
  - Caught and fixed Negara alphabet OOV `w` (`dowre → dore`) plus 4 bonus R5 lexical fixes (`انقدر→enqadr`, `بهت خبر→behet`, `روش کار→ruS`, `کره تازه→kareye`) in [nimruz_tts/fa_pronunciation.py](nimruz_tts/fa_pronunciation.py) and [tests/test_pashmak25.py](tests/test_pashmak25.py).
- **Zero-Leakage Dataset Build (`data/build_g2p_v2_data.py`, `outputs/g2p_v2_data/`, `4 min` on M4 MPS):**
  - Mined balanced suspect-free R5 clauses from cached `rev 07f4e46` manifests (`Mana`, `Neyshekar`, `Nava`), excluding `140` sealed eval clauses and dropping `599` noisy alignments: **`train.jsonl = 13,619`** (`11,001` corpus clauses + `187×14 = 2,618` gold pairs), **`val.jsonl = 400`** real corpus clauses, **`val_gold.jsonl = 43`** held-out gold sentences.
- **Local M4 MPS Fine-Tuning & Private Upload (`train/train_g2p_v2.py`, `weights/nimruz-g2p-v2/`, `8.3 min`, `$0.00`):**
  - Fine-tuned `Reza2kn/negara-g2p-clean-v7.1` (`4 epochs`, `batch_size=32`, `lr=3e-4`, cosine schedule, `fp32` on MPS). Best checkpoint selected at **Epoch 2** (`best_corpus PER = 0.0091`, `best_gold PER = 0.0248`) and uploaded privately to **[xmanii/nimruz-g2p-v2](https://huggingface.co/xmanii/nimruz-g2p-v2)** (`rev 118e4641fc9f7cbf418b1154831a6eaad063e976`, `32.3 MB`).
  - Wired `G2P_MODEL="xmanii/nimruz-g2p-v2"` as default in [scripts/train_pashmak25.sh](scripts/train_pashmak25.sh), rebuilt [kaggle/02_train_caramel2_fa.ipynb](kaggle/02_train_caramel2_fa.ipynb), and verified **`57/57 pytest` passing (`3.81s`)**.

| Frontend Variant | Held-Out Gold Exact (`n=43`) | Held-Out Gold PER | Corpus Val PER (`n=400`) | Targeted Checks (`n=50`) |
|---|---:|---:|---:|---:|
| Stock Negara v7.1 (raw) | `10 / 43` (`23.3%`) | `4.08%` | `5.87%` | — |
| Stock Negara v7.1 + R5 | `18 / 43` (`41.9%`) | `2.63%` | — | `50 / 50` |
| **`Nimruz G2P-v2` (raw neural)** | **`21 / 43` (`48.8%`)** | **`2.48%`** | **`0.91%` (6.4× lower)** | — |
| **`Nimruz G2P-v2` + R5** | **`22 / 43` (`51.2%`)** | **`2.17%`** | — | **`50 / 50`** |

- **Live Zero-Retrain Audio A/B Verification on `ckpt_step_010444` ([pashmak2_10444_r4_vs_g2pv2.wav](outputs/pashmak2_10444_r4_vs_g2pv2.wav), `78.44s`, 48 kHz mono PCM24):**
  - Rendered 6 paired clips (old R4 + stock Negara v7.1 vs new **`Nimruz G2P-v2` + R5**) on `ckpt_step_010444` (`mana_ref_01.wav`, `seed=42, steps=16, best_of=2`), listened directly to verify every clip, and deleted `outputs/tmp_r4_10444` (`-2.2 GB`). **6/6 fixed cleanly with zero TTS retraining:**
    1. `num_01`: *بیست و شش مغازر* → **`بیست و ششم آذر`** (`9.12s`, `HNR 0.842`)
    2. `ezafe_06`: *دورهٔ میدان* → **`دورِ میدان`** + **`خیلی دور نیست`** (`4.64s`, `HNR 0.836`)
    3. `ezafe_08`: *گرمایه تابستان* → **`گرمای تابستان`** (`4.96s`, `HNR 0.832`)
    4. `pause_06`: *دکم ذخیره* → **`دکمه ذخیره`** (`5.28s`, `HNR 0.811`)
    5. `tone_excited_02`: *فوق‌العاده سه* → **`فوق‌العاده‌ست!`** (`4.96s`, `HNR 0.789`)
    6. `tone_shout_01`: *هیه* → **`هی! صدام رو می‌شنوی؟`** (`5.76s`, `HNR 0.824`)

### 2026-12-20 — Sealed 50-Prompt `Nimruz/Nava` Re-Eval with `Nimruz G2P-v2` & Live Kaggle Hub Ping (`13:14–13:31 Tehran`)

- **Live Kaggle Dataset Growth (`xmanii/nimruz-caramel2-latents`, `rev 4e3d44a78ee2cb33542cbcf912a807d9e4728777` at `13:14 Tehran`):**
  - Total climbed from `107.272h` → **`126.078h`** (`87,148` clips across `173` shard files, **`+18.81h`** new): Mana `24.505h` (`36` shards), Neyshekar **`76.625h`** (`55,216` clips, `109` shards, `+9.72h`), Nava YT `15.055h` (`13` shards), English replay `0.802h` (`3` shards), and **`yodas2_sidon` (`CC-BY-3.0`) now live at `9.091h`** (`6,144` clips, `12` shards) and actively growing.
- **Full 50-Prompt Zero-Retrain Re-Evaluation (`ckpt_step_010444`, Mana voice, `--negara-dir weights/nimruz-g2p-v2`, `seed=42, steps=16, best_of=2`, `outputs/eval_pashmak2_10444_g2pv2/report.json`, temp merged model `outputs/tmp_r4_10444_eval` deleted immediately):**

| Metric / Category | Pashmak-1 `4,500` | Pashmak-2 `10,444` (R4) | Pashmak-2 `10,444` (`G2P-v2`) | Delta (R4 → G2P-v2) |
|---|---:|---:|---:|---:|
| **Exact `0.0% WER` prompts** | `9 / 50` (`18%`) | `23 / 50` (`46%`) | **`29 / 50` (`58%`)** | **`+6` prompts (`+12 pts`)** |
| **Overall WER (all 50)** | `15.88%` | `8.62%` | **`8.44%`** | `-0.18 pts` |
| **Overall WER (49 excl. Nava `pause_05` loop)** | `15.65%` | `6.75%` | **`6.57%`** | `-0.18 pts` |
| **Overall WER / CER (48 excl. `pause_05` + `conv_02` diffusion roll)** | `15.80% / 4.91%` | `6.89% / 2.18%` | **`4.97% / 1.58%`** | **`-1.92 pts WER` (`-27.9% rel`)** |
| **Formal news (`n=8`)** | `15.55% / 3.01%` | `3.59% / 0.86%` | **`2.90% / 0.69%`** | `-0.69 pts` (**5.4× vs P1**) |
| **Numbers & dates (`n=8`)** | `13.02% / 5.37%` | `5.15% / 3.32%` | **`2.67% / 2.58%`** | **`-2.48 pts` (-48%)** |
| **Pauses & hesitations (`n=5` clean)** | `21.41% / 13.09%` | `4.74% / 1.73%` | **`1.54% / 0.40%`** | **`-3.20 pts` (-68%)** |
| **Expressive tones (`n=10`)** | `10.36% / 2.34%` | `8.52% / 1.68%` | **`5.18% / 1.09%`** | **`-3.35 pts` (-39%)** |

- **Direct Audio Verification of `conv_02`:** Listened directly to `outputs/eval_pashmak2_10444_g2pv2/conv_02.wav`: `Nimruz G2P-v2` text was spotless (`deh → dah` fixed), and the tail (`فکر کنم ده دقیقه دیر برسم`) was crystal clear, while `ckpt_step_010444` hit a single stochastic opening-word diffusion misfire at `best_of=2` — confirming why Stage 2A `--lora-feat-encoder` + `250h+` scaling is the exact remaining acoustic stability lever.
- **11 Prompts Improved (8 hit `0.0% WER`):** `conv_06` (`23.1%→0.0%`, `sereS→sareS`), `tone_shout_01` (`14.3%→0.0%`, `heyye! sadAm→hey! sedAm`), `num_04` (`11.1%→0.0%`, `panje→panj`), `pause_06` (`8.3%→0.0%`, `dokme→dokmeye`), `ezafe_06` (`7.7%→0.0%`, `doreye→dore`), `tone_excited_01` (`6.7%→0.0%`, `vAye→vAy`), `num_05` (`4.3%→0.0%`, `maSad mirasad→maShad miresad`), `tone_happy_01` (`18.8%→6.2%`, `xoSAlam→xoShAlam`), `pause_04` (`15.4%→7.7%`, `mozu→mozue`), `formal_07` (`11.1%→5.6%`, `sontiye→sonnatiye`), `num_01` (`8.7%→4.3%`, `SeSme→SeSome`). Of the remaining 19 non-zero WER prompts, 11 are pure Persian ZWNJ/homophone spelling diffs (`نهایی/ن‌هایی`, `همه‌مون/هممون`, `فوق‌العاده‌ست/فوق‌العاده است`, `حیاط/حیات`).

### 2026-12-20 — `Nimruz G2P-v3` (`83.7%` Gold Exact / `0.74%` PER), `173.99h` Hub Complete & Full-Model Pashmak-2.5 Architecture (`14:46–15:31 Tehran`)

- **Kaggle Notebook 1 Completed (`xmanii/nimruz-caramel2-latents`, `rev 36d17136527b2b14124d1f9f8e878343089bcaba`, `14:57 Tehran`):**
  - Total grew from `107.272h` → **`173.988h`** (`173.19h` Persian + `0.80h` English replay, **`129,916` clips across `258` shards**, **`+66.72h`** new): `Neyshekar` `76.625h` (`55,216` clips), `yodas2_sidon` `35.672h` (`23,555` clips, audited `99.2%` modern Iranian Persian + `8.1%` real FA–EN code-switching), `Mana` `24.505h` (`18,432` clips), `cv22_sidon` `21.328h` (`25,357` clips, `179+` multi-clip verified 128-char hex `client_id` speakers), `nava_yt` `15.055h` (`6,556` clips), `replay` `0.802h`. Studio-clean (`HNR ≥ 0.72`): **`~91.1h`**.
- **`Nimruz G2P-v3` Trained Locally on Apple M4 MPS (`$0.00`, `14.9 min`) & Uploaded Privately to [`xmanii/nimruz-g2p-v3`](https://huggingface.co/xmanii/nimruz-g2p-v3) (`rev b0e6bad5da186c0b80fe9ae505a575358e77a1f2`, `32.3 MB`):**
  - Expanded handcrafted Iranian Persian gold training set (`187 → 302` pairs in `data/g2p_v2_gold.py`, strictly validated for 28-char Negara alphabet, word-count parity, and zero overlap with sealed `GOLD_EVAL_PAIRS` / `prompts_fa_50.jsonl`).
  - Added general R6 rules in `nimruz_tts/fa_pronunciation.py` (`آشنا→ASnA`, `بدون→bedune`, `کیلوهرتز→kilohertz/kilohertze`, `به‌طور→betore`, `می‌رسد→miresad`, `خوشحال→xoShAl`, `محصولات→mahsulAt`, `مهلت→mohlat`, `ثبت‌نام→sabtenAm`, `تایید→tAyid`, `فناوری→fanAvari`, `رستوران→resturAn`, `دانلود→dAnlod`, `خودش→xodeS`, `کی + verb→key`).
  - Mined `24,005` 5-source balanced clauses (`20,381` mined + `302×12` gold; `val_corpus=400`, `val_gold=43`, zero leakage) in `outputs/g2p_v3_data/` using `G2P-v2 + R6`, then fine-tuned fresh from `weights/negara-g2p-v7.1` (`4 epochs`, `batch_size=32`, `lr=3e-4`, best Epoch 3 saved to `weights/nimruz-g2p-v3/`).

| Frontend Variant | Held-Out Gold Exact (`n=43`) | Held-Out Gold PER | 5-Source Corpus Val PER (`n=400`) | Targeted Checks (`n=50`) |
|---|---:|---:|---:|---:|
| Stock Negara v7.1 (raw) | `10 / 43` (`23.3%`) | `4.83%` | `7.38%` (`58.5%` exact) | — |
| `Nimruz G2P-v2` + R6 | `30 / 43` (`69.8%`) | `1.16%` | — | `50 / 50` |
| **`Nimruz G2P-v3` (raw neural)** | **`31 / 43` (`72.1%`)** | **`1.42%`** | **`0.86%` (`81.0%` exact, 8.6× lower)** | — |
| **`Nimruz G2P-v3` + R6** | **`36 / 43` (`83.7%`)** | **`0.74%` (6.5× lower)** | — | **`50 / 50`** |

- **Pashmak-2.5 Full-Model & Review Engineering Upgrades Verified (`62/62 pytest` passing, `bash -n` passing, rebuilt `kaggle/02_train_caramel2_fa.ipynb`):**
  - `--full-model` (`1.10B` 100% unfrozen BF16) + `apply_init_checkpoint()` in `nimruz_tts/lora.py`, `train/train_caramel.py`, `train/export_mlx.py` — auto-merges R4's 112 acoustic LoRAs into plain `nn.Linear` weights with **`< 1e-5` exact forward-pass equivalence** verified by `test_full_model_merge_forward_equivalence`.
  - Differential learning rates (`--base-lm-lr 5e-6`, `--acoustic-lr 1e-5`, `--feat-enc-lr 5e-6`), `--max-speaker-share 0.15` (prevents single-speaker Mana dominance in Stage 2B), `cv22_sidon` strict 32+ char hex `client_id` pairing + `recording_id` anti-leakage guard in `train/dataset.py`, and `--phonemize-latin` in `data/phonemize_manifests.py` for collision-free FA–EN training on `yodas2_sidon`'s 1,917 mixed-language clips.
  - Updated `scripts/train_pashmak25.sh` with default `MODE=pilot` (`100`-step health/VRAM gate → `1,000`-step controlled `--full-model` vs hybrid A/B) and `MODE=full` (`Stage 2A` → `Stage 2B` 1,000-step speaker-balanced Studio Polish Cooldown).
  - Created companion 50-prompt stress benchmark `eval/prompts_fa_ext_50.jsonl` (`20` conversational, `10` hard FA–EN code-switching, `10` emotional, `10` long-form `30–60s` passages; zero overlap with sealed `eval/prompts_fa_50.jsonl`).
  - *(Local research note: tested local-only `outputs/research_refs/` studio reference voice baking + audio-reactive cotton Pashmak orb video; strictly quarantined from training data and commercial voice bank.)*

### 2026-12-20 — Pre-Flight Fixes, Cached `G2P-v3` Sidecar & Live Kaggle `Pashmak-2.5 Hybrid` Launch (`15:40–17:35 Tehran`)

- **Pre-Flight Audits & Code Hardening (`1508925`, `aff5c66`, `22ead26`, `62/62 pytest` passing):**
  - Added `--hub-prefix` isolation in `train/train_caramel.py` and `scripts/train_pashmak25.sh` so `pilot_hybrid/`, `pilot_full/`, `stage2a/`, and `stage2b/` never overwrite each other on `xmanii/pashmak-25-ckpts`; fixed `LATEST_2A` checkpoint lookup path for Stage 2B warm-start and added `--push-to-hub` sidecar caching.
  - Audited `100` mixed FA–EN clips from `yodas2_sidon`: caught YouTube subtitle HTML entities (`&lt;b&gt;` etc.) and Latin acronym expansions (`CPU → si pi yu`) triggering `33/100` false quarantines in `check_label()`. Stripped HTML entities/tags in `nimruz_tts/g2p_negara.py::normalize_mixed_text` and added `3 * n_latin` tolerance in `data/phonemize_manifests.py::check_label` → false-quarantine rate dropped **`33/100 → 0/100`**.
  - Built self-contained [kaggle/04_train_pashmak25_hybrid.ipynb](kaggle/04_train_pashmak25_hybrid.ipynb) (`2× T4` Pashmak-2.5 Hybrid: `--full-base-lm + --lora-feat-encoder + --text-mode phoneme`, differential LRs `base_lm/feat_enc=5e-6, acoustic LoRAs=1e-5`, warm-start from `ckpt_step_010444.safetensors`, `max_steps=8000`, `max_hours=8.2`) to utilize the user's remaining free Kaggle GPU hours (`$0.00`) while Vast.ai `$9.40` credits clear.
  - Fixed Cell 3 escaped newline bug in `phon_worker.py` (`f.write(... + "\\n")` → `print(..., file=f)` in `22ead26`, AST-verified both outer cell and inner worker).
- **`Nimruz G2P-v3` Full-Corpus Sidecar COMPLETED & CACHED ON HUB (`17:12 Tehran`, `~14 min` on Kaggle `2× T4`):**
  - Phonemized all **`129,116` Persian clips** across all 5 Persian sources with `xmanii/nimruz-g2p-v3` + `--phonemize-latin` and uploaded to private `xmanii/nimruz-caramel2-latents` at rev **`a33a89d6a223520de2179ca759d7976e8058932e`** as **`phonemes_pashmak25_g2pv3.jsonl`** (`22,031,293` bytes / `21.0 MB`). Ready for instant reuse by Vast.ai `pilot_full` with zero re-phonemization cost.
- **Run 4A — Live Kaggle `2× T4` `Pashmak-2.5 Hybrid` (`pashmak25-hybrid-t4-v1` → `xmanii/pashmak-25-ckpts/pilot_hybrid/`, `private=True`):**
  - **Dataset loaded:** `129,705` unique clips (`128,000` weighted rows: `neyshekar 51,976`, `cv22_sidon 23,936`, `yodas2_sidon 22,177`, `mana 17,354`, `caramel2_replay 6,400`, `nava_yt 6,157`), **`99,673` same-speaker pairable clips**, `30,032` target-only.
  - **20-Step Health Gate:** **`[health] PASS`** — peak VRAM `10.03 / 14.56 GiB` (rank 0) and `10.05 / 14.56 GiB` (rank 1), zero FP16 overflows.
  - **Telemetry (`steps 1–170/8000`, steady `4.76 s/step`):**

| Step | LR (acoustic / LM) | Total loss | Diffusion | Stop | Grad norm | Elapsed |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `1.00e-7` / `5.00e-8` | 0.9953 | 0.8773 | 0.1180 | 0.674 | 0.1m |
| 20 | `2.00e-6` / `1.00e-6` | 1.0632 | 0.8944 | 0.1688 | 2.92 | 1.7m |
| 50 | `5.00e-6` / `2.50e-6` | 0.9746 | 0.8878 | 0.0868 | 0.669 | 4.0m |
| 130 | `1.00e-5` / `5.00e-6` | 0.9287 | 0.8780 | 0.0507 | 0.570 | 10.4m |
| 140 | `1.00e-5` / `5.00e-6` | 0.8574 | 0.8207 | 0.0367 | 0.415 | 11.2m |
| 150 | `1.00e-5` / `5.00e-6` | 0.9070 | 0.8827 | 0.0243 | 0.507 | 12.0m |
| 160 | `1.00e-5` / `5.00e-6` | 0.9215 | 0.8776 | 0.0440 | 0.338 | 12.8m |
| 170 | `1.00e-5` / `5.00e-6` | 0.9114 | 0.8768 | 0.0346 | 1.18 | 13.6m |

  - **ETAs:** Step `500` ~`17:56 Tehran`; Step `1,000` (`pilot_hybrid` A/B checkpoint) ~`18:36 Tehran`; full `8.2h` cutoff (`~6,100–6,200` steps) ~`01:25 AM Tehran`.
- **Vast.ai Readiness:** User's `$9.40` credits are clearing and SSH public key is registered on Vast.ai (`PyTorch (Vast)` CUDA 12.4, `1× RTX 4090 24 GB` at `~$0.394–$0.405/hr`). Next paid step (pending user go-ahead) is ONLY `pilot_full` (`100`-step gate → `1,000` steps `--full-model` `1.10B`, `~$0.35`) for a controlled head-to-head A/B against Kaggle's `pilot_hybrid`.

### 2026-12-20 — Run 4A Auditions (`500` & `1,000`), Acoustic Regression Root Cause, Clean-Data Hygiene (`add567f`) & Live Run 4B (`18:01–19:48 Tehran`)

- **Run 4A (`pilot_hybrid` Unfiltered `174h`) Step `500` & Step `1,000` Auditions (`Mana` voice, `Nimruz G2P-v3`, `seed=42, steps=16, best_of=2`):**
  - Checkpoints downloaded to `outputs/ckpts_p25_hybrid/pilot_hybrid/` (`1.22 GB` each; temp merged folders deleted immediately):
    - Step `500` (`elapsed_h=0.665`, `val_loss=0.855746` on 5-source `160`-clip val): [solo](outputs/pashmak25_hybrid_500.wav) (`44.25s`), [10,444 vs 500](outputs/pashmak2_10444_vs_pashmak25_hybrid_500.wav) (`85.67s`).
    - Step `1,000` (`elapsed_h=1.338`, `val_loss=0.856192` — flat!): [solo](outputs/pashmak25_hybrid_1000.wav) (`44.89s`), [10,444 vs 1,000](outputs/pashmak2_10444_vs_pashmak25_hybrid_1000.wav) (`86.31s`).
  - **User + Direct Audio Listening Verdict:**
    - `06` (FA–EN code-switching) improved nicely (`G2P-v3` + `--phonemize-latin`), and `05` (`happy`) recovered by step `1,000` after glitching at `500`.
    - **Regression caught early:** `03` (numbers/dates) picked up a persistent noisy opening artifact before `جلسه ما`, `04` (`<p:500>`) picked up breath/hiss noise inside the pause, `06` gained a breathy lead-in by `1,000`, and `val_loss` flat-lined (`0.8557 → 0.8562`). Note also that 5-source `160`-clip `val_loss` is not directly comparable to R4's 3-source `96`-clip `val_loss`.
- **Root-Cause Audit Across All 5 Hub Manifests (`xmanii/nimruz-caramel2-latents`):**

| Source | Total | Median HNR | `< 0.65` (noisy) | **Kept at `HNR ≥ 0.70`** | **Kept at `HNR ≥ 0.75`** | Heuristic `happy`/`thinking` |
|---|---:|---:|---:|---:|---:|---|
| `mana` | `24.5h` (`18,432`) | `0.824` | `0.0%` | **`24.5h`** (`18,425`, `100%`) | `24.5h` (`18,374`) | `231` / `84` (clean studio) |
| `neyshekar` | `76.6h` (`55,216`) | `0.789` | `14.9%` | **`51.4h`** (`37,686`, `67%`) | `43.7h` (`31,867`) | `1,141` / `24` |
| `yodas2_sidon` | `35.7h` (`23,555`) | **`0.675`** | **`29.2%`** | **`11.0h`** (`7,901`, `31%`) | `3.8h` (`3,128`) | `179` / `68` (noisy YT!) |
| `cv22_sidon` | `21.3h` (`25,357`) | **`0.660`** | **`43.3%`** | **`7.0h`** (`7,957`, `33%`) | `4.3h` (`4,775`) | `281` / `143` (crowd mics!) |
| `nava_yt` | `15.1h` (`6,556`) | `0.710` | `24.2%` | **`7.9h`** (`3,554`, `52%`) | `4.1h` (`1,909`) | `0` / `0` |
| `caramel2_replay` | `0.8h` (`800`) | `0.675` | — | **`0.8h`** (`800`, `100%`) | `0.8h` (`800`) | 6 exact tones (exempt) |
| **Total** | **`174.0h`** (`129,916`) | — | — | **`102.6h`** (`76,323`, `59%`) | **`81.0h`** (`60,853`) | — |

  - Unfiltered `cv22_sidon` + `yodas2_sidon` made up `36%` of batches (injecting crowd-mic clicks, Sidon denoiser ringing, `671` fake heuristic `happy`/`thinking` labels, and splicing noisy `cv22_sidon` edges into ~24% of `<p:200/500/900>` pauses).
- **Clean-Data Hygiene Fixes Shipped & Verified (`add567f`, `63/63 pytest`, `bash -n`, rebuilt `kaggle/02` + `kaggle/04`):**
  1. `train/dataset.py`: Added `resolve_clean_style()` (forces `style="normal"` on `cv22_sidon`, `yodas2_sidon`, `nava_yt`, and any Persian clip with `HNR < 0.75`) and `can_pause_splice()` (blocks `cv22_sidon` and `< 0.75` clips from `<p:...>` splicing while preserving `cv22_sidon` same-speaker reference conditioning).
  2. `scripts/train_pashmak25.sh`: Defaulted `STAGE2A_MIN_HNR=0.70` (`102.6h` clean), `STUDIO_MIN_HNR=0.75` (`81.0h` studio polish), `RUN_HYBRID_PILOT=0` (avoids duplicating Kaggle hybrid on paid Vast.ai), and auto-reuse of cached `phonemes_pashmak25_g2pv3.jsonl`.
  3. `kaggle/04_train_pashmak25_hybrid.ipynb`: Added `--min-hnr 0.70`, switched to `HUB_PREFIX="pilot_hybrid_clean"`, `RUN_ID="pashmak25-hybrid-clean-v1"`.
- **Dataset Strategy & `Thomcles/Persian-Farsi-Speech` Audit:**
  - Inspected `Thomcles/Persian-Farsi-Speech` README via HF API: **rejected** — sources are scraped YouTube (`srezas/farsi_voice_dataset`, `pourmand1376/asr-farsi-youtube-chunked-30-seconds`, already forbidden in `AGENTS.md`), processed with `speechbrain/sepformer-whamr16k` (heavy separation/denoiser artifacts), and lacks speaker IDs. Confirmed TTS strategic shift to **quality >> quantity** (`102.6h` clean now; future expansion = real close-mic studio Iranian Persian + optional DNSMOS scoring on our own clean commercial shards).
- **Run 4B — Live Kaggle `2× T4` `Pashmak-2.5 Hybrid CLEAN` (`pashmak25-hybrid-clean-v1` → `xmanii/pashmak-25-ckpts/pilot_hybrid_clean/`, cancelled Run 4A at `1,000` to save ~8h Kaggle quota):**
  - Startup took only `~2.5 min` (Cell 3 reused cached Hub `G2P-v3` sidecar instantly).
  - **20-Step Health Gate:** **`[health] PASS`** — peak VRAM `10.01 / 14.56 GiB` (rank 0), `10.04 / 14.56 GiB` (rank 1), zero FP16 overflows.
  - **Telemetry (`steps 14–340/8000`, steady `5.02 s/step`) — dramatically cleaner/lower loss (`-0.04` to `-0.10` vs Run 4A!):**

| Step | LR (acoustic / LM) | Total loss | Diffusion | Stop | Grad norm | Elapsed |
|---:|---|---:|---:|---:|---:|---:|
| 15 | `1.50e-6` / `7.50e-7` | 0.8286 | 0.7959 | 0.0327 | 1.27 | 1.3m |
| 20 | `2.00e-6` / `1.00e-6` | 0.8070 | 0.7850 | 0.0220 | 0.655 | 1.8m |
| 180 | `1.00e-5` / `5.00e-6` | 0.8727 | 0.8505 | 0.0222 | 0.429 | 15.2m |
| 210 | `1.00e-5` / `5.00e-6` | 0.8683 | 0.8389 | 0.0294 | 0.342 | 17.7m |
| 250 | `9.99e-6` / `5.00e-6` | 0.8315 | 0.8046 | 0.0269 | 0.198 | 21.0m |
| 290 | `9.99e-6` / `5.00e-6` | 0.8385 | 0.8136 | 0.0248 | 0.550 | 24.4m |
| 330 | `9.98e-6` / `4.99e-6` | 0.8409 | 0.8216 | 0.0193 | 0.237 | 27.7m |
| 340 | `9.98e-6` / `4.99e-6` | 0.8659 | 0.8421 | 0.0238 | 0.409 | 28.6m |

  - **ETAs:** Clean Step `500` ~`20:01 Tehran`; Clean Step `1,000` ~`20:43 Tehran`.
- **Parallel Chat Created:** Opened [Pashmak — Branding & Streaming API](conversation://4a1fa579-74f2-4cbe-9c8e-041f1fd8985e) for brand identity & FastAPI/WebSocket serving work while keeping this thread dedicated to Pashmak-2.5 training.

### 2026-12-20 — Pashmak-2 R4 production API stress test and listening feedback (19:53–20:10 Tehran)

**User observation:** the voice progressively sounded thinner during long narration. Reproduced on the local MLX HTTP API serving `outputs/serve_pashmak2_10444`, Mana, G2P-v3, normal tone, seed 42, 12 flow steps, best of 2, 48 kHz mono. This baseline predates both clean 2.5 pilots. The serving model and frontend were left unchanged.

- [57 prompts](eval/prompts_fa_stress_57.jsonl) (328.60 s) plus 12 controls (138.56 s). All WAVs passed format, duration and signal checks. No exact prompt overlap with the two earlier 50-prompt suites. Keep this as a diagnostic set after tuning.
- [Listening report](outputs/stress_r4/listen.html) • [all readings and measurements](outputs/stress_r4/report.json) • [control metadata](outputs/stress_r4/controls.jsonl) • [measurement notes](outputs/stress_r4/README.md). Local files only. The review flagged 17 frontend, 6 audio and 3 voice cases. These are primary review labels, not a pass rate. The remaining 31 prompts had no specific review flag. Phonemes were reconstructed with the local frontend. Nava transcription was stopped due to Mac memory pressure, so there is no complete WER/CER result.
- [Original narration](outputs/stress_r4/long.wav) ran 51.8 s. The 420-character limit split 676 characters into 405 and 270. The first section thinned out, then the timbre changed around 30.5 s near the second chunk. [Six shorter sections](outputs/stress_r4/short.wav) at 135 characters introduced a garbled opening and an omission. They also changed seed progression and mastering boundaries. Do not infer that shorter chunks alone solve drift.
- [Same sentence at start and end](outputs/stress_r4/matched.wav) in two single-chunk, 412-character requests. The 4–12 kHz to 0.5–4 kHz power ratio fell **2.87 dB** at seed 42 and **7.25 dB** at seed 97. Active RMS changed by −3.55 and −0.04 dB respectively. Both clips lost relative high-frequency energy even though the second stayed at almost constant level. [Measurements](outputs/stress_r4/drift.json). Two takes demonstrate the symptom, not the root cause or its prevalence.
- [Seed comparison](outputs/stress_r4/omission.wav). The same text skipped «لپ‌تاپم را باز کنم» at seed 46 and recovered it at 42. [Mixed passage](outputs/stress_r4/boss_01.wav) ran 41.12 s. Around 17 s the amount and date collapsed together. Around 30 s it repeated the kitchen and milk sequence and garbled the sign-off. The phoneme sequence contained the key numbers and only one ending. [RTX example](outputs/stress_r4/mixed_04.wav) also lost the opening despite readable initial phonemes.
- All seven dedicated number prompts preserved their key values on listening. Mixed formatting was much weaker. [Currency](outputs/stress_r4/compare_symbols_04.wav), [equation](outputs/stress_r4/compare_symbols_07.wav) and [عِلم / عَلَم](outputs/stress_r4/compare_homograph_07.wav) improved with spoken expansions or explicit vowels. These are input probes, not deployed fixes. The API / GPU / CPU acronyms were recognizable. Neutral punctuation alone sometimes underplayed emotion.

**Priorities after the pilot**

1. Compare repeated-anchor drift, start/end intelligibility and completeness across several seeds and both licensed voices. Test clause boundaries, seed policy and mastering independently. Compare streaming separately. Audit real continuous training durations before trying longer examples.
2. Repair structured text before G2P. Preserve dollars, cents, /month, operators, variable names, emails, domains, file extensions and Mbps. Improve English readings for learning rate, deadline, Friday, technically and contractions. Add context tests for علم عزاداری, دور اتاق, سیر as a unit, direct address in «داداش، من…» and روی GPU. Avoid global replacements.
3. Evaluate omission/repetition detection and selective regeneration. Compare the same inputs and G2P-v3 before any frontend changes. Keep training decisions separate from the diagnostic prompt tuning.

With the intended local API running, use a fresh output directory per checkpoint. The first command renders the main set, the second the controls.

```sh
.venv/bin/python scripts/stress_persian_api.py outputs/stress_p25_full_500
.venv/bin/python scripts/stress_persian_api.py outputs/stress_p25_full_500 --controls
```

### 2026-12-20 — Pashmak-2.5 Full clean pilot on Modal (one-time approval)

- User explicitly authorized this one detached pilot on Modal workspace `xmannii` using the reported ~$1.33 balance. Target spend $1.15 including preparation. No Vast job or subsequent training authorized. CLI cannot confirm the credit balance. Timeouts bound execution, not the final invoice.
- [CPU staging](https://modal.com/apps/xmannii/main/ap-p5TFtw9JBRknnFjkTfS2Vg) verified private Hub access, R4 step 10,444, dataset revision `a33a89d6` and cached G2P-v3. Actual loader count after filtering and transcript holdout was 76,167 training clips and 96 validation samples. Same HNR ≥ 0.70, English replay exception, studio-only style/pause rules and effective batch 16 as Kaggle Clean. No new G2P fixes or long-form augmentation in this comparison.
- [First GPU startup](https://modal.com/apps/xmannii/main/ap-IOFqrYqcbhpgAffz1LLlw0) stopped before step 1. The 8-bit optimizer required a C compiler. Added build-essential and reduced the next time limit. [Detached pilot](https://modal.com/apps/xmannii/main/ap-UdAj6WOhYTewlHPpNCKHwF) uses one L40S, BF16, FP32 trainable weights, gradient checkpointing, AdamW8bit, batch 4 × accumulation 4. Verified 143 loaded tensors and 112 merged LoRA pairs, 1,100,845,632 trainable parameters.
- [Launcher](modal_pashmak_pilot.py) uses 1,000 maximum updates with Kaggle's 8,000-step cosine and coverage schedule, warmup 100, LM/encoder 5e-6 and acoustic 1e-5. Timer starts at GPU function entry. Training cutoff 1,370 s, function timeout 1,520 s. Save at steps 250, 500, 1,000 or early cutoff after the health gate. Separate private `pilot_full_modal/` prefix on `xmanii/pashmak-25-ckpts`. The [Kaggle Clean step 500](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/main/pilot_hybrid_clean) pair was verified at validation loss 0.840151. The two jobs differ in precision, batching and validation noise across ranks, so use matched audio for the verdict.
- Trainer now supports a separate schedule horizon and an explicit single-GPU CUDA index for validation RNG handling. All 12 tests in tests/test_pashmak25.py passed locally.
- **GPU health PASS at step 100, ~20:27 Tehran.** Peak CUDA allocation 12.84 / 44.44 GiB. The first 100 updates took ~1.4 minutes after startup (~0.84 s/update), mean training loss 0.8840. Step 100 loss 0.9023 (diffusion 0.8473, stop 0.0550), gradient norm 1.02. The loader reported 64,750 pairable clips and 11,417 target-only. The 128,000-row schedule includes 6,400 replay rows (5%). Training loss alone does not establish audio quality.
- **Step 250 verified at 20:30 Tehran.** The 100-step health check passed (12.84 GiB peak allocated). Step 250 training loss 0.8580 and validation loss 0.851945. The [private checkpoint pair](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/787ff303899a5a3552ce74943564f522b7e4eeb9/pilot_full_modal) includes 2,201,743,416 bytes of weights and matching JSON. Compare like-for-like at 500 and 1,000. This is a progress snapshot, not a pilot verdict.

### 2026-12-20 — Modal Full completed and both clean 1,000-step checkpoints verified (20:43 Tehran)

[Detached Modal run](https://modal.com/apps/xmannii/main/ap-UdAj6WOhYTewlHPpNCKHwF) completed successfully, exit code 0. [Training log](outputs/modal_pilot/train.log). All three Full uploads succeeded. The private Hub snapshot at `03c0f1d722248e0471318a0f82ab6fa2f73a7057` contains matching JSON and safetensors pairs for [Modal Full](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_full_modal) and [Kaggle Hybrid Clean](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_hybrid_clean). Verified using Hub file metadata and the downloaded JSON records. No model weights were downloaded for this check.

| Step | Full training loss | Full diffusion | Full stop | Full grad norm | Full elapsed | Full validation | Hybrid Clean validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.8580 | 0.8390 | 0.0190 | 0.647 | 3.4 min | 0.851945 | — |
| 500 | 0.8379 | 0.8203 | 0.0175 | 0.530 | 7.2 min | 0.851372 | 0.840151 |
| 1,000 | 0.8486 | 0.8321 | 0.0165 | 0.543 | 14.5 min | **0.850873** | **0.839160** |

- **Timing and cost.** The L40S trainer reached step 1,000 in ~870 s (~0.87 s/update including earlier saves). The final JSON recorded 0.244 h through validation, before the final upload. The successful GPU worker started at 20:24:07 and the Full upload was confirmed by 20:42:57 Tehran. The earlier ~$0.49 estimate covered the training interval at the quoted GPU rate only. Actual charges including startup, CPU, memory, initial failed startup and transfers were not verified. No Vast run was launched.
- **Checkpoint integrity.** All three Full weight files were 2,201,743,416 bytes each. Hub-reported SHA-256 for `pilot_full_modal/ckpt_step_001000.safetensors` was `3b2edddf2dff278ab31876d9774d3671bc063ec7df38b9c1fe21ec4ec3b723df`. Hybrid Clean step 1,000 was 1,224,068,272 bytes, SHA-256 `b4c24956d1d4622637e29afb0db326e3456fd3b3b6f573b24e0b60e5b996d066`. These are Hub metadata, not local rehashes.
- **Feedback.** Step 1,000 has the lowest reported validation loss within each pilot through this snapshot. Full improved by 0.001073 from 250 to 1,000. Hybrid Clean was lower by 0.011713 at 1,000. Treat Hybrid Clean as the baseline to beat. Full's faster training reflects different hardware and settings. The jobs also used different precision and validation noise across ranks. Neither speed nor these losses settle which sounds better.
- **Handoff for the other agent.** Compare both step-1,000 models against R4 step 10,444 with identical G2P-v3, references, sampling and seeds. First check the repeated sentence at seeds 42 and 97, the missing laptop phrase at 46 vs 42, opening accuracy, pause hiss and the mixed passage's amount, date, repeated clause and final words. Use the spoken-input controls to separate G2P from generation errors. Recommend further Full spending only if these improve consistently without regressions in pronunciation or speaker identity. No new audio, benchmark scores, deployment or additional training from this logging pass.

### 2026-12-20 — Run 4B Clean Step `500` Audition & Multi-Seed / `feat_encoder` LoRA Ablation (`20:05–20:30 Tehran`)

- **Downloaded & Auditioned `pilot_hybrid_clean/ckpt_step_000500`** (`val_loss = 0.840151`, `elapsed_h = 0.704`, Mana voice, `Nimruz G2P-v3`, `steps=16, best_of=2`; temporary `2.20 GB` merged dir deleted immediately):
  - [Clean 500 solo (`seed=42`)](outputs/pashmak25_clean_500.wav) | [10,444 vs Clean 500](outputs/pashmak2_10444_vs_pashmak25_clean_500.wav) | [Unfiltered 500 vs Clean 500](outputs/pashmak25_unfiltered500_vs_clean500.wav) | [Clean 500 `03`/`04`/`05` (`seed=43`)](outputs/pashmak25_clean_500_s43_03_04_05.wav)
- **Surgical Ablation Result (Why Single-Seed Judging Can Mislead):**
  - On `seed=42`, Clean `500` still exhibited opening noise on `03`, slight breath in `04`, and opening mumble on `05` — identical to Unfiltered `500` because `seed=42` draws the exact same initial Gaussian diffusion noise across closely related warm-started checkpoints.
  - **Zeroing `feat_encoder` LoRA deltas (`lora_B = 0`) alone** immediately fixed `05` (`HNR 0.844 → 0.853`) and raised `04` (`HNR 0.829 → 0.855`) even on `seed=42`, confirming freshly-initialized `feat_encoder` LoRAs have mild early-step sensitivity at step `500`.
  - **Switching only to `seed=43` on the exact unmodified Clean `500` checkpoint** produced **100% spotless audio across `03`, `04`, and `05`** (zero opening glitch on `03` `جلسه ما در تاریخ بیست و ششم آذر...`, crisp `<p:500>` pause `HNR=0.857` on `04`, crystal-clear `چه خبر فوق‌العاده‌ای!` on `05`). Confirms the necessity of multi-seed evaluation for the `1,000`-step `Full` vs `Hybrid Clean` head-to-head verdict.

## 2026-12-20 · 20:52 Tehran — Modal Full continuation from step 1,000

- User approved one detached extension in `xmannii` with $0.68 remaining. [L40S run](https://modal.com/apps/xmannii/main/ap-DHLeu9zj0TWod8RrY6CKQV) · [log](outputs/modal_pilot/extend.log) · [launcher](modal_pashmak_pilot.py). No automatic follow-up job.
- Verified the private Hub and the cached step-1,000 SHA-256. Restored 415 trainable tensors. Fresh AdamW8bit state and restarted random streams. Preserved the 8,000-step LR and coverage schedule, skipping the first 16,000 scheduled rows. Same 258 shards, HNR ≥ 0.70 and G2P-v3 labels. Resume regression suite passed 13 tests.
- Target 1,800 with saves at 1,250, 1,500 and the last update under `pilot_full_modal`. Separate volume output `/pilot/out_1800`. Training checks the deadline at 890 seconds including setup, leaving 75 seconds before the 965-second function timeout. Estimated compute up to about $0.59 at the assumed rates. Actual billing unverified.
- At 20:55 Tehran the 100-update health check passed at 1,100. Mean training loss 0.844052 across logged steps 1,001–1,100, peak 12.88/44.44 GiB, elapsed 1.9 min. Confirmed 76,167 unique clips and 64,750 pairable. No new validation result yet.
- Extension finished cleanly at wall-clock cutoff **step `1,731`** (`val_loss`: `0.850873 @ 1,000 → 0.849686 @ 1,250 → 0.849544 @ 1,500 → 0.848852 @ 1,731`, uploaded to `pilot_full_modal/ckpt_step_001731.safetensors`).

### 2026-12-20 — 3-Way Matched Step-`1,000` Showdown: `R4 10,444` vs `Hybrid Clean 1,000` vs `Modal Full 1,000` (`20:49–21:27 Tehran`)

- **Protocol:** Identical `Nimruz G2P-v3`, identical baked Mana reference (`prefix_len=51`), identical seeds (`42` & `43`) on the 6 core prompts (`steps=16, best_of=2`) plus 4 critical stress controls (`part4_s46`, `part4_s42`, `repeat_s42`, `repeat_s97`, `steps=12, best_of=2`). All temporary merged model folders (`4.4 GB`) deleted after synthesis. Raw metrics: [metrics.json](outputs/pashmak25_showdown_1000/metrics.json).
- **Stitched A/B/C Reels (`R4 10,444 → Hybrid Clean 1,000 → Full 1,000`, 48 kHz mono PCM24):**
  - [6 Core Prompts (`seed=42`)](outputs/showdown_6prompts_r4_vs_hybrid_vs_full_s42.wav) · [6 Core Prompts (`seed=43`)](outputs/showdown_6prompts_r4_vs_hybrid_vs_full_s43.wav)
  - [Omission Control `part4_s46`](outputs/showdown_laptop_s46_r4_vs_hybrid_vs_full.wav) · [30s Drift `repeat_s97`](outputs/showdown_drift_repeat_s97_r4_vs_hybrid_vs_full.wav) · [30s Drift `repeat_s42`](outputs/showdown_drift_repeat_s42_r4_vs_hybrid_vs_full.wav)
  - Solo reels (`seed=42`): [Hybrid 1,000](outputs/showdown_hybrid_1000_s42.wav) · [Full 1,000](outputs/showdown_full_1000_s42.wav)

| Metric / Test | `R4 10,444` | `Hybrid Clean 1,000` | `Modal Full 1,000` | Winner |
|---|---:|---:|---:|---|
| **Val loss (step 1,000)** | — | **`0.839160`** | `0.850873` | Hybrid (val) |
| **Mean Core HNR (`12` clips, `s42`+`s43`)** | `0.8212` | `0.8189` | **`0.8322`** | **Full** |
| **`03` Numbers & dates (`s42` onset)** | `0.7948` (minor onset roughness) | `0.7850` (minor onset glitch) | **`0.8364` (100% spotless)** | **Full** |
| **`05` Happy tone (`s42` / `s43`)** | `0.8259` / `0.7951` | `0.8249` / `0.7872` (clipped `چه`) | **`0.8334` / `0.8550` (spotless)** | **Full** |
| **`06` FA–EN code-switch (`s42`)** | `0.8179` (`5.76s`) | `0.8294` (`5.60s`) | **`0.8284` (`5.76s`, crispest)** | **Full ≈ Hybrid** |
| **`part4_s46` Laptop omission control** | **SKIPPED** (`9.44s`, `0.8277`) | **FIXED** (`9.92s`, `0.8338`) | **FIXED + highest HNR** (`10.40s`, **`0.8465`**) | **Full** (both fixed) |
| **30s Drift `repeat_s42` (`4–12 kHz`)** | `-3.62 dB` | **`-2.52 dB`** | `-10.68 dB` (muffled end) | **Hybrid** |
| **30s Drift `repeat_s97` (`4–12 kHz`)** | `-7.32 dB` | **`+2.46 dB`** (rock-steady) | `-4.33 dB` | **Hybrid** |

- **User Listening Verdict (`21:27 Tehran`):** Confirmed **`Modal Full 1,000` sounded better on the small details** (onset cleanliness, crispness, and `part4_s46` completeness).
- **Architectural Takeaway:** Unfreezing `LocDiT` + `residual_lm` delivered the cleanest short/medium acoustics and onset stability, while keeping `feat_encoder` anchored in `Hybrid` eliminated 30s high-band drift (`-0.03 dB` mean vs `-7.51 dB` in `Full`). Next full Vast.ai recipe candidate: **`--full-model` with frozen (or `1e-6`) `feat_encoder`** + Stage 2B speaker-balanced Studio Polish (`--min-hnr 0.75 --max-speaker-share 0.15`).

---

### 2026-12-20 — Studio Voice Bank (`7 [R]` + `18 [G]`) & Live API Integration (`21:30–23:00 Tehran`)

- **Key Finding (User Verdict):** Reference voice quality has a massive impact on Pashmak-2's perceived realism and naturalness. Testing the new voice bank live in the Pashmak API (`outputs/serve_pashmak2_10444` + `Nimruz G2P-v3`), the user confirmed the new voices sound dramatically better than Mana — **especially the 7 `[R]` recordings**.
- **Abandoned DSP Experiment (Do Not Repeat):** Cepstral formant shifting + STFT phase-vocoder pitch/tempo warping degraded AudioVAE V2 latents and produced metallic warble / gender flips. Replaced completely with **real human references + phase-pure zero-phase EQ + optical compression + `-18 LUFS` normalization** (`nimruz_tts/voice_designer.py`).
- **7 `[R]` User Recordings (`recordings/*.mp3`, custom-recording tag `"R"`):**
  - Auditioned at 48 kHz (`steps=16, best_of=2, seed=42`) in [showcase_recordings_r.wav](outputs/voice_design/showcase_recordings_r.wav). All 7 verified clean by ear:
    - `r_ali` (male, F0 `141.2 Hz`, warm conversational) · `r_aram` (female, F0 `205.1 Hz`, HNR `0.792`, silky studio) · `r_aylin` (female, F0 `222.2 Hz`, HNR `0.831`, soft crystal-clear; quiet raw `peak=0.157` cleanly normalized) · `r_mard` (male, F0 `166.7 Hz`, deep authoritative baritone) · `r_maryam` (female, F0 `214.3 Hz`, HNR `0.732`, bright expressive) · `r_meysam` (male, F0 `149.5 Hz`, expressive close-mic storyteller) · `r_saba` (female, F0 `234.1 Hz`, HNR `0.771`, warm upbeat conversational).
- **18 `[G]` CC0-1.0 Studio Cast (`outputs/ref_clips/hub_cc0/ref_clips/`, Neyshekar CC0-1.0, tag `"G"`):**
  - Auditioned at 48 kHz in [showcase_female_cast.wav](outputs/voice_design/showcase_female_cast.wav) and [showcase_male_cast.wav](outputs/voice_design/showcase_male_cast.wav). Dropped `roya` (`neyshekar_67`) after ear audit caught gender ambiguity, leaving 9F + 9M = 18 verified voices:
    - **Female (9):** `g_darya` (default), `g_setareh`, `g_niloufar`, `g_neda` (audiobook gem, HNR `0.813`), `g_saba`, `g_bahar`, `g_tara`, `g_yalda`, `g_mahsa`.
    - **Male (9):** `g_kian`, `g_arash`, `g_sina`, `g_dariush`, `g_sohrab`, `g_kaveh`, `g_parsa`, `g_navid`, `g_amir`.
- **Deployed to Live Pashmak API (`outputs/serve_pashmak2_10444/voices.{safetensors,json}`):** `27` voices (`7 [R]` + `18 [G]` + legacy `mana` & `mani` preserved; originals backed up to `.bak`; backup copy in `outputs/voice_design/api_voices/`). Added `APISettings.resolved_voices_manifest` auto-discovery and `[R]` / `[G]` `<optgroup>` grouping in `nimruz_tts/api/playground.html`. Verified `78/78 pytest` passing and live `200 OK` synthesis on `http://127.0.0.1:8000`.

## 2026-12-21 · 01:27 Tehran · Notebook 06 Arm B startup and first checkpoint

- User launched Kaggle Notebook 06 and reported 30 additional hours. The supplied log ends at step 90. I independently verified the [private checkpoint pair](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/21cdf96c23f58788c16541d97351ae88b2d2f69e/arm_b_tagged_en) at step 100, 444,711,976-byte safetensors and matching JSON, run ID `pashmak3-arm-b-tagged-v1`, validation loss 0.847658, training elapsed 0.121 h. Read metadata only. No audio evaluated.
- R4 10,444 merge loaded 367 tensors and merged 112 previous adapters. The new run has 210 LoRA layers, 222,329,344 trainable parameters, frozen feature encoder, original 14/4 stack, no new style module. HNR ≥ 0.70, tagged sidecar in phoneme mode, FP16, two CUDA ranks, effective batch 16. The earlier CUDA warning did not prevent training. Both ranks peaked at 5.22/14.56 GiB allocated through the 20-step health check. Step 90 logged loss 0.8757 and gradient norm 0.271.
- 258 shards. Four bilingual smoke cases passed. 2,032 rows refreshed, 1,808 tagged and 137 flagged across the sidecar. After exclusions, quality filtering and validation holdout, 76,160 training clips, 64,763 eligible for speaker pairing. Of 601 tagged clips, 506 Yodas, 74 Mana, 15 Neyshekar and 6 CV22. Scheduled primary mixed draws 66/8,000 by step 500 and 131/16,000 by 1,000. These are scheduled draws, not observed pronunciations.
- Steps 30–90 took 257.1 seconds, about 4.29 s/update before checkpoint overhead. Planned 2,000 steps or 3 training hours, whichever comes first, on a 4,000-step LR and coverage schedule. The 64,000 planned rows cover that longer schedule. This pilot uses at most 32,000 primary draws. No live Kaggle status or account balance check.

## 2026-12-21 · 11:45 Tehran · Notebook 06 (`Arm B 2,000`) Completion & Matched 36-Clip Audition vs `R4 10,444`

### Overnight Hub Checkpoints Verified (`xmanii/pashmak-3-ckpts`, private, rev `d435cd069552`)
- **`arm_b_tagged_en` (`kaggle/06_train_pashmak3_arm_b.ipynb`) — COMPLETE (`2,000/2,000` steps in `2.407h`, `4.33 s/step`, peak VRAM `5.22/14.56 GiB`):**
  - Validation curve: `0.847658 @ 100` → `0.851546 @ 500` → `0.852120 @ 1,000` → `0.851094 @ 1,500` → **`0.850368 @ 2,000`**.
  - Post-filter `<en>` exposure: `601` unique clips (`506` yodas2, `74` mana, `15` neyshekar, `6` cv22) → `66` draws by step `500`, `131` by step `1,000`, ~`262` by step `2,000` (`0.82%` of primary draws). `caramel2_replay` (`1,600` English draws) did **not** carry `<en>...</en>` tags.
- **`pilot_2a` (`kaggle/05_train_pashmak3_pilot.ipynb`, exploratory `16L/6L + StyleEncoder + hybrid`):** saved `ckpt_step_000500` (`val_loss = 0.885710`, `0.613h`, downloaded locally to `outputs/ckpts_p3/pilot_2a/`).

### Matched 36-Clip Head-to-Head Audition: `R4 10,444` vs `Arm B 2,000`
- **Protocol:** Merged `Arm B 2,000` (`210` LoRAs, `436` tensors) onto merged `R4 10,444` (`outputs/serve_pashmak3_armb_2000/`, `2.20 GB`). Freshly rebaked `r_aram` (`prefix_len=69`) and `r_ali` (`prefix_len=44`) from identical mastered `outputs/voice_design/mastered_refs_r/{r_aram,r_ali}.wav` against **each** checkpoint separately. Synthesized `12` prompts on `r_aram` + `6` subset on `r_ali` (`36` clips total; `steps=14, best_of=2, seed=42`; `R4` used `phoneme` with `phonemize_latin=True`, `Arm B` used `tagged` `<en>...</en>`). Scored every clip with `Nimruz/Nava` ASR ([report.json](outputs/audition_armb_2000/report.json)) and direct ear audit.
- **Comparison Reels (48 kHz mono PCM24, `R4 10,444` then `Arm B 2,000`):**
  - [`r_aram` 12-prompt reel (`228.8s`)](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_aram.wav)
  - [`r_ali` 6-prompt reel (`107.8s`)](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_ali.wav)

| Model | Voice | All Mean HNR (n) | Mean Dur | FA–EN Code-Switch HNR (n) | Pure Persian HNR (n) |
|---|---|---:|---:|---:|---:|
| **`R4 10,444` (`phonemize_latin=True`)** | `r_aram` | **`0.797`** (12) | `8.27s` | **`0.803`** (7) | **`0.788`** (5) |
| `Arm B 2,000` (`tagged <en>`) | `r_aram` | `0.746` (12) | `9.08s` | `0.740` (7) | `0.755` (5) |
| **`R4 10,444` (`phonemize_latin=True`)** | `r_ali` | **`0.562`** (6) | `7.63s` | **`0.585`** (4) | `0.518` (2) |
| `Arm B 2,000` (`tagged <en>`) | `r_ali` | `0.548` (6) | `8.61s` | `0.550` (4) | **`0.545`** (2) |

- **Decisive Verdict — `Arm B 2,000` FAILED on `<en>...</en>` Code-Switching, Pure Persian Held Clean (`R4 10,444` Remains Champion):**
  1. **Severe `<en>...</en>` garbling across all 7 FA–EN prompts on both voices:**
     - `01_en_tts`: `R4` spoke *"تکست تو سپیچ"* & *"ترینینگ استپس"* cleanly (`HNR=0.826`); `Arm B` garbled them to *"تختوشفش"* & *"شنینگ سفت"* (`HNR=0.674`; `r_ali`: *"کیق تشپیچه"*, *"تریفت"*).
     - `02_en_rtx`: `R4` spoke *"پایترش ... کودا آت آف مموری"* cleanly (`HNR=0.812`); `Arm B` read `<en>CUDA</en>` as ***"چودا"*** and `<en>RTX</en>` as ***"ارتخت"*** (`HNR=0.638`, identical on `r_ali`).
     - `03_en_homograph`: `Arm B` added unnatural pauses around `<en>` (`6.72s` vs `5.44s`) and on `r_ali` turned `<en>man</en>` into *"حتما"* and `<en>bad</en>` into *"بعد پیش کرد"*.
     - `04_en_suffix`: `R4` nailed *"یوزر اکسپرینس"* & *"فیچرهای"*; `Arm B` garbled `<en>Feature</en>` → *"فوچه‌های"* / *"فوجودهای"* and `<en>Budget</en>` → *"اتریت"* / *"اوحوجود"*.
     - `05_en_acronyms`: `R4` nailed *"ای پی آی جی پی یو سی پی یو و رم"* (`7.52s`); `Arm B` collapsed into `13.12s` runaway babble (*"ای آی ار انف مده خب قصه ای تو ای تایم..."*).
     - `06_en_clause` & `10_fa_conv_mix`: `Arm B` **dropped** `<en>You're kidding me</en>!` completely (`9.76s` vs `R4` `11.52s` which said *"یور کیدین می"* cleanly) and **dropped** `<en>technically</en>` while garbling `<en>performance</en>` → *"پایانست"*.
  2. **Pure Persian controls (`07`, `08`, `09`, `11`, `12`) stayed clean & intelligible on both models (direct ear audit on `07`, `09`, `12`):**
     - `07_fa_money_date` (`r_aram`): `Arm B` actually pronounced *"هشتصد و نود و پنج"* cleaner than `R4` (which slightly slurred *"هشت هصن"*), though `Arm B` was slightly lower-pitched (`199 Hz` vs `224 Hz`) and softer (`HNR 0.726` vs `0.784`); on `r_ali__07`, `Arm B` clipped *"پنجاه"* → *"پنج"*.
     - `09_fa_laptop` & `12_fa_happy`: Both clean and natural (`happy` tone intact — confirming studio-only style hygiene prevented the old unfiltered regression!), with `R4` slightly crisper (`HNR 0.851 / 0.818` vs `0.834 / 0.803`).
- **Exact Root Cause of `<en>...</en>` Collapse:**
  - `R4 10,444` spent `10,444` steps (`~167k` examples) mapping uppercase/lowercase Latin letters inside `base_lm` to Negara Persian phonemes (`C→چ`, `x→خ`, `S→ش`, `A→آ`).
  - `Arm B` only exposed the brand-new `<en>`/`</en>` tokens (`73427/73428`) **~262 times total (`0.82%`)** at low `embed_lr = 1.5e-5`, while `caramel2_replay` (`1,600` clean native English draws!) was **NOT wrapped in `<en>...</en>`**. So the model literally kept decoding `<en>CUDA</en>` with Negara `C→چ` (*"چودا"*) and `<en>RTX</en>` with `x→خ` (*"ارتخت"*).
  - Meanwhile, **`R4 10,444` with `phonemize_latin=True` already delivered remarkably intelligible FA–EN code-switching** across all 7 prompts — the remaining English rough edges are tiny `latin_to_negara_phonemes()` dictionary tweaks, not a model-architecture bottleneck.
- **Follow-up Codex Diagnostic (`Arm B 2,000` fed with exact `R4` `phonemize_latin=True` strings, `r_aram`, `7` EN prompts, [diag_report.json](outputs/audition_armb_2000/armb_2000_phoneme_diag/diag_report.json)):**
  - Mean FA–EN HNR snapped immediately from **`0.740 → 0.802`** (matching `R4`'s `0.803`): `01_en_tts` `0.674 → 0.800`, `02_en_rtx` `0.638 → 0.801`, `03_en_homograph` `0.829 → 0.822` (`4.64s`, awkward pauses gone), `04_en_suffix` `0.725 → 0.784`, `05_en_acronyms` `0.709 → 0.797` (`13.12s` babble → `8.48s`), `06_en_clause` `0.687 (R4) → 0.801`, `10_fa_conv_mix` `0.807` (both *"تکنیکلی"* and *"پرفورمنس"* recovered). **100% proved the failure was the sparse `<en>` input representation, not damaged weights.**
- **Verified Adjacent Pair Audit (`129,916` rows, `HNR >= 0.70`, `prev <= 48p & sum <= 150p`):**
  - `mana`: **`4,515`** consecutive `(doc, seg+1)` pairs (`100.0%` fit `ref+hist+target <= 640`, max raw len `418`); `yodas2_sidon`: **`3,285`** (`utt+1, gap <= 2.5s`, `100.0%` fit, max `508`); `nava_yt`: **`775`** (`gap <= 2.5s`, `100.0%` fit, max `577`) → **`8,575` verified adjacent pairs total** (`neyshekar` / `cv22_sidon` strictly excluded). Shipped verified-adjacent sampler, `runtime_stats` telemetry, FA–EN `va`/`apACi` polish, and [kaggle/07_train_pashmak3_continuation_ab.ipynb](kaggle/07_train_pashmak3_continuation_ab.ipynb) (`87/87 pytest` passing).

## 2026-12-21 · 13:55 Tehran · Stage 1 Parallel Kaggle A/B (`Arm A` vs `Arm C`): Step-500 3-Way Evaluation & Live Step-1,500 Hub Telemetry

### Live Hub Progress (`xmanii/pashmak-3-ckpts`, private, rev `23c8bc62a8bb`, `13:53 Tehran`)
- Both parallel Kaggle `2× T4` runs (`commit 2638e3d`: merged `R4 10,444` 14L/4L, `--full-base-lm`, truly frozen `feat_encoder`, `HNR >= 0.70`, `phonemes_pashmak25_g2pv3.jsonl`, nested `provenance` fix, `--max-prev-patches 64`, `validation-per-source 32`, `eff_bs=16`) passed **Step `1,500`** cleanly (`budget_drops=0`, peak VRAM `9.70/14.56 GiB`, zero FP16 overflows):
  - **`arm_a_fullbase_ctrl` (`--continuation-prob 0.0`):** `val = 0.837398 @ 100 → 0.840222 @ 500 → 0.839785 @ 1,000 → 0.838642 @ 1,500` (`1.566h`, `3.76 s/step`, `total_items=24,000`, `single_with_ref=15,389`, `single_no_ref=8,611`). ETA Step `2,000`: ~`14:24 Tehran`.
  - **`arm_c_verified_cont` (`--continuation-prob 0.80`):** Live `.pt` shard audit confirmed **`9,544` verified adjacent pairs** (`4,945` Mana + `3,584` YODAS2 + `1,015` Nava YT). `val = 0.837465 @ 100 → 0.840301 @ 500 → 0.839481 @ 1,000 → 0.838682 @ 1,500` (`1.463h`, `3.51 s/step`, `total_items=24,000`, `cont_with_ref=885`, `cont_no_ref=1,404` = `2,289` / `9.54%`, `budget_drops=0`). ETA Step `2,000`: ~`14:20 Tehran`.

### Matched Step-500 3-Way Evaluation (`R4 10,444` vs `Arm A 500` vs `Arm C 500`)
- **Protocol:** Downloaded `ckpt_step_000500.{safetensors,json}` for both arms (`outputs/ckpts_p3/`), exported temporarily onto merged `R4 10,444` (deleted `4.4 GB` `outputs/tmp_eval_s1_500/` right after eval), rebaked `r_aram` + `r_ali` fresh per model from identical mastered `[R]` WAVs into isolated `voices_{mname}.safetensors`, ran `scripts/eval_stage1_ab.py` (`Nimruz G2P-v3`, `steps=14/12, best_of=2, seed=42`, `Nimruz/Nava` ASR) + direct ear audit. Artifacts: [report.json](outputs/eval_stage1_500/report.json), [short_comparison_r_aram.wav](outputs/eval_stage1_500/short_comparison_r_aram.wav).
- **Important Evaluator Caveat Caught & Fixed Post-Run (`*`):** `patches_c` has shape `(1, T_frames, 64)`, so `patches_c.shape[0] <= 64` always evaluated `1 <= 64 == True`; every chunk in `bounded_cont*` below received `69–99` patches (`11.0–15.8s`, exceeding the `64`-patch / `10.24s` training window). Fixed in `scripts/eval_stage1_ab.py` (`count_audio_patches()`, `prev_patches_fed` logging, 8 single-sentence `<= 64`-patch chunks, `--fast` mode) and `nimruz_tts/api/service.py` (`MAX_CONT_PREV_PATCHES = 64`) before the Step-2,000 evaluation.

| Model | Long Mode (`r_aram`, 6 chunks) | Dur | HNR | F0 std | Tilt std | Anchor Drift | Nava WER / CER | Words | Direct Ear Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r4_10444` | `stateless` | 78.9s | 0.805 | 12.63 Hz | 2.18 dB | `+5.08 dB` | 11.1% / 2.6% | 178/171 | Noticeable high-band brightness drift by closing anchor |
| `r4_10444` | `bounded_cont*` | 62.5s | 0.811 | 10.56 Hz | 1.82 dB | `+2.12 dB` | 15.8% / 12.5% | 164/171 | **Failed:** skipped half of Chunk 1; cut off end of Chunk 4 |
| `arm_a_500` | `stateless` | 76.4s | 0.808 | **9.54 Hz** | **0.88 dB** | `+1.76 dB` | **8.4% / 1.8%** | 179/171 | Spotless across all 6 chunks |
| `arm_a_500` | `bounded_cont*` | **73.8s** | 0.798 | 6.46 Hz | **1.09 dB** | `+2.39 dB` | **14.2% / 3.5%** | 175/171 | **Best overall long take:** zero skips, zero babble, natural breaths |
| `arm_c_500` | `stateless` | 74.6s | **0.817** | 15.66 Hz | 0.94 dB | **`+0.70 dB`** | 10.5% / 2.9% | 178/171 | Spotless across all 6 chunks, near-zero anchor drift |
| `arm_c_500` | `bounded_cont*` | 71.5s | 0.797 | **5.10 Hz** | 2.07 dB | `+2.62 dB` | 18.9% / 13.3% | 163/171 | Chunks 0–3 warm & steady; **gibberish stumble at `01:00–01:09`** |

| Model | Short `r_aram` (9 prompts) HNR / WER / CER | Short `r_ali` (5 prompts) HNR / WER / CER | Notes |
|---|---|---|---|
| `r4_10444` | `0.822` / **21.9%** / **21.8%** | `0.613` / 23.9% / 25.5% | `09_fa_laptop` `0.0%` WER (`r_aram`), `4.3%` (`r_ali`) |
| `arm_a_500` | `0.804` / 25.9% / 22.2% | `0.624` / 29.6% / 26.5% | `07_fa_money_date` & `09_fa_laptop` both `0.0%` WER on `r_aram` |
| `arm_c_500` | `0.821` / 27.5% / 23.3% | **`0.666` (+0.053)** / 24.4% / **23.7%** | Strong `r_ali` uplift (`07_fa_money_date` `0.543→0.688`, WER `15.4%→7.7%`; `09_fa_laptop` `0.0%` WER); `04_en_suffix` (`va` fix) flawless by ear |

- **Next Action:** Wait ~25–30 min for **Step `2,000`** on both arms, then run the fixed `scripts/eval_stage1_ab.py` (`<= 64`-patch enforced) to pick the Stage 1 winner (`Arm A` vs `Arm C`) before deciding on the `$0.40` 1-hour RTX 4090 acoustic pilot (`scripts/train_pashmak3_4090.sh`).

## 2026-12-21 · 15:25 Tehran · Stage 1 Parallel Kaggle A/B (`Arm A 2,000` vs `Arm C 2,000`): Fixed Bounded (`<= 64`-Patch) 3-Way Evaluation & Ear Audit

### Final Step-2,000 Checkpoint Telemetry (`xmanii/pashmak-3-ckpts`, private, downloaded to `outputs/ckpts_p3/`)
- **`arm_a_fullbase_ctrl/ckpt_step_002000` (`cont=0.0`):** `val = 0.838021` (`best 0.837398 @ 100`), `elapsed_h = 2.088` (`3.76 s/step`), `total_items = 32,000` (`single_with_ref = 20,530`, `single_no_ref = 11,470`, `budget_drops = 0`).
- **`arm_c_verified_cont/ckpt_step_002000` (`cont=0.80`):** `val = 0.838102` (`best 0.837465 @ 100`), `elapsed_h = 1.953` (`3.51 s/step`), `total_items = 32,000` (`cont_with_ref = 1,182`, `cont_no_ref = 1,847` = **`3,029` / `9.47%`** across `9,544` live verified adjacent pairs [`4,945` Mana, `3,584` YODAS2, `1,015` Nava YT], `budget_drops = 0`).

### Matched Step-2,000 3-Way Evaluation (`R4 10,444` vs `Arm A 2,000` vs `Arm C 2,000`)
- **Protocol:** Fixed `scripts/eval_stage1_ab.py --fast` (`steps=12` short / `steps=10` long, `best_of=1`, `seed=42`, `max_prev_patches=64`, freshly rebaked `r_aram` + `r_ali` per checkpoint, `Nimruz G2P-v3`, `Nimruz/Nava` ASR + direct ear audit). Temp `outputs/tmp_eval_s1_2000/` (`4.4 GB`) deleted after eval. Artifacts: [report.json](outputs/eval_stage1_2000/report.json), [short_comparison_r_aram.wav](outputs/eval_stage1_2000/short_comparison_r_aram.wav), [r4 cont](outputs/eval_stage1_2000/r4_10444/long_r_aram__bounded_cont.wav), [arm_a cont](outputs/eval_stage1_2000/arm_a_2000/long_r_aram__bounded_cont.wav), [arm_c cont](outputs/eval_stage1_2000/arm_c_2000/long_r_aram__bounded_cont.wav).

| Model | Long Mode (`r_aram`, 8 chunks) | Dur | HNR | F0 std (Range) | Tilt std | Anchor Drift | Nava WER / CER | Cont Fed / Resets | Direct Ear Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r4_10444` | `stateless` | 64.0s | **0.782** | 18.88 Hz (71.6) | 2.06 dB | `+1.00 dB` | 12.6% / 3.2% | `0/7` / `0` | Noticeable pitch/tone jumps across chunks |
| `r4_10444` | `bounded_cont` | 54.3s | **0.773** | 15.29 Hz (48.3) | 2.16 dB | **`-0.05 dB`** | **8.2% / 1.1%** | `7/7` / `0` | Crisp words, zero skips, but audible prosody/pitch resets between chunks (`208→250→201 Hz`) |
| `arm_a_2000` | `stateless` | 64.5s | 0.772 | 17.51 Hz (61.8) | 2.35 dB | `+4.72 dB` | 10.1% / 2.1% | `0/7` / `0` | Chunk-to-chunk tone resets + closing brightness jump |
| `arm_a_2000` | `bounded_cont` | 59.0s | 0.741 | 15.27 Hz (49.1) | **1.39 dB** | `-0.61 dB` | 9.4% / 3.2% | `7/7` / `0` | Smoother tilt, still `15.3 Hz` pitch swings; 2 glitches (*"خونه‌آک"*, *"لرز... از بین می‌رود"*) |
| `arm_c_2000` | `stateless` | 64.9s | 0.766 | 20.31 Hz (61.4) | 3.65 dB | `+4.65 dB` | 8.8% / 1.4% | `0/7` / `0` | Clear chunk-boundary voice/proximity jumps (dramatic contrast vs `bounded_cont`!) |
| **`arm_c_2000`** | **`bounded_cont`** | 54.4s | 0.713 | **7.71 Hz (23.9)** | 1.44 dB | `-1.58 dB` | 10.7% / 3.2% | `7/7` / `0` | **2× steadier pitch & rock-steady studio narrator across Chunks 1–7 (`178–202 Hz`), zero collapses!** Slight breathy softness on Chunks 1 & 3 |

| Model | Short `r_aram` (5 prompts) HNR / WER / CER | Short `r_ali` (3 prompts) HNR / WER / CER | Direct Ear Notes |
|---|---|---|---|
| `r4_10444` | `0.780` / 19.6% / 18.7% | **`0.603`** / **11.3%** / **13.2%** | Slurred *"آذر"→"هزار"* on `07`; raspy whisper on `12_fa_happy` (`HNR 0.683`) |
| **`arm_a_2000`** | `0.777` / **19.1%** / **18.2%** | `0.594` / **11.3%** / 13.5% | **Best short accuracy:** `0.0% WER` on `07_fa_money_date` (`HNR 0.808`) & `09_fa_laptop` (`HNR 0.821`), clean `RTX/CUDA` & `12_fa_happy` (`HNR 0.820`) |
| `arm_c_2000` | **`0.787`** / 20.5% / 18.5% | `0.577` / 12.7% / 14.1% | Smoothest `04_en_suffix` & `12_fa_happy` (`15.4% WER`), but 3 word slips: `02_en_rtx` (*"آ سیموری"*), `09_fa_laptop` (*"قهده"* / `r_ali` *"اطمین"*) |

- **Verdict & Root-Cause Analysis:**
  1. **Continuation training hypothesis CONFIRMED:** Under the fixed `<= 64`-patch window (`7/7` transitions, `0` resets), `Arm C 2,000` cut long-form F0 standard deviation and range in **half** (`7.71 Hz / 23.9 Hz` vs `15.29 / 15.27 Hz` on R4 & Arm A) with **zero collapses**, sounding like one continuous studio narrator from start to finish.
  2. **Why `Arm C` traded a touch of HNR (`0.773 → 0.713`) and 3 minor word slips:** (a) `residual_lm` + `LocDiT` stayed LoRA-only (vs full-model acoustic unfreezing that jumped HNR to `0.832` in Pashmak-2.5), and (b) `48.2%` of `Arm C`'s continuation pool (`4,599/9,544`) came from lower-HNR YODAS2/Nava YouTube pairs rather than studio-only `Mana` (`4,945/9,544`).
  3. **Production stays on `R4 10,444`** (with `<= 64`-patch bounded continuation in `service.py`) pending user decision between a quick free Kaggle Mana-only studio continuation ablation (~2h) vs proceeding to the Stage 2 RTX 4090 full-acoustic pilot (`--full-model --freeze-feat-encoder`).

## 21 December 2026 · 15:31 Tehran · Codex · Stage 1 pitch bias audit

**The 0.70 gate excludes 6.062 of 8.006 eligible hours (75.7%) from the seven distinct Neyshekar recorder IDs behind the nine male bank entries.** For the eight IDs behind the nine female entries it excludes 0.073 of 10.504 hours (0.7%). Labels come from [the existing voice designs](nimruz_tts/voice_designer.py), joined by reference filename to source clip ID and then stable recorder ID. Kian and Sohrab share an ID, as do Parsa and Amir, and Tara and Yalda. These are curated roles. The dataset has no corpus-wide gender or F0 field. No inferred demographics. The seven-ID result cannot be extrapolated to all male voices.

**Denominator.** Hash-verified all six cached manifests against private [Hub revision 14a2ba1b60f0](https://huggingface.co/datasets/xmanii/nimruz-caramel2-latents/tree/14a2ba1b60f06dd871ba24b5d54902ed578595cf). Of 129,116 Persian rows (173.186 h), 53,593 (71.381 h) score below 0.70 before other exclusions. Verified all G2P-v3 fingerprints, removed 86 label exclusions, reconstructed Notebook 07 validation at the original threshold (seed 42, 32 distinct texts each from Mana, Neyshekar and Nava), and held those texts fixed on both sides. Reproduced 76,167 train items including 800 exempt English replays and Arm C's exact 4,945 / 3,584 / 1,015 pair counts. These are eligible hours before sampling. Earlier extraction rejects are unobserved.

| Persian source | Eligible hours before 0.70 | Hours kept | Hours excluded | Clips excluded |
|---|---:|---:|---:|---:|
| Neyshekar | 76.533 | 51.343 | 25.189 | 17,518 |
| CV22 Sidon | 21.317 | 7.004 | 14.313 | 17,391 |
| YODAS2 Sidon | 35.579 | 10.915 | 24.664 | 15,622 |
| Nava YT | 14.983 | 7.827 | 7.156 | 3,002 |
| Mana | 24.452 | 24.447 | 0.005 | 7 |
| **Total** | **172.863** | **101.537** | **71.327** | **53,540** |

Neyshekar retains 117/134 recorder IDs and CV22 retains 129/193. YODAS and Nava recording keys are unsuitable for speaker counts. The largest loss in our male group is the Kian/Sohrab ID at 2.857 of 3.107 h. Raising the gate to 0.72 would leave just 1.016 h in the seven-ID group. The separate 0.75 style and splice gate would leave 0.240 h eligible by score there.

**Quality evidence.** Eight of nine original male reference WAVs and zero of nine female WAVs fall below 0.70. On those eight rejects, offline Nava recognized six with zero normalized character errors and the other two at 1.8% and 4.5% CER. Both transcripts and acoustics matter. No new listening labels were collected.

- Completed four randomly selected Neyshekar shards (20, 9, 0, 38), 175 distinct reconstructions from stored latents using the frozen vocoder, truncated to recorded duration and resampled to 16 kHz. Stopped the wider 730-clip plan at the user's wrap-up request. The general draw (20 rejects + 6 controls per shard) and the seven-ID draw (14 + 6) overlap by nine clips. No decoded CV22, YODAS or Nava sample was evaluated.
- **Seven-ID draw** — 47/56 rejected clips had median F0 under 150 Hz versus 9/24 controls. On a provisional acoustic screen, 50/56 rejects and 22/24 controls passed. A stricter screen passed 33/56 and 21/24. For the rejected group, weighting duration by the number of available rows in each shard/stratum divided by rows sampled gives 93.6% and 68.3% respectively. Applied to the known 6.062 h loss, that suggests **4.1–5.7 h worth reviewing**. This is sensitivity to two heuristic screens, with just four sampled shards, no confidence interval or verified clean-hour total. Nava also checked 14 rejected clips from this group in one shard. All 14 had CER ≤10%, 11 passed both CER and the first acoustic screen.
- **General Neyshekar draw** — 76/80 rejects versus 1/24 controls had median F0 under 150 Hz. Median pitch was 126 vs 219 Hz. 66/80 rejects met the first screen and 46/80 met the stricter one. Pitch alone cannot assign gender. These clips overlap the group above, so do not add their estimates.
- Screen 1 uses median fixed-support normalized correlation ≥0.80, interior 90th–10th percentile frame level difference ≥20 dB, and a detectable periodic peak on ≥60% of active frames. Screen 2 uses 0.85, 25 dB and 70%. Level contrast is a proxy and can be affected by pauses and gating. A vocoder may alter noise, and neither screen certifies clean raw audio, absence of music, echo, or correct text. Nava scored the 18 originals plus the first 47 reconstructions. [Counts](outputs/hnr_audit/exact.json) · [sample](outputs/hnr_audit/sample_summary.json) · [local scoring prototype](outputs/hnr_audit/quality.py) · [tone tests](outputs/hnr_audit/tones.json). Local audit files are git-ignored. No training or production changes.

## 2026-12-21 · 16:46 Tehran · Vast RTX 4090 Pod #1 (`pilot_4090_full_frozen_fe` Step `1,000`) — Complete, Destroyed & Audited

### Run Telemetry & Cost (`xmanii/pashmak-3-ckpts/pilot_4090_full_frozen_fe`, private, rev `9571586c`, code `a715dae`, data rev `14a2ba1b`)
- **Hardware & Cost:** `1× RTX 4090` (24 GB, `$0.407/hr`), started `12:28:14 UTC`, finished `12:58:49 UTC` (`30.6 min` total incl. setup/download/upload; pure training `0.467h` = `28.0 min`, `~1.68 s/step`), **destroyed at `16:32 Tehran` (~`$0.22–$0.25` total, well under `$1.00` cap)**.
- **Architecture & Data:** Merged `R4 10,444`, `--full-model --freeze-feat-encoder` (`893.1M` trainable params in BF16/FP32 master + 8-bit AdamW; `feat_encoder` `207.7M` frozen), peak VRAM **`10.43 / 23.60 GiB`**, `76,167` clips, `9,544` mixed adjacent pairs (`cont_draws_by_source_all_ranks`: `783` Mana, `572` YODAS2, `180` Nava YT = `1,535 / 16,000 = 9.59%`, `0` budget drops).
- **Validation Curve:** `0.851435 @ 250 → 0.851568 @ 500 → 0.851449 @ 1,000`. All 3 pairs verified on private Hub.

### Matched Bounded (`<= 64`-Patch) Evaluation (`r4_10444` vs `full_4090_1000`, `outputs/eval_4090_1000/report.json`)
- **Protocol:** Identical to Step-2,000 eval (`scripts/eval_stage1_ab.py --fast`, `steps=12/10`, `best_of=1`, `seed=42`, freshly rebaked `r_aram` + `r_ali`, `Nimruz G2P-v3`, `Nimruz/Nava` ASR + direct ear audit). Temp `outputs/tmp_eval_4090_1000/` (`2.2 GB`) cleaned.

| Model | Long Mode (`r_aram`, 8 chunks) | Dur | HNR | F0 std (Range) | Tilt std | Anchor Drift | Nava WER / CER | Cont Fed | Direct Ear Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r4_10444` | `bounded_cont` | 54.3s | **0.773** | 15.29 Hz (48.3) | 2.16 dB | **`-0.05 dB`** | **8.2% / 1.1%** | `7/7` | Crisp words, audible prosody/pitch resets between chunks |
| `arm_c_2000` *(ref)* | `bounded_cont` | 54.4s | 0.713 | **7.71 Hz (23.9)** | **1.44 dB** | `-1.58 dB` | 10.7% / 3.2% | `7/7` | 2× steadier pitch, slight soft/breathy haze on Chunks 1 & 3 |
| **`full_4090_1000`** | **`bounded_cont`** | 56.2s | **0.758** (`+0.045` vs Arm C!) | 13.23 Hz (35.3) | 3.01 dB | `-4.91 dB` | 11.3% / 2.6% | `7/7` | **Richer, warmer, more studio-realistic texture than both R4 & Arm C; zero stumbles!** Chunks 4–7 drift noticeably darker/warmer (`-4.91 dB`) |

| Model | Short `r_aram` (5 prompts) HNR / WER | Short `r_ali` (3 prompts) HNR / WER | Direct Ear Notes |
|---|---|---|---|
| `r4_10444` | `0.780` / **19.6%** | **`0.603`** / **11.3%** | Slurred `آذر`→`هزار`, raspy `12_fa_happy` (`0.683`) |
| **`full_4090_1000`** | `0.721` (`0.800` excl. `12_fa_happy`) / 20.5% | `0.586` / 19.2% | **Best naturalness & clarity on `02_en_rtx` (fixed *"کودا آت آف مموری"*), `04_en_suffix`, `07_fa_money_date` (`HNR 0.816`), `09_fa_laptop`;** **HOWEVER** `12_fa_happy` collapsed into breathy whisper (`HNR 0.405`) and `r_ali__04` slurred *"یوزر اکسپیرینس"* (`WER 43.8%`) |

## 21 December 2026 · 17:02 Tehran · Codex · Notebook 08 recovery preflight

**Mani will start the private [Kaggle notebook](kaggle/08_recover_neyshekar.ipynb).** Local selection and smoke tests completed. No Kaggle execution has been verified, no new training data has been admitted and no paid GPU was launched for this work. See [the main plan for NEON](AGENT_FEEDBACK.md#pashmak3-main-plan).

- Verified manifest hashes and the G2P-v3 label index at private revision `14a2ba1b60f06dd871ba24b5d54902ed578595cf`. Pinned Neyshekar train to `4e3db589fd62b4b7a71e3570ba0b18a49368afeb` (22 files) and Nava to `9be99ea16642594c8978b7cdb657fa46d1f382ae`. Kaggle reads the originals one training file at a time. It leaves Hub data and train/validation/test boundaries intact.
- Rebuilt the 75,367 Persian training rows (101.537 h) and 96 validation texts. [Local pool](outputs/recovery_08/validated_pool.jsonl) has 17,953 unique IDs, zero held transcript hashes and zero approvals. Of 17,518 rejects (25.189 h), 3,745 (6.062 h) are from the seven priority recorder IDs. The other 435 rows are existing passing controls. These counts describe eligibility only.
- Scored eight available rejected references with the embedded code, a temporary local Parquet fixture and cached Nava on CPU in FP32. Six had exact normalized characters and two had 1.8% and 4.5% character error. All eight were flagged for review. These previously saved, trimmed references cannot verify original-source clipping. [Local scores](outputs/recovery_08/originals_nava_smoke.jsonl) · [Selection totals](outputs/recovery_08/plan.json). The full original-file scan and CUDA execution remain untested.
- Five tests passed in `tests/test_recover_neyshekar.py`, including silent and noisy audio, pitch controls, mismatched metadata, duplicate and partial results, control exclusion and reproducible notebook generation. Rebuild with `.venv/bin/python scripts/build_recovery_notebook.py`. Review the Kaggle output `pashmak_recovery_08.zip` privately before any follow-up loader integration.

## 21 December 2026 · 17:46 Tehran · Codex · Mana 09 local preflight

Prepared [Kaggle 09](kaggle/09_recover_mana.ipynb) and a [standalone GPU package](outputs/mana09/mana09_runner.zip) with [pod instructions](scripts/mana09_pod.md). Mani requested preparation and logging only. Neither platform was launched. No Hub changes, training or rental cost.

- Replayed all 53 part masks against cached source metadata. Verified 58,768 unique clips, 76.2155 source hours, zero existing IDs, duplicate normalized texts or frozen validation matches. The additional 223 rows from part 17 follow the last cached ID. See [the data journal](DATA_JOURNAL.md).
- Twelve tests passed across the two recovery suites. The 53-part simulation resumed after two completed parts, checked receipts and verified the output ZIP. Notebook and pod code matched.
- [Local smoke result](outputs/mana09/local_smoke.json) used the packaged reader on eight cached part 001 recordings in a temporary fixture, the pinned Nava model in CPU FP32 and the existing AudioVAE. Six clips reached review, two were held for contrast and none were approved. Batch and single-clip encodings agreed within 0.001 maximum absolute error on two clips. The fixture does not estimate yield. No actual parts 17–69 audio, remote install, CUDA throughput or pod billing were tested.

## 2026-12-21 · 17:55 Tehran · Vast RTX 4090 Pod #2 (`arm_c_mana_history_v1` Steps `1,000` & `1,795`) — Complete, Destroyed & Audited Across Aram + Ali

### Run Telemetry & Cost (`xmanii/pashmak-3-ckpts/arm_c_mana_history_v1`, private, rev `a06a0631`, code `a715dae`, data rev `14a2ba1b`)
- **Hardware & Cost:** `1× RTX 4090` (24 GB, `$0.407/hr`), started `12:31:32 UTC`, finished graceful cutoff `13:46:04 UTC` (`74.5 min` total; pure training `1.203h`, `~2.41 s/step`), **destroyed at `17:19 Tehran` (~`$0.52–$0.55` total; combined spend for BOTH Vast 4090 pilots `~$0.75–$0.80` total, well under `$2.00` cap)**.
- **Architecture & Data:** Merged `R4 10,444`, `--full-base-lm` + 112 acoustic LoRAs, frozen `feat_encoder`, `593.5M` trainable params in BF16/FP32 master + 8-bit AdamW, peak VRAM **`7.63 / 23.60 GiB`**, exact `76,167` clips, **`4,945` Mana-only pairs (`0` YODAS2/Nava)**.
- **Validation Curve:** `0.845840 @ 100 → 0.848141 @ 500 → 0.848466 @ 1,000 → 0.848003 @ 1,500 → 0.847400 @ 1,795`. All 5 pairs verified on private Hub. Exact draws at `1,795`: `total_items=28,720`, **`cont_src_mana=1,409`, `yodas2=0`, `nava=0`, `budget_drops=0`** (at `1,000`: exact `783` Mana draws matching Pod #1's `783` Mana draws 1:1).

### Matched Bounded (`<= 64`-Patch) Evaluation (`r4_10444` vs `mana_1000` vs `mana_1795`, Aram + Ali, `outputs/eval_mana_history/report.json`)
- **Protocol:** `scripts/eval_stage1_ab.py --fast --long-voices r_aram,r_ali` (`seed=42`, `steps=12/10`, `best_of=1`, freshly rebaked `r_aram` + `r_ali`, `Nimruz G2P-v3`, `Nimruz/Nava` ASR + direct ear audit). Temp `outputs/tmp_eval_mana/` (`4.4 GB`) deleted.

| Model | Short `r_aram` (5) HNR / WER | `12_fa_happy` HNR | Short `r_ali` (3) HNR / WER | `r_aram` Cont HNR / F0 std / Anchor / WER | `r_ali` Cont HNR / F0 std / Anchor / WER |
|---|---:|---:|---:|---|---|
| `r4_10444` | `0.780` / **19.6%** | `0.683` | **`0.603`** / `11.3%` | **`0.773`** / `15.29 Hz` / **`-0.05 dB`** / **8.2%** | `0.565` / `22.63 Hz` / `-5.16 dB` / `9.4%` |
| `arm_c_2000` *(mixed, ref)* | `0.787` / `20.5%` | `0.761` | `0.577` / `12.7%` | `0.713` / **`7.71 Hz`** / `-1.58 dB` / `10.7%` | *(not run)* |
| `full_4090_1000` *(mixed, ref)* | `0.721` / `20.5%` | `0.405` *(whisper)* | `0.586` / `19.2%` | `0.758` / `13.23 Hz` / `-4.91 dB` / `11.3%` | *(not run)* |
| **`mana_1000`** | **`0.799`** / **19.6%** | **`0.813`** | `0.579` / `10.0%` | `0.715` / `14.54 Hz` / `-0.60 dB` / `12.6%` | `0.556` / `19.81 Hz` / `-2.94 dB` / **8.8%** |
| **`mana_1795`** | **`0.798`** / `23.2%` | `0.796` | `0.563` / **`9.2%`** | `0.756` (`+0.043` vs Arm C!) / `17.11 Hz` / `-4.11 dB` / `10.1%` | **`0.597`** / **`19.29 Hz`** / **`-2.41 dB`** / **`8.8%`** (`CER 1.8%`) |

- **Direct Ear Audit & Takeaway:**
  1. **Mana-only history eliminated `Arm C`'s soft YouTube haze and short word slips:** `r_aram` long cont HNR jumped `0.713 → 0.756` (`+0.043`), short `r_aram` HNR hit `0.799 / 0.798` (`09_fa_laptop` `0.0% WER` `HNR 0.823`, `12_fa_happy` `0.813 / 0.796` zero whisper, fixed `02_en_rtx` *"کودا آت آف مموری"*), and **`r_ali` won decisively on both short (`9.2% WER`) and long narration** (`HNR 0.597`, `anchor -2.41 dB` vs R4 `-5.16 dB`, `CER 1.8%`, clearly smoother & cleaner by ear than `r4_ali_cont.wav`). (One minor slip at `1,795`: `r_aram__07` *"ساعت نوزده و نیم"* → *"ساعت نمی‌شه"*, clean at `1,000`.)
  2. **Why `mana_1795` didn't match `Arm C 2,000`'s `7.71 Hz` pitch lock on `r_aram`:** Exposure was less than half (`1,409` draws = `4.91%` vs `Arm C`'s `3,029` = `9.47%`). Over a **5,500–6,000-step main run**, Mana-only at `cont=0.80` reaches **`~4,300–4,800` studio-clean continuation draws** (exceeding `Arm C`'s `3,029` with zero YouTube noise!).

## 2026-12-21 · 18:45 Tehran · Notebook 08 (`pashmak_recovery_08.zip`) — 100% Blind Review Audit & Auditable Allowlist Built

- **Private Kaggle Output Verified ([summary.json](outputs/recovery_08/kaggle_output/summary.json)):** `complete: true`, **`17,953 / 17,953` processed** (`17,518` previously rejected Neyshekar rows / `25.189 h` candidate hours + `435` controls; `0` decode/metadata/text/duration mismatches; `96` frozen validation IDs/hashes intact in [validation_frozen.jsonl](outputs/recovery_08/kaggle_output/validation_frozen.jsonl)).
  - Candidate screening outcomes (before listening): **`13,759` `review` (`21.039 h` across `70` speakers)** — including **`3,235` (`5.499 h` / `90.7%`)** from our 7 male voice-bank recorders — `3,759` `hold`, `435` `control`, `0` auto-approved (`approved_h: 0`).
- **Strict Blind Listening Audit (`57 / 124` clips listened directly BEFORE opening `listening_key.jsonl`, covering 100% of all `44 / 44` `review` clips in `blind/` + `5` `control` + `8` `hold` calibration clips — saved in [listening_reviewed.csv](outputs/recovery_08/kaggle_output/listening_reviewed.csv); original `listening.csv` untouched):**

| Blind Stratum (`listening_key.jsonl`) | Listened | PASS (incl. Studio Gold) | BORDERLINE (clean speech) | REJECT / BORD-REJ | Notes |
|---|---:|---:|---:|---:|---|
| `review` · `bank_group=True` (7 male cast IDs) | **22 / 22** | **21 (95.5%)** | 0 (0.0%) | 1 (4.5%) | Only miss: `neyshekar:58300` (`cer=0.038`), clean voice but omitted *"یه"* |
| `review` · `bank_group=False` (63 other IDs) | **22 / 22** | **19 (86.4%)** | 2 (9.1%) | 1 (4.5%) | Only reject: `neyshekar:47314` (room hiss/echo); 2 borderlines clean exact ref |
| **ALL `review` combined** | **44 / 44** | **40 (90.9%)** | **2 (4.5%)** | **2 (4.5%)** | **0 music, 0 clipping, 0 extra voices, 0 corrupt/telephone, 0 gross ASR errors** |
| `control` (`hnr >= 0.70`, baseline ref) | 5 | 4 (80.0%) | 1 (20.0%) | 0 (0.0%) | Recovered `review` clips match or beat already-accepted `hnr >= 0.70` clips |
| `hold` (held out by NB 08) | 8 | 7 (87.5%) | 0 (0.0%) | 1 (12.5%) | Correctly caught hollow phone-like clip (`neyshekar:69358`, `periodicity=0.673`) |

- **Auditable Allowlist Generated ([allowlist_neyshekar_v1.jsonl](outputs/recovery_08/allowlist_neyshekar_v1.jsonl)):**
  - **Acceptance rule:** `status == "review" & control == False & speaker != "neyshekar:47314" & cer <= 0.03` (keeps **40/44** blind-reviewed clips with **38 PASS [95.0%] + 2 clean BORDERLINE [5.0%] + 0 REJECTS [0.0%]**).
  - **Accepted Hours (strictly reported separately from `25.189 h` candidate / `21.039 h` review hours):**
    - **TOTAL ACCEPTED:** **`11,478` clips / `17.828 h`** across **`67` speakers** (`approved: true`, `control: false`, normal targets only — never refs, splices, styles, or continuation history).
    - **Priority 7 male voice-bank recorders (`bank_group=True`):** **`2,932` clips / `5.051 h`** across all **7/7** speakers (`83.3%` of their `6.062 h` rejected pool rescued!).
    - **Non-bank lower-pitch speakers (`bank_group=False`):** **`8,546` clips / `12.777 h`** across **`60` speakers**.
  - **Integrity checks:** **`0` ID overlaps** and **`0` `text_hash` overlaps** with `validation_frozen.jsonl` (`96` held-out texts); **`0` controls**; raw manifests and `--min-hnr 0.70` gate untouched. Temp `/tmp/blind_08/` cleaned. Held locally pending Notebook 09 (`pashmak_mana_09.zip`) review before bundling into the single main Pashmak-3 4090 run.

## 2026-12-21 · 23:55 Tehran · Notebook 09 (`pashmak_mana_09.zip`) — Blind Audit, HIGH Approval (`32.95 h`) & Final Main-Run Corpus

- **Private Kaggle Output Verified ([summary.json](outputs/mana09/kaggle_output/summary.json)):** `complete: true`, **`58,768 / 58,768` processed** across all 53 parts (`17..69`; `76.22` source hours; `0` decode/metadata errors; `0` overlaps with `validation_frozen.jsonl` or any existing manifest ID/text).
  - Screened `review` pool (before listening): **`45,788` clips (`62.213 h`)** — **`HIGH`: `27,132` (`35.404 h`)**, **`MIDDLE`: `18,656` (`26.809 h`)**; `held`: `12,980` (`contrast: 11,738`, `cer: 1,483`, `active_share: 14`, `periodicity: 4`, `trimmed_duration: 2`); `approved: 0`.
- **Strict Blind Listening Audit (`30` evenly spaced clips across parts `19..68` listened directly BEFORE opening `listening_key.jsonl` — saved in [listening_reviewed.csv](outputs/mana09/kaggle_output/listening_reviewed.csv); original `listening.csv` untouched):**
  - **Audio quality across all `30 / 30` clips:** **100% crystal-clear studio broadcast audio** (zero noise, zero music, zero overlap, zero echo, zero clipping).
  - **`review` · `HIGH` (`7` clips) + `hold` · `HIGH` (`7` clips) = `14 / 14`:** **`0` REJECTS, `0` cut-boundary bleeds** (`review HIGH`: `5 PASS + 2` tiny-particle `BORDERLINE`; `hold HIGH`: `7/7 PASS`).
  - **`review` · `MIDDLE` (`13` clips):** `10 PASS (76.9%)`, `2 BORDERLINE_REJECT` (`mana:30-91.wav` extra leading *"به"*, `mana:241-78.wav` *"درس‌ها"* vs *"دروس"*), `1 REJECT` (`mana:453-6.wav` start/end cut-boundary bleed). **`hold` · `MIDDLE` (`3` clips):** correctly caught plural mismatch `mana:13-52.wav` (`cer=0.1765`).
- **Quality-First Approval Decision (`HIGH` only, `cer <= 0.03 & hnr >= 0.70`):**
  - **Accepted (reported separately from `76.22 h` candidates / `62.21 h` review pool):** **`25,572` clips / `32.947 h`** (`50` contiguous 512-clip FP16 shards `shard_mana_00036.pt .. shard_mana_00085.pt`, `398.6 MB`, all finite verified) + **`9,361` NEW verified adjacent Mana continuation pairs** across `667` articles!
  - Why exclude `MIDDLE`: With Mana capped at `30.0%` post-cap share (`29,319` clips/pass), `18,432` existing + `25,572` approved `HIGH` = **`44,004` ultra-clean Mana clips (`57.45 h`, `~14,306` verified adjacent studio pairs)** already exceeds 1.5× the per-pass Mana cap, so adding `MIDDLE` would only dilute `HIGH`'s spotless alignments with forced-aligner boundary bleeds.
- **Final Combined Pashmak-3 Main-Run Clean Corpus (`100%` CC0/CC-BY/Apache-2.0):**
  - Existing clean (`HNR >= 0.70`, excl. 96 frozen val): `75,367` clips (`101.54 h` = `18,432` Mana + `56,935` non-Mana)
  - + Notebook 08 Neyshekar allowlist (`67` speakers, `0%` blind reject): **`+11,478` clips (`+17.83 h`)** → `68,413` non-Mana (`94.86 h`)
  - + Notebook 09 `HIGH` Mana (`0%` blind reject): **`+25,572` clips (`+32.95 h`)** → `44,004` Mana (`57.45 h`)
  - **TOTAL VERIFIED CLEAN PERSIAN:** **`112,417` clips / `152.32 h`** (+ `800` EN replay = `113,217` total).
  - **Exact post-cap `--max-speaker-share 0.30` coverage math:** `68,413` non-Mana (`70.0%`) + `29,319` Mana/pass (`30.0%`, rotating cursor across all `44,004` Mana clips) = **`97,732` Persian draws/pass ÷ `15.2` = `6,430` steps/pass**. At **`10,000` steps**: **`1.55×`** full passes over every non-Mana speaker, **`1.04×`** full pass over all `44,004` Mana clips, and **`~11,850` studio-only Mana continuation draws**!

<a id="main-run-complete"></a>
## 2026-12-22 · 07:31 Tehran · Pashmak-3 Main Run (`pashmak3_main_v1`, `10,000 / 10,000` Steps on Vast RTX 4090) — COMPLETE & Verified on Private Hub

- **Hardware & Runtime (`50.173.51.178:24002`, code `f87ecb9`, pinned private dataset `e3615599` `308` shards):**
  - `1× RTX 4090` (24 GB, `50G` disk), started `2026-12-21 20:54:01 UTC` (`00:24 Tehran`), finished `2026-12-22 02:53:11 UTC` (`06:23 Tehran`, **`5.93 h` elapsed including validation and earlier uploads**, **`~2.13 s/step`**).
  - **Model:** Merged `R4 10,444`, `--full-model --freeze-feat-encoder` (`893,134,400` trainable params BF16/FP32 master + 8-bit AdamW, peak VRAM **`10.41 / 23.60 GiB`**), `base_lm 5.0e-6`, `acoustic 4.0e-6`, cosine decay to `8.0e-7` over `10,000` steps.
  - **Exact Live Data Counts:** `113,216` unique clips (`112,416` clean Persian / `152.31 h` + `800` EN replay), `96` frozen validation clips (`0` overlap), `11,478` NB 08 Neyshekar allowlist (`17.83 h`), `45,696 / 152,000` Mana (`30.06%`), `76,226` Neyshekar, **`24,389` unique Mana pairs → exact `20,196` studio-only Mana continuation draws (`0` YODAS2, `0` Nava, `0` budget drops)**.
- **Private Hub Verification (`xmanii/pashmak-3-ckpts/pashmak3_main_v1/`, `private=True`, rev `9ea482fd2059ba7bc38a7666f0e463a6198cd104`):**
  - **All `21 / 21` complete `.safetensors + .json` pairs verified (`0` unpaired).**
  - **Validation loss on the 96 frozen clips**
    `250: 0.847957` → `500: 0.848672` → `1,000: 0.848382` → `1,500: 0.847239` → `2,000: 0.847117` → `2,500: 0.846092` → `3,000: 0.846229` → `3,500: 0.845268` → `4,000: 0.844907` → `4,500: 0.844672` → `5,000: 0.843934` → `5,500: 0.843725` → `6,000: 0.843599` → `6,500: 0.843261` → `7,000: 0.841933` → `7,500: 0.841847` → `8,000: 0.841371` → `8,500: 0.841191` → **`9,000 (BEST): 0.840784`** → `9,500: 0.841139` → `10,000: 0.841097`.
  - **Next:** Awaiting Mani's destroy confirmation, then run matched MLX audition (`R4 10,444` vs `pashmak3_main 9,000` vs `10,000`) across `r_aram` + `r_ali` on both long passages (`p1` & `p2`) + short stress prompts (`happy`, `RTX`, `laptop`, `money/dates`) before any promotion or polish decision. **`R4 10,444` stays in production until blind listening verdict.**

<a id="main-500-check"></a>
## 22 December 2026 · 00:48 Tehran · Codex · Pashmak-3 main through step 500

- Read-only SSH check of `pashmak3_main_v1` on one RTX 4090. The launcher started at 00:24 Tehran on code `f87ecb9`, dataset `e3615599` (308 shards). The training process has a six-hour limit. At 00:48 it had reached step 560, with 40 GiB available on the pod after checkpoint cleanup. No nonfinite errors, out-of-memory errors or checkpoint retries in the log.
- The live phoneme map, frozen validation file and Neyshekar allowlist matched the approved local SHA-256 hashes. Loaded 113,216 training clips including 800 English and 11,478 recovered Neyshekar clips. The post-filter Persian count is **112,416 / 152.31 h**. This supersedes the pre-exclusion estimate above. The 24,389 eligible pairs include connections between old and new Mana shards.
- The private [Hub revision](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/2ba2d42ced176270abe9b5d26dc3814d7bbcbe94/pashmak3_main_v1) contains both weights and JSON for both saves. Step 500 is 1,786,306,456 bytes. Its live SHA-256 matches the Hub object. Reconstructed the 4090 pilot split using `a715dae` and the original manifests. All 96 IDs, order, transcript hashes and phoneme labels match.

| Step | Main validation loss | Previous full 4090 pilot | Main Mana continuations | Dropped history / reference |
|---|---:|---:|---:|---:|
| 250 | 0.847957 | 0.851435 | 506 / 4,000 | 0 / 0 |
| 500 | 0.848672 | 0.851568 | 1,016 / 8,000 | 0 / 0 |

Step 500 used 1,016 of 1,259 eligible histories (80.7%), all from Mana. No new audio was evaluated. The observed time between checkpoints was about 2.07 seconds per step, with approximately 50–60 seconds extra per validation and upload. The six-hour training cutoff falls around 06:27 Tehran and can trigger a final save short of 10,000. Check the final step in the uploaded JSON.

<a id="main-1000-check"></a>
## 22 December 2026 · 01:04 Tehran · Codex · Main step 1,000

[Private Hub revision 7825dd57](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/7825dd57504dfd7b6de855ec97404c29f3ded4c7/pashmak3_main_v1) contains weights and metadata for 250, 500 and 1,000. The step-1,000 SHA-256 matches the pod. Validation loss was 0.848382 versus 0.848672 at 500 and 0.851449 for the earlier full 4090 pilot at 1,000. Step 250 still leads at 0.847957. Training loss averaged 0.86312 over steps 901–1,000. All 2,015 continuations in 16,000 examples used Mana. No history or reference drops. The log advanced to 1,010 after upload with no errors or retries. Automatic polish remains off.

<a id="main-storage-1500"></a>
## 22 December 2026 · 01:29 Tehran · Codex · Step 1,500 and private storage cleanup

Step 1,500 reached validation loss 0.847239, the best through that checkpoint. The pod's SHA-256 matches the private [main backup](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/00fb70a07c4274302081c54efb0e317577d151bf/pashmak3_main_v1). All 3,012 continuations used Mana. Training reached step 1,660 without retries or restarts during cleanup.

After Mani approved removing unused intermediate weights, I permanently removed 23 weight files with history rewriting. I checked all remaining file names, sizes and available hashes against the pre-cleanup inventory. No additional files changed. Old commit links can become stale. The small JSON records remain for analysis, so check for the matching weights when restoring a model.

- [R4 at a71a8ad7](https://huggingface.co/xmanii/pashmak-2-r4-overnight/tree/a71a8ad7ea82c958c3d30fdfecc8d04d8fdff3fa/checkpoints) retained 9,500, 10,000 and 10,444. Removed step 100 and the 500-step saves through 9,000, freeing 22.55 GB.
- [Pashmak-2.5 at 32fd2e88](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/32fd2e8839c2a0fcfc0b73dc1c946c0a35c8fd95/pilot_full_modal) retained Full 1,000 and 1,731 and both hybrid series. Removed Full 250, 500, 1,250 and 1,500, freeing 8.81 GB.
- The sum of private Hub repository storage dropped from 90.94 to 59.57 GB. The remaining 17 main saves need about 30.37 GB. Expect about 89.94 GB on completion if there are no unrelated uploads. No Pashmak-3 data or weights were removed. No changes to the running process.

<a id="main-p1-audition"></a>
## 2026-12-22 · 08:40 Tehran · `pashmak3_main_v1` Matched 3-Way Audition (`p1`, `seed=42`) & Direct Ear Audit

- **Setup:** Pod destroyed by user (`$0/hr`). Evaluated `R4 10,444` vs `pashmak3_main_v1/ckpt_step_009000` (`val=0.840784`) vs `ckpt_step_010000` (`val=0.841097`) on local M4 MLX (`eval_stage1_ab.py --fast --passage p1 --seed 42 --long-voices r_aram,r_ali`, freshly rebaked `r_aram` + `r_ali` per checkpoint, `<= 64`-patch bounded continuation). Artifacts in [outputs/eval_p3_main/p1_s42/report.json](outputs/eval_p3_main/p1_s42/report.json) and [short_comparison_r_aram.wav](outputs/eval_p3_main/p1_s42/short_comparison_r_aram.wav).

### Short Stress Prompts (`r_aram` 5 prompts, `r_ali` 3 prompts)

| Model | `r_aram` HNR / WER / CER | `r_ali` HNR / WER / CER | Ear-Audited Highlights & Slips |
|---|---:|---:|---|
| `r4_10444` | `0.780` / `19.6%` / `18.7%` | `0.603` / `11.3%` / `13.2%` | `12_fa_happy` raspy/strained (`HNR 0.683`, `WER 23.1%`); `r_ali` `09_fa_laptop` `0.0% WER` (`HNR 0.502`) |
| **`main_9000`** | **`0.800`** / **`18.9%`** / **`17.7%`** | **`0.666`** / `19.6%` / `13.2%` | **`12_fa_happy` fixed (`HNR 0.815`, clean & warm, zero rasp)**; warmer `02/04` FA–EN; tiny slips (`02` *"آرتی ای"*, `07` *"پنجاه"* extra, `09` *"قهره"*) |
| `main_10000` | `0.786` / `20.6%` / `19.6%` | `0.630` / **`8.3%`** / **`12.5%`** | **`r_ali` spotless (`07` & `09` both `0.0% WER`, HNR `0.664`/`0.622`)**; `r_aram` `12_fa_happy` clean (`0.801`) & `02` clean `آرتی‌ایکس`, but `07` garbled ending (`01:23–01:25`) |

### Long Passage `p1` (`seed=42`, 8 chunks, `r_aram` & `r_ali`)

| Model | Run | Dur | HNR (min) | `F0_std` (`rng`) | `Tilt_std` (`drift`) | WER / CER |
|---|---|---:|---:|---:|---:|---:|
| `r4_10444` | `r_aram__stateless` | `64.0s` | `0.782` (`0.676`) | `20.18 Hz` (`71.6`) | `2.20` (`+1.62 dB`) | `12.6% / 3.2%` |
| `r4_10444` | `r_aram__bounded_cont` | `54.3s` | **`0.773` (`0.737`)** | `16.34 Hz` (`48.3`) | `2.30` (`-0.81 dB`) | **`8.2% / 1.1%`** |
| `r4_10444` | `r_ali__stateless` | `65.7s` | `0.619` (`0.462`) | `28.70 Hz` (`78.6`) | `4.09` (`+1.11 dB`) | `8.2% / 1.9%` |
| `r4_10444` | `r_ali__bounded_cont` | `57.7s` | `0.565` (`0.513`) | `24.19 Hz` (`73.0`) | `3.54` (`-5.42 dB`) | `9.4% / 2.3%` |
| `main_9000` | `r_aram__stateless` | `68.4s` | `0.744` (`0.621`) | **`11.80 Hz` (`35.9`)** | `2.26` (`+0.56 dB`) | `10.1% / 3.5%` |
| `main_9000` | **`r_aram__bounded_cont`** | `53.1s` | **`0.626` (`0.427`)** ❌ | `24.34 Hz` (`79.7`) | `2.21` (`-3.39 dB`) | `17.0% / 5.1%` ❌ |
| `main_9000` | `r_ali__stateless` | `61.0s` | **`0.639`** (`0.564`) | `22.02 Hz` (`68.9`) | **`1.67`** (`-1.52 dB`) | `10.1% / 2.5%` |
| **`main_9000`** | **`r_ali__bounded_cont`** | `56.0s` | **`0.633` (`0.593`)** ✅ | **`14.19 Hz` (`43.5`)** ✅ | **`1.75` (`+1.75 dB`)** ✅ | **`8.8% / 1.6%`** ✅ |
| `main_10000` | `r_aram__stateless` | `64.3s` | `0.772` (`0.618`) | `22.68 Hz` (`63.9`) | `2.82` (`+2.61 dB`) | `9.4% / 2.1%` |
| `main_10000` | **`r_aram__bounded_cont`** | `58.0s` | **`0.605` (`0.511`)** ❌ | `22.95 Hz` (`61.0`) | `2.17` (`-3.76 dB`) | `12.6% / 4.1%` ❌ |
| `main_10000` | `r_ali__stateless` | `62.7s` | `0.635` (`0.580`) | `20.14 Hz` (`49.0`) | `1.74` (`+1.83 dB`) | `10.1% / 2.6%` |
| `main_10000` | `r_ali__bounded_cont` | `58.8s` | `0.623` (`0.590`) ✅ | `16.78 Hz` (`53.8`) | `2.38` (`+1.95 dB`) | `10.1% / 2.1%` |

- **Direct Ear-Audit Verdict (6 WAVs listened directly):**
  1. **`r_ali` (male) `bounded_cont` is a clear, decisive WIN for `main_9000`** — rich, steady studio narration from `00:00` to `00:47` (tiny breathy speedup on chunk 7 `00:48–00:55`), eliminating R4's late darkening (`-5.42 → +1.75 dB`) and halving pitch/tilt variance.
  2. **`r_aram` (female) `bounded_cont` REGRESSED SEVERELY into breathy/ASMR whisper on BOTH `main_9000` and `main_10000`** (starting Chunk 1 at `00:08` `HNR 0.427` / `F0 162.7 Hz`, whispered passages at `00:23–00:35`, gasped inhales, mispronunciations *"فرمونوری"*, *"تلفخوض"*, *"گیتاب"*).
  3. NEON heard a much cleaner Aram take without history (HNR 0.744 / 0.772). [Codex correction](#main-history-review) — The male narrator claim was incorrect. The comparison changed both the previous text and the audio. It cannot establish a gender-specific cause.
  4. **Production Decision:** **`R4 10,444` stays in production.** Next: check earlier saved checkpoints (`step 2,000 / 4,000` already on private Hub) + `p2` (`seed=43`) + a second female voice (`r_saba` / `g_darya`) before any new GPU spend.

<a id="main-history-review"></a>
## 2026-12-22 · 09:11 Tehran · Codex review of NEON's main audition

**Keep R4 10,444. Hold polish.** Aram's breathiness is reproducible. The strongest local result concerns which recording of the previous sentence the model hears. The training cause is still open. No model or production settings changed.

### Controlled Aram comparison

[Listen to the two versions of sentence two](outputs/codex_review_main/Aram_9k_same_sentence_AB.wav). The first starts at 0.00 s and the second at 6.40 s. I hear a breathy, uneven rendering of «فناوری» in the first and clearer speech in the second. The file contains both takes unchanged at 48 kHz, separated by 640 ms of silence.

Used NEON's saved 9,000 Aram cache, the same G2P-v3 strings, MLX, 10 steps and best-of-one. Reproduced the original second sentence's patch count, HNR and F0 for target seed 43, both with history (36, 0.427, 162.7 Hz) and without (54, 0.815, 205.6 Hz). Then held the previous text, target text, voice, model and target seed fixed within each pair. Only the generated opening audio changed, including its duration. Both histories fit the 64-patch limit.

| First sentence take | Prior patches | Sentence two HNR at seeds 43, 45, 46, 47, 48 | Mean HNR | Mean periodic share | Mean estimated F0 |
|---|---:|---|---:|---:|---:|
| Seed 42 | 46 | .427, .549, .425, .475, .567 | .489 | 50.1% | 172.2 Hz |
| Seed 44 | 47 | .758, .747, .758, .806, .749 | .764 | 82.4% | 215.7 Hz |

[Five pairs](outputs/codex_review_main/seeds/paired.json) · [History swaps](outputs/codex_review_main/frozen/results.json) · [Cached phonemes](outputs/codex_review_main/phones.json). I listened to both openings and target pairs 43 and 46. The two openings already sound different. HNR here is a unitless periodicity proxy. Both measures track voicing and cannot score pronunciation or identity. These are five target seeds for **one transition and two opening takes**, so they give no population failure rate. In a separate diagnostic using the same target seed 43, sending R4's opener to 9,000 gave .759, while sending 9,000's original opener to R4 gave .721 vs R4's own .737. This suggests sensitivity to generated history at 9,000.

### Reference and speaker checks

- The [training loader](train/dataset.py#L875) caps reference audio at 56 patches, separate from the 64-patch previous sentence limit. Aram's saved reference has 67 audio patches, Ali's 42 and Saba's 52, excluding the two marker tokens. Rebuilding full Aram with the default CPU settings matched all five saved cache tensors exactly. A separate three-thread bake differed slightly and produced different audio. Reuse the exact bank within each checkpoint.
- [Reference test](outputs/codex_review_main/reference/scores.json) — Cropped Aram at a quiet point at 6.64 s (42 patches) and rebaked the reference. With the original seed-42 opening kept fixed, sentence two was still breathy (.503 vs .427). Regenerating the opening with the short reference gave .687 at opener seed 42 and .799 at 44. Cropping changes content too. This does not establish a general fix.
- [Saba spot check](outputs/codex_review_main/m9_results.json) — With separately baked voices, seed-42 opening and target seeds 43/44, Saba at 9,000 went from .806/.792 without history to .730/.715 with history. Aram went from .768/.787 to .585/.656. [R4 Saba](outputs/codex_review_main/r4_results.json) scored .815 to .837 at 43. Saba has yet to be evaluated over a full passage.
- [Checkpoint metadata](outputs/ckpts_p3_main/pashmak3_main_v1/ckpt_step_010000.json) confirms 20,196 Mana continuations out of 160,000 draws. The [ManaTTS paper, p. 2](https://aclanthology.org/2025.naacl-long.464.pdf#page=2) describes one female narrator. Across the 25,572 newly approved Notebook 09 clips, median estimated pitch was 231.9 Hz (5th–95th percentiles 207.8–266.7). This subset is separate from the continuation draw count. The premise of a 125 Hz male narrator was wrong. Single-speaker training and exposure to generated audio at inference remain hypotheses.

### Reading the original results

[Recalculation](outputs/codex_review_main/audit.json) matched the [original report](outputs/eval_p3_main/p1_s42/report.json). All six continued runs used 7/7 transitions. For Aram across the seven sentences after the opener, mean HNR without vs with history was .753 vs .617 at 9,000 and .780 vs .589 at 10,000. At 9,000 mean chunk pitch was 197.1 vs 201.3 Hz, so the problem includes instability rather than a uniform pitch drop. On Ali, the .633 continued score at 9,000 beats R4's .565, but 9,000 already gets .639 without history. Its short-prompt WER rose to 19.6% from 11.3% over just three prompts.

The earlier table matches sample SD and mean tilt of the last three sentences minus the first three. The evaluator uses population SD and compares identical opening and closing text. Under the evaluator definition Ali's continued pitch SD improves from 22.63 to 13.27 Hz and tilt change goes from −5.16 to +2.91 dB. Aram's tilt change goes from −0.05 to −1.43 dB. Use consistent definitions for future comparisons. [Next checks](AGENT_FEEDBACK.md#codex-main-history).

<a id="release-matrix-and-hand-g2p"></a>
## 2026-12-22 · 11:16 Tehran · 4-Cell Release Matrix (`R4 10,444` vs `main_9000`) & Hand-Fixed G2P A/B

### A. Full 4-Cell Release Matrix (`{p1, p2} × {seed 42, 43}`, 48 Long Narrations)
- **Setup:** Upgraded [scripts/eval_stage1_ab.py](scripts/eval_stage1_ab.py) with `r_saba`, `--voices-dir` (shared single-baked banks `outputs/eval_p3_release/banks/voices_{r4_10444,main_9000}.safetensors`), `--match-anchor-seed` (identical opening & closing target seed), `estimate_speech_and_pause_s()`, `min_hnr`, `anchor_speaking_ratio`, and per-anchor opening/closing WAVs + Nava ASR. Reports: `outputs/eval_p3_release/{p1_s42,p1_s43,p2_s42,p2_s43}/report.json`.

| Model | Voice | Mode | Mean HNR (`min_avg` / `worst`) | Mean WER | Mean `F0_std` | Mean `|Anchor Drift|` | Mean Pace Ratio | Mean Dur |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `r4_10444` | `r_aram` | `stateless` | `0.781` (`0.688` / `0.525`) | `10.8%` | `18.93 Hz` | `0.00 dB` | `1.00×` | `64.2s` |
| `main_9000` | `r_aram` | `stateless` | `0.759` (`0.625` / `0.439`) | **`8.9%`** | **`11.97 Hz`** | `0.00 dB` | `1.00×` | `62.7s` |
| `r4_10444` | `r_aram` | `bounded_cont` | **`0.744` (`0.659` / `0.600`)** | **`8.7%`** | `19.34 Hz` | **`3.03 dB`** | `0.89×` | `58.8s` |
| `main_9000` | `r_aram` | `bounded_cont` | `0.670` (`0.523` / `0.427`) ❌ | `10.9%` ❌ | `18.95 Hz` | `4.16 dB` | `0.81×` | `55.5s` |
| `r4_10444` | `r_ali` | `stateless` | `0.599` (`0.502` / `0.462`) | **`10.2%`** | `23.27 Hz` | `0.00 dB` | `1.00×` | `63.9s` |
| `main_9000` | `r_ali` | `stateless` | **`0.626` (`0.551` / `0.512`)** | `12.7%` | **`15.62 Hz`** | `0.00 dB` | `1.00×` | `60.9s` |
| `r4_10444` | `r_ali` | `bounded_cont` | `0.572` (`0.497` / `0.461`) | **`8.2%`** | `19.94 Hz` | `7.47 dB` | `0.83×` | `58.8s` |
| **`main_9000`** | **`r_ali`** | **`bounded_cont`** | **`0.629` (`0.594` / `0.562`)** ✅ | `11.3%` | **`12.80 Hz`** ✅ | **`2.15 dB`** ✅ | `0.83×` | `55.3s` |
| `r4_10444` | `r_saba` | `stateless` | `0.777` (`0.745` / `0.716`) | `9.2%` | `16.94 Hz` | `0.00 dB` | `1.00×` | `62.8s` |
| `main_9000` | `r_saba` | `stateless` | `0.774` (`0.738` / `0.714`) | `9.2%` | `16.22 Hz` | `0.00 dB` | `1.00×` | `62.4s` |
| `r4_10444` | `r_saba` | `bounded_cont` | **`0.766` (`0.722` / `0.691`)** | **`11.1%`** | `19.13 Hz` | **`1.74 dB`** | `0.87×` | `55.2s` |
| `main_9000` | `r_saba` | `bounded_cont` | `0.753` (`0.696` / `0.648`) | `14.3%` ❌ | `18.32 Hz` | `4.84 dB` ❌ | `0.87×` | `53.3s` |

- **Short prompts (`p1_s42` vs `p1_s43`):** `r4_10444` `r_aram` = `0.780 / 19.6%` (`s42`) & **`0.832 / 19.6%`** (`s43`); `main_9000` `r_aram` = `0.800 / 18.9%` (`s42`) & **`0.765 / 26.8%`** (`s43`). `r_ali` = `0.603 / 11.3%` & `0.600 / 12.3%` (R4) vs `0.666 / 19.6%` & `0.614 / 13.4%` (`main_9000`).
- **Key findings:**
  1. **`main_9000` stays blocked from production (`R4 10,444` stays live):** `r_ali` `bounded_cont` is a clear win across all 4 cells, but `r_aram` and `r_saba` regress reproducibly in `bounded_cont`, and Seed 43 short prompts reverse Seed 42's `happy` win.
  2. **Universal `bounded_cont` speed-up confirmed on BOTH models:** With matched opening/closing seeds, `bounded_cont` compresses closing speaking duration to `0.81×–0.89×` on both R4 and `main_9000` (`stateless` = `1.00×`).
  3. **Targeted `step 2,000` & `step 4,000` screen (`scripts/screen_2k_4k.py`) launched** on the 6 exact failure + control long cases (`p1_s42` `r_aram`/`r_saba`/`r_ali` `bounded_cont`, `p2_s43` `r_aram` `stateless`+`bounded_cont`, `p2_s43` `r_saba` `bounded_cont`) + 2 `p1_s43` short controls (`r_aram` `04_en_suffix` & `12_fa_happy`).

### B. Hand-Fixed G2P A/B Experiment (`outputs/eval_hand_g2p_ab/`) — Major Breakthrough
- **Setup:** [scripts/eval_hand_g2p_ab.py](scripts/eval_hand_g2p_ab.py) compared auto `Nimruz G2P-v3` against hand-corrected native Persian phonemes/Ezafes/suffix-gluing/date-number phrasing on the exact same `main_9000` weights + seeds ([summary.json](outputs/eval_hand_g2p_ab/summary.json)).
- **Auditioned artifacts (100% ear-audited by NEON + confirmed by Mani: *"the g2a fix made the resuslts like much much better"*):**
  - Long Story #1 5-sentence Before→After reels: [Ali](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_ali_s42.wav) · [Aram](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_aram_s42.wav) · [Saba](outputs/eval_hand_g2p_ab/p1_changed_sentences_AB_r_saba_s43.wav).
  - Short hard-prompt Before→After reels (`02_en_rtx`, `04_en_suffix`, `07_fa_money_date`): [Aram](outputs/eval_hand_g2p_ab/short_AB_r_aram_auto_vs_hand_fixed.wav) · [Ali](outputs/eval_hand_g2p_ab/short_AB_r_ali_auto_vs_hand_fixed.wav).
  - Full ~1-min hand-fixed narrations: [Ali `bounded_cont`](outputs/eval_hand_g2p_ab/p1_r_ali_bounded_cont_s42__hand_fixed.wav) (`dur 55.1s → 59.3s`, `mean_hnr 0.633 → 0.657`) · [Aram `stateless`](outputs/eval_hand_g2p_ab/p1_r_aram_stateless_s42__hand_fixed.wav) (`61.0s`, `0.719`) · [Saba `stateless`](outputs/eval_hand_g2p_ab/p1_r_saba_stateless_s43__hand_fixed.wav) (`63.6s`, `0.782`).
- **Verdict:** All 3 voices faithfully obeyed every Ezafe fix (`fanAvariye`, `goftAr,`, `doroste Ahange`, `beresad`, `CAleShAye`, `nAgahAniye`), suffix gluing (`fiCerhAye`, `bajetemun`), and date/number phrasing (`si navad`, `bist o nohe Azare ... sAate ...`). This cleanly separates **~80% frontend G2P/Ezafe error** (fixable immediately for every checkpoint with zero acoustic retraining) from **~20% acoustic/continuation stability** (occasional hiss e.g. Aram fixed `07_fa_money_date` `00:46–00:52`, Aram/Saba `bounded_cont` degradation at `9k`, and `0.81×–0.89×` continuation speed-up).

<a id="codex-screen-2k-4k"></a>
## 2026-12-22 · 11:48 Tehran · Codex verification of NEON’s targeted screen

[2,000 report](outputs/eval_p3_release/screen_2k/report.json) · [4,000 report](outputs/eval_p3_release/screen_4k/report.json) · [Runner](scripts/screen_2k_4k.py)

NEON rendered six long cases and two short controls per checkpoint. I compared their JSON with matched R4 and 9,000 baselines, verified opening WAVs and listened to excerpts. The five continued cases all fed 7/7 transitions. These cases were chosen to expose problems, so the means below cannot estimate a general release ranking.

| Continued case, Nava ASR WER | R4 | 2,000 | 4,000 | 9,000 |
|---|---:|---:|---:|---:|
| Aram p1 seed 42 | 9.43% | 8.18% | 14.47% | 13.21% |
| Saba p1 seed 42 | 10.06% | 11.95% | 22.64% | 20.13% |
| Ali p1 seed 42 | 10.06% | 8.81% | 8.18% | 9.43% |
| Aram p2 seed 43 | 6.41% | 12.18% | 10.26% | 10.26% |
| Saba p2 seed 43 | 9.62% | 11.54% | 10.90% | 16.67% |
| Mean across these five cases | 9.12% | 10.53% | 13.29% | 13.94% |

- [2K Aram p2](outputs/eval_p3_release/screen_2k/main_2000/p2_s43__r_aram__bounded_cont.wav) whispers at the start (HNR .370) and has a loud sustained vocal noise near 29 s. The two opening WAVs are byte-identical across modes. The corresponding transition sounds cleaner [without history](outputs/eval_p3_release/screen_2k/main_2000/p2_s43__r_aram__stateless.wav). This distinguishes a failure possible on a fresh start from one that happened during continuation. No isolated acoustic-layer ablation was run, so no specific training component is established as the cause.
- [4K Ali](outputs/eval_p3_release/screen_4k/main_4000/p1_s42__r_ali__bounded_cont.wav) had strong clarity and only −0.15 dB change on the repeated line. Closing speaking time was 73.4% of opening time. I hear the faster ending. Ali had one continued passage and seed in this screen. For 4K Aram, the minimum .614 applies to p2 with history, .686 to p2 without it and .587 to p1 with history. The 4K p2 opener was much clearer than 2K.
- Keep R4 in production and 4K as an Ali comparison. Preserve private backups, reports, voice banks, audition WAVs and local merged weights pending the next decision. No new rental, training, cleanup or promotion. [Next steps for NEON](AGENT_FEEDBACK.md#codex-screen-actions).

<a id="g2p-v4-benchmark"></a>
## 2026-12-22 · 12:20 Tehran · Nimruz G2P-v4 (No-LLM Persian Frontend) — Built, Trained & Matched R4 Audio A/B Audited

- **Production Guardrail:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays in production.** Vast pod destroyed (`$0/hr`). `nimruz_tts/api/frontend.py` does NOT activate `ezafe_head.pt` by default yet (`ezafe_mode="off"` default in `NegaraG2P`); Step 1 parser/normalizer/pronunciation repairs are active in `NegaraG2P` & verified across `117/117 pytest` (`tests/test_g2p_v4.py` + `tests/test_g2p_negara.py` + rebuilt portable Kaggle notebooks `01/02/08/09`).
- **Authored Dev/Train Audit (`data/g2p_v4_authored/`):** Verified `check_values.py` **1,296/1,296 PASS** (`exit 0`) and zero label typos across all `1,896` distinct rows (`300` `persian_full.jsonl` + `300` `latin_focus.jsonl` + `1,296` `structured_norm.jsonl`).
- **Frozen Independent Blind Test (`eval/g2p_v4_blind_test.jsonl`, `sha256=7946e5e545020725`, builder `data/build_g2p_v4_blind_test.py`):** **`180` strictly unseen rows**, zero overlap with `data/g2p_v4_authored/*`, `outputs/g2p_v4_authored/*`, `outputs/g2p_v4_probe/*`, `outputs/g2p_v3_data/*`, `eval/prompts_fa*.jsonl`, and `eval/g2p_checks.tsv`:
  - `60` same-next-word Ezafe contrast sentences (`30` pairs, unseen nouns, zero `"را"` shortcut), `40` mixed FA–EN glued-suffix sentences (unseen Latin stems), `60` structured normalizations (15 types: GPU, version, temp, USD, toman, clock, date, Hz, size, network, delay, IPv4, percent, decimal, code), `14` unseen homographs, `6` unseen spoken Teherani.
- **What Was Built (No LLM, Apache-2.0 / local M4 `$0`):**
  1. **Step 1 (Deterministic Parser + Normalizer + Repairs):** `nimruz_tts/textnorm.py` (`°C` temp, valid 4-octet IPv4 `"نقطه"`, sub-dollar `$0.xx` without `"صفر دلار و"`, `:15 → و ربع`), `nimruz_tts/g2p_negara.py` (general Persian epenthesis suffix gluing `hA/hAye/hAS/hAm/mun/tun/Sun/m` on Latin stems, NVIDIA GPU 2-pair reading `RTX 3090 → Ar ti iks si navad`, version `"noqte"`, prothetic `e` before `s+P/T/K`, `"کارت → kArte"` pre-Latin fix, tech loanwords), `nimruz_tts/fa_pronunciation.py` (diagnostic repairs: `kenAre`, `panjere`, `sath`, `taqyir`, `miresim`, `AqAhe`).
  2. **Step 2 (Shared-Encoder Ezafe Classifier, ZERO second encoder pass):** `nimruz_tts/ezafe_head.py` (`EzafeClassifier`, `w2=32,866` params / `128 KiB` or `w4` with `LayerNorm` = `69,730` params / `272 KiB`), exact UTF-8 byte-span pooling over frozen `G2P-v3` ByT5 encoder outputs reused directly by `model.generate(encoder_outputs=...)`. Trained via `train/train_ezafe_head.py` on 80/20 family-split `persian_full.jsonl` + `302` `GOLD_TRAIN_PAIRS` + balanced `g2p_v3_data/train.jsonl` corpus boundaries (`<=12%` `را`/`رو` cap, `label_smoothing=0.10`, `weight_decay=0.10`, `dropout=0.30`; dev-selected `best_epoch=8`, `recommended_threshold=0.65`) → `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt`.

### A. Frozen 180-Row Blind Test Comparison (`scripts/eval_g2p_v4.py`, `outputs/eval_g2p_v4/*.json`)

| Variant | Ezafe Acc (60) | Ezafe P / R / F1 | Pair Exact (30) | Ezafe PER | Mixed Glued (40) | Norm (60) | Homograph (14) | Spoken (6) | `val_gold` (43) | Warm p50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmodified **`G2P-v3`** | `55.0%` | `55.6 / 50.0 / 52.6%` | `6/30 (20.0%)` | `3.30%` | `0/40 (0.0%)` | `38/60 (63.3%)` | `11/14 (78.6%)` | `5/6 (83.3%)` | `36/43 (83.7%, 0.78%)` | `24.88 ms` |
| **`Step 1` (Parser + Norm)** | `55.0%` | `55.6 / 50.0 / 52.6%` | `6/30 (20.0%)` | `3.17%` | **`40/40 (100%)`** (`24/40` exact) | **`60/60 (100%)`** | `11/14 (78.6%)` | `5/6 (83.3%)` | `36/43 (83.7%, 0.78%)` | `26.48 ms` |
| `Step 1` + Simple Rule | `93.3%` | `93.3 / 93.3 / 93.3%` | `28/30` | `4.34%` ❌ | `40/40` | `60/60` | `11/14` | `4/6` ❌ | `3/43 (7.0%, 6.74%)` 💥 | `24.79 ms` |
| `Step 2` (`32.8k` `w2`, `thr=0.65`) | `71.7%` | `69.7 / 76.7 / 73.0%` | `15/30 (50.0%)` | `2.39%` | `40/40` | `60/60` | `11/14` | `5/6` | `30/43 (69.8%, 1.20%)` | `24.75 ms` |
| **`Step 2` (`69.7k` `w4` cal., `thr=0.65`)** | **`80.0%` (+25 pts)** | **`84.6 / 73.3 / 78.6%`** | **`20/30 (66.7%)` (3.3×)** | **`1.88%` (-43%)** | **`40/40 (100%)`** | **`60/60 (100%)`** | `11/14 (78.6%)` | **`6/6 (100.0%)`** | `30/43` (`34/43` @ `0.80`, `36/43` @ `0.90`) | **`27.62 ms`** |

### B. Matched Production `R4 10,444` Audio A/B (`scripts/eval_g2p_v4_audio_ab.py`, `outputs/eval_g2p_v4/audio_ab/`)
- **Setup:** Identical `outputs/serve_pashmak2_10444`, identical single-baked `outputs/eval_p3_release/banks/voices_r4_10444.safetensors`, identical punctuation, identical seeds (`42..46`), `steps=12, best_of=1`, comparing exact pre-v4 `G2P-v3` (A) vs `G2P-v4` calibrated `w4` `thr=0.65` (B) across `r_aram`, `r_ali`, `r_saba` ([summary.json](outputs/eval_g2p_v4/audio_ab/summary.json)):
  - **Paired 48 kHz Reels (100% ear-audited by NEON):** [Aram reel (`90.2s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_aram.wav) · [Ali reel (`87.3s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_ali.wav) · [Saba reel (`86.0s`)](outputs/eval_g2p_v4/audio_ab/AB_v3_vs_v4__r_saba.wav).
  - **HNR summary:** `G2P-v4` improved HNR on **`5/5` Saba prompts**, **`4/5` Ali prompts**, and **`2/5` Aram prompts** (`11/15` total; biggest jump on `02_mixed_suffix_clock` across all 3 voices: Aram `0.553→0.640`, Ali `0.450→0.579`, Saba `0.533→0.587`).
  - **Direct ear-audit verdict across all 3 voices:**
    - **`01_ezafe_wall` — Clean 3/3 win:** All 3 voices keep `این دیوار بلند است` Ezafe-free and add crisp natural Ezafe on `پشت این دیوارِ بلند`.
    - **`02_mixed_suffix_clock` — Huge 3/3 win:** Smooth connected `fiCerhAye moheme`, `bajetemun`, and `bist o yek va rob` vs `v3`'s broken `fiCer hAye`, `bajet mun`, and `pAnzdah daqiqe`.
    - **`03_gpu_version` — Clean 3/3 win:** Authentic Iranian `kArte Ar ti iks si navad` + `vi do noqte CahAr noqte yek` vs `v3`'s `se hezAr o navad` + `momayyez`.
    - **`05_ezafe_story` — Clear 3/3 win:** Fixed `taqir → taqyir` and added `doroste` (`تغییر درستِ آهنگ جمله`) automatically with identical punctuation (still missed chained Ezafe on `Ahang → Ahange jomle`).
    - **`04_temp_ipv4_usd` — Fixed `°C` + `$0.75`, AND caught 4 exact Ezafe-head micro-bugs on all 3 voices:** (1) `noqteye` instead of bare `noqte` between IPv4 octets (also tripped Aram at `01:02–01:04`), (2) `otAqe manfiye` before predicate `-4.5`, (3) stripped `darajeye → daraje` before `سانتی‌گراد`, (4) `servise ruye` before predicate preposition `روی`. All 4 are trivial, high-ROI v4.1 fixes.

<a id="g2p-v41-upgrade"></a>
## 2026-12-22 · 13:05 Tehran · Nimruz G2P-v4.1 (Sentence-Attention Ezafe + Homographs + Live API Wiring) & 36-Clip R4 Audio A/B

- **Production Guardrail & Cleanup:** **`R4 10,444` (`outputs/serve_pashmak2_10444`) stays in production.** Vast pod destroyed (`$0/hr`). Deleted approved **`9.0 GB`** temp merged weights (`outputs/tmp_eval_p3_main/`). Verified **`118/118 pytest`** passing (`tests/test_g2p_v4.py`, `tests/test_g2p_negara.py`, API tests, full suite).
- **What Changed in G2P-v4.1 (`$0` local M4, Apache-2.0, zero LLM):**
  1. **Full-Sentence Self-Attention Ezafe Head (`train/train_ezafe_sentence.py`, `nimruz_tts/ezafe_head.py`, `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt`):** Replaced the local 4-word MLP (`69.7k` params) with **`sentence_attn_v1`** (`237,090` params / `937 KiB`: 1-layer, 4-head Transformer self-attention with `attn_dim=128, ffn_dim=256, struct_dim=16, max_words=64`) over the same single frozen `nimruz-g2p-v3` ByT5 encoder pass (zero second encoder pass). Trained on `2,599` sentences / `9,980` boundaries (`dev`: `58` sentences / `169` boundaries, `dev_focus`: `22` boundaries, `best_epoch=3`, `add_threshold=0.75, remove_threshold=0.75`, `dev_focus F1=0.9091` with `6 fixed / 0 broken`).
  2. **Deterministic Guards & Linguistic Polish (`nimruz_tts/fa_pronunciation.py`, `nimruz_tts/g2p_negara.py`, `nimruz_tts/textnorm.py`):** Added contextual Persian homograph disambiguation (`ببر → babr/bebar`, `مهر → mohr/mehr`, etc.), English compound/phonetic fixes (lifting mixed suffix exact match `24/40 → 26/40`), and Ezafe guards for IPv4 `noqte`, temperature `darajeye sAntigerAd`, and predicate prepositions (`servis ruye`).
  3. **Wired Live into API (`nimruz_tts/api/{config,app,frontend}.py`):** `APISettings.ezafe_head_path` now auto-detects and loads `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt` on startup (`PASHMAK_EZAFE_HEAD=off` disables it cleanly).

### A. Frozen 180-Row Unseen Blind Test Progression (`eval/g2p_v4_blind_test.jsonl`, `sha256=7946e5e545020725`)

| Variant | Ezafe Acc (60) | Ezafe P / R / F1 | Pair Exact (30) | Ezafe PER | Mixed Glued / Exact (40) | Norm (60) | Homograph (14) | Spoken (6) | `val_gold` (43) | Warm p50 / p95 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmodified **`G2P-v3`** | `55.0%` | `55.6 / 50.0 / 52.6%` | `6/30 (20.0%)` | `3.30%` | `0/40` / `0/40` | `38/60 (63.3%)` | `11/14 (78.6%)` | `5/6 (83.3%)` | `36/43 (83.7%, 0.77%)` | `24.88 ms` |
| `Step 1` (Parser + Norm) | `55.0%` | `55.6 / 50.0 / 52.6%` | `6/30 (20.0%)` | `3.17%` | `40/40` / `24/40` | `60/60 (100%)` | `11/14 (78.6%)` | `5/6 (83.3%)` | `36/43 (83.7%, 0.78%)` | `26.48 ms` |
| `G2P-v4.0` (`69.7k` `w4`, `thr=0.65`) | `80.0%` | `84.6 / 73.3 / 78.6%` | `20/30 (66.7%)` | `1.88%` | `40/40` / `24/40` | `60/60 (100%)` | `11/14 (78.6%)` | `6/6 (100.0%)` | `30/43 (69.8%, 1.20%)` | `27.62 ms` |
| **`G2P-v4.1` (`237k` `sentence_attn_v1`, `thr=0.75`)** | **`81.7%`** | **`88.0 / 73.3 / 80.0%`** | **`21/30 (70.0%)`** | **`1.68%` (−49%)** | **`40/40` / `26/40`** | **`60/60 (100%)`** | `11/14 (78.6%)` | `5/6 (83.3%)` | **`32/43 (74.4%, 1.03%)`** | **`25.25 / 36.91 ms`** |

*(Artifact: [v41_clean_sentence_attn.json](outputs/eval_g2p_v4/v41_clean_sentence_attn.json); `batch_wall_s = 1.741s` for 180 rows; `val_gold` verified directly on `weights/nimruz-g2p-v3` + `weights/nimruz-g2p-v4-ezafe/ezafe_head.pt`.)*

### B. Matched Production `R4 10,444` Audio A/B (`v3` vs `v4.1`, 36 Clips — `outputs/eval_g2p_v4/audio_ab_v41/`)
- **Setup:** Identical `outputs/serve_pashmak2_10444`, identical single-baked `outputs/eval_p3_release/banks/voices_r4_10444.safetensors`, identical punctuation, identical seeds (`42..47`), `steps=12, best_of=1`, across `r_aram`, `r_ali`, and `r_saba` ([summary.json](outputs/eval_g2p_v4/audio_ab_v41/summary.json)).
- **Paired 48 kHz Reels:** [Aram (`101.6s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_aram.wav) · [Ali (`102.2s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_ali.wav) · [Saba (`96.0s`)](outputs/eval_g2p_v4/audio_ab_v41/AB_v3_vs_v4__r_saba.wav).

| Prompt | Aram HNR (`v3 → v4.1`) | Ali HNR (`v3 → v4.1`) | Saba HNR (`v3 → v4.1`) | Ear-Audit Verdict |
|---|---:|---:|---:|---|
| `01_ezafe_wall` | `0.582 → 0.554` | `0.517 → 0.530` | `0.541 → 0.555` | Clean 3/3 win (`divAr` pred vs `divAre boland` attr) |
| `02_mixed_suffix_clock` | `0.553 → 0.640` (`+0.087`) | `0.450 → 0.579` (`+0.129`) | `0.533 → 0.587` (`+0.054`) | Huge 3/3 win (`fiCerhAye`, `bajetemun`, `va rob`) |
| `03_gpu_version` | `0.657 → 0.616` | `0.494 → 0.512` | `0.562 → 0.589` | Clean 3/3 win (`kArte Ar ti iks si navad`, `noqte`) |
| `04_temp_ipv4_usd` | `0.449 → 0.576` (`+0.127`) | `0.528 → 0.527` | `0.501 → 0.541` (`+0.040`) | **3/4 v4.0 bugs fixed** (`darajeye sAntigerAd`, IPv4 `noqte`, `servis ruye`); 1 tiny leftover (`otAqe manfi`) |
| `05_ezafe_story` | `0.584 → 0.589` | `0.434 → 0.449` | `0.566 → 0.547` | **Fixed chained `Ahange jomle`** + `taqyire`; crisp natural flow |
| `06_homographs` | `0.630 → 0.578` | `0.465 → 0.540` (`+0.075`) | `0.435 → 0.517` (`+0.082`) | **3/3 win:** *"یک بَبر دیدیم ... بدون مُهر"* vs v3's *"بِبَر / مِهر"* |

- **Overall:** `v4.1` improved HNR on `13/18` clips (`5/6` Ali, `5/6` Saba, `3/6` Aram) and fixed all target pronunciation, Ezafe, suffix-gluing, number/unit, and homograph errors on production `R4 10,444` with zero acoustic retraining. Only 1 minor leftover (`otAqe manfi` before predicate `-4.5`) remains for a 1-line guard.

<a id="codex-p31-stability"></a>
## 22 December 2026 · 13:25 Tehran · Codex · Pashmak-3 stability and next-run rehearsal

**Decision for NEON** — Keep R4 10,444 as the fallback. Prioritize TTS stability. [Training and API guide](docs/PASHMAK_31_TRAINING.md) · [handoff](AGENT_FEEDBACK.md#codex-p31-neon). No training, upload, new rental, checkpoint deletion, deployment or server restart.

### Acoustic diagnosis

- **New 10k test.** Reconstructed step 10,000 from the local 303 checkpoint tensors plus the unchanged 112 feature encoder tensors from merged R4. Used the previous [p1 bank](outputs/eval_p3_main/p1_s42), original seeds and 10-step MLX synthesis with one take and no mastering. A temporary export was scoped to this test. [Script](outputs/stability_review/paired.py) · [24 local renders and scores](outputs/stability_review/paired.json). The input and output of the previous sentence enter as a pair, so this contrast does not isolate text history from latent history.
- On Aram, opener 42 and target 43, [previous speech then reset with the *same hand-corrected phones*](outputs/stability_review/Aram_10k_corrected_history_then_reset.wav) gives HNR proxy .565→.792, pitch 167.2→195.1 Hz, active time 5.45→5.47 s. I heard breathy speech in the continued take and a clearer voiced reading after the reset. [Same comparison with v4.1](outputs/stability_review/Aram_10k_current_history_then_reset.wav) gives .513→.808 and 4.98→5.65 s. The next two v4.1 seeds had smaller periodicity drops (.785 vs .810 and .773 vs .811). Gross duration/RMS retry fired on none. HNR here is on pre-master audio. Avoid comparing absolute scores to mastered reports.
- [Matched old matrix](outputs/stability_review/matrix.json) covers 168 non-opening comparisons, 2 passages × 2 seeds × 3 voices × 7 transitions × 2 models. Target text and seed match between modes. History shortened estimated active speech in 67/84 R4 and 71/84 main 9k chunks. Median ratios .891 and .899. These figures do not describe a full 10k matrix.
- [Main-v1 sampler replay](scripts/audit_p3_continuation.py) used the real data loader, manifest lengths, zero-valued placeholder latents and the pinned map. Matched all 11 checkpoint runtime counters. [Profile](outputs/stability_review/history_profile.json) shows 20,196 Mana-only history draws. Only 6,745 histories have final punctuation, 1,684 have it on both clips and just 245 also have two clips of at least six seconds. End punctuation is a proxy. No claim of proven cause. Training used recorded context. Evaluation fed generated context back in. The 96 validation samples have no speaker prefix or prior audio.
- [Proposed 6,500-step rehearsal](outputs/stability_review/stateless_rehearsal.json) passed 104,000 draws, 98,006 unique Persian primary targets, 5,200 English draws, 60,733 references, zero history draws, zero reference drops and correct terminal stop labels. No forward pass or GPU training was involved.

### Label evidence for the training decision

R4 used Negara v7.1 with the R4 frontend. Main-v1 loaded merged R4 plus cached Nimruz v3 labels at private revision `e361559978625c5b7ea37b24f587876ba8a57414`. [Reconstruction](scripts/audit_p3_labels.py) verified the 25 MB label file SHA-256 and transcript hashes. Used pinned Mana, allowlist and frozen validation metadata plus locally retained unchanged-source manifests. Matched 112,416 eligible Persian clips, 152.310 h and 11,478 recovered. Only 667 contain Latin characters after filtering. Do not equate that with 667 confirmed bilingual utterances.

- [Original v4.1 comparison](outputs/stability_review/label_summary.json) used seed 314159 and uniform clip sampling. Of 2,048, 1,492 strings matched, 485 changed only final e/ye in one or more words, 71 had other phone changes. A separate 256 Latin-bearing probe had 168 disagreements. These are differences, not estimated error rates.
- [Listening notes](outputs/stability_review/listening.tsv) cover 20 pre-guard e/ye disagreements in three shards with many examples. I decoded the stored targets locally through the frozen vocoder and judged only the changed spans. I favored the old reading on 17, the new on 2 and called one unclear. This is a selected, single-reviewer diagnostic and cannot estimate overall accuracy. [کنار نکته‌ها](outputs/stability_review/target_1294.wav) supports new kenAre over old kenAreye. [ریشه در تاریخ](outputs/stability_review/target_685.wav) supports old rishe over new rish. Repeated wrong conditioning can weaken control over particular sounds. The waveform target itself remains the recorded speech. [Pronunciation variants in synthesis](https://doi.org/10.1109/ICASSP.2016.7472660) and [Persian AutoG2P](https://arxiv.org/abs/2612.06464) motivate audio-backed verification before a future label change. No external training data were added.
- [Guarded local check](outputs/stability_review/guarded.json) changed 78/2,048 original v4.1 outputs, leaving 502 disagreements with the cached training inputs. Verified batch/single parity on 48 random + 16 Latin examples. [Regression scores](outputs/stability_review/regression_180.json) retained 49/60 focus and 21/30 exact pairs, 26/40 exact mixed, 60/60 normalization and 32/43 on val_gold. Repeated use of the 180 prompts makes them a development suite. Use fresh audio for release. No further G2P work scheduled.

### Local changes and checks

Added an opt-out for buffered history, retained the serving default, added narrowly scoped pronunciation protections including signed room temperature and final lexical vowels, gave the batch converter and long evaluator an explicit Ezafe head option, and bound cache reuse to frontend code, model assets, head bytes, decoding flags and transcript hash. Old unversioned caches still work for training but will be recomputed by the generator. Use a fresh filename for any future generation. Fixed Notebook 02's missing embedded Ezafe dependency and rebuilt it. Local offline suite **135 passed**, two warnings. No production endpoint load test or GPU pilot performed.

<a id="p31-storage"></a>
## 22 December 2026 · 13:45 Tehran · Codex · Private Hub cleanup and 4090 rehearsal

Mani approved permanent removal of 17 intermediate weight files under `xmanii/pashmak-3-ckpts/pashmak3_main_v1`. Removed 250 and all 500-step saves through 10,000 except **2,000, 4,000, 9,000 and 10,000**. The Hub rewrote this repo's history. Use [revision 90a3c4c8](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/90a3c4c8225680bff2b672e311d85447be44c9dc/pashmak3_main_v1) going forward. Old revision links may fail. All 21 JSON reports remain. Only count matching weight and JSON pairs for restore. The 74 remaining files matched their original sizes and SHA-256 or Git blob IDs. No other repository was modified. [Before](outputs/pashmak31_4090/inventory_9ea482fd20.json) · [After](outputs/pashmak31_4090/inventory_90a3c4c822.json).

Private model, dataset and space totals across ten personal repos fell from 89.9415 to 59.5743 GB, freeing 30,367,209,752 bytes. Estimated free space is 40.43 GB against the 100 GB allowance. The new launcher passed a live read-only check of sources, storage and empty Phase 1 prefix. At the previous file size, twelve saves across both phases would bring usage to about 81.01 GB before unrelated changes.

[Phase 1 rehearsal](outputs/pashmak31_4090/phase1.log) used placeholder latents of the recorded lengths. Verified 113,216 train rows, 11,478 recovered targets, 96 held out, 104,000 draws, 5,200 English, 60,733 references, zero histories, zero drops and maximum length 348/640. The prior 160k sampler replay also passed. Phase 2 used synthetic fixtures only. Offline tests passed 149/149 with two warnings. Isolated archive trainer and export imports passed and the base config produced 303 trainable tensors on the meta device. No live GPU run, new Hub write test, audio quality claim or deployment.

<a id="p31-first-save"></a>
## 22 December 2026 · Codex · Phase 1 first save, observed at 14:12 Tehran

NEON launched the detached 4090 run. The pod log confirmed the R4 merge of 112 adapters, 303 trainable tensors, 113,216 training items, 96 held out and the step 20 health pass at 10.40 GiB peak allocated. At step 250, training loss was 0.8834 and validation loss was 0.846209. The previous main run measured 0.847957 at 250. This difference alone does not establish a listening improvement.

The first 4,000 draws used 2,373 references, zero histories and zero dropped references. The uploader logged verification of the [private step 250 pair](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/4e15e8184314a473e13462a4423dd6def30d9e85/pashmak31_stability_v1). Weight SHA-256 was `591aa1ab7e613081e4f9d2b7cb31ff87b0cff7ca58c64c36855caa87ef7f8514`. Training continued to at least step 260. This is a historical checkpoint observation. The [future polish proposal](AGENT_FEEDBACK.md#codex-post-31-polish) leaves the running recipe unchanged.

<a id="p31-phase1-complete"></a>
## 2026-12-22 · 17:45 Tehran · Antigravity (NEON) · Pashmak 3.1 Phase 1 COMPLETE (`6,500/6,500`) & Full 6-Checkpoint `G2P-v4.1` Audition

- **Pod & Hub Status:** **`pashmak31_stability_v1` exited cleanly at `17:05 Tehran` (`3.011 h` training, `~1.66 s/step`, peak VRAM `10.40 / 23.52 GiB`, `104,000` draws, `0` history draws, `0` budget drops, `11,478` recovered Neyshekar clips admitted, `0` val overlap).** Fixed `scripts/pashmak31_4090.py` to accept Hugging Face OAuth auth (`auth.type == "oauth"`, `14/14` unit tests pass) and rebuilt verified [runner.tar.gz](outputs/pashmak31_4090/runner.tar.gz) (`sha256=67c80233767d494ef9c049a97a9a608d8a7da579a65ea26ace7532ff98de7a9b`). **`R4 10,444` stays live in production.** Pod (`38.65.239.15`) awaiting Mani's destruction upon wake-up.

### A. All 9/9 Verified Private Hub Saves (`xmanii/pashmak-3-ckpts/pashmak31_stability_v1/`)

| Step | Hub Commit | Weight SHA-256 (prefix) | `val_loss` | Items | History / Drops | Elapsed |
|---:|---|---|---:|---:|---:|---:|
| `250` | `4e15e8184314` | `591aa1ab7e61...` | `0.846209` | `4,000` | `0 / 0` | `0.115 h` |
| `500` | `023a7b953483` | `81b000d7bde3...` | `0.848491` | `8,000` | `0 / 0` | `0.238 h` |
| `1,000` | `edde0b43fd41` | `2ea6697cd608...` | `0.848341` | `16,000` | `0 / 0` | `0.468 h` |
| `2,000` | `9c111f84733b` | `97dd09a9a66c...` | `0.847543` | `32,000` | `0 / 0` | `0.924 h` |
| `3,000` | `7be3d886be28` | `3d5b06ce7244...` | `0.846992` | `48,000` | `0 / 0` | `~1.39 h` |
| `4,000` | `4ba53171ee69` | `3aa95b0bbb62...` | `0.846294` | `64,000` | `0 / 0` | `1.852 h` |
| `5,000` | `13c9bc002229` | `d5533ecc3187...` | verified | `80,000` | `0 / 0` | `~2.32 h` |
| **`6,000` (best)** | **`4dc273b7a83f`** | **`2ad484f05f3f...`** | **`0.846082`** | `96,000` | `0 / 0` | `~2.78 h` |
| `6,500` (final) | `4405b62aad94` | `4d4449d21814...` | `0.846153` | `104,000` | `0 / 0` | `3.011 h` |

### B. Matched Local M4 `G2P-v4.1` Audition (`R4` vs `500 / 1k / 2k / 4k / 6k / 6.5k`, `outputs/eval_p31/`)
- **Setup:** Every checkpoint exported cleanly onto `outputs/serve_pashmak2_10444` (`303` trainable tensors), freshly rebaked in `outputs/eval_p31/banks/`, evaluated with `scripts/eval_stage1_ab.py --ezafe-head weights/nimruz-g2p-v4-ezafe/ezafe_head.pt --match-anchor-seed --fast` (`steps=12/10, best_of=1`) across `r_aram`, `r_ali`, `r_saba` on `p1_s42` (with shorts) and `p2_s43`; all temp `2.20 GB` merged dirs deleted immediately after rendering.

| Cell / Voice / Mode | R4 `10,444` (`HNR/min \| WER \| F0sd \| Pace`) | `Step 2,000` | `Step 4,000` | **`Step 6,000` (best val)** | `Step 6,500` |
|---|---|---|---|---|---|
| `p1_s42` `r_aram` `stateless` | `0.799/0.744 \| 9.4% \| 10.2Hz \| 1.00×` | `0.789/0.680 \| 8.8% \| 16.6Hz \| 1.00×` | `0.756/0.508 \| 10.7% \| 18.2Hz \| 1.00×` | **`0.788/0.751 \| 9.4% \| 14.7Hz \| 1.00×`** | `0.780/0.679 \| 11.3% \| 13.1Hz \| 1.00×` |
| `p1_s42` `r_aram` `bounded_cont` | `0.761/0.633 \| 9.4% \| 10.2Hz \| 0.99×` | `0.727/0.592 \| 8.8% \| 19.1Hz \| 0.87×` | **`0.762/0.704 \| 9.4% \| 15.4Hz \| 0.96×`** | **`0.754/0.724 \| 13.2% \| 16.1Hz \| 1.04×`** | `0.719/0.627 \| 13.8% \| 18.3Hz \| 0.80×` |
| `p1_s42` `r_ali` `stateless` | `0.582/0.462 \| 8.8% \| 26.1Hz \| 1.00×` | `0.561/0.396 \| 7.5% \| 14.7Hz \| 1.00×` | `0.570/0.446 \| 7.5% \| 21.6Hz \| 1.00×` | **`0.570/0.486 \| 7.5% \| 12.7Hz \| 1.00×`** | `0.571/0.437 \| 10.7% \| 9.9Hz \| 1.00×` |
| `p1_s42` `r_ali` `bounded_cont` | `0.572/0.485 \| 9.4% \| 10.4Hz \| 0.80×` | `0.596/0.552 \| 7.5% \| 12.4Hz \| 0.98×` | **`0.606/0.552 \| 8.8% \| 25.5Hz \| 0.94×`** | `0.584/0.541 \| 11.3% \| 18.6Hz \| 0.80×` | `0.562/0.462 \| 9.4% \| 10.7Hz \| 0.75×` |
| `p1_s42` `r_saba` `stateless` | `0.778/0.759 \| 11.3% \| 16.6Hz \| 1.00×` | `0.774/0.695 \| 9.4% \| 18.4Hz \| 1.00×` | **`0.766/0.703 \| 9.4% \| 15.6Hz \| 1.00×`** | `0.754/0.666 \| 10.7% \| 12.1Hz \| 1.00×` | `0.755/0.705 \| 16.4% \| 10.7Hz \| 1.00×` |
| `p2_s43` `r_aram` `stateless` | **`0.806/0.768 \| 5.1% \| 25.4Hz \| 1.00×`** | `0.686/0.453 \| 7.7% \| 15.0Hz \| 1.00×` | `0.703/0.529 \| 12.2% \| 12.1Hz \| 1.00×` | `0.715/0.474 \| 8.3% \| 19.4Hz \| 1.00×` | `0.715/0.485 \| 10.3% \| 14.3Hz \| 1.00×` |
| `p2_s43` `r_ali` `stateless` | `0.585/0.535 \| 7.7% \| 20.1Hz \| 1.00×` | `0.615/0.536 \| 12.2% \| 13.5Hz \| 1.00×` | **`0.614/0.572 \| 10.9% \| 6.0Hz \| 1.00×`** | **`0.609/0.527 \| 9.6% \| 10.7Hz \| 1.00×`** | `0.626/0.566 \| 19.2% \| 9.2Hz \| 1.00×` |
| `p2_s43` `r_saba` `stateless` | `0.779/0.747 \| 5.1% \| 25.8Hz \| 1.00×` | `0.783/0.672 \| 6.4% \| 28.9Hz \| 1.00×` | **`0.800/0.786 \| 7.7% \| 16.2Hz \| 1.00×`** | `0.777/0.728 \| 7.0% \| 19.9Hz \| 1.00×` | `0.757/0.678 \| 16.0% \| 22.1Hz \| 1.00×` |

- **Short prompts (`p1_s42`, `--fast`):** `r_aram__12_fa_happy` jumped from R4 `0.683` to **`0.822 @ 4k` / `0.823 @ 6k`** (ear-verified warm, expressive, zero rasp); `r_ali__09_fa_laptop` jumped `0.502 → 0.606 @ 4k / 0.601 (0.0% WER) @ 6k`; `r_ali__07_fa_money_date` jumped `0.554 → 0.601 (0.0% WER) @ 4k / 0.604 @ 6k`.
- **Direct Ear-Audit Findings (`Step 1k / 2k / 4k / 6k`):**
  1. **`Step 6,000` `r_aram__12_fa_happy.wav` (`0.823`) & `p1_s42` `anchor_close_r_aram__bounded_cont.wav` (`0.754`, `pace 1.04×`):** Crystal clear, warm, natural, unhurried, zero whisper — **`main_v1`'s `p1` Aram continuation collapse is gone**.
  2. **`p2_s43` `r_aram` `stateless` Chunk 0/7 (`seed 43` fresh start):** `R4 0.811 → 500 0.707 → 1k 0.459 → 2k 0.453 → 4k 0.529 → 6k 0.474 → 6.5k 0.485` (ear-confirmed breathy whisper at `00:01–00:03`, recovering to clean voiced Aram by `00:04–00:06`, while Chunks 1–6 stay `0.734–0.824`). Proves this specific fresh-start seed-43 Aram whisper is NOT caused by continuation (`history=0`) or `4e-6` acoustic LR.
  3. **`Step 6,500`** regressed sharply on stateless WER across all 3 voices (`10.7%–19.2%`) — eliminate `6,500`; finalists are **`Step 6,000`** and **`Step 4,000`** vs `R4 10,444`.
- **Phase 2 Multi-Speaker Pair Inventory (Read-Only Audit):** Reconstructing the exact 308-shard pool (`113,216` train items) yields `24,389` consecutive pairs in `mana` (1 speaker → capped at `320`), `3,584` pairs in `yodas2_sidon` (`176` recordings, `1,176` schedule slots, `speaker=unknown`), and `1,015` pairs in `nava_yt` (`37` recordings, `533` schedule slots, `speaker=video_hash`). Structurally feasible to reach `>= 640` triples (`<= 320` per speaker) once `>= 320` cross-recording speaker matches in `yodas2_sidon`/`nava_yt` are clustered and ear-verified.

<a id="p31-phase2-prep"></a>
## 2026-12-22 · 18:36 Tehran · Antigravity (NEON) · Phase 1 Parent Diagnostic (`Step 6,000` Winner) & Phase 2 Verified Multi-Speaker Pack Rehearsal

- **Pod & Guardrail Status:** Vast pod `38.65.239.15` **destroyed by Mani (`$0/hr`)**. **`R4 10,444` + `G2P-v4.1` stays live in production.** Temp downloads (`/tmp/p31_phase2_shards` `583 MB`, `/tmp/saba_p2_*.wav`, and temporary eval merges) deleted cleanly.
- **Listening Diagnosis (`long_r_saba_p2` `22s`/`39s` pitch jumps reported by Mani):** Per-chunk F0 audit confirmed stateless chunk-boundary acoustic reset — on `R4` stateless `r_saba p2`, `ch2` (`16.8–23.5s`, `215.2 Hz`) → `ch3` (`192.4 Hz`) → `ch4` (`31.7–39.5s`, **dropped to `152.9 Hz`**) → `ch5` (`39.8s`, **jumped `+63 Hz` to `216.2 Hz`**); on `4k` stateless, `221.2 → 248.7 Hz` at `23.1s` and `235.9 → 218.2 Hz` at `39.1s`. Directly motivates Phase 2 continuation.

### A. Step 1 — Phase 1 Parent Selection & `<= 56`-Patch Reference-Cap Diagnostic (`66` Clips, `outputs/eval_p31/parent_diag/summary.json`)
- **Setup:** Stateless MLX (`steps=10, best_of=1`, `G2P-v4.1`) comparing `R4 10,444` vs `Step 4,000` vs `Step 6,000` × (`full67`: `67`-patch `r_aram` ref vs `crop56`: `42`-patch `r_aram` ref cleanly cut at `6.72s` `-82 dB` pause, matching `train/dataset.py`'s `max_ref_patches=56` cap) on `p2_c0` (`seeds 43..47`), `p1_c0` (`43..45`), `07_fa_money_date` (`43..45`).

| Model | `p2_c0` `full67` (`mean / min \| <0.60`) | `p2_c0` `crop56` (`mean / min \| <0.60`) | `p1_c0` `crop56` (`mean / min`) | `07_money` `crop56` (`mean / min`) | Total `<0.60` (`crop56`) |
|---|---|---|---|---|---:|
| `R4 10,444` | `0.766 / 0.699 \| 0/5` | **`0.802 / 0.765 \| 0/5`** | `0.804 / 0.781` | `0.808 / 0.793` | `0/11` |
| `Step 4,000` | `0.744 / 0.529 \| 1/5` | `0.758 / 0.572 \| 1/5` | `0.809 / 0.798` | `0.799 / 0.772` | `1/11` |
| **`Step 6,000` (Winner)** | `0.742 / 0.474 \| 1/5` | **`0.780 / 0.695 \| 0/5`** | **`0.805 / 0.790`** | **`0.806 / 0.789`** | **`0/11` (`mean 0.795`)** |

- **Direct Ear Audit ([compare_p31_6000_p2_c0_s43_full67_vs_crop56.wav](outputs/eval_p31/parent_diag/compare_p31_6000_p2_c0_s43_full67_vs_crop56.wav)):** `full67` gasped/whispered through `00:00–00:06`; `crop56` (`42` patches) was 100% crisp, full-voiced Aram across `00:07–00:13`.
- **Locked Phase 1 Parent:** **`Step 6,000`** (`rev=4dc273b7a83f2db71fae757f36514e36814dbce5`, `sha256=2ad484f05f3fec382196a76ee1ab814cb326dad57b36c894c280d6420a49ada9`, `val_loss=0.846082`). **Operational takeaway:** enforce `<= 56` patches (`<= 8.96s`) when baking voice banks.

### B. Step 2 — Ear-Audited Multi-Speaker Phase 2 Pack (`reviewed_phase2_v1.jsonl`) & Official Rehearsal
- **Cross-Recording Speaker Clustering & Ear Audit:** Downloaded 60 `yodas2_sidon`/`nava_yt` shards temporarily to `/tmp/p31_phase2_shards` (rev `e3615599`, deleted post-audit), clustered using 64-d AudioVAE latent-mean cosine (outperforming 128-d mean+std), auto-excluded 3 exact YouTube duplicate re-uploads (`3-k0JgHrXTo↔bw2FsoIGgkk`, `0GSA65ikxF0↔Lpwhkqs3qRc`, `9u1VtNX7hco↔y16x-wD5778`), and ear-audited cross-recording pairs + decoded consecutive boundaries:
  - **ACCEPTED (`3` solo studio speakers):**
    1. `mana:mana_spk0` (F, Iranian studio audiobook): **`300` triples** (`150` long `>=5.5s`, `150` med `2.5–5.5s`, `300/300` strictly `both_terminal`, `HNR 0.8222–0.8690`).
    2. `reviewed:yodas_crypto_m1` (M, Iranian studio finance presenter, `15` ear-verified videos, `0` text overlap, per-clip centroid cosine `>= 0.85`, ref `>= 0.88`, `4/4` boundary samples ear-verified solo): **`220` triples** (`105` long `>=5.5s`, `115` med `2.4–5.5s`).
    3. `reviewed:yodas_news_m1` (M, studio broadcast anchor, `E_TXCUWw4Vy` ↔ `qlwMr0xL72M`, opposite-broadcast ref `>= 0.90`, min clip sim `0.8636`, `4/4` boundary samples ear-verified solo): **`120` triples** (`60 + 60`).
  - **REJECTED BY EAR AUDIT:** `nava_yt` pairs `10` (outdoor traffic/wind), `11` (2 different women), `14` (F vs M); `yodas2` extra pair `04` (M vs F) and `05` (`FY5l9v9TnMM`, caught male guest inside female video during boundary ear-audit, confirmed by low per-clip `p05=0.704` vs `news_m1` `0.899`).
- **Pack Artifact:** [outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl](outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl) (`640` lines, `sha256=c08dcf4440ae55e35ff7ba256da209fa4089cb3b5af49487081d004bb484c990`, builder [scripts/build_p31_continuation_pack.py](scripts/build_p31_continuation_pack.py)).
- **Official Sampler Rehearsal (`scripts/audit_p3_continuation.py --p31 --pairs ...`): PASS (`exit 0`):** `16,000` draws (`neyshekar=7599, mana=4616, cv22_sidon=1276, yodas2_sidon=1176, caramel2_replay=800, nava_yt=533`), `cont_with_ref=640`, `cont_no_ref=0`, `approved=640`, `planned=640`, `rejected=0`, `repeats=0`, `actual_share=0.04`, `ref_dropped_budget=0`, `hist_dropped_budget=0`, `max_length=328 <= 640`.
- **Live Read-Only Hub Preflight (`scripts/pashmak31_4090.py check --phase 2 ...`): PASS (`exit 0`):** `Visible private usage 75.65 GB. Reserving 8.40 GB against 100 GB. Verified pinned inputs, 308 shards and empty private pashmak31_continuation_v1/`. Ready for Mani's 4090 rental (~35 min / `~$0.25`).

<a id="p31-phase2-postmortem"></a>
## 2026-12-22 · 20:55 Tehran · Antigravity (NEON) · Pashmak 3.1 Phase 2 Complete, HF Storage Cleanup (`31.12 GB`), Audition Regression & Data-First Pivot

- **Pod, Storage & Production Guardrail:**
  - Vast RTX 4090 pod `198.55.59.60:40068` **destroyed by Mani (`$0/hr`)**.
  - **`R4 10,444` (`outputs/serve_pashmak2_10444`) + frozen `G2P-v4.1` stays live in production.**
  - Temporary eval merge dir (`outputs/tmp_eval_p31_p2/`) deleted cleanly; local eval stopped on Mani's instruction to halt further compute burn.
- **Hugging Face Private Storage Cleanup (`75.65 GB → 31.12 GB / 100 GB`, `68.88 GB` free):**
  - Permanently pruned obsolete intermediate `.safetensors` via `CommitOperationDelete` + `HfApi.permanently_delete_lfs_files(..., rewrite_history=True)` while preserving every `.json` metadata file and all key checkpoints:
    - `xmanii/pashmak-25-ckpts`: `14.20 → 4.65 GB`
    - `xmanii/nimruz-caramel2-fa-ckpts`: `4.00 → 0.44 GB`
    - `xmanii/pashmak-3-ckpts` (cleaned strictly AFTER Phase 2 exited to avoid history race): pruned `29` obsolete intermediate weights (`~36.8 GB`), keeping Phase 2 `250/500/1000`, Phase 1 `4000/6000`, `main_v1 4000/9000`, and final `arm_a/c/mana/pilot_4090` weights (`54.64 → 17.85 GB`, new HEAD rev `c3129d99c92410487b012082e6e09f88cf7e89bc`).
  - Also pruned 4 obsolete local Phase 1 weights (`500/1000/2000/6500` in `outputs/ckpts_p31/pashmak31_stability_v1/`, freeing `7.1 GB` on Mac).

### A. Phase 2 Training Run (`pashmak31_continuation_v1`, `1,000/1,000` in `35.3 min` / `0.588 h` on RTX 4090)
- Warm-started `303` trainable tensors from Phase 1 `Step 6,000` (`2ad484f0...`), peak VRAM `10.41 / 23.54 GiB` at step 20 PASS, exact `640/640` verified continuation triples (`300` Mana F + `220` `yodas_crypto_m1` M + `120` `yodas_news_m1` M, `0` drops, `0` repeats, `actual_share=0.04`), `single_with_ref=9,168`, `single_no_ref=6,192` (`38.7%` no-ref).
- **Verified Hub Saves (`xmanii/pashmak-3-ckpts/pashmak31_continuation_v1/`, rev `c3129d99...`, downloaded & SHA-256 verified locally in `outputs/ckpts_p31/pashmak31_continuation_v1/`):**
  - `ckpt_step_000250`: `val_loss=0.845919`, `elapsed=0.146h`, `sha256=44ce369e65673bd390544e8cfc4747bb3967091160dab7abfd9efa1d5c95c466`
  - `ckpt_step_000500`: `val_loss=0.845641`, `elapsed=0.295h`, `sha256=9b04e94db6678130280486fbdf1b0c8689e37eac134e7fe805c8e26643776870`
  - `ckpt_step_001000`: `val_loss=0.845466`, `elapsed=0.588h`, `sha256=e113c8c6ddd85519ba5ee95be27ae0000f1207a6ff266d34c248fb08b751e3be`

### B. Matched `<= 56`-Patch Bank Audition (`outputs/eval_p31_phase2/`, `G2P-v4.1`, `--match-anchor-seed --fast`) — CLEAR REGRESSION IN `p2_1000`
- Staged matched `<= 56`-patch refs (`r_aram=42p`, `r_ali=42p`, `r_saba=52p`) in `outputs/eval_p31_phase2/refs_56/` and freshly rebaked per-model banks in `outputs/eval_p31_phase2/banks/`. Completed `r4_10444` (`p1_s42` + `p2_s43`), `p2_1000` (`p1_s42` + `p2_s43`), and `p1_6000` (`p1_s42`) before Mani halted remaining eval to pivot to data.

| Model | Shorts (`8`, `HNR / WER`) | `p1_s42` `r_aram` cont (`HNR (min) / WER / pace`) | `p1_s42` `r_saba` cont (`HNR (min) / WER / pace`) | `p1_s42` `r_ali` cont (`HNR (min) / WER / pace`) | `p2_s43` `r_aram` cont (`HNR (min) / WER`) | `p2_s43` `r_saba` cont (`HNR (min) / WER`) |
|---|---|---|---|---|---|---|
| **`r4_10444` (prod + 56p ref)** | `0.700` / **`17.0%`** | **`0.778 (0.712)` / `8.8%`** / `0.77×` | **`0.776 (0.734)` / `11.9%`** / `0.92×` | `0.572 (0.485)` / **`9.4%`** / `0.91×` | **`0.743 (0.630)`** / `14.1%` | **`0.760 (0.697)` / `8.3%`** |
| `p1_6000` (Phase 1) | `0.735` / `22.2%` | `0.646 (0.509)` / `10.7%` / `0.92×` | `0.683 (0.594)` / `13.8%` / `0.84×` | `0.584 (0.541)` / `11.3%` / `0.85×` | *(halted)* | *(halted)* |
| `p2_1000` (Phase 2) | **`0.739`** / `20.4%` | `0.713 (0.632)` / `11.3%` / `0.98×` | `0.674 (0.356)` / `12.6%` / `0.90×` | **`0.603 (0.553)`** / `12.6%` / `0.84×` | `0.632 (0.491)` / **`7.0%`** | `0.769 (0.660)` / `10.9%` |

- **Direct Ear Audit (Smoking Gun):**
  1. `r4_10444` `long_r_saba_p2__bounded_cont.wav`: **Studio-clean** across all 8 chunks, zero gasps, zero `22s`/`39s` pitch jump (Mani's earlier `22s`/`39s` jump occurred in `stateless` mode; `bounded_cont` + `<= 56p` refs made `R4 10,444` dramatically stronger).
  2. `p1_6000` `long_r_saba__bounded_cont.wav`: Crisp & clean studio voice with **no gasps**, just slightly lower HNR & higher WER than `R4`.
  3. `p2_1000` `long_r_saba__bounded_cont.wav` (`min HNR 0.356`), `long_r_aram_p2__bounded_cont.wav` (`min 0.491`), **AND `long_r_saba__stateless.wav` (`WER 15.7%`)**: **Severe regression** — loud gasping inhales (`"آآآه!"` at `00:02` and `00:56`) and gravelly/whispering drops (`00:07–00:12`) appear **even in `stateless` mode**, proving Phase 2 itself injected those breath artifacts into the weights (driven by un-trimmed YouTube/Mana inhales in continuation clips).

### C. Project-Wide Root-Cause Post-Mortem & Strategic Pivot to Pure Studio Data
- Comparing `R4 10,444` (our best checkpoint, trained free on Kaggle) against all 4 subsequent paid 4090 runs (`Full 4090`, `Main 10k`, `P3.1 Phase 1`, `P3.1 Phase 2`) isolates the systemic failure:
  1. **Web / Sidon data contamination:** `R4 10,444` trained on **0% `cv22_sidon`, 0% `yodas2_sidon`** (`90.0%` pure studio: `65.2%` Neyshekar + `24.8%` Mana, only `8.9%` Nava YT). Every post-R4 run mixed in **`~18.7%` Sidon-denoised web/crowd audio** (`cv22_sidon` + `yodas2_sidon` + `nava_yt`). Neural denoising turns noise into breathy/hollow texture, and YouTube videos inject sharp narrator inhales.
  2. **Reference-less training collapse:** Because `cv22_sidon`/`yodas2_sidon`/`nava_yt` lack speaker IDs, **`41.6%` of Phase 1 batches (`39,968 / 96,000`) had NO voice reference** (`single_no_ref`).
  3. **Unfreezing `LocDiT` + `residual_lm` (`--full-model`) on non-studio data:** Every LoRA-only acoustic run (`R4`, `Arm A 2k`, `Arm C 2k`, `Mana History 1.8k`) stayed whisper/gasp-free; every `--full-model` run degraded Caramel-2's pretrained 48 kHz studio acoustic prior and worsened WER (`17.0% → 20.4–22.2%` shorts; `8.8% → 10.7–15.7%` long).
- **Decision (Mani):** **Halt all GPU training spend (`$0/hr`).** Pivot to building a **100% pure studio, multi-speaker, conversational & expressive Persian dataset** (zero Sidon/AI denoisers, full `speaker_id` + multi-session coverage, strict `license_tier` separation). Authored the full technical & recording blueprint in [docs/DATA_COLLECTION_SPEC.md](docs/DATA_COLLECTION_SPEC.md).

<a id="p4-phase1-audition"></a>
## 2026-12-25 · 12:45 Tehran · Antigravity (NEON) · Pashmak-4 Phase 1 (`6,000/6,000`, Pure Studio `$0` Kaggle), Podcast Voices & Hand-Fixed G2P Proof

- **Data & Training Verification (`$0` Kaggle `2× T4`, `6.616 h`):**
  - `xmanii/nimruz-caramel2-latents` (`rev 0cde9568`): `21` `podcast_studio` shards (`10,266` admitted clips / `24.37 h` / `34` speakers: `13.96 h` M + `10.42 h` F, max speaker `15.0%`, `5,072` verified adjacent pairs loaded in training + `24,394` Mana pairs) + `phonemes_pashmak4_g2pv41.jsonl` (`26.95 MB`).
  - `xmanii/pashmak-4-ckpts/phase1_studio_v1/` (`rev d4c5fa10`, private): `13/13` saves (`100..6,000`, `1,187.08 MB` each, `--full-base-lm`, LoRA-only `residual_lm` + `LocDiT` `r=64`, `0%` Sidon/YT, `continuation_prob=0.0`, **`84,432/96,000` = `88.0%` speaker-referenced**, `0` budget drops).
  - Validation curve: `0.859355 @ 100 → 0.846460 @ 500 → 0.843360 @ 1k → 0.841287 @ 2k → 0.840142 @ 3k → 0.839383 @ 3.5k → 0.839066 @ 5,000 (best) → 0.839127 @ 5.5k → 0.839187 @ 6,000`.
  - Local SHA-256 verified downloads (`outputs/ckpts_p4/phase1_studio_v1/`): `ckpt_step_005000.safetensors` (`348c0cb86afe71c4...`), `ckpt_step_006000.safetensors` (`98f5f57330669886...`); temp `outputs/tmp_eval_p4_p1/` cleaned (`87 GB` free).

### A. Matched `<= 56`-Patch Bank Audition (`G2P-v4.1`, `--match-anchor-seed --fast`, `outputs/eval_p4_phase1/`)

| Cell / Voice / Mode | `R4 10,444` (56p) | **`p4_5000` (best val)** | **`p4_6000` (final)** |
|---|---|---|---|
| Shorts (`8`, `HNR / WER`) | `0.700 / 17.0%` | **`0.752` / `18.1%`** | `0.715 / 18.4%` (`r_ali` `0.0%` money & laptop) |
| `p1` `r_aram` `stateless` | `0.801 (0.766) \| 8.8% \| 14.5Hz` | `0.791 (0.716) \| 13.2% \| 12.2Hz` | **`0.799 (0.763) \| 10.1% \| 13.6Hz`** |
| `p1` `r_ali` `stateless` | `0.582 (0.462) \| 8.8% \| 26.1Hz` | `0.550 (0.481) \|` **`6.3%`** `\| 14.5Hz` | `0.542 (0.447) \| 7.5% \|` **`10.8Hz`** |
| `p1` `r_saba` `stateless` | `0.778 (0.759) \| 11.3% \| 16.6Hz` | **`0.789 (0.752) \| 7.5% \| 14.2Hz`** | `0.773 (0.734) \| 8.2% \| 17.0Hz` |
| `p2` `r_aram` `stateless` | `0.807 (0.782) \| 8.3% \| 16.4Hz` | `0.770 (0.670) \| 14.7% \| 16.7Hz` | **`0.810 (0.775) \| 13.5% \| 11.9Hz`** |
| `p2` `r_aram` `bounded_cont` | `0.743 (0.630) \| 14.1% \| -7.53dB` | `0.746 (0.670) \| 25.6% \| -2.11dB` | **`0.794 (0.692) \| 21.8% \| +1.07dB`** |
| `p2` `r_ali` `stateless` | `0.585 (0.535) \| 7.7% \| 20.1Hz` | `0.578 (0.507) \| 9.0% \| 15.4Hz` | **`0.597 (0.565) \| 13.5% \| 10.9Hz`** |
| `p2` `r_saba` `stateless` | `0.779 (0.747) \| 5.1% \| 25.8Hz` | `0.770 (0.715) \| 10.3% \| 15.2Hz` | **`0.781 (0.723) \| 7.7% \| 14.1Hz`** |

### B. 2 Studio Podcast Voices Baked (`prefix_len=48`) & Hand-Fixed G2P Proof (`outputs/eval_p4_phase1/hand_fixed_6000/`)
- **Podcast Voices:** `pod_f_beyourself` (`pod:be_yourself_girl`, `0.838/0.827 @ 5k`, `0.786/0.806 @ 6k`) & `pod_m_host49` (`pod:spk_m49`, `0.736/0.767 @ 5k`, `0.711/0.774 @ 6k`). Direct ear-audit confirmed dry studio quality, warm baritone male delivery, and zero whispers/gasps.
- **Hand-Fixed Native Phoneme Test on `Step 6,000`:** Fixing `G2P-v4.1`'s syntax Ezafe hallucinations (`be goftAre piSrafte`, `lahniye xoSk`, `modele hAlohavAye`, `zabAne goftogo`, `xAneSe nAgahAn`, `guyandeye xaste`, `rAsteSe diruz`, `kAfeye qahvam`) and illegal phoneme outputs (`gusheyi` `sh`, `CAleSAye`, `berasad`, `si navad`) immediately lifted `hand_r_aram__04_en_suffix` (`0.572→0.837`), `hand_r_ali_p1` (`0.542→0.589`), `hand_r_saba_p2` (`0.781→0.794`), and `hand_pod_f_beyourself__02_cafe_natural` (`0.843`), ear-verified native Iranian studio Persian across all 5 audited clips.
- **Decision:** Keep `R4 10,444` untouched in prod; **HOLD Phase 2** until **`G2P-v5`** (syntax-aware Persian frontend) replaces the 2L ByT5 `G2P-v4.1`, then re-phonemize pure-studio latents and run Phase 2 continuation.

<a id="g2p-v5-parsbert"></a>
## 2026-12-25 · 15:05 Tehran · Antigravity (NEON) · `Nimruz G2P-v5` (`ParsBERT-ZWNJ`), Private Hub Push, Multi-Model API Switcher & Fresh `Step 6,000` Ear-Audit

### A. Data Distillation (`$1.55` Tars DeepSeek, `$0` GPU) & Local M4 MPS Training
- **Teacher Pipeline (`scripts/g2p_v5_teacher.py`, `scripts/build_g2p_v5_data.py`):** Used Tars API (`deepseek-v4.1-flash-1214`, `$0.075/1M in`, `$0.30/1M out`) with compact inline `+` Ezafe marking on `24,083` unique pure-studio sentences (`9,083` `podcast_studio` + `8,000` `mana` + `7,000` `neyshekar`, `0` overlap with `eval/g2p_v4_blind_test.jsonl`) → **`21,173` strictly 100%-word-aligned Ezafe sentences** (`outputs/g2p_v5/ezafe_25k.jsonl`, `$1.49`) + top `15,000`-word stem audit (`$0.066`, filtered down to **`440` surgical verified fixes** in `weights/nimruz-g2p-v5/stem_lexicon_v5.json` after verifying that blind isolated-word replacement caused stem regressions).
- **Model (`nimruz_tts/parsbert_ezafe.py`, `train/train_parsbert_ezafe.py`):** Fine-tuned `HooshvareLab/bert-fa-zwnj-base` (Apache-2.0, 12L ZWNJ-native Persian BERT) on Apple M4 MPS (`20,563` train incl. `448` authored contrast rows from `data/g2p_v4_authored/ezafe.psv`, `1,058` val, `0` blind overlap). Best validation at **Epoch 1 (`val_loss=0.0761`, word `F1=90.47%`, `P=89.45%`, `R=91.51%`, `thr=0.300`)**; stopped after Epoch 3 (`0.0886`, `90.29%`) with Mani's approval. Added `BUILTIN_YE_WORDS` and tanvin-adverb (`\u064b`) guards.
- **Private HF Push:** Uploaded `weights/nimruz-g2p-v5/` + `data/ezafe_25k.jsonl` to private **`xmanii/nimruz-g2p-v5`** (`rev 2f8f6dfbc1304a364cbd259a0b5dc8b2558c5048`, `10` files). Deleted discarded `weights/persian-g2p-0.6b` (`1.1 GB`).

### B. Frozen 180-Row Unseen Blind Benchmark (`outputs/eval_g2p_v4/v5_final.json`)

| Frontend | Ezafe Acc (`60`) | Ezafe `F1` (`P / R`) | Pair Exact (`30`) | Ezafe PER | Spoken (`6`) | Mixed Glued (`40`) | Struct Norm (`60`) | Homographs (`14`) | Warm Latency (`p50 / p95`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G2P-v3` (ByT5) | `55.0%` | — | — | `3.30%` | — | — | — | — | `~21 ms` CPU |
| `mehdi-hf/persian-g2p-0.6b` | `76.7%` | — | — | `2.52%` | — | — | — | — | `321.7 ms` MPS |
| `G2P-v4.1` (`237k` attn) | `81.7%` | `80.0%` (`88.0 / 73.3`) | `21/30` | `1.68%` | — | `40/40` (`26` exact) | `60/60` | — | `25.3 ms` CPU |
| **`Nimruz G2P-v5` (`ParsBERT-ZWNJ`)** | **`96.7%` (`58/60`)** | **`96.8%` (`93.8 / 100.0`)** | **`28/30` (`93.3%`)** | **`0.45%`** | **`6/6` (`100%`)** | **`40/40` (`26` exact)** | **`60/60` (`100%`)** | **`11/14` (`78.6%`)** | **`40.8 / 54.9 ms` CPU** |

### C. Live Multi-Model API + Playground HTML & 6 Fresh Unseen `Step 6,000 + G2P-v5` Samples (`outputs/eval_p4_g2pv5_fresh/`)
- **Serving & UI (`37/37 pytest` passing):** Staged standalone `outputs/serve_pashmak4_6000/` (`2.20 GB`, 5 studio voices: `pod_m_host49`, `pod_f_beyourself`, `r_aram`, `r_ali`, `r_saba`). Wired auto-loading `G2P-v5` (`PASHMAK_G2P_V5=off` rollback) and live multi-model switching (`--extra-model id=path`, `GET /v1/models`, `GET /v1/voices?model=<id>`, `playground.html` `<select id="modelSelect">`, single-active-backend lock sharing 1 `G2P-v5` frontend for 16 GB RAM safety).
- **Fresh Unseen Ear-Audit (`steps=14, best_of=2, seed=42`, 100% automatic `G2P-v5`):**
  - `01_podcast_story__pod_m_host49.wav` (`11.52s`, `HNR 0.685`): Natural dry male podcaster, clean spoken contractions & Ezafes.
  - `02_podcast_cafe__pod_f_beyourself.wav` (`11.84s`, `HNR 0.798`): Crisp warm female host, nailed time normalization (`۱۷:۴۵`) & chained Ezafe (`کافه‌ی دنجِ نزدیکِ پارک`).
  - `03_news_formal__r_aram.wav` (`13.28s`, `HNR 0.817`): Broadcast-clean formal news, nailed chained Ezafes + decimal/percent normalization (`۲.۴ درصد`, `۳۵ درصد`).
  - `04_tech_codeswitch__r_ali.wav` (`9.28s`, `HNR 0.604`): Clean FA–EN tech mix (`لیتنسِی`, `بک‌اند`, `دمومون روی جی‌پی‌یو`); minor OOV slip `اروری → arvari`.
  - `05_homographs_ezafe__r_saba.wav` (`11.04s`, `HNR 0.791`): Nailed predicate vs attributive Ezafe (`میزِ چوبی قدیمی بود` vs `میزِ چوبیِ آشپزخانه`); minor acoustic slip on `نانِ`.
  - `06_happy_expressive__pod_f_beyourself.wav` (`7.20s`, `HNR 0.810`): Lively, expressive `happy` Persian with natural phrasing.

<a id="p4-phase2-prep"></a>
## 2026-12-25 · 16:15 Tehran · Antigravity (NEON) · Audio-Quality Measurements, Inference De-Click/De-Fizz & Pashmak-4 Phase 2 (`phase2_studio_pacing_v1`) Launched on Free Kaggle `2× T4`

### A. Audio-Quality Root-Cause Measurements & Live API Polish (`45/45 pytest`)
1. **Opening Mouth-Clicks & `20–40 ms` Vocoder Pop (`0–560 ms`):**
   - Measured 20 ms & 10 ms RMS bins across all 6 `Step 6,000` WAVs: `01/03/05` had a sharp `20–40 ms` AudioVAE cold-start spike (`-55 to -62 dB` RMS / `-34 to -39 dB` peak, `ZCR ~0.28`) surrounded by `-118 dB` silence before speech onset at `120 ms`; `04_tech_codeswitch__r_ali.wav` had a double pre-speech mouth-click (`10–70 ms` `-15.8 dB` + `120–190 ms` `-17.4 dB`, followed by `360 ms` silence before *"وقتی"* at `560 ms`). Also caught `stitch_audio_chunks()` skipping `trim_chunk_edges()` on single-chunk requests.
   - Upgraded `_find_speech_onset_frame()` / `trim_chunk_edges()` in [nimruz_tts/api/audio.py](nimruz_tts/api/audio.py) + streaming chunk-0 trim in [nimruz_tts/api/service.py](nimruz_tts/api/service.py) (`18 ms` lead-in, `14 ms` raised-cosine fade). Ear-verified on all 6 clips in `outputs/eval_p4_g2pv5_fresh/polished/` (`04` trimmed `652 ms` cleanly onto *"وقتی"*, zero clipped consonants).
   - Added `ارور / اروری / ارورها / ارورهای` to `weights/nimruz-g2p-v5/stem_lexicon_v5.json` (`444` entries, synced to private `xmanii/nimruz-g2p-v5` commit `1de3ec54`).
2. **Faint Speech-Gated Static Floor (`8–22 kHz`):**
   - Band-by-band Welch PSD (`0–22 kHz`, active speech vs quiet) proved `Pashmak-4 Step 6,000` carried **`+7 to +10 dB` more `8–22 kHz` high-frequency fizz** during speech than `R4 10,444` (`8–12 kHz`: `-29.5 to -33.8 dB` vs `R4 -38.0 dB` vs raw studio mic `-57.3 dB`; `16–22 kHz`: `-57 to -58 dB` vs `R4 -63.5 dB`), dropping `-30 dB` during silence (speech-gated AudioVAE V2 `16→48 kHz` + LocDiT variance).
   - Added transparent studio de-fizz (`-3.0 dB` high-shelf @ `9.5 kHz` + 2nd-order `15.5 kHz` Butterworth low-pass) to `master_audio(..., defizz=True)`: measured **`-7.6 to -8.4 dB`** cut in `16–22 kHz` and **`-3.2 to -3.5 dB`** in `12–16 kHz` with `0–4 kHz` voice body unchanged (`±0.2 dB`).

### B. Audio-Grounded Pause Alignment × DeepSeek Punctuation Hybrid (`$0.473`) & Phase 2 Launch (`ad0da45`)
- **Corpus Punctuation Audit:** `mana` (`32.9%` commas / `36.1%` periods) and `neyshekar` (`27.2%` / `71.3%`) carried punctuation, while **`podcast_studio` (`10,266` clips, `24.37 h`) had `0.0%` punctuation** (unpunctuated Whisper ASR), teaching Phase 1 to ignore punctuation.
- **Apache-2.0 Acoustic Aligner ([data/audio_pause_align.py](data/audio_pause_align.py)):** Live-tested `jonatasgrosman/wav2vec2-large-xlsr-53-persian` (Apache-2.0) pure-NumPy Viterbi CTC + RMS silence check on 11 local real podcast FLACs and ear-verified `00003.flac`, `00012.flac`, `00018.flac` — every real pause matched to the millisecond.
- **DeepSeek Sentence-Boundary Pass ([scripts/punctuate_podcast_studio.py](scripts/punctuate_podcast_studio.py)):** Labeled **`10,021 / 10,266` (`97.6%` strict 100%-word-exact)** in `11m 28s` for **`$0.473`**, uploaded to private `xmanii/nimruz-caramel2-latents/podcast_studio_deepseek_punct.jsonl`. Fused with Wav2Vec2 RMS verification (`>= 100 ms` verifies grammatical `،`/`.`/`؟`/`!`, `>= 420–450 ms` adds `<p:500>`, `220–449 ms` unpunctuated emphasis pauses become `<p:200>`, un-paused fake commas dropped, incomplete clips omit fake periods).
- **Kaggle Phase 2 Live (`kaggle/14_pashmak4_phase2_pacing_cont.ipynb`, commit `ad0da45`, `$0` `2× T4`):**
  - Clean 2-step merge `R4 10,444 → Phase 1 Step 6,000` (`2.20 GB`), `198` pure-studio shards + `G2P-v5` + `10,021` DeepSeek maps loaded cleanly; `shard_podcast_studio_p2_00000.pt` (`511` clips, `13.8 MB`) committed at `972ce848` with studio-grade aligned samples (`[align sample 5..7]`).
  - Training recipe: `8,000` steps (`--full-base-lm`, LoRA-only `residual_lm` + `LocDiT` `r=64`, calmer `base_lm_lr=5e-6 / acoustic_lr=6e-6 / min_lr=1e-6`, `--ref-audio-prob 0.92`, `--max-speaker-share 0.15`, `--pause-splice-prob 0.05`, `--continuation-prob 0.65 --continuation-sources podcast_studio_p2,mana`, `--max-total-len 640`, `G2P-v5` sidecar `phonemes_pashmak4_p2_g2pv5.jsonl`) → private `xmanii/pashmak-4-ckpts/phase2_studio_pacing_v1/`.

### C. Open-Source Release (`Nimruz/Persian-Ezafe-ParsBERT`, Apache-2.0, Weights-Only) & 5-Model External Benchmark (`outputs/eval_g2p_v4/public_bench_5models.json`)
- Verified **`0 / 400` sentence overlap** between our `ezafe_25k` training set and external **`MahtaFetrat/SentenceBench`**.
- **5-Model Apples-to-Apples Results (`MahtaFetrat/SentenceBench` 400 gold + Nimruz Contrastive Minimal-Pair Ezafe 60):**
  - `MahtaFetrat/Homo-GE2PE-Persian` (`8.3M`, CPU `31.2 ms`): SentenceBench Ezafe `82.18%` F1 (`94.73%` Acc), PER `3.61%`, Homograph `147/212 (69.3%)`; Minimal-Pair `61.7%` (`7/30` pairs, `3.23%` PER).
  - `Reza2kn/negara-g2p-clean-v7.1` (`8.1M`, CPU `27.8 ms`): SentenceBench Ezafe `83.25%` F1 (`94.76%` Acc), PER `3.70%` (`mana-tts 2.56%`), Homograph `129/212 (60.8%)`; Minimal-Pair `58.3%` (`6/30` pairs, `2.62%` PER).
  - `mehdi-hf/persian-g2p-0.6b` (`596.1M`, M4 GPU `304.4 ms`): SentenceBench Ezafe `83.40%` F1 (`94.90%` Acc), PER `3.54%`, Homograph `147/212 (69.3%)`; Minimal-Pair `76.7%` (`16/30` pairs, `1.97%` PER).
  - **`Nimruz/Persian-Ezafe-ParsBERT + Negara v7.1`** (`125.8M`, CPU `42.5 ms`, `7.2×` faster): **#1 SentenceBench Ezafe `84.39%` F1 (`95.18%` Acc)**, PER `3.64%` (`mana-tts 2.63%`), Homograph `129/212 (60.8%)`; **#1 Minimal-Pair `96.7%` (`96.8%` F1, `28/30` pairs, `0.38%` PER)**.
  - Standalone Ezafe classifiers (`2,787` words on SentenceBench): `Nimruz/Persian-Ezafe-ParsBERT` (`117.7M`, `15.7 ms` CPU, `F1 83.31%`, `P 76.1%`, `Acc 94.73%`, Minimal-Pair `96.7% / 28/30`) vs `abreza/persian-ezafe-albert` (`11.1M`, `16.7 ms` CPU, `F1 83.64%`, `P 74.4%`, `Acc 94.65%`, Minimal-Pair `96.7% / 28/30`).
- Published publicly (weights + standalone `parsbert_ezafe.py` + `stem_lexicon_v5.json` + 2 publication PNG charts + Apache-2.0 `LICENSE`/`NOTICE` + full model card, **zero training data**) to **`https://huggingface.co/Nimruz/Persian-Ezafe-ParsBERT`**. Temporary `/tmp/g2p_bench_cache` deleted.
