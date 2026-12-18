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

### Dec 19 daytime plan — Pending

1. Check extraction status and resume from the private Hub snapshot. Audit licensing, source and speaker balance, transcript accuracy and acoustic quality. Keep Mana 70–77 held out. Verify exclusions in the rows actually loaded. Save a reproducible filtered dataset inventory.
2. Start a separate 4,500-step Kaggle 2× T4 run from stock on the approved mix. Effective batch 16 implies 72,000 nominal sampled rows, 18× the pilot exposure. Quality gains cannot be extrapolated from that ratio. Check initial loss, throughput, uploads and resume state.
3. Repeat the six listening tests every 500 steps. Track specific word errors, accent, timing and missing endings. If errors persist, inspect source alignments and test a targeted Harakat/Ezafe pass. Compare final candidates on 50 prompts with human listening and separate ASR scoring. See [HANDOFF.md](HANDOFF.md) for commands and the step 3750 save decision.
