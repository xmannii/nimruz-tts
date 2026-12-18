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
| Stock Caramel-2 Persian baseline (`eval_bench --limit 1`) | Hit cap (`62.08s` for 10 words, `HNR=0.800`) — confirmed stock `stop_head` never stops on Persian |
| Local disk footprint | **3.6 GB total** (`2.6 GB` weights, `1.0 GB` `.venv`) |

---

## 2026-12-18 — Phase 1: Replay Shard & Kaggle Extraction

### Run 1A — Expressive 6-Tone Caramel-2 English Self-Replay (Local M4 MLX)
- Command: `.venv/bin/python -m data.generate_replay --count 200 --steps 10 --best-of 1` → `data.extract_latents --sources local`
- Result: **200/200 clips kept** (`0.25h`, both voices, all 6 tones + `<p:200/500/900>`), uploaded to `xmanii/nimruz-caramel2-latents` as `shard_replay_00000.pt` (**3.02 MB**) + `silence_patch.pt` + `manifest_replay.jsonl`.

### Run 1B — Kaggle Notebook 1 (`01_extract_persian_latents.ipynb`, Active)
- Target sources: `mana` (45h cap) → `neyshekar` (45h cap) → `yodas2_sidon` → `nava_yt` → `cv22_sidon` → `xmanii/nimruz-caramel2-latents`.
- Live checkpoint at `23:55 +03:30`:
  - `mana`: **14,336 clips / 19.06h** (28 shards, 230.3 MB), `avg HNR = 0.822` (`min=0.635, max=0.880`), `avg dur = 4.78s` (`1.65s–11.99s`), styles `{normal, happy, serious, thinking}`.
  - Throughput: ~35 hours of Persian audio encoded & uploaded per hour.

### Run 2A — Pashmak-1 Quick 500-Step Sanity Pilot (`03_quick_sanity_test.ipynb`, Queued)
- Target repo: `xmanii/pashmak-sanity-pilot` (`2× T4`, `eff_bs=16`, `lr=1.5e-4 → 3e-5`, saves at step 250 & 500).
- *(Record real sec/step, loss curve, and Persian eval audio notes here once step 250/500 lands.)*
