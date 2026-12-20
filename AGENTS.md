# Working on Pashmak-1 (`nimruz-tts`)

**Pashmak-1 (`pashmak-1`)** is Nimruz's closed-source-capable, commercially clean (Apache-2.0 base + CC0/CC-BY data) **48 kHz real-time streaming Persian TTS** model built on [`naklecha/caramel-2`](https://huggingface.co/naklecha/caramel-2) (1.1B, distilled from [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)). It is the TTS sibling to **Nava** (Persian STT in `/Users/manimirzaei/Documents/stt-nimruz`).

## Start Here in Every New Chat
1. Read **[HANDOFF.md](HANDOFF.md)** first for current live state, active Kaggle jobs, and exact next commands.
2. Read **[RUN_LOG.md](RUN_LOG.md)** for verified Phase 0 numbers, uploaded shard counts, and checkpoint results.
3. Read **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full Caramel-2 / VoxCPM2 technical teardown, tokenizer audit, LoRA recipe, and 8 GB RTX serving notes.

## Hard Workspace & Business Rules
- **Never use browser use or computer use** unless the user explicitly asks for it.
- **Zero Modal credits:** Do NOT schedule Modal jobs. Use **Kaggle `2× T4`** (30 hrs/week free, 12h sessions) or Vast.ai RTX 4090/A100 if user elects later.
- **Keep local Mac disk lean:** User is on **Apple M4, 16 GB RAM**. Keep weights (~2.6 GB) and `.venv` (~1.0 GB) local; NEVER download raw multi-GB audio datasets to the Mac. All latent shards live in Hugging Face Hub (`xmanii/nimruz-caramel2-latents`, ~11.5 MB/hr).
- **Commercial License Firewall (STRICT — Closed-Source API Target):**
  - Base weights & frontend (`naklecha/caramel-2`, `openbmb/VoxCPM2`, `Reza2kn/negara-g2p-clean-v7.1`): **Apache-2.0** (closed-source commercial API allowed; retain `LICENSE` and `NOTICE` crediting Cloudy + OpenBMB + Negara).
  - **ALLOWED datasets only:** `MahtaFetrat/Mana-TTS` (CC0-1.0, parts 1–69 only; 70–77 held out), `sananazari/Neyshekar` (CC0-1.0), `sarulab-speech/commonvoice22_sidon` (CC0-1.0), `sarulab-speech/yodas2_sidon` (CC-BY-3.0), `xmanii/Nava-Persian-ASR-v1` `youtube-agreement` (verify zero CC-BY-SA before final commercial release), Caramel-2 English self-replay (Apache-2.0).
  - **STRICTLY FORBIDDEN datasets:** `MohammadJRanjbar/ParsVoice` (CC BY-NC), `ShEMO` (academic), `filimo`, `yt_persets`, `Thomcles/Persian-Farsi-Speech` (unclear provenance), `Kamtera/ParsiGoo` (contains synthetic Edge/Ariana TTS).
- **Privacy:** Trained checkpoints and latent datasets MUST stay **private** on Hugging Face (`xmanii/nimruz-caramel2-latents`, `xmanii/nimruz-caramel2-fa-ckpts`, `xmanii/pashmak-v2-negara-ckpts`, `xmanii/pashmak-sanity-pilot`).

## Accounts & Repos
- **GitHub (`gh` authenticated as `xmannii`):** `https://github.com/xmannii/nimruz-tts`
- **Hugging Face (`hf` authenticated as `xmanii`, org `Nimruz`):**
  - Latent shards (private dataset): `xmanii/nimruz-caramel2-latents`
  - Run 3A checkpoints (private model): `xmanii/nimruz-caramel2-fa-ckpts`
  - Pashmak-2 Negara checkpoints (planned private model): `xmanii/pashmak-v2-negara-ckpts`
  - Quick 500-step sanity pilot (private model): `xmanii/pashmak-sanity-pilot`
  - Existing ASR dataset (private): `xmanii/Nava-Persian-ASR-v1`

## Invariants That Must Not Regress
- **AudioVAE V2 CPU on Apple Silicon:** Keep `torch.backends.mkldnn.enabled = False` on CPU in `nimruz_tts/vae_encoder.py` (works around PyTorch 2.16 ARM64 Xbyak depthwise dilated conv1d crash).
- **SciPy on macOS:** Keep `scipy>=1.16.0` in `pyproject.toml` (`scipy==1.15.3` fails `dlopen` on newer macOS Mach-O `__thread_bss`).
- **T4 FP16 + GradScaler:** Keep `trainable_dtype=torch.float32` whenever `precision=="fp16"` (GradScaler refuses FP16 gradients).
- **DDP sync:** Always invoke `model(...)` (not `raw_model.compute_training_loss(...)`) with `model.no_sync()` on non-final grad-accum microbatches.
- **Voice KV-cache format:** Exact prefix is `[REF_AUDIO_START_ID=103, ref_patches, REF_AUDIO_END_ID=104]` with `loss_mask=0`.
- **Stop-head index:** `stop_labels=1` strictly on the **final target audio patch** (matches `caramel.py` yielding `pred` then breaking if `stop == 1`).
- **Kaggle notebook re-runs:** Always `%cd /kaggle/working` before `!rm -rf /kaggle/working/nimruz-tts`.
- **Caramel-2 output path:** Always pass `.resolve()` absolute paths to `CaramelEngine.generate(..., output=...)` (relative paths redirect into `OUT_DIR`).
- **Mixed-dtype safety (`--full-base-lm` + BF16):** Keep per-submodule weight dtype casts (`enc_dtype`, `lm_dtype`, `res_dtype`, `dit_dtype`) in `nimruz_tts/model_torch.py` so FP32 `base_lm` master weights and BF16 acoustic modules never mismatch.
- **Negara G2P digit normalization:** Always run `normalize_for_tts` (`normalize=True`) before Negara v7.1 (`data/phonemize_manifests.py`, `nimruz_tts/g2p_negara.py`) so stray digits never hit raw ByT5.
- **Tokenizer / Transformers pin:** Keep `tokenizers==0.22.2` + `transformers==4.57.6` + `scipy>=1.16.0` in `.venv` (which uses `uv`, not `.venv/bin/pip`) and remote launchers.
- **Drop-in baked voice slots:** `caramel.py` restricts `VOICES = ("caramel-2-female", "caramel-2-male")` — overwrite one of those slots when baking custom voices for drop-in `CaramelEngine` playback.
