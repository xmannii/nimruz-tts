# Pashmak-1 Architecture & Technical Reference

## 1. Caramel-2 Lineage (`naklecha/caramel-2` vs `openbmb/VoxCPM2`)

`naklecha/caramel-2` (released Dec 16, 2026, Apache-2.0, `1,100,845,632` BF16 params) is a **layer- and FFN-pruned distillation of OpenBMB's `openbmb/VoxCPM2` (2B)** that preserves 100% of VoxCPM2's continuous acoustic/diffusion modules and 48 kHz vocoder:

| Component | `openbmb/VoxCPM2` (2B) | `naklecha/caramel-2` (1.1B) | Notes |
|---|---|---|---|
| **Tokenizer (`vocab_size`)** | 73,448 (MiniCPM-4 BPE + 256 bytes) | **73,448 (identical)** | Zero `<unk>` on Persian |
| **`base_lm`** | 28L, hidden 2048, FFN 6144 | **14L, hidden 2048, FFN 3072** | GQA 16Q/2KV, head_dim 128, LongRoPE (32768) |
| **`residual_lm`** | 8L, no RoPE | **4L, no RoPE** | Models fine acoustic texture filtered out by FSQ |
| **`feat_encoder` (`PatchEncoder`)** | 12L, hidden 1024, FFN 4096 | **Identical** | Encodes 4-frame (160 ms) 64-dim patches |
| **`feat_decoder.estimator` (`LocDiT`)** | 12L, hidden 1024, FFN 4096 | **Identical** | Continuous CFM Euler ODE + CFG-Zero\* |
| **`fsq_layer`** | latent_dim 512, scale 9 | **Identical** | Uses Straight-Through Estimator (STE) in training |
| **Audio Decoder (`vocoder.safetensors`)** | Causal AudioVAE V2 (`[8,6,5,2,2,2]`) | **Identical (frozen)** | 25 Hz latents → **48 kHz** mono (super-resolved) |
| **Audio Encoder (`audiovae.pth`)** | AudioVAE V2 (`[2,5,8,8]`, **16 kHz**) | **Not bundled in Caramel-2** | Loaded from `openbmb/VoxCPM2` (377 MB) for training & voice baking |
| **Special tokens** | `BOS=1`, `AUDIO_START=101`, `REF=103/104` | Same + `<p:200>=73442`, `<p:500>=73443`, `<p:900>=73444` | Pause IDs reuse `<\|tool_call\|>`, `<\|execute_start\|>`, `<\|execute_end\|>` |

### Why Caramel-2 Sounds ElevenLabs-Grade
1. **Continuous flow matching (no discrete audio codebooks):** Preserves subtle breaths, micro-intonation, laughs, and transitions.
2. **Brain vs. Texture split:** `base_lm → FSQ` handles language/prosody/stopping; `residual_lm` adds raw acoustic texture; both condition `LocDiT`.
3. **Asymmetric 16 kHz → 48 kHz causal AudioVAE V2:** Encodes 16 kHz mono audio into 25 Hz 64-dim latents (**~11.5 MB/hr in fp16!**) and causally super-resolves to 48 kHz (`0.9971` log-STFT round-trip verified in Phase 0).
4. **Pre-baked voice KV caches (`voices.safetensors`):** Each voice stores `{name}.{bk,bv,rk,rv,vec}` (~1 MB per voice) for `[103, ref_patches, 104]`. Zero reference-encoding delay at inference (~0.2 s streaming TTFB, 320 ms chunks).
5. **Inference polish (`caramel.py`):** Parallel `best_of=4` acoustic reranking (HNR, vocal-fry penalty, pause-bleed penalty, timbre cosine similarity, duration consensus, clean-stop penalty) + mastering chain (72 Hz HPF, +1 dB @ 2.7 kHz EQ, optional 48k `libopus` VoIP conditioning, `-16 LUFS` true-peak limiter).

---

## 2. Empirical Persian Tokenizer Audit

Direct inspection of `weights/caramel-2/tokenizer.json` (73,448 total tokens):
- **Token distribution:** **37,677 Latin**, **28,322 CJK**, and only **38** Arabic/Persian Unicode tokens: 25 single letters (`ا ل م ر ن و ت د ب ه س ی ع ف ق ح ج ش خ ز ص ک ط ي ك أ ة`), 6 bigrams (`ال ▁ال ▁م ▁ب ▁و ان`), and **ZWNJ (`\u200c`) as a single dedicated token**.
- `پ`, `چ`, `ژ`, `گ`, `آ`, `ذ`, `ض`, `ظ`, `ث`, `غ`, Persian digits `۰–۹`, and Harakat (`َ ِ ُ ّ ْ`) hit **256 UTF-8 byte fallback tokens** (2 tokens per character, zero `<unk>`).
- **Empirical Run 3A lesson (why raw Persian script plateaus on a 14L LM):** Raw Persian averages **5.18–6.31 tokens/word** (`پژوهشگران` = 12 UTF-8 byte/char tokens) vs English **1.25 tokens/word**. Even with `embed_tokens` unfrozen and 4,500 steps of LoRA (`r=64`), the shallow 14-layer `base_lm` spends early layers reassembling UTF-8 bytes and guessing unwritten short vowels (*Harakat*/*Ezafe*), leaving persistent slips on unvocalized words (`صفر→سفر`) and inline English (`Caramel-2→کرملی`). This directly motivated the **Pashmak-2** Negara v7.1 ASCII-phoneme frontend + full `base_lm` fine-tuning design (Section 5).

---

## 3. Proven Training Recipe (Modeled on `ekremcet/caramel-2-tr`)

Reference proof-of-concept: `ekremcet/caramel-2-tr` adapted `naklecha/caramel-2` to Turkish on ~78h clean audio, dropping WER from **177.71% → 2.28% (0.62% CER)** with **0.00% WER across all 6 tones** and **100% clean stop**.

Our Pashmak-1 setup (`nimruz_tts/lora.py`, `train/dataset.py`, `train/train_caramel.py`):
- **Frozen:** `vocoder.safetensors` (100%) + all 210 base linear weight matrices.
- **Trainable (~222.3M params = ~20% of model, ~445 MB checkpoint in BF16):**
  - LoRA (`r=64, alpha=64, dropout=0.05`) on all **210** linear layers (`q/k/v/o/gate/up/down_proj`) across `base_lm` (98), `residual_lm` (28), and `feat_decoder.estimator` (84).
  - Directly unfrozen: `base_lm.embed_tokens`, `fsq_layer` (STE), `stop_proj`, `stop_head`, `enc_to_lm_proj`, `lm_to_dit_proj`, `res_to_dit_proj`, `fusion_concat_proj`.
- **Sequence & Conditioning (`train/dataset.py`):**
  - Eligible clips request a **different clip from the same speaker** with probability 0.75 (`[103, ref_patches, 104]`, `loss_mask=0`). Both target clips are excluded after pause splicing. Nava recording IDs and ambiguous labels are target-only.
  - 15% of clips perform **on-the-fly same-speaker `<p:200/500/900>` pause splicing** in latent space using pre-encoded `silence_patch.pt` (1, 3, or 6 patches = 160 / 480 / 960 ms).
  - Style prefix `({STYLES[style]}){text}` applied for non-`normal` clips (`thinking`, `happy`, `excited`, `serious`, `shout`).
  - The full run schedules 40% Mana, 45% Neyshekar, 10% Nava and 5% Caramel-2 English replay by primary clip count. Each source cycles through shuffled clips before reuse. Both ranks split one deterministic schedule. References and splices are additional conditioning and augmentation.
- **Loss (`CaramelTorchModel.compute_training_loss`):**
  - Conditional Flow Matching MSE (`log-norm` timestep `t = sigmoid(N(-0.4, 1.0))`, `cfg_drop_rate=0.1`) + `stop_head` Cross-Entropy (`stop_labels=1` on final target patch only).
- **Schedule & Export (`train/export_mlx.py`):**
  - `eff_bs=16` (`batch=1 × 2 GPUs × grad_accum=8` on Kaggle `2× T4`), cosine LR `1.2e-4 → 1.5e-5`, 4,500 steps, 3-way WARP checkpoint averaging (e.g. `0.35·s3000 + 0.25·s3500 + 0.40·s4500`), mathematically merged back into a standalone 2.20 GB `model.safetensors`.

---

## 4. Persian Text Normalization & Pronunciation Strategy

- **`nimruz_tts/textnorm.py`** (ported & extended from `stt-nimruz/nimruz/textnorm.py`):
  - Standardizes Arabic/Persian glyphs (`ي→ی`, `ك→ک`, presentation forms, ZWNJ).
  - **Preserves** `<p:200/500/900>` pause tags, expressive punctuation, Latin/English words (`Caramel-2`), and optional Harakat (`َ ِ ُ ّ`).
  - Deterministically expands Jalali & Gregorian dates, clocks/times (`15:30 → پانزده و نیم`), percentages, decimals, negative numbers, currency/commas, and leading-zero codes into spoken Persian words.
- **v1 → v2 Pronunciation Roadmap:**
  - **v1 (Run 3A, completed 4,500 steps):** Plain normalized Persian text (`text` column) + 210-layer LoRA (`r=64`). Proved strong natural prosody and clean pure-Persian sentences (`01–05`), while exposing the raw UTF-8 byte-tokenization and unwritten short-vowel bottleneck on `06` (`Caramel-2`, `صفر`).
  - **v2 (Pashmak-2, built & verified locally — see Section 5):** Replace raw Persian input with **Negara v7.1 ASCII phonemes** + **full 14-layer `base_lm` fine-tuning** on RTX 4090 BF16.
  - **v2.5 flagship voices & code-switching:** Add 15–30 min of clean studio colloquial Persian + FA–EN mixed sentences in a short polish stage, plus 5–10 consented baked voices.

---

## 5. Pashmak-2 Architecture (`Negara v7.1` Phonemic Frontend + Full `base_lm` FT)

Designed after Run 3A to eliminate both the raw-script tokenizer tax and the shallow-LoRA pronunciation ceiling while staying 100% Apache-2.0 / commercially clean:

### 5.1 Clause-Preserving G2P Frontend (`nimruz_tts/g2p_negara.py`)
- **Model:** [`Reza2kn/negara-g2p-clean-v7.1`](https://huggingface.co/Reza2kn/negara-g2p-clean-v7.1) (**Apache-2.0**, `32.3 MB`, 2L/2L micro-ByT5, cached in `weights/negara-g2p-v7.1/`).
- The R4 frontend first protects pause tags and Latin spans, including version strings and selected product numbers. It normalizes the Persian gaps with vowel marks retained. Training and audition use the same converter.
- `nimruz_tts/fa_pronunciation.py` handles common colloquial verb endings, explicit vowels, selected contextual readings and narrow lexical repairs. The rules depend on transcript spelling. Missing Ezafe, ambiguous colloquialisms and names remain possible.
- Greedy decoding runs first. Suspicious word counts trigger a five-beam retry, followed by clause splitting for unresolved cases. This costs more than greedy decoding alone. Throughput on the training GPU remains unmeasured.
- Run `python -m scripts.check_g2p` for the targeted checks. Add `--data-dir <snapshot>` for a seeded sample of transcripts. Expected fragments exercise specific regressions. Native-speaker assessment of full sentences and synthesized speech is separate.

### 5.2 Phoneme labels from existing latents
- Run `python -m data.phonemize_manifests --data-dir <snapshot>` to build `phonemes_negara_v71_r4.jsonl`. Resume uses transcript hashes. Interrupted writes use a .partial file. Extreme alignment mismatches stop publication and produce a local .review.tsv. Inspect the original text and recording before editing the corresponding pending entries, then rerun.
- In phoneme mode the loader checks all Persian IDs, duplicate labels, empty labels and available transcript hashes. English replay stays unchanged. The original Persian text mode remains available for comparison.

### 5.3 Full 14-Layer `base_lm` Fine-Tuning (`--full-base-lm`)
- **Trainable split (`nimruz_tts/lora.py`, `train/train_caramel.py`):**
  - **Full BF16/FP32 unfreeze:** Entire 14-layer `base_lm` (all attention, MLP, norms, `embed_tokens`) + `fsq_layer` (STE) + `stop_proj`/`stop_head` + cross-projections.
  - **LoRA (`r=64, α=64`) preserved on acoustics:** 112 LoRA layers on `residual_lm` (28) + `feat_decoder.estimator` / `LocDiT` (84) so Caramel-2's studio 48 kHz timbre & flow-matching decoder stay rock-solid (optional `--lora-feat-encoder` flag also available).
  - **Parameter & checkpoint footprint:** **593,499,648 trainable params** (~51.5% of 1.15B), **~1,187 MB** BF16 checkpoint.
  - **Differential LR:** `--lr 6e-5 --min-lr 6e-6 --embed-lr-mult 2.0` (1.2e-4 on `embed_tokens`, 6e-5 on transformer/LoRA blocks).
  - **Dtype safety (`nimruz_tts/model_torch.py`):** Per-submodule weight dtype casts (`enc_dtype`, `lm_dtype`, `res_dtype`, `dit_dtype`) handle mixed FP32/BF16 boundaries cleanly.
  - **Drop-in export (`train/export_mlx.py`):** Auto-detects `full_base_lm` from checkpoint metadata, writes updated `base_lm` weights directly and merges the 112 acoustic LoRAs into the exact same standalone **2.20 GB `model.safetensors`** (zero inference code changes; only prepend `NegaraG2P` before `CaramelEngine.generate`).
- **RTX 4090 (24 GB BF16) launcher (`scripts/train_rtx4090_v2.sh`):**
  - Fits in ~14–16 GB VRAM (`batch=2 × grad_accum=8`, `eff_bs=16`, `--precision bf16`, `--grad-checkpoint`, `--use-8bit-adam`).
  - Projected speed: **~0.8–1.2 s/step** (~3.5–5× faster than Kaggle `2× T4`): 4,500 steps in **~1.1–1.5h (~\$0.65 at \$0.51/hr)**, 9,000 steps (~2.5 epochs) in **~2.5–3h (~\$1.50)**.

---

## 6. Production API & Deployment (Closed-Source Commercial)

- **8 GB NVIDIA RTX GPU (e.g., RTX 4060 / 3070):**
  - **BF16/FP16:** `~3.8 GB` VRAM (`best_of=1` streaming) / `~4.8 GB` (`best_of=4` or 4 concurrent). **~150–250 ms TTFB**, **2.5–4× faster than real time**.
  - **INT8 (`torchao`/`int8`):** `~2.8–3.8 GB` VRAM, fits 4–6 concurrent live streams.
  - **C++ / GGUF option:** Compatible with `ggml`-based `bluryar/VoxCPM.cpp` (`--backend cuda/cpu/vulkan`) once converted with Caramel-2's 14L/4L config.
- **Unlimited Baked Voices:** ~1 MB per voice in `voices.safetensors`, ~100 ms on GPU to bake any consented 6–10 s clip for Instant Voice Cloning.
- **Target API Stack:** FastAPI + PyTorch CUDA Graphs offering OpenAI-compatible `POST /v1/audio/speech` + 320 ms WebSocket streaming, paired with **Nava Realtime STT** for full Persian voice agents.
