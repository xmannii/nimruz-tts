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

Direct inspection of `weights/caramel-2/tokenizer.json`:
- **38** tokens contain Arabic/Persian Unicode chars: 25 single letters (`ا ل م ر ن و ت د ب ه س ی ع ف ق ح ج ش خ ز ص ک ط ي ك أ ة`), 6 bigrams (`ال ▁ال ▁م ▁ب ▁و ان`), and **ZWNJ (`\u200c`) as a single dedicated token**.
- `پ`, `چ`, `ژ`, `گ`, `آ`, `ذ`, `ض`, `ظ`, `ث`, `غ`, Persian digits `۰–۹`, and Harakat (`َ ِ ُ ّ ْ`) hit **256 UTF-8 byte fallback tokens** (2 tokens per character, zero `<unk>`).
- **Consequence:** Character/byte-level granularity is actually cleaner for TTS grapheme-to-acoustic alignment, **provided `base_lm.embed_tokens` is unfrozen** during fine-tuning.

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
- **v1 → v1.5 Pronunciation Roadmap:**
  - **v1 (current):** Plain normalized Persian text (`text` column). Fast data extraction; infers short vowels & *Ezafe* from context.
  - **v1.5 upgrade (if eval shows Ezafe/homograph slips):** Run `MahtaFetrat/Homo-GE2PE-Persian` offline on manifest *texts only* (~20 min, zero audio re-extraction) into `text_harakat`; `train/dataset.py` ALREADY supports stochastic mixing (50% plain / 35% full Harakat / 15% partial Ezafe)!
  - **v1.5 code-switching & flagship voices:** Add 15–30 min of clean studio colloquial Persian + FA–EN mixed sentences in a 500–1,000-step polish stage.

---

## 5. Production API & Deployment (Closed-Source Commercial)

- **8 GB NVIDIA RTX GPU (e.g., RTX 4060 / 3070):**
  - **BF16/FP16:** `~3.8 GB` VRAM (`best_of=1` streaming) / `~4.8 GB` (`best_of=4` or 4 concurrent). **~150–250 ms TTFB**, **2.5–4× faster than real time**.
  - **INT8 (`torchao`/`int8`):** `~2.8–3.8 GB` VRAM, fits 4–6 concurrent live streams.
  - **C++ / GGUF option:** Compatible with `ggml`-based `bluryar/VoxCPM.cpp` (`--backend cuda/cpu/vulkan`) once converted with Caramel-2's 14L/4L config.
- **Unlimited Baked Voices:** ~1 MB per voice in `voices.safetensors`, ~100 ms on GPU to bake any consented 6–10 s clip for Instant Voice Cloning.
- **Target API Stack:** FastAPI + PyTorch CUDA Graphs offering OpenAI-compatible `POST /v1/audio/speech` + 320 ms WebSocket streaming, paired with **Nava Realtime STT** for full Persian voice agents.
