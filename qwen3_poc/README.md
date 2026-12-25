# Qwen3-TTS Raw-Persian (Zero-G2P) Proof of Concept

Tests whether **`Qwen/Qwen3-TTS-12Hz-1.7B-Base`** (Apache-2.0, Qwen3 151k-vocab Brain, 97 ms streaming, 24 kHz 12.5 Hz multi-codebook tokenizer) can learn **native Iranian Persian directly from raw Persian script with ZERO G2P** on a `$2.71` Vast.ai RTX 4090 budget.

## Known Upstream SFT Bugs Patched in This POC
1. **#371 / #406 double-shift bug:** `train_qwen3_fa.py` computes exact single-shifted Talker CE directly from `talker.model` + `talker.codec_head` (bypassing HF's internal loss wrapper) and verifies step-0 loss before training.
2. **#372 / #378 FlashAttention-2 NaN / crash:** Uses `sdpa` on Talker and `eager` on `code_predictor`.
3. **Sub-talker metallic artifacts:** Freezes `code_predictor` (codebooks 1–15) and `speaker_encoder` by default so the 24 kHz Mouth stays clean while **Full Talker SFT** learns Persian.
4. **New language routing:** Registers a dedicated `"persian"` language token in `codec_language_id` warm-started to the mean of existing language embeddings.
5. **Multi-speaker & calm delivery:** Conditions every clip on a *different* clean same-speaker reference clip via `speaker_encoder(ref_mels)`, filters out theatrical volume/pitch spikes (`prosody_filter.py`), and uses zero noisy style tags.

## Vast.ai Launch Steps (~`$1.50–$2.00` total)

1. Rent **1× RTX 4090 (24 GB)** on Vast.ai (`~$0.30–$0.40/hr`, PyTorch CUDA 12.4+ template, **60 GB disk**).
2. SSH in, start `tmux`, clone `nimruz-tts`, and run:

```bash
tmux new -s qwen3_poc
git clone https://github.com/xmannii/nimruz-tts.git /workspace/nimruz-tts
cd /workspace/nimruz-tts
export HF_TOKEN="hf_YOUR_TOKEN_HERE"
bash qwen3_poc/run_vast_poc.sh 2>&1 | tee /workspace/qwen3_poc.log
```

3. Watch the first ~15 minutes to confirm `[preflight] PASS!` and `[health] PASS at step 20`.
4. Total wall time for `2,500` steps (`eff_bs=16`, ~4.5 epochs on ~20h spike-filtered studio data): **~3.5–4.5 hours (`~$1.40–$1.80`)**.
5. Once `ALL DONE!` prints, **destroy the Vast.ai instance immediately** — both `eval_baseline/`, `eval_poc_best/`, and `best/` are safely uploaded to private `xmanii/qwen3-tts-fa-poc`.
