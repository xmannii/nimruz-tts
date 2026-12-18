# Nimruz TTS (`nimruz-tts`)

License-clean (Apache-2.0) Persian (Farsi) Text-to-Speech adaptation of [naklecha/caramel-2](https://huggingface.co/naklecha/caramel-2) (1.1B parameters, 48 kHz streaming TTS distilled from [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)).

## Phase 0 Verification Commands (Apple Silicon MLX + PyTorch)

```bash
# 1. Unit tests (Persian TTS normalizer + sealed 50-prompt benchmark)
.venv/bin/pytest -v tests/

# 2. Verify 16 kHz -> VoxCPM2 AudioVAE V2 encoder -> Caramel-2 48 kHz vocoder round-trip
.venv/bin/python scripts/verify_phase0_vae.py

# 3. Verify exact MLX <-> PyTorch numerical parity, training gradients (FSQ STE), and 210-layer LoRA merge
.venv/bin/python scripts/verify_phase0_parity.py

# 4. Verify voice KV-cache baking into voices.safetensors + native MLX synthesis
.venv/bin/python scripts/verify_phase0_voice_bake.py

# 5. Run sealed Persian benchmark (use --limit N for quick checks)
.venv/bin/python -m nimruz_tts.eval_bench --weights-dir weights/caramel-2 --out-dir outputs/eval_baseline --best-of 1 --limit 3
```

## License & Attribution

Apache-2.0. Built on `naklecha/caramel-2` by [Cloudy](https://cloudy.so), distilled from `openbmb/VoxCPM2` by OpenBMB (Apache-2.0). All training data is restricted to auditable commercially permissive corpora (CC0-1.0, Apache-2.0, CC-BY-3.0/4.0).
