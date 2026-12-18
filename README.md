# Pashmak-1 (`nimruz-tts`)

License-clean (Apache-2.0) **48 kHz real-time streaming Persian (Farsi) Text-to-Speech** built on [`naklecha/caramel-2`](https://huggingface.co/naklecha/caramel-2) (1.1B parameters, distilled from [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)), sibling to Nimruz's **Nava** Persian STT.

## Documentation Map
- **[AGENTS.md](AGENTS.md)** — Assistant onboarding, commercial license firewall, accounts, and technical invariants.
- **[HANDOFF.md](HANDOFF.md)** — Live project status, active Kaggle runs, and exact next commands.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full Caramel-2 / VoxCPM2 architecture teardown, tokenizer audit, training recipe, and 8 GB NVIDIA RTX API deployment specs.
- **[RUN_LOG.md](RUN_LOG.md)** — Verified Phase 0 benchmarks, dataset stats, and experiment journal.
- **[kaggle/README_KAGGLE.md](kaggle/README_KAGGLE.md)** — Free `2× T4` Kaggle notebook workflow (`01_extract_persian_latents.ipynb`, `02_train_caramel2_fa.ipynb`, `03_quick_sanity_test.ipynb`).

## Local Verification Commands (Apple Silicon MLX + PyTorch)

```bash
# 1. Unit tests (Persian TTS normalizer + sealed 50-prompt benchmark)
.venv/bin/pytest -v tests/

# 2. Verify 16 kHz -> VoxCPM2 AudioVAE V2 encoder -> Caramel-2 48 kHz vocoder round-trip
.venv/bin/python scripts/verify_phase0_vae.py

# 3. Verify exact MLX <-> PyTorch numerical parity, training gradients (FSQ STE), and 210-layer LoRA merge
.venv/bin/python scripts/verify_phase0_parity.py

# 4. Verify voice KV-cache baking into voices.safetensors + native MLX synthesis
.venv/bin/python scripts/verify_phase0_voice_bake.py

# 5. End-to-end local pipeline smoke test (extract -> dataset -> train -> export -> MLX)
.venv/bin/python scripts/smoke_test_pipeline.py
```

## License & Attribution

Apache-2.0. Built on `naklecha/caramel-2` by [Cloudy](https://cloudy.so), distilled from `openbmb/VoxCPM2` by OpenBMB (Apache-2.0). Both [LICENSE](LICENSE) and [NOTICE](NOTICE) are retained per Section 4(d) of the Apache License 2.0. All training data is restricted to auditable commercially permissive corpora (CC0-1.0, Apache-2.0, CC-BY-3.0/4.0).
