# Pashmak-2 R4 — live handoff

## Completed overnight training · 20 December 2026, Tehran

**Pashmak-2 R4 overnight training on Kaggle `2× T4` is COMPLETE (`10,444` steps in `10.877h` pure train time, `11h 15m` wall-clock cutoff, `~3.75 s/step` avg, `~2.19` epochs).** All **22/22** complete checkpoint pairs (`100`, `500`, `1000`, …, `10000`, `10444`) are uploaded and verified on the [private overnight repo](https://huggingface.co/xmanii/pashmak-2-r4-overnight/tree/main) (`rev 83625a69e0ec42d8bc4525d0cb68871cc5b477a0`).

- **ACTIVE Kaggle Job (`2026-12-20 13:14 Tehran` live check):** Kaggle Notebook 1 ([01_extract_persian_latents.ipynb](kaggle/01_extract_persian_latents.ipynb)) is actively streaming and uploading! Hub reached **`rev 4e3d44a` = `126.078h`** (`87,148` clips, `173` shards, **`+18.81h`** over `107.27h`): Neyshekar finished climbing to **`76.625h`** (`55,216` clips, `109` shards) and **`yodas2_sidon`** (`CC-BY-3.0`) is live at **`9.091h`** (`6,144` clips, `12` shards) and growing. **Do NOT run another writer to `xmanii/nimruz-caramel2-latents` until it finishes.**
- **NEW — `Nimruz G2P-v2` TRAINED, UPLOADED & 50-PROMPT BENCHMARKED (`$0.00` local M4 MPS, `8.3 min`, `57/57 pytest`):**
  - Trained locally from `Reza2kn/negara-g2p-clean-v7.1` on `13,619` zero-leakage clauses (`11,001` R5 corpus clauses + `187×14` handcrafted Iranian Persian gold pairs in [data/g2p_v2_gold.py](data/g2p_v2_gold.py)) and uploaded privately to **[xmanii/nimruz-g2p-v2](https://huggingface.co/xmanii/nimruz-g2p-v2)** (`rev 118e4641fc9f7cbf418b1154831a6eaad063e976`, `32.3 MB`, local copy at `weights/nimruz-g2p-v2/`). User's $1.33 Modal credit preserved 100% untouched.
  - **Sealed 50-Prompt `Nimruz/Nava` Benchmark on `ckpt_step_010444` (ZERO TTS retraining, `outputs/eval_pashmak2_10444_g2pv2/report.json`):**
    - **Exact `0.0% WER` prompts:** `9/50 (18%)` (P1) → `23/50 (46%)` (P2-R4) → **`29/50 (58%)`** (**`+6` new zero-error prompts, `11` improved**)!
    - **All-50 WER:** `15.88%` → `8.62%` → **`8.44%`** | **49-clean (excl. Nava `pause_05` loop):** `6.75%` → **`6.57%`** | **48-clean (excl. single stochastic opening roll on `conv_02`, G2P verified spotless):** `6.89%` → **`4.97% WER / 1.58% CER`**!
    - **Category jumps (R4 → G2P-v2):** Formal news `3.59% →` **`2.90% WER / 0.69% CER`**; Numbers & dates `5.15% →` **`2.67% WER`**; Pauses `4.74% →` **`1.54% WER / 0.40% CER`**; Expressive tones `8.52% →` **`5.18% WER / 1.09% CER`**.
  - **4-Way Held-Out G2P Eval (`43` unseen hard gold sentences + `400` real corpus clauses):** Stock raw `23.3%` (`4.08%` PER, `5.87%` corpus PER) → `Nimruz G2P-v2` raw **`48.8%`** (`2.48%` PER, **`0.91%` corpus PER, 6.4× lower**) → **`Nimruz G2P-v2` + R5: `51.2%` (`2.17%` PER, `50/50` checks)**.
  - **Live 6/6 Audio A/B Proof on `ckpt_step_010444` ([pashmak2_10444_r4_vs_g2pv2.wav](outputs/pashmak2_10444_r4_vs_g2pv2.wav), `78.44s`):** User confirmed major pronunciation jump across all 6 clips (`بیست و ششم آذر`, `دورِ میدان`, `گرمای تابستان`, `دکمه ذخیره`, `فوق‌العاده‌ست!`, `هی! صدام رو می‌شنوی؟`).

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
- **Next Milestone — Pashmak-2.5 Status (`57/57 pytest` passing):**
  1. **Data Scaling (`107h → 250–350h+`, RUNNING ON KAGGLE NOW):** Kaggle Notebook 1 ([01_extract_persian_latents.ipynb](kaggle/01_extract_persian_latents.ipynb), `160 ms` breath margin + `cps`/`speed` buckets) is pulling remaining Neyshekar + **`yodas2_sidon`** (CC-BY-3.0) + **`cv22_sidon`** (CC0-1.0) onto `xmanii/nimruz-caramel2-latents`.
  2. **Neural `Nimruz G2P-v2` (DONE & UPLOADED):** Live at private [`xmanii/nimruz-g2p-v2`](https://huggingface.co/xmanii/nimruz-g2p-v2) (`rev 118e464`, local `weights/nimruz-g2p-v2/`), wired as the default `G2P_MODEL` in [scripts/train_pashmak25.sh](scripts/train_pashmak25.sh). Optional next check: re-run the sealed 50-prompt `Nimruz/Nava` eval on `ckpt_step_010444` with `Nimruz G2P-v2` to measure the zero-retrain WER drop below `6.75%`.
  3. **Two-Stage Training from `ckpt_step_010444` (READY FOR WHEN KAGGLE DATA FINISHES):** [scripts/train_pashmak25.sh](scripts/train_pashmak25.sh) (`Stage 2A` broad scaling with `xmanii/nimruz-g2p-v2` + `--lora-feat-encoder` → `Stage 2B` Studio Polish Cooldown `--min-hnr 0.65`, `lr 1e-5 → 1e-6`).
  4. **Production Voice Bank & 8 GB RTX API:** Bake 6–10 close-mic studio Persian voices (steady energy, de-noised + LUFS normalized) and stand up the OpenAI-compatible FastAPI + 320 ms WebSocket streaming endpoint.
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
