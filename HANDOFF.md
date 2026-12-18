# Pashmak-1 — Live handoff

Updated 2026-12-19 around 01:00 Tehran time, after the Dec 18–19 overnight pilot.

**The Colab pilot is complete. Next session starts with data quality and extraction resume, then a fresh full run on Kaggle.** No full-run checkpoint was on the Hub at the last check. No job was scheduled as part of this handoff.

## What we learned

- The listener heard recognizable Persian with a heavy accent and partial intelligibility at step 250. **Step 500 improved pacing and accent on almost every prompt. Pronunciation is still poor and overall quality is below the target.** Keep step 500 as the listening baseline. The six clips give us a reason to continue, without predicting when native pronunciation will emerge.
- [Listen to the 89.5-second comparison](outputs/pashmak_250_vs_500.wav). Each prompt plays 250 then 500. Order is greeting, news, numbers/dates, hesitation, happy, FA–EN. [Run log](RUN_LOG.md) has metrics and reproduction details. No Persian WER/CER or full 50-prompt results yet.
- The actual run used **one Colab T4**, FP16, effective batch reported as 8, 500 steps in 35 minutes. [Notebook 3](kaggle/03_quick_sanity_test.ipynb) describes a different two-GPU configuration. Do not rerun the pilot by default.
- Phase 0 passed local VAE, MLX/PyTorch parity, gradient, LoRA merge, voice baking and end-to-end smoke checks. All 10 unit tests passed during the overnight session. See [architecture](ARCHITECTURE.md) and [workspace rules](AGENTS.md).

## Private Hub snapshot

Checked 2026-12-19 around 00:57 Tehran. All three repos were private.

| Repo under `xmanii/` | Verified contents |
|---|---|
| `nimruz-caramel2-latents` | Revision `f6689d133b84a238f771fbea598a95225feadf0d`. Mana 18,432 clips, 24.51 h, 36 shards. English replay 200 clips, 0.25 h, 1 shard. Silence patch present. No other sources, progress files or remote reference WAVs. |
| `pashmak-sanity-pilot` | Steps 250 and 500, each with safetensors and JSON. Both cached under `outputs/ckpts_pilot/checkpoints/`. |
| `nimruz-caramel2-fa-ckpts` | Only `.gitattributes`. Keep full training separate from the pilot. |

Last latent update was 00:06 Tehran. Kaggle job status is unconfirmed. Check for an existing writer before restarting. Refresh the snapshot without pulling audio or weights.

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

## Next session — Dec 19 daytime

1. **Resume extraction on Kaggle.** Use the updated [Notebook 1](kaggle/01_extract_persian_latents.ipynb) with Internet and the private HF_TOKEN secret. Use current main with resume support (`5d38c41`) and tokenizer compatibility (`0d65e64`, notebook pin `tokenizers==0.22.2`). Verify the log recognizes 18,432 Mana IDs and the next shard is 00036 if the snapshot is unchanged. Without old progress files the extractor may revisit input files and skip known IDs. Check for duplicate IDs, missing shards, skipped sources and upload errors. Keep raw datasets off the Mac.
2. **Filter and audit before training.** Keep Mana parts 1–69 only, hold out 70–77. Continue Mana → Neyshekar → YODAS2 Sidon → Nava youtube-agreement → CV22 Sidon, up to 45 h per source. Aim for 90+ clean Persian hours if available. Prioritize transcript alignment, natural speech, speaker identity and clean studio audio over hours. Sample each source and reject mismatches, music, overlapping speakers, noise, clipping, long silences and duplicates. Verify Nava provenance and exclude any CC-BY-SA or unclear rows before inclusion. Preserve required attribution and follow the AGENTS.md allowlist.
3. **Make filtering effective.** The loader reads every `shard_*.pt` directly. Materialize accepted rows in a separate clean training directory or implement and test filtering in the loader. Manifest-only edits leave training unchanged. Preserve originals, record the source revision, accepted/rejected counts, hours, speaker distribution and actual weighted sampling shares. Keep replay and the silence patch. Check the default Mana 3× and replay 2× mix before committing GPU time.
4. **Start full training from stock Caramel-2** using [Notebook 2](kaggle/02_train_caramel2_fa.ipynb) pointed at the verified clean set. Kaggle 2× T4 only, zero Modal. Confirm world size 2, FP16, FP32 trainables, GradScaler, checkpointing, 8-bit AdamW, batch 1 × 2 × accumulation 8 = 16. Target 4,500 steps, warmup 150, cosine LR 1.2e-4 → 1.5e-5. Verify finite losses and time per step early. Save privately every 500 steps and check both files uploaded. The 11 h cutoff may require another session. Resume restores trainable weights and step from JSON, with fresh optimizer, scaler and data order. Verify paired files before resuming.
5. **Listen every 500 steps** using the same six prompts, Mana reference and fixed generation settings. Compare against pilot 500 and the prior full checkpoint. Log pronunciation, Ezafe, vowels, accent, pacing, omitted/repeated words, endings, pauses, tone and code-switching. If progress stalls, inspect text/audio pairs, normalization and source balance before extending training. Reserve the 50-prompt benchmark for candidate evaluation. Add ASR transcription and normalized WER/CER separately. The current benchmark CLI reports timing and HNR only.

## Reproduce a six-prompt audition on the M4

The [audition script](scripts/audition_pashmak.py) is local and untracked. Keep it with this checkout. It merges the checkpoint, bakes `outputs/ref_clips/mana_ref_01.wav` and generates WAVs using absolute paths. The following example uses a temporary merged model and a new output directory to preserve the original pilot samples.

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

For a full checkpoint, download from the full repo and change both the checkpoint and sample paths above.

```bash
.venv/bin/hf download xmanii/nimruz-caramel2-fa-ckpts checkpoints/ckpt_step_000500.safetensors checkpoints/ckpt_step_000500.json --local-dir outputs/ckpts_full
```

## After the full run

- Compare the best single checkpoint with a three-way average via `train.export_mlx`. The proposed 3000/3750/4500 mix (0.35/0.25/0.40) needs an extra save at 3750. Decide before training or choose a saved middle step such as 3500. Evaluate both on the same 50 prompts with listening and ASR.
- If pronunciation still lags, test Harakat/Ezafe with a reviewed text-only pass. The loader needs `text_harakat` in the rows it reads. Consider 15–30 minutes of consented colloquial and FA–EN studio material.
- Later goals include 5–10 baked Persian voices, phone/date/currency normalization, and an OpenAI-compatible FastAPI speech endpoint with 320 ms WebSocket chunks. Benchmark on an 8 GB RTX before claiming serving performance.
