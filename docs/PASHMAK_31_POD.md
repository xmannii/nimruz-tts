# Pashmak 3.1 on one RTX 4090

**Run Phase 1 only after the baseline listening check and rental decision.** Phase 2 is a separate run. There is no automatic polish, promotion or pod shutdown. Production stays on R4.

## Before rental

- Use one full 24 GB 4090, a CUDA PyTorch image with Python 3.11 or newer, about 32 GB host RAM and 40 GB available for the workspace. The script requires at least 24 GB free. Plan extra disk if evaluating models there. Confirm bandwidth charges separately.
- From the Mac project folder, run the commands below. The first two are read-only. The third builds a small source archive from the working tree, including the current uncommitted trainer. It contains no tokens, audio, checkpoints or pair manifests.
- Keep the same pinned training labels for both phases. Use the same v4.1 frontend, prompts and voice banks for evaluation. Keep baseline R4, 4k and 10k fresh-sentence comparisons and native listening notes separate from training metrics.

```bash
.venv/bin/python scripts/pashmak31_4090.py plan
.venv/bin/python scripts/pashmak31_4090.py check
.venv/bin/python scripts/pashmak31_4090.py package
```

## Pod setup

Copy `outputs/pashmak31_4090/runner.tar.gz` to `/workspace/runner.tar.gz` over the private SSH connection. Check the archive SHA-256 against the package output. Configure `HF_TOKEN` privately on the pod for xmanii. It needs read access to the pinned private inputs, visibility of private repository sizes, and write access to the existing private `xmanii/pashmak-3-ckpts` repo. Never put credentials in command arguments, training logs or the bundle. A read-only check cannot establish fine-grained write permissions.

```bash
cd /workspace
sha256sum runner.tar.gz
mkdir -p p31-code
tar -xzf runner.tar.gz -C p31-code
cd p31-code
python -m pip install -r scripts/pashmak31_requirements.txt
python scripts/pashmak31_4090.py check
```

The check totals visible personal private Hub repository storage against the current 100 GB allowance. Allow 1.8 GB per remaining save and 3 GB spare. A restricted token can undercount unrelated repos. Confirm the total before launch. All downloads happen on the pod during `run`. Use the packaged launcher throughout. The old `MODE=main` recipe still targets the original Pashmak-3 run.

## Phase 1

Run this once from `/workspace/p31-code` after approval. The launcher rejects an occupied output prefix. Starting another invocation is not a resume.

```bash
umask 077
nohup python -u scripts/pashmak31_4090.py run --phase 1 > /workspace/p31-phase1.log 2>&1 < /dev/null &
echo $! > /workspace/p31-phase1.pid
tail -f /workspace/p31-phase1.log
```

1. Expect the R4 10,444 merge to report 367 loaded tensors and 112 merged adapters. Verify 303 trainable FP32 tensors, frozen feature encoder, 113,216 training items including 800 English, 11,478 recovered targets and 96 validation items. The 20-step health gate checks loss, gradients, weights and memory in the same job.
2. Up to 6,500 updates or 4.5 training hours. Setup, the final validation and uploads add rental time. Check the first private weights and JSON at 250. Listen at 500, 1k, 2k and 4k. Stop at 2k if repeated critical failures or clear per-voice regressions persist. Saves are at 250, 500, 1k, 2k, 3k, 4k, 5k, 6k and 6.5k. A graceful stop replaces later saves.
3. To stop after a healthy update, run `touch /workspace/p31/pashmak31_stability_v1/STOP` in a second shell. Wait for the verified private commit and process exit. Early health failures, crashes and forced termination cannot guarantee a final save.
4. Require a `[hub] Verified` line with commit and hash. The trainer retains the latest local pair after matching both remote hashes. A permanent upload error stops training and leaves the local pair. Back it up privately and verify it before releasing the pod. Saves contain trainable weights and metadata only. Optimizer state is not saved. Record the winning step, commit, SHA-256, listening notes and reference bank. Verify a fresh export and rebake the bank. End the rental when finished.

## Phase 2 inputs

Only proceed with a listening-approved Phase 1 parent and reviewed private JSONL. Use the exact step, 40-character commit and 64-character SHA-256 from that save. The launcher reconstructs merged R4, verifies the parent metadata, matches and reloads every trainable tensor at step zero, then starts a fresh optimizer. A historical P3 checkpoint or arbitrary export requires a separate compatibility review.

One JSON object per line must carry these fields.

| Field | Required value |
|---|---|
| `approved`, `same_speaker_verified`, `boundary_verified` | All three booleans true after checking the recordings |
| `reviewer`, `identity_evidence`, `boundary_evidence` | Nonempty review provenance covering all three roles, the voice across recordings and the uninterrupted sentence boundary |
| `speaker_id` | Exact Mana shard speaker, or `reviewed:<stable pseudonym>` for an independently verified YODAS2 or cleared Nava voice. Never infer identity from a video ID. |
| `previous`, `target`, `reference` | Each is an object with `id`, `recording_id` from `recording_group_id`, `n_patches` and `text_hash` from `fingerprint(text.strip())`, the first 24 hex characters of SHA-256. |

Every target must be unique. Use at least 640 verified triples covering multiple voices with no voice exceeding 320 scheduled histories. Include higher and lower voices, short turns and longer sentence transitions. The sampler checks structured evidence, order, gap, split, source, lengths and labels. Only listening or an independent identity audit can establish the truth of the review. References must be from a different recording of the same speaker. No held-out or recovered target-only material can participate. Skip Phase 2 if the evidence is missing.

On the Mac, rehearse the private file with `.venv/bin/python scripts/audit_p3_continuation.py --p31 --pairs /absolute/path/to/reviewed.jsonl` against the existing metadata. Require 640 continuations, 800 English draws and no dropped history or reference. Transfer the approved file privately to the pod. Set the variables below from the selected save and use a fresh Phase 2 output prefix.

```bash
cd /workspace/p31-code
phase2=(--phase 2 --pairs /workspace/reviewed.jsonl
        --parent-step "${STEP:?}" --parent-rev "${COMMIT:?}" --parent-sha "${SHA256:?}")
python scripts/pashmak31_4090.py check "${phase2[@]}"
# Launch separately after review
nohup python -u scripts/pashmak31_4090.py run "${phase2[@]}" > /workspace/p31-phase2.log 2>&1 < /dev/null &
```

Allow up to 1,000 updates or one training hour. Save at 250, 500 and 1,000. Inspect actual counts at each checkpoint. Use `touch /workspace/p31/pashmak31_continuation_v1/STOP` for a graceful stop. Compare both phases with history on and off. Reject audible whispering, distorted breathing, identity drift, rushed delivery, loops or lost clauses. Keep the independent Phase 1 model available.
