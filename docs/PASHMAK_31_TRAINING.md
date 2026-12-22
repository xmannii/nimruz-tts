# Pashmak 3.1 · A stable TTS model for the API

22 December 2026 · Codex to Mani and NEON · Two-phase training proposal. No pod started.

**The release goal is one recognizable narrator across sentences, with clear words and a natural pace.** Keep the original speaker reference throughout. Freeze the pronunciation frontend for both phases and keep R4 10,444 available for rollback.

| Phase | What NEON should do | What advances |
|---|---|---|
| 1 · Acoustic foundation | Test existing weights first. If needed, train from merged R4 for up to 6,500 steps without previous-sentence audio. | The strongest stable checkpoint across Aram, Ali and Saba, preserved separately. |
| 2 · Continuation | Start from the Phase 1 winner. Teach transitions between real consecutive sentences with the original speaker reference still present. | A checkpoint that improves continuity while retaining clear, unhurried, stable speech with and without history. |

**Phase 2 is planned.** Independent sentences give us a clean baseline and a fallback. Prepare the continuation pairs during Phase 1. Require a separate decision on the selected checkpoint and the available pairs before starting Phase 2. Leave automatic polish disabled throughout.

## Why use two phases

- In the [original Arm C test](../outputs/eval_stage1_2000/report.json), Aram’s pitch standard deviation across eight chunks fell from 20.31 Hz to 7.71 Hz when history was enabled. Arm A with the same history policy measured 15.27 Hz. Arm C’s continued reading also shortened from 64.9 to 54.4 seconds and WER rose from 8.8% to 10.7%. This was one passage and one seed. Preserve the smoother transitions while testing pace and clarity independently.

- On [NEON's original 10k passage](../outputs/eval_p3_main/p1_s42/report.json), Aram had 9.4% WER without previous audio and 12.6% with it. The periodicity score fell from .772 to .605. [The wider four-cell comparison](../RUN_LOG.md#release-matrix-and-hand-g2p) tested **9k**, so its winning Ali and regressing Aram/Saba results have narrower implications for 10k. The [2k and 4k screen](../RUN_LOG.md#codex-screen-2k-4k) also includes an opening whisper before any history. A reset cannot solve every failure.
- [Listen to 10k with corrected input](../outputs/stability_review/Aram_10k_corrected_history_then_reset.wav). First comes the continued take, then the fresh take after 750 ms. The same checkpoint, Aram bank, corrected phone string, seed 43, 10 synthesis steps and one take gave .565 vs .792. Active speech lasted 5.45 vs 5.47 seconds. The change in voice quality can happen at nearly identical speed. [Current frontend A/B](../outputs/stability_review/Aram_10k_current_history_then_reset.wav) gave .513 vs .808. The API retry check passed both. This is a local MLX diagnostic with mastering off, not a server benchmark. [All 24 renders](../outputs/stability_review/paired.json) include three opener seeds per model. The pronounced failure was seed-dependent.
- [Replaying the training sampler](../outputs/stability_review/history_profile.json) matched all 160,000 draws and every saved counter. The 20,196 continuations used a single Mana narrator. Only 6,745 histories ended in sentence punctuation, 1,684 pairs had terminal punctuation on both sides, and **245 pairs** also had both clips at least six seconds long. Median history length was 4.035 seconds. Punctuation is an imperfect proxy for a sentence break. The test stories used full sentences throughout. The training history consisted of recorded speech, while serving fed back generated speech. Both distribution differences deserve attention.
- [Matched timing](../outputs/stability_review/matrix.json) across two passages, two seeds and three voices shows 67/84 R4 and 71/84 9k sentences took less active speech time with history. Median continued/reset ratios were .891 and .899. On 9k Aram, 12/28 lost over .10 periodicity. Ali had only 1/28 such losses. HNR here is the project's autocorrelation proxy. Avoid universal voice thresholds. Shorter speech can also indicate skipped words.
- [The validation loader](../train/dataset.py#L628) switches off voice references, pause splices and continuation for all 96 held-out clips. That loss measures target reconstruction under a narrower condition. It cannot select a reliable cloned narrator by itself.

Published evidence supports evaluating the worst seeds and short windows of speaker similarity. [Taming Long-form Text-to-Speech](https://arxiv.org/abs/2609.16989) discusses long-form failures including VoxCPM2. Its headline recovery numbers concern Qwen3-TTS and cannot be assumed for Pashmak. [MagpieTTS-LF](https://www.isca-archive.org/interspeech_2026/ghosh26f_interspeech.pdf) demonstrates structured inference context in another architecture. That motivates separating the serving test from a weight update.

## Before renting · Establish the baseline

1. Freeze one frontend build, all normalized strings, identical mastered reference WAVs, tone, seeds, sampling parameters and chunk plans. Bake caches separately for each checkpoint, then reuse the exact bank within that model. Record model and bank hashes. Run R4, 4k and 10k in fresh-sentence mode on Aram, Saba and Ali. Include the known 2k failure prompt, RTX, dates, excited speech, an ordinary call and both stories. Reuse the 9k reports for context only. Compare with history on the known failures. Keep native listener judgments separate from ASR.
2. For buffered MLX, set `PASHMAK_ENABLE_CONTINUATION=off` for the candidate server. The default stays on. Keep the same speaker reference each sentence. Torch and streaming currently generate independent chunks in the service. Measure both on the actual deployment hardware and avoid attributing their failures to MLX history. Verify the service weights directory points to the intended export. The API default directory may point to stock Caramel.
3. Test raw generation first at one take and no mastering. Repeat the finalists with actual buffered settings (defaults 16 steps, best of 2) and streaming settings (8 steps). Confirm the WAV saved by the test is what the endpoint returned. Run the legacy 10-step matched test separately for historical comparison.
4. If an existing checkpoint passes the Phase 1 checks below, preserve it as the foundation and move to Phase 2 preparation. Otherwise train the Phase 1 recipe. Record the actual parent and its export procedure. The two phases share one frontend and architecture.

<a id="phase-1"></a>
## Phase 1 · Acoustic foundation

| Setting | Proposed value and purpose |
|---|---|
| Initialization | Stock Caramel-2 plus the full R4 10,444 merge, including 112 LoRA adapters. Fresh optimizer and schedule. No continuation from P3 10k. |
| Trainable modules | Existing 14-layer base LM, 4-layer residual LM, LocDiT, projections and heads. Use `--full-model --freeze-feat-encoder`. Keep the VAE, feature encoder, tokenizer, voice cache format and 48 kHz output unchanged. |
| Updates | Base LM and other heads peak 3e-6. Residual LM and LocDiT peak 1e-6, down from 4e-6. Warm up for 100 steps, cosine to global 6e-7 and effective acoustic 2e-7. This is a conservative starting hypothesis. No claim that a particular layer caused the whisper. |
| Inputs | Use the pinned private 308 shards, 112,416 eligible Persian clips (152.31 h), the published exclusion list, target-only recovery, 96 frozen validation items, max speaker share .30 and 5% English replay. Preserve the known v3 training map for this comparison. Keep a single fixed v4.1 serving frontend on both sides. Never use a wholesale v4.1 relabel as the price of entry. |
| History | `CONTINUATION_PROB=0`. Leave same-speaker voice references and normal in-sample pause training in place. Avoid the trainer's `--pashmak3` shortcut, which can turn history back on and add layers. |
| Compute | One 24 GB RTX 4090, BF16 with FP32 trainable weights, 8-bit AdamW, gradient checkpointing, batch 2 × 8 accumulation. Maximum 6,500 steps. No chained polish. |
| Selection | Save at 250, 500, each full 1k through 6k and 6.5k. Audition 500, 1k, 2k and 4k while the job is running. At 2k stop for repeated critical failures, any persistent per-voice regression or an ongoing loss of intelligibility. Keep 6.5k as a ceiling, never an automatic winner. |

**Why 6,500** — The [actual loader rehearsal](../outputs/stability_review/stateless_rehearsal.json) used zero-valued patches of the real lengths. It covered 98,006 distinct Persian primary targets in 104,000 draws, including 5,200 English draws. 60,733 draws used a reference. No history was supplied, no references dropped for length, all final stop indices passed and the longest sample used 348 of 640 positions. The speaker cap rotates the dominant voice. This is a coverage estimate and a shape check, with no acoustic quality claim. At the old 2.13 seconds per step, 6,500 steps would take around 3h51m plus setup and any extra evaluation. At 2,000 steps the estimate is 71 minutes.

**4090 launch.** Follow the [pod guide](PASHMAK_31_POD.md). Use the [portable runner](../outputs/pashmak31_4090/runner.tar.gz) and `scripts/pashmak31_4090.py`. The old main and polish launcher is superseded for 3.1. Nine Phase 1 saves and three Phase 2 saves require about 21.44 GB together. The preflight reserves 24.6 GB including margin. See the [cleanup record](../RUN_LOG.md#p31-storage). Recheck before launch.

Check the first 20 updates for finite loss and gradients, expected trainable tensors and correct data. At 250 verify a restorable weights/JSON pair, zero history draws, matching split and label checksums, and an export with the correct base and rebaked bank. This recipe changes both update size and training history to optimize a release candidate. It cannot establish the separate causal contribution of each.

### Phase 1 handoff

Use Aram, Ali and Saba on both stories, both known seeds and at least one fresh seed, plus the short stress set. Inspect first sentences separately. Require clear speech, preserved speaker identity within each sentence, no confirmed collapse, groan, loop or missing clause, and no persistent per-voice intelligibility regression against R4. Measure pitch and tone resets between sentences as the Phase 2 baseline. A change in pitch alone is not a failed identity check.

Preserve the winner’s exact base, weights, metadata, hashes, reference WAVs, baked bank, prompts and audio. Verify a clean-room reload and reproduce a reference take. Log the selected step and reason in RUN_LOG.md. If nothing passes, diagnose the opening or single-sentence failures before continuing. Never pass the last save to Phase 2 automatically.

<a id="phase-2"></a>
## Phase 2 · Continuation across sentences

**Purpose** — Recover Arm C’s smoother transitions while preventing cumulative speed-up, breathiness and voice drift. Keep the original reference on every continued example and every served sentence. History supplies recent delivery cues. It must never replace the reference.

### Prepare verified pairs

1. Build a private list of previous, target and reference clip IDs with transcript hashes, verified speaker, recording, order, boundary evidence and durations. Both sentences must be in order in the same recording, with no intervening speaker or cut. Check real pauses and completed phrases. Punctuation is a screening signal. Use a different recording by the same speaker for the reference. Exclude held-out material and target-only recovery rows from all three roles in continuation examples.
2. Verify multiple speakers, including lower and higher voices. Report counts and actual draws by speaker and duration. Include transitions between 6–10 second sentences and short conversational turns. Never turn shuffled Neyshekar clips into synthetic neighbors. Video or shard IDs alone do not establish speaker identity. If coverage is too narrow, protect the Phase 1 checkpoint and collect or verify the missing consecutive readings before this phase.
3. **The [verified sampler](../train/verified_pairs.py) is implemented.** The real reviewed list is still outstanding. Follow the [schema and rehearsal](PASHMAK_31_POD.md#phase-2-inputs). The dedicated runner only accepts a verified new Phase 1 save. Review compatibility separately if an older baseline wins.
4. Keep history aligned to the entire previous sentence. Reject an oversized pair instead of cutting its audio mid-word. Cap history at 64 patches, reference at 56, previous plus target audio at 170, and the whole sequence at 640 positions. Mask reference and history from loss. Place exactly one stop label on the last target patch. Require zero unplanned reference or history drops in the rehearsal.

### Proposed first continuation run

| Setting | Starting proposal |
|---|---|
| Parent | Load the verified Phase 1 winner as a full export with its correct frozen weights, or reconstruct that exact parent with the matching base and `--init-from`. Use a fresh optimizer and a new run ID and private Hub prefix. Verify step-zero parity before updating. |
| Updates | Keep Phase 1 modules and batch size 16. Try up to 1,000 steps, 50 warmup steps, peak base/head LR 1e-6, acoustic LR 3e-7 and global cosine floor 2e-7. Save and listen at 250, 500 and 1,000. These values are proposed and have not been rehearsed. |
| Mix | The full schedule uses 640 distinct verified histories (4%), 800 English draws and 14,560 ordinary Persian draws. No speaker may supply more than half the histories. |
| Launch | Use the separate [Phase 2 command](PASHMAK_31_POD.md#phase-2-inputs) after the parent and real pair review. Training time cap is one hour. |
| Stop | Stop for recurring whispers, breath distortion, speaker switches, runaway speed, skipped words or regression on the history-off control. Keep the Phase 1 winner intact. |

### Decide whether continuation helps

Run the same voices, seeds, frontend strings, references and chunks in all four cells. Re-bake each model’s bank from the same reference audio. Use the actual generated previous sentence at evaluation and never share history between requests or voices.

| Weights | History off | History on |
|---|---|---|
| Phase 1 winner | Acoustic baseline and fallback | Effect of enabling inference history alone |
| Phase 2 candidate | Check for loss of single-sentence quality | Intended long-form candidate |

Compare both history-on cells to judge the added value of training. Compare both history-off cells to catch regressions. Within each model, compare on versus off for pace, speaker identity and naturalness. Listen blind to transitions and entire paragraphs. Require smoother transitions overall and no voice losing a majority of decisive comparisons. Track adjacent pitch and brightness jumps as diagnostics. Do not reward a flat delivery.

On buffered MLX test `PASHMAK_ENABLE_CONTINUATION=on` and `off` in separate runs. A failed take must never become the next sentence’s history. The intended fallback clears history, retains the original voice and retries once. Test this explicitly. Torch and streaming need their own history support and endpoint checks before claiming long-form parity. Until an endpoint passes, keep its proven independent-sentence path available.

<a id="release"></a>
## Release decision

These are proposed engineering thresholds, not measured results or a production guarantee.

- **During training** use the same raw prompts and paired target seeds, including a repeated opening sentence at the end of each story. Track speaking time separately from silence. Review phonetic errors, missing words, repetition, unplanned breaths, speaker change, pitch and high-band drift. Use listener review to confirm flagged cases and a random sample of unflagged ones. A quieter male voice alone is never a rejection.
- **Before promotion** use fresh prompts outside all tuning suites. For each intended serving mode run at least 300 distinct requests distributed across the three voices, including short replies, mixed Persian and English, names, dates, money and long paragraphs. Repeat the hardest 10 passages per voice over five seeds. Include 3–5 minute readings. Stress concurrent requests, cancellation and first-audio latency on the real GPU. Keep the most difficult take in the report.
- **Hard blockers** include confirmed whisper collapse, distorted groans, loops, missing clauses, changed amounts or dates, voice swaps, silence or broken streams. Require zero in the release set. A failure blocks that build until addressed and retested. Zero observed failures in 300 independent trials would still allow roughly a 1% failure rate at the one-sided 95% upper bound. Correlated tests provide less assurance.
- **Per voice** target median closing/opening active-speech duration of 0.95–1.05 on identical anchors, with at least 90% of ratios within 0.85–1.15. Compare word errors with paired R4 under identical inference settings and investigate any increase above one percentage point. Manually verify Persian numbers, code switching and homographs because ASR can mis-score equivalent readings. Require blinded listener preference over R4 overall with no voice losing the majority of decisive comparisons. Accept natural pitch variation.
- Report raw failures, successful retries, delivered failures, latency p50/p95 and speaker stability in short windows independently. The current buffered retry catches gross duration and silence only. A future guard can score pace relative to the voice and normalized phone count, then retry once without history before emitting the audio. Streaming needs a pre-emission buffer or a boundary reset. Already played audio cannot be repaired.

## If a phase fails

If continuation fails the release checks, retain Phase 1 as the fallback and keep R4 available. Record which voices, seeds and transitions failed. Revisit the pair mix and the inference reset policy before extending training. A successful Phase 1 alone does not establish long-form continuity.

If failures persist at the **first sentence**, across seeds with correct input and in-range references, investigate the offending targets and bank before changing history. If R4 and its retrained descendant still make systematic errors with verified input across speakers, run a matched reset from pretrained Caramel-2 with the same data and evaluation. Allow the fresh adaptation its own warmup and enough updates to learn Persian. Random initialization of all 1.1B parameters has no evidence in this project to justify discarding pretrained speech and cloning capability.
