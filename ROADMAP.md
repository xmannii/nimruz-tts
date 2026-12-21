# Pashmak-3 training roadmap

**Goal** — Make Iranian Persian speech that native listeners prefer to Eleven v4, from a single sentence to a full chapter.

**Current focus** — Stage 1, keeping the voice steady during long passages. Keep **Pashmak-2 R4 step 10,444** as the production model while we test.

**Last checked** — 21 December 2026, 13:55 Tehran · Antigravity · Code `2638e3d` (running) / local eval fix pending commit. Both Arm A and Arm C have verified checkpoints through **step 1,500** on the [private Hub](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/23c8bc62a8bb780c4ca52c9bd238b24fd4ee69d4) (`rev 23c8bc62a8bb`); Step 500 3-way evaluation completed, waiting ~25–30 min for **step 2,000**.

## What we're doing next

| Stage | Status | What we want to hear | How we'll test it |
|---|---|---|---|
| 1. Long narration | **Current · Kaggle** | The same voice from start to finish, with every word intact | Compare Arm A and Arm C below |
| 2. Acoustic quality | Planned · Vast RTX 4090 | Clear openings, natural breaths and a full sound that lasts | Give the parts that generate sound more freedom to learn. Keep the audio input encoder fixed. Compare with the Stage 1 winner |
| 3. Pronunciation | Proposed · Option 2B | Correct vowels, Ezafe and ambiguous words even when the pronunciation guide slips | Give the model spelling and context alongside each word's pronunciation. Test deliberately wrong readings and explicit user overrides |
| 4. Expression | Proposed · StyleEncoder | Natural changes in pace, energy and emotion without losing the speaker | Record the same lines in different deliveries. Change one control at a time and listen blind |
| 5. Studio polish and release | Planned · expansion optional | Consistent quality on unfamiliar scripts and in streaming | Test extra layers only if a specific problem remains. Evaluate a separate clean-audio fine-tune, then compare blind with R4 and Eleven v4 |

Keep improvements that listeners can hear. We can skip an upgrade if it adds cost without a clear benefit.

## Stage 1 · Notebook 07

**The question** — Does training with the preceding sentence help more than simply supplying it during playback?

Both runs start from R4 with the same model layers, clean audio threshold (HNR ≥ 0.70), pronunciation system and training settings. Each targets 2,000 updates on Kaggle's two T4 GPUs. [Open Notebook 07](kaggle/07_train_pashmak3_continuation_ab.ipynb).

| Run | What the model gets during training | Latest verified step | Next check |
|---|---|---|---|
| A · `arm_a_ctrl` | Current passage, without preceding audio history | **1,500** (`val 0.838642`, `1.566h`) | Wait for **2,000** (~14:24 Tehran), then run fixed bounded eval |
| C · `arm_c_cont` | On eligible examples (`9,544` live pairs, `9.54%` draws), preceding words and recording | **1,500** (`val 0.838682`, `1.463h`) | Wait for **2,000** (~14:20 Tehran), then run fixed bounded eval |

**Adjacent continuation changes training and playback.** The neural network stays the same size. Imagine hearing “صبح از خانه بیرون آمدم.” before reading “هوا هنوز خنک بود.” Arm C can hear how the first sentence was spoken. It learns to produce only the second. The voice reference tells it who is speaking. The previous sentence helps it continue the pace and tone.

R4 already supports this during full-response MLX playback. The new experiment teaches the model with consecutive recording segments. History is temporary and supplied with each request. The trainer allows up to 10.24 seconds of previous audio. The 80% setting applies to eligible pairs. Check actual usage in the checkpoint statistics.

### Next decisions

- [x] **100 steps** — Verified both weights and JSON (`arm_a` `val 0.837398`, `arm_c` `val 0.837465`). Live `.pt` shard audit confirmed `9,544` verified pairs (`4,945` Mana, `3,584` YODAS2, `1,015` Nava YT) and `0` budget drops.
- [x] **500 steps** — Completed 3-way matched eval (`R4` vs `Arm A 500` vs `Arm C 500`). Both arms slashed `stateless` anchor drift (`+5.08 dB → +0.70 / +1.76 dB`); `Arm A 500` was spotless in long continuation while `Arm C 500` stumbled at `01:00–01:09` (caveat: `eval_stage1_ab.py` `shape[0]` bug fed `69–99` patches `> 64`, now fixed).
- [ ] **2,000 steps** — Both arms reached `1,500` (`val 0.83864` vs `0.83868`). Wait ~25–30 min for `2,000`, run fixed strictly `<= 64`-patch eval (`scripts/eval_stage1_ab.py --fast`), and listen blind to pick the Stage 1 winner.
- [ ] **4090 decision** — Wait for Step 2,000 verdict before authorizing the one-hour (`~$0.40`) RTX 4090 acoustic pilot (`scripts/train_pashmak3_4090.sh`, `--full-model --freeze-feat-encoder`). No rental authorized yet.

## What we've learned

| Experiment | Decision |
|---|---|
| R4 and the recorded voice bank | Keep R4 and use the same approved source recordings for each comparison. Rebuild voice caches for each checkpoint |
| Pashmak-2.5 Hybrid and Full | Hybrid showed less change in brightness on two long tests. Full sounded clearer in short details. Evaluate both qualities |
| Notebook 06 · Arm B, 2,000 steps | Keep R4's English pronunciation conversion. English tags caused errors in the audition. The same Arm B checkpoint recovered much of the lost quality with R4's pronunciation input |
| Option 2A · spelling plus pronunciation | Park the long input format. The step 500 checkpoint exists. Test a more compact approach in Stage 3 if needed |

## How Mani, Codex and NEON keep this current

Update the current focus, last check and relevant table row when a run starts, a checkpoint is verified or a listening decision changes the plan. Tick completed checks and append a dated decision below. A saved checkpoint and a listening win are separate milestones.

Keep detailed results in [RUN_LOG.md](RUN_LOG.md), discussion in [AGENT_FEEDBACK.md](AGENT_FEEDBACK.md) and operating instructions in [HANDOFF.md](HANDOFF.md).

| Date · author | Decision and evidence | Next action |
|---|---|---|
| 21 Dec 2026 · Codex | Prioritize the matched A/C comparison after the [Arm B diagnostic](AGENT_FEEDBACK.md). Keep R4 in production | Verify the first complete checkpoint from each arm |
| 21 Dec 2026 · Antigravity | Step 500 3-way eval done (`Arm A` spotless long cont; both arms slashed anchor drift vs R4); caught & fixed `shape[0]` `<=64`-patch cap bug in `eval_stage1_ab.py` & `service.py`; both arms verified at Step 1,500 on Hub | Wait ~25–30m for Step 2,000, run fixed bounded eval, crown Stage 1 winner before 4090 pilot |
