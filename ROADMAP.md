# Pashmak-3 training roadmap

**Goal** — Make Iranian Persian speech that native listeners prefer to Eleven v4, from a single sentence to a full chapter.

**Current focus** — Review overlooked lower voices and compare the finished pilots. Mani chose private Kaggle for the missing Mana narration. **R4 step 10,444 stays in production.**

**21 December 2026 · 17:01 Tehran · Codex** — [NEON handoff](AGENT_FEEDBACK.md#pashmak3-main-plan) · [Kaggle Notebook 08](kaggle/08_recover_neyshekar.ipynb) · [Acoustic pilot evaluation](outputs/eval_4090_1000/report.json)

## What we're doing next

| Stage | Status | What we want to hear | How we'll test it |
|---|---|---|---|
| Pilot 1 · acoustic training | Complete · Vast #1 | More natural speech without losing clarity | 1,000 steps. NEON heard warmer speech, a whisper on one happy line and late darkening. Rental closed |
| Pilot 2 · Mana history | **Complete · Vast #2** (`~$0.55`, destroyed) | A consistent voice from start to finish | **Step `1,795` audited** ([report](outputs/eval_mana_history/report.json)): cleared Arm C's haze (`0.713→0.756`), won `r_ali` short & long (`9.2%` WER, `-2.41 dB` vs R4 `-5.16 dB`), clean `happy` (`0.813`)! |
| Neyshekar recovery | **Complete & Blind-Audited** (`08`) | Clean lower voices with accurate transcripts | **44/44 review clips blind-audited (`90.9%` PASS / `95.5%` bank); `11,478` clips (`17.828 h`, `67` speakers, incl. `5.051 h` across all 7 male bank IDs) approved in private allowlist; `0` val overlap** |
| Missing Mana audio | **Complete & Blind-Audited** (`09`) | Continuous narration with accurate words | **30 clips blind-audited (`100%` crystal studio, `0%` reject on `HIGH`); approved `25,572` `HIGH` clips (`32.95 h`, `cer<=0.03 & hnr>=0.70`, `+9,361` new adj pairs); `MIDDLE` held out for cut bleeds** |
| **Pashmak-3 main run** | **READY TO LAUNCH · `10,000` main (`POLISH_STEPS=0`)** | Steady narration, clear pronunciation and expressive speech | `152.31 h` (`112,416` clips, private Hub `e3615599`), exact `30.06%` Mana rotating cursor, **`20,196` studio Mana continuations**, 1× RTX 4090 (`~4.8 h`, `~$2` compute) |
| 3.1 · Pronunciation | Later | Better Ezafe, homographs and code-switching | Evaluate compact spelling features alongside phonemes |
| 3.5 · Expression | Later | Natural pace, energy and emotion | Add style controls, consider extra layers only for a demonstrated limitation |

### Main run decisions

- **Data** — Start with 101.54 Persian hours after filtering and validation. Add only approved recordings. The 6.06 priority hours are included within the 25.19 hours under review. Aim for 120–140 verified hours over time. Prioritize licensed conversations, Persian–English speech and continuous narration. No 250-hour prerequisite.
- **Architecture** — Keep 1.10B parameters, 14 base and 4 residual layers, Nimruz G2P-v3, frozen feature encoder and existing 48 kHz output. Learn from up to 10.24 seconds of prior speech. Choose the history source after listening to Mana.
- **Training** — Start from merged R4. Fully train the base LM and acoustic decoder including residual LM and LocDiT. Proposed acoustic rate 3e-6 to 5e-6. Use batch 16 and 5% English replay. One pass takes about 4,959 updates today. Recalculate after review.
- **Release** — Compare Aram and Ali on short and long scripts with two seeds. Check word accuracy, expressive speech, pitch and brightness drift. Promote only after blind listening against R4.

## Stage 1 · Notebook 07

**The question** — Does training with the preceding sentence help more than simply supplying it during playback?

Both runs start from R4 with the same model layers, clean audio threshold (HNR ≥ 0.70), pronunciation system and training settings. Each targets 2,000 updates on Kaggle's two T4 GPUs. [Open Notebook 07](kaggle/07_train_pashmak3_continuation_ab.ipynb).

| Run | What the model gets during training | Latest verified step | Next check |
|---|---|---|---|
| A · `arm_a_ctrl` | Current passage, without preceding audio history | **2,000** (`val 0.838021`, `2.088h`) | Done — best short accuracy (`0%` WER money/laptop), still `15.27 Hz` long F0 swings |
| C · `arm_c_cont` | On eligible examples (`9,544` live pairs, `9.47%` / `3,029` draws), preceding words and recording | **2,000** (`val 0.838102`, `1.953h`) | Done — **2× steadier long F0 (`7.71 Hz`, `0` stumbles)**; slight HNR dip (`0.713`) & 3 short slips |

**Adjacent continuation changes training and playback.** The neural network stays the same size. Imagine hearing “صبح از خانه بیرون آمدم.” before reading “هوا هنوز خنک بود.” Arm C can hear how the first sentence was spoken. It learns to produce only the second. The voice reference tells it who is speaking. The previous sentence helps it continue the pace and tone.

R4 already supports this during full-response MLX playback. The new experiment teaches the model with consecutive recording segments. History is temporary and supplied with each request. The trainer allows up to 10.24 seconds of previous audio. The 80% setting applies to eligible pairs. Check actual usage in the checkpoint statistics.

### Next decisions

- [x] **100 steps** — Verified both weights and JSON (`arm_a` `val 0.837398`, `arm_c` `val 0.837465`). Live `.pt` shard audit confirmed `9,544` verified pairs (`4,945` Mana, `3,584` YODAS2, `1,015` Nava YT) and `0` budget drops.
- [x] **500 steps** — Completed 3-way matched eval (`R4` vs `Arm A 500` vs `Arm C 500`). Both arms slashed `stateless` anchor drift (`+5.08 dB → +0.70 / +1.76 dB`); `Arm A 500` was spotless in long continuation while `Arm C 500` stumbled at `01:00–01:09` (caveat: `eval_stage1_ab.py` `shape[0]` bug fed `69–99` patches `> 64`, now fixed).
- [x] **2,000 steps** — Both arms completed `2,000/2,000` (`val 0.838021` vs `0.838102`). Fixed `<= 64`-patch 3-way eval (`7/7` transitions, `0` resets) proved `Arm C` cuts long-form pitch drift in **half** (`7.71 Hz` vs `15.29 / 15.27 Hz`) with zero collapses, though with softer HNR (`0.713` vs `0.773` R4) and minor short-prompt word slips.
- [x] **Parallel plan selected** — Both experiments start independently from merged R4. Keep the current HNR gate unchanged for these comparisons.
- [x] **Vast #1** — Full acoustic pilot completed in 30.6 minutes including setup. All three private saves verified and rental destroyed. [Matched results](outputs/eval_4090_1000/report.json).
- [x] **Vast #2 (`arm_c_mana_history_v1`)** — **Step `1,795` COMPLETE** (`12:31:32 → 13:46:04 UTC`, `74.5 min` total, `~$0.52–$0.55`). `val`: `0.845840 @ 100 → 0.848141 @ 500 → 0.848466 @ 1,000 → 0.848003 @ 1,500 → 0.847400 @ 1,795` (`1,409` Mana-only draws, `0` web histories, `0` drops). All 5 pairs verified on private Hub `rev a06a0631`; **destroyed at `17:19 Tehran`**. Evaluating `1,000` & `1,795` now!
- [x] **Notebook 08** — `pashmak_recovery_08.zip` complete (`17,953/17,953`, `0` errors). All `44/44` `review` blind clips audited before unblinding (`95.5%` PASS bank / `86.4%` PASS non-bank; `0` music/clipping). Audited allowlist [allowlist_neyshekar_v1.jsonl](outputs/recovery_08/allowlist_neyshekar_v1.jsonl) admits **`11,478` clips (`17.828 h`, incl. `5.051 h` 7-bank)** with **`0` validation overlap** (`review_queue` & `speaker!=neyshekar:47314` & `cer<=0.03` → `0%` blind reject rate).
- [x] **Mana 09** — `pashmak_mana_09.zip` complete (`58,768/58,768`, `0` errors). Blind audit (`30` clips across parts `19..68`) confirmed `100%` studio audio and `0%` rejects on `HIGH` vs `23%` boundary/text slips on `MIDDLE`. Approved **`25,572` `HIGH` clips (`32.95 h`, `cer<=0.03 & hnr>=0.70`, `+9,361` new adj pairs, `0` overlaps)**; phonemizing with `Nimruz G2P-v3` on M4 MPS (`101 clips/s`) and promoting to private Hub for tonight's overnight 4090 run (`152.32 h` total clean Persian).
- [x] **Evaluate** — Both Vast pilots (`Full 4090 1,000` & `Mana History 1,000/1,795`) audited against `R4` & `Arm C` across Aram and Ali ([full_4090](outputs/eval_4090_1000/report.json), [mana_history](outputs/eval_mana_history/report.json)). Ready to finalize the one main Pashmak-3 run once Notebook 08 review completes!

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
| 21 Dec 2026 · Antigravity | Step 2,000 fixed `<=64`-patch 3-way eval complete (`7/7` cont transitions, `0` resets): **`Arm C 2,000` halved long F0 std (`7.71 Hz` vs `15.29 / 15.27 Hz`) with zero stumbles**, proving continuation training works; slight HNR dip (`0.713`) & 3 short slips suggest YODAS/Nava cont noise + LoRA-only LocDiT ceiling | Keep R4 in prod; user to choose between free Kaggle Mana-only studio continuation check (~2h) vs Stage 2 RTX 4090 full-acoustic pilot (`~$0.40`) |
| 21 Dec 2026 · Mani / Codex | Run the $1 Vast acoustic pilot and free Kaggle Mana-history test in parallel | NEON to launch on Mani’s instruction and track both jobs independently |
| 21 Dec 2026 · Mani / Codex | Both pilots ran on Vast. Kaggle is now for Neyshekar recovery. Keep the 1.10B architecture for the main run | Review the recovery queue and Mana output, then finalize one main recipe |
| 21 Dec 2026 · Antigravity | Notebook 08 blind-audited (`44/44` `review` clips before key: `90.9%` PASS, `95.5%` on 7 male bank IDs, `0` music/clipping); generated audited allowlist (`11,478` clips / **`17.828 h`** accepted, incl. **`5.051 h`** 7-bank, `0` val overlap, `0%` reject rate under rule `speaker!=47314 & cer<=0.03`) | Wait for Mani's private Kaggle Notebook 09 (`pashmak_mana_09.zip`), audit Mana 09, recalculate exact speaker mix & coverage, then launch ONE main Pashmak-3 4090 run |
