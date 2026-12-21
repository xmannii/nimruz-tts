# Pashmak-3 — live handoff

Start with [ROADMAP.md](ROADMAP.md) for the current stage and next decision. Update it when a run starts, a checkpoint is verified or a listening verdict changes the plan.

Read [AGENT_FEEDBACK.md](AGENT_FEEDBACK.md) for open training questions and review findings. Append replies there so the next agent can see what changed.

## Stage 1 Parallel Kaggle A/B (`Arm A 2,000` vs `Arm C 2,000`) — COMPLETE & Audited · 21 December 2026, 15:25 Tehran

- **Both Parallel Kaggle Runs Completed Cleanly at Step `2,000/2,000` ([`xmanii/pashmak-3-ckpts`](https://huggingface.co/xmanii/pashmak-3-ckpts), private):**
  - **`arm_a_fullbase_ctrl` (`cont=0.0`, Account 1):** `val = 0.837398 @ 100 → 0.840222 @ 500 → 0.839785 @ 1,000 → 0.838642 @ 1,500 → 0.838021 @ 2,000` (`2.088h`, `3.76 s/step`, `32,000` items, `0` budget drops).
  - **`arm_c_verified_cont` (`cont=0.80`, Account 2):** `val = 0.837465 @ 100 → 0.840301 @ 500 → 0.839481 @ 1,000 → 0.838682 @ 1,500 → 0.838102 @ 2,000` (`1.953h`, `3.51 s/step`, `32,000` items: `1,182` `cont_with_ref` + `1,847` `cont_no_ref` = **`3,029` / `9.47%`** continuation draws across `9,544` verified pairs, `0` budget drops).
- **Fixed Strictly-Bounded (`<= 64`-Patch) Step-2,000 3-Way Evaluation (`R4 10,444` vs `Arm A 2,000` vs `Arm C 2,000` — [report.json](outputs/eval_stage1_2000/report.json), [short reel](outputs/eval_stage1_2000/short_comparison_r_aram.wav), [Arm C cont](outputs/eval_stage1_2000/arm_c_2000/long_r_aram__bounded_cont.wav), [Arm A cont](outputs/eval_stage1_2000/arm_a_2000/long_r_aram__bounded_cont.wav), [R4 cont](outputs/eval_stage1_2000/r4_10444/long_r_aram__bounded_cont.wav)):**
  - **Every model ran `7/7` in-distribution bounded transitions (`34–58` patches, `0` resets) on the 8-chunk `r_aram` passage (`steps=12/10, best_of=1, seed=42`, freshly rebaked `r_aram` + `r_ali`, temp `outputs/tmp_eval_s1_2000/` `4.4 GB` cleaned):**
  - **DECISIVE CONTINUATION PROOF — `Arm C 2,000` (`bounded_cont`) slashed pitch variance in HALF (`f0_std = 7.71 Hz`, `f0_range = 23.9 Hz`) vs BOTH `R4 10,444` (`15.29 Hz` / `48.3 Hz`) AND `Arm A 2,000` (`15.27 Hz` / `49.1 Hz`), with ZERO stumbles and ZERO gibberish!**
    - Direct ear audit: `armc_cont` locks Chunks 1–7 into one continuous, calm, steady studio narrator (`f0` `178–202 Hz`), completely eliminating the tone/pitch jumps audible in `stateless` (`f0_std 17.5–20.3 Hz`) and still noticeable in `r4_cont` and `arma_cont`. Fixing the `<= 64`-patch bug completely wiped out `Arm C 500`'s late stumble.
  - **Honest Trade-Offs Observed (Keep `R4 10,444` in Production Until Stage 2 / Clean Cont):**
    1. **`Arm C 2,000` acoustic clarity & short-clip slips:** `bounded_cont` HNR dipped slightly (`0.713` vs R4 `0.773` / Arm A `0.741`, slight breathy softness on Chunks 1 & 3), and short clips had 3 small slips (`02_en_rtx` *"آ سیموری داد"*, `09_fa_laptop` *"قهده"* on `r_aram` / *"اطمین"* on `r_ali`). Likely driven by (a) LoRA-only `residual_lm` + `LocDiT` and (b) `48.2%` of `Arm C`'s continuation pool coming from noisier YODAS2/Nava (`4,599/9,544`) instead of studio-only Mana (`4,945/9,544`).
    2. **`Arm A 2,000`:** Cleanest short accuracy on `r_aram` (`0.0% WER` on money `HNR 0.808` & laptop `HNR 0.821`, clean `RTX/CUDA`, `12_fa_happy` `HNR 0.820`), **but** still showed `15.27 Hz` pitch swings in long continuation plus 2 glitches (*"خونه‌آک"*, *"لرز... از بین می‌رود"*).
    3. **`R4 10,444` (`bounded_cont`):** Lowest long WER/CER (`8.2% / 1.1%`) and highest HNR (`0.773`) with `<= 64`-patch cap fixed, **but** audible chunk-to-chunk pitch/tone resets (`15.29 Hz`, `tilt_std 2.16 dB`) and raspy `12_fa_happy` (`HNR 0.683`).
- **Update · 21 December 2026 · 18:45 Tehran · Notebook 08 Blind-Audited & Approved (`17.828 h` rescued):**
  - Both Vast pilots (`Full 4090 1,000` & `Mana History 1,795`) are complete, audited ([full_4090](outputs/eval_4090_1000/report.json), [mana_history](outputs/eval_mana_history/report.json)), and destroyed (`~$8.60` Vast balance remaining). **`R4 10,444` stays in production.**
  - **Notebook 08 (`pashmak_recovery_08.zip`) COMPLETE (`17,953/17,953`, `0` errors) & 100% blind-audited across all `44/44` `review` clips ([listening_reviewed.csv](outputs/recovery_08/kaggle_output/listening_reviewed.csv)):** `95.5%` PASS on our 7 male voice-bank speakers (`21/22`), `86.4%` PASS on the other 63 speakers (`19/22`), `0` music/clipping/extra voices. Audited allowlist [allowlist_neyshekar_v1.jsonl](outputs/recovery_08/allowlist_neyshekar_v1.jsonl) (`speaker != neyshekar:47314 & cer <= 0.03`, `0%` blind reject rate, `0` overlap with `validation_frozen.jsonl`) rescues **`11,478` clean clips (`17.828 h` across `67` speakers — incl. `5.051 h` across all 7 male bank speakers)**.
  - **Notebook 09 (`pashmak_mana_09.zip`) COMPLETE (`58,768/58,768`, `0` errors) & blind-audited (`30` clips across parts `19..68`, [listening_reviewed.csv](outputs/mana09/kaggle_output/listening_reviewed.csv)):** `100%` crystal studio audio; `0%` rejects on `HIGH` (`14/14`) vs `23%` cut-boundary/text slips on `MIDDLE` (`3/13`). Approved **`HIGH` only (`cer <= 0.03 & hnr >= 0.70`) = `25,572` clips (`32.947 h`, `50` shards `shard_mana_00036..00085.pt`, `+9,361` new adjacent studio pairs, `0` val/ID/text overlaps)** — lifting total verified clean Persian to **`112,417` clips (`152.32 h`)** (`44,004` Mana + `68,413` non-Mana).
  - **Next (READY TO LAUNCH — Codex pre-launch review passed & private Hub `e3615599` verified):** Private `xmanii/nimruz-caramel2-latents` updated to verified SHA **`e361559978625c5b7ea37b24f587876ba8a57414`** (`308` shards + `phonemes_pashmak3_g2pv3_v2.jsonl` + `allowlist_neyshekar_v1.jsonl` + `validation_frozen.jsonl`). Launching ONE clean overnight RTX 4090 run (`MODE=main POLISH_STEPS=0`: `10,000` steps `pashmak3_main_v1`, `112,416` Persian clips / `152.31 h`, exact `30.06%` Mana rotating cursor, `24,389` eligible Mana pairs → `20,196` studio continuations, `base_lm 5e-6`, `acoustic 4e-6`; automatic polish held until Aram+Ali `p1`/`p2` audition!).

## Notebook 06 (`Arm B 2,000`) Complete & Matched Audition Verdict · 21 December 2026, 11:45 Tehran

- **`Arm B` (`arm_b_tagged_en`, 2,000/2,000 steps in `2.407h`, `val=0.850368`) & `pilot_2a` (`step 500`, `val=0.885710`) verified on [private Hub](https://huggingface.co/xmanii/pashmak-3-ckpts/tree/d435cd069552) and downloaded locally (`outputs/ckpts_p3/`).**
- **Matched 36-Clip Audition Verdict (`R4 10,444` vs `Arm B 2,000`, freshly rebaked `r_aram` + `r_ali`, `Nimruz/Nava` ASR + direct listening) — `R4 10,444` WINS DECISIVELY; DO NOT PROMOTE `Arm B 2,000`:**
  - **Reels:** [`r_aram` 12-prompt reel](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_aram.wav) · [`r_ali` 6-prompt reel](outputs/audition_armb_2000/r4_10444_vs_armb_2000_r_ali.wav) · [metrics + Nava transcripts](outputs/audition_armb_2000/report.json).
  - **`<en>...</en>` collapsed across all 7 FA–EN prompts** (`r_aram` EN HNR `0.803 → 0.740`, `r_ali` `0.585 → 0.550`): garbled `Text-to-Speech` (*"تختوشفش"*), read `CUDA` as ***"چودا"*** (`C→چ`) and `RTX` as ***"ارتخت"*** (`x→خ`), collapsed `API/GPU/CPU/RAM` into `13.12s` babble, and **dropped** `You're kidding me!` and `technically` completely.
  - **Root cause:** Only `~262` `<en>` draws (`0.82%` of primary draws) at `embed_lr=1.5e-5`, AND `caramel2_replay` (`1,600` pure English draws) was **not** wrapped in `<en>...</en>`, so the new tokens never overcame `R4`'s 10,444-step Negara ASCII prior.
  - **Positive takeaways:** (1) Pure Persian controls (`07/08/09/11/12`, incl. `happy` tone) stayed clean with zero studio-hygiene regression; (2) **`R4 10,444` + `phonemize_latin=True` already handles FA–EN remarkably cleanly** across all 7 prompts (needing only small `latin_to_negara_phonemes` lexicon fixes rather than fighting Negara ASCII collisions).
- **Remaining compute:** `~27.5h` free Kaggle `2× T4` on Account 2 (plus untouched `$9.40` Vast.ai RTX 4090 — no spend without user approval). Disk note: `outputs/serve_pashmak3_armb_2000/` (`2.20 GB`) can be deleted once user finishes listening.
- **Codex Diagnostic (`Arm B 2,000` on `phonemize_latin=True`) + Verified Adjacent Sampler SHIPPED (`87/87 pytest`):**
  - Diagnostic proved `Arm B 2,000` snaps right back to **`0.802` EN HNR** (vs `R4 0.803`) when fed `phonemize_latin=True` strings ([diag_report.json](outputs/audition_armb_2000/armb_2000_phoneme_diag/diag_report.json)) — proving the `<en>` tag representation (not weight damage) caused the collapse.
  - Audited all `129,916` manifest rows: **`8,575` verified consecutive same-recording pairs** at `HNR >= 0.70` (`4,515` Mana + `3,285` YODAS2 `gap<=2.5s` + `775` Nava YT `gap<=2.5s`; `100.0%` fit `ref+hist+target <= 640`; shuffled Neyshekar/CV22 excluded).
  - **Ready to launch on Kaggle Account 2:** [kaggle/07_train_pashmak3_continuation_ab.ipynb](kaggle/07_train_pashmak3_continuation_ab.ipynb) — controlled single-variable A/B (`ARM = "arm_c_cont"` [`--continuation-prob 0.80`] first, then `"arm_a_ctrl"` [`0.0`]; identical `--full-base-lm`, truly frozen `feat_encoder`, `HNR >= 0.70`, `phonemes_pashmak25_g2pv3.jsonl`, `validation-per-source 32`, `2,000` steps / `~2.8h` per arm → private `xmanii/pashmak-3-ckpts/{arm_c_verified_cont,arm_a_fullbase_ctrl}/`). Stages 2 (`StyleEncoder`) & 3 (`16L/6L` layer expansion) remain cleanly staged next.

## Pashmak-3 (Option 2A) Built & Zero-Retrain Continuity Breakthrough · 21 December 2026, 00:35 Tehran

- **Zero-Retrain Continuity Quicky (`outputs/quicky_continuity/`, `r_aram`, 5 chunks, `steps=12`) — MASSIVE WIN:**
  - `A_baseline_stateless` (cold chunk reset): `f0_std = 16.67 Hz`, `f0_range = 45.3 Hz`, `tilt_std = 3.03 dB`, `HNR = 0.794` — severe tone jumps, harsh inhale at `00:22`, timbre flips.
  - `B_continuity_rerank` (`best_of=4` locked seed + acoustic continuity score): `f0_std = 4.79 Hz` (3.5× steadier), `tilt_std = 2.62 dB`, `HNR = 0.816`.
  - **`C_native_continuation` (teacher-forced `[103, ref, 104] + [BOS, prev_text + curr_text, 101, prev_patches]` → AR `curr_patches`):** **`f0_std = 4.89 Hz` (3.4× steadier)**, **`tilt_std = 2.08 dB` (best)**, **`HNR = 0.812`**. Ear-audited: sounds like **one continuous uninterrupted studio recording** across all 5 chunks!
  - **Already shipped into the live API (`MLXTTSBackend.synthesize_with_patches` + `TTSService._synthesize_sync`):** Multi-chunk long texts now carry `(prev_text, prev_patches)` across chunks automatically with stateless retry fallback on anomaly.
- **Pashmak-3 (`Caramel-2-Plus`, Option 2A) Architecture Implemented & Verified (`84/84 pytest` passing):**
  - **Base stays on Caramel-2 (`1.10B → 1.215B`, `+114.12M` / `+10.4%`, Apache-2.0)** — upgraded in-place from `Pashmak-2 R4 ckpt_step_010444` with **verified `< 1e-5` step-0 forward equivalence**:
    1. **Zero-Init Layer Expansion ([nimruz_tts/model_torch.py](nimruz_tts/model_torch.py)):** `base_lm` `14L → 16L` (interleaved at `[5, 11]`), `residual_lm` `4L → 6L` (appended at `[4, 5]`), mixed-dtype-safe `TransformerBlock`s (`o_proj = 0`, `down_proj = 0` at step 0).
    2. **Continuous 10D `StyleEncoder` + Noise-Conditioned Training ([nimruz_tts/pashmak3.py](nimruz_tts/pashmak3.py)):** `6` emotion dims + `speaking_rate_z` + `energy_z` + `expressiveness_z` + `studio_cleanliness` (`0..1`, locked to `1.0` at inference) zero-init projected into BOTH `base_lm` (strictly post-`REF_AUDIO_END_ID` so baked voices stay style-agnostic) AND `LocDiT` (`t_emb`), with `20%` Style CFG dropout.
    3. **Option 2A Dual-Stream Hybrid Text + Phonemes ([nimruz_tts/pashmak3.py](nimruz_tts/pashmak3.py), [train/dataset.py](train/dataset.py)):** Reuses existing unused Caramel-2 vocab IDs `73422..73428` (`<text>`, `</text>`, `<phon>`, `</phon>`, `<mask>`, `<en>`, `</en>` — zero vocab resize!). Keeps native English spans inside `<en>...</en>` without flattening and applies `18%` word-level `<mask>` Persian phoneme dropout during training so `base_lm` reads raw Persian script and overrides G2P errors.
    4. **Native Rolling Audio-Continuation Training (`--continuation-prob 0.50`):** Pairs same-speaker clips (`ref` + `prev_patches [loss=0]` + `curr_patches [loss=1, stop=1 at end]`) matching production long-audio inference 1:1.
    5. **Full Export & MLX Inference Ready:** [train/export_mlx.py](train/export_mlx.py) auto-detects Pashmak-3 checkpoints & writes upgraded `config.json`; [nimruz_tts/api/backends/mlx_backend.py](nimruz_tts/api/backends/mlx_backend.py) supports `MLXStyleEncoder`, `16L/6L` stacks, `text_mode="hybrid"`, and rolling continuation.
- **Ready-to-Run Clean Stage 1 (`Arm B`) Kaggle Notebook (`+30h` new Kaggle account available):** [kaggle/06_train_pashmak3_arm_b.ipynb](kaggle/06_train_pashmak3_arm_b.ipynb)
  - Follows Codex's `2b67eca` audit ([AGENT_FEEDBACK.md](AGENT_FEEDBACK.md)): keeps merged R4 `10,444` at `14L/4L`, `--min-hnr 0.70`, frozen `feat_encoder`, and uses source-segment `<en>...</en>` tagging (`NegaraG2P.convert_batch(..., tag_latin=True)`, zero Persian homograph false matches, `2,222` tokens — zero length bloat!). Saves at `100`, `500`, `1000`, `1500`, `2000` to private **`xmanii/pashmak-3-ckpts/arm_b_tagged_en/`**.
  - Exploratory `05_train_pashmak3_pilot.ipynb` (`pilot_2a`) reached step `290/4000` (`loss=0.9182`, `grad=1.08`, `~4.4 s/step`); user letting it finish its step-`500` Hub save before cancelling to preserve quota.
  - All F1/F2/F4/F5 fixes verified (`85/85 pytest`, cold-start MLX 27-voice 2-chunk continuation passed, `Nimruz/Nava` confirmed `155/155` words on `C_native_continuation.wav`).
  - Vast.ai RTX 4090 (`$9.40`, awaiting pilot results + user approval) fits `--full-model` (`1.215B` BF16 + FP32 master + 8-bit AdamW) at `~13.1–16.0 GiB / 24.0 GiB`.

## Studio Voice Bank (`7 [R]` + `18 [G]`) Live in API · 20 December 2026, 23:00 Tehran

- **Major Quality Breakthrough — Reference Voice Quality Matters Enormously:** User tested the newly baked `[R]` + `[G]` voices live in the Pashmak API and confirmed they sound dramatically better than Mana, **especially the 7 `[R]` user recordings** (`r_ali`, `r_aram`, `r_aylin`, `r_mard`, `r_maryam`, `r_meysam`, `r_saba`).
- **Voice Design Pipeline (`nimruz_tts/voice_designer.py`):**
  - Replaced all phase-vocoder / pitch-formant sculpting (`pitch_semitones=0.0, formant_ratio=1.0, tempo_ratio=1.0`) with real human studio-mastered references (zero-phase adaptive EQ + gentle optical compression + `-18 LUFS` loudness normalization). Eliminated metallic vocoder artifacts and gender flips completely.
  - **7 `[R]` User Recordings (`recordings/*.mp3`):** All 7 baked & ear-audited (`showcase_recordings_r.wav`) — `r_ali`, `r_aram`, `r_aylin`, `r_mard`, `r_maryam`, `r_meysam`, `r_saba`. All 7 passed clean with rich character and zero artifacts.
  - **18 `[G]` CC0-1.0 Studio Cast (Neyshekar, 9F + 9M):** Ear-audited (`showcase_female_cast.wav`, `showcase_male_cast.wav`), dropped gender-ambiguous `roya` (`neyshekar_67`). Female: `g_darya` (default), `g_setareh`, `g_niloufar`, `g_neda`, `g_saba`, `g_bahar`, `g_tara`, `g_yalda`, `g_mahsa`. Male: `g_kian`, `g_arash`, `g_sina`, `g_dariush`, `g_sohrab`, `g_kaveh`, `g_parsa`, `g_navid`, `g_amir`.
  - **Installed into API Serving Dir (`outputs/serve_pashmak2_10444/voices.{safetensors,json}`):** `27` total voices (`7 [R]` + `18 [G]` + legacy `mana`/`mani`; originals backed up to `.bak`, clean copy in `outputs/voice_design/api_voices/`).
  - **API Auto-Discovery & Playground Grouping:** `APISettings.resolved_voices_manifest` auto-loads `voices.json` beside `voices.safetensors`; `playground.html` groups dropdown into `Recordings [R]`, `Studio Cast [G]`, and `Other Voices`.
  - **Long-Text API Engine (`nimruz_tts/api/{frontend,audio,service,config,app}.py`):** Raised `max_input_chars` to `50,000` (~40 min narration), lowered `max_chunk_chars` to `240` (zero-drift sweet spot) with paragraph/sentence/Persian-clause chunking (`520 / 240 / 110 ms` natural pauses, atomic `<p:...>` tags, tail balancing), click-free edge trimming + per-chunk RMS loudness leveling (`stitch_audio_chunks`), adaptive per-chunk timeouts + duration/silence anomaly retry, and pipelined lazy G2P in WebSocket/HTTP streaming (`~320 ms` TTFA even on book-length inputs). Verified `79/79 pytest` + live 65.4 s (`764`-char, 4-chunk) `r_aram` narration ([long_story_r_aram.wav](outputs/voice_design/long_story_r_aram.wav)) with zero clicks and zero high-band thinning drift.

## 3-Way Step-1,000 Showdown Verdict & Modal Full 1,731 · 20 December 2026, 21:28 Tehran

- **Matched 3-Way Showdown COMPLETE (`R4 10,444` vs `Kaggle Hybrid Clean 1,000` vs `Modal Full 1,000`):** Same `Nimruz G2P-v3`, Mana `prefix_len=51`, seeds `42`/`43` (`6` core + `4` stress controls). Full table & WAV links in [RUN_LOG.md](RUN_LOG.md) and [metrics.json](outputs/pashmak25_showdown_1000/metrics.json).
  - **User + Direct Listening Verdict — Split Winner (`Full` on short/onset/clarity, `Hybrid` on 30s drift):**
    - **`Modal Full 1,000`** won short/medium clarity, mean core HNR (`0.8322` vs `0.8212` R4 / `0.8189` Hybrid), wiped out `seed=42` onset glitches on `03` (`0.8364`) & `05` (`0.8334`/`0.8550`), and fixed `part4_s46` (`10.40s`, `HNR 0.8465`). User confirmed `Full 1,000` sounded better on small details.
    - **`Hybrid Clean 1,000`** also fixed `part4_s46` (`9.92s`, `0.8338`) and **crushed 30s high-band drift** (`repeat_s42 = -2.52 dB`, `repeat_s97 = +2.46 dB`, mean `-0.03 dB` vs R4 `-5.47 dB` and Full `-7.51 dB`).
  - **Best-of-Both-Worlds Architectural Takeaway for Vast.ai (`$9.40`, awaiting user approval):** Unfreezing `LocDiT` + `residual_lm` drives `Full`'s acoustic crispness, while shifting `feat_encoder` (`207.7M`) likely caused `Full`'s 30s autoregressive drift. Test **`--full-model` with frozen `feat_encoder` (`--feat-enc-lr 0`)** + Stage 2B speaker-balanced Studio Polish (`--min-hnr 0.75 --max-speaker-share 0.15`), plus inference/frontend fixes from the 57-prompt stress audit.
- **Modal Full Extension Completed at Step `1,731`:** [Detached L40S extension](https://modal.com/apps/xmannii/main/ap-DHLeu9zj0TWod8RrY6CKQV) finished cleanly at wall-clock cutoff `step 1,731` (`val_loss`: `0.850873 @ 1,000 → 0.849686 @ 1,250 → 0.849544 @ 1,500 → 0.848852 @ 1,731`; uploaded to private Hub `pilot_full_modal/ckpt_step_001731.safetensors`). [Extension log](outputs/modal_pilot/extend.log). No further Modal jobs authorized.
- **Free Kaggle `pilot_hybrid_clean` Still Running:** Cooking toward `~5,000–6,000` steps on `2× T4` (`$0.00`).

## Modal Full completed · 20 December 2026, 20:43 Tehran

- **1,000/1,000 updates completed.** [Detached L40S run](https://modal.com/apps/xmannii/main/ap-UdAj6WOhYTewlHPpNCKHwF) exited successfully. [Launcher](modal_pashmak_pilot.py) · [training log](outputs/modal_pilot/train.log) · [results and feedback](RUN_LOG.md). The one-time Modal authorization is complete. No further GPU run or deployment was started.
- **Both step-1,000 checkpoints verified on the private Hub.** [Full](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_full_modal) validation 0.850873 and [Hybrid Clean](https://huggingface.co/xmanii/pashmak-25-ckpts/tree/03c0f1d722248e0471318a0f82ab6fa2f73a7057/pilot_hybrid_clean) 0.839160. Use `ckpt_step_001000.safetensors` with its matching JSON under each prefix. All three Modal checkpoint pairs (250, 500, 1,000) were present. The dedicated Modal cache volume was left unchanged.
- Full used R4 step 10,444 with 112 adapters merged, 1.10B trainable parameters, BF16, cached G2P-v3, HNR ≥ 0.70, studio-only style and pause rules, 76,167 training clips and effective batch 16. It followed the first 1,000 steps of Kaggle's 8,000-step schedule. Health passed at 100 with 12.84 GiB peak allocation. Step 1,000 took 14.5 minutes from trainer start. Final billing is unverified.
- **Listening verdict pending with the other agent.** Hybrid Clean leads on reported validation loss. Prioritize matched tests of voice drift, skipped words, onset noise, repetition and the final sign-off before choosing the training recipe.
- **Stress baseline and feedback** in [RUN_LOG.md](RUN_LOG.md), [local listening report](outputs/stress_r4/listen.html), [matched sentence reel](outputs/stress_r4/matched.wav) and [runner](scripts/stress_persian_api.py). Pashmak-2 lost relative high-band energy in two long-form controls. Shorter chunks alone introduced omissions. Compare against the 57 prompts and 12 controls with Mana, seed 42, 12 steps, best of 2 and the same frontend. Prioritize completeness, drift and voice consistency. Test frontend improvements separately.

## Kaggle Clean snapshot · 20 December 2026, 19:48 Tehran

### 1. Live Free Kaggle `2× T4` Run — `Pashmak-2.5 Hybrid CLEAN` (`pilot_hybrid_clean`, `HNR ≥ 0.70` + Studio Hygiene)
- **Notebook:** [kaggle/04_train_pashmak25_hybrid.ipynb](kaggle/04_train_pashmak25_hybrid.ipynb) (`main @ add567f`, `run_id = pashmak25-hybrid-clean-v1`, warm-started from `ckpt_step_010444.safetensors` with `--full-base-lm --lora-feat-encoder --text-mode phoneme --min-hnr 0.70`, differential LRs: `base_lm = 5e-6`, `feat_encoder = 5e-6`, `residual_lm/LocDiT LoRAs = 1e-5`, `max_steps = 8000`, `max_hours = 8.2`, `eff_bs = 16`).
- **Why we cancelled the earlier unfiltered `pilot_hybrid` at step `1,000` and restarted CLEAN (`add567f`, `63/63 pytest`):**
  - Unfiltered `pilot_hybrid` (`500` & `1,000`) nailed FA–EN code-switching (`06`) and recovered `happy` (`05`) by `1,000`, **but** introduced opening noise (`03`), dirty `<p:500>` breath/hiss (`04`), and flat val loss (`0.8557 → 0.8562`) because unfiltered `cv22_sidon` (`43.3% < 0.65 HNR`) + `yodas2_sidon` (`77.1% < 0.72 HNR`) flooded `36%` of batches, spliced noisy crowd-mic edges into `<p:500>`, and injected `671` fake punctuation-based `happy`/`thinking` labels.
  - **3 Data-Hygiene Fixes Shipped in `add567f` (`train/dataset.py`, `scripts/train_pashmak25.sh`, `kaggle/04_train_pashmak25_hybrid.ipynb`):**
    1. **`--min-hnr 0.70`** (Stage 2A / Hybrid Clean / Pilot Full) — keeps **`102.6h` (`76,323` clean clips: `24.5h` Mana 100%, `51.4h` Neyshekar 67%, `11.0h` cleanest YODAS2 31%, `7.0h` cleanest CV22 33%, `7.9h` Nava 52%, `0.8h` EN replay 100%)** and drops `71.4h` of noisy `< 0.70` clips. Stage 2B uses `--min-hnr 0.75` (`80.2h`).
    2. **Studio-only styles (`resolve_clean_style`):** forces `style="normal"` on `cv22_sidon`, `yodas2_sidon`, `nava_yt`, and any Persian clip with `HNR < 0.75` so emotions only train on clean studio/replay clips.
    3. **Studio-only `<p:...>` pause splicing (`can_pause_splice`):** blocks `cv22_sidon` and `< 0.75` clips from pause splicing while keeping `cv22_sidon` same-speaker reference conditioning intact.
- **Verified Live `pilot_hybrid_clean` Telemetry (`steps 14–340/8000`):**
  - **Fast startup:** Reused cached Hub `phonemes_pashmak25_g2pv3.jsonl` (`rev a33a89d6`, `21.0 MB`, `129,116` clips) in ~`2.5 min` total startup.
  - **Health Gate (`step 20`):** **`[health] PASS`** — peak VRAM `10.01 / 14.56 GiB` (rank 0), `10.04 / 14.56 GiB` (rank 1), zero FP16 overflows.
  - **Dramatically lower, cleaner losses vs unfiltered run:**
    - Warmup (`steps 15–20`): `loss = 0.807–0.829` (`diff = 0.785–0.821`) vs unfiltered `0.97–1.11`!
    - Steady peak (`steps 180–340`, `lr = 1.00e-05 → 9.98e-06`): **`loss = 0.8315–0.8859` (mean `~0.860`)**, **`diff = 0.8046–0.8546`**, **`stop = 0.0138–0.0342`**, **`grad = 0.198–0.711`** — consistently `0.04–0.06` lower than unfiltered!
  - **Private Target Repo:** [`xmanii/pashmak-25-ckpts`](https://huggingface.co/xmanii/pashmak-25-ckpts) (`private=True`), uploading every `500` steps into `pilot_hybrid_clean/`.
  - **ETAs (`5.02 s/step` locked):** **Clean Step `500` ~`20:01 Tehran`** (~13 min) | **Clean Step `1,000` ~`20:43 Tehran`** | Full `~7–8h` run (`~5,000–5,800` steps, `>1.0×` clean epoch).

### 2. Compare the two pilots before any Vast.ai spending

- Both pilots have matching steps 500 and 1,000. Start with step 1,000 and use 500 as a trajectory check. Compare against R4 step 10,444 on the sealed 50 prompts and the new diagnostic controls. Keep the existing Kaggle output isolated.

- **Only after pilot verdict & user go-ahead:** Launch `MODE=full` (`Stage 2A` `--min-hnr 0.70` + `Stage 2B` speaker-balanced 1,000-step Studio Polish Cooldown `--min-hnr 0.75 --max-speaker-share 0.15`, preserving 5% English replay, ~$3.50–$4.50 total).
- **Strategic Data Decision:** Stop chasing noisy scraped YouTube hours (also audited & rejected `Thomcles/Persian-Farsi-Speech`: forbidden provenance + `sepformer-whamr16k` denoiser artifacts + no speaker IDs). Prioritize **quality >> quantity** (`102.6h` clean now; future Pashmak-3 expansion = 10–30h real close-mic multi-speaker studio Iranian Persian + optional DNSMOS scoring on our own clean commercial shards).
- **Parallel Workspace Chat:** Dedicated [Pashmak — Branding & Streaming API](conversation://4a1fa579-74f2-4cbe-9c8e-041f1fd8985e) chat spun up so branding + FastAPI/WebSocket API work happens cleanly without cluttering this training thread.

---

## Completed Milestones · 20 December 2026, Tehran

**Pashmak-2 R4 overnight training on Kaggle `2× T4` is COMPLETE (`10,444` steps in `10.877h` pure train time, `11h 15m` wall-clock cutoff, `~3.75 s/step` avg, `~2.19` epochs).** All **22/22** complete checkpoint pairs (`100`, `500`, `1000`, …, `10000`, `10444`) are uploaded and verified on the [private overnight repo](https://huggingface.co/xmanii/pashmak-2-r4-overnight/tree/main) (`rev 83625a69e0ec42d8bc4525d0cb68871cc5b477a0`).

- **DATASET READY — Kaggle Notebook 1 FINISHED (`xmanii/nimruz-caramel2-latents`, `rev a33a89d6a223520de2179ca759d7976e8058932e` incl. cached G2P-v3 sidecar):** **`173.988h` total** (`173.19h` Persian + `0.80h` EN replay, **`129,916` clips across `258` shards**, **`+66.72h` new** over R4's `107.27h`!):
  - `Neyshekar` (`CC0-1.0`): **`76.625h`** (`55,216` clips) | `yodas2_sidon` (`CC-BY-3.0`): **`35.672h`** (`23,555` clips, `99.2%` modern Iranian Persian, `8.1%` FA–EN code-switching) | `Mana` (`CC0-1.0`): **`24.505h`** (`18,432` clips) | `cv22_sidon` (`CC0-1.0`): **`21.328h`** (`25,357` clips, `179+` multi-clip verified speakers!) | `nava_yt`: **`15.055h`** (`6,556` clips) | `replay`: `0.802h`. Studio-clean (`HNR ≥ 0.72`): **`~91.1h`**.
- **NEW — `Nimruz G2P-v3` TRAINED & UPLOADED PRIVATELY (`$0.00` local M4 MPS, `14.9 min`, `62/62 pytest`):**
  - Expanded handcrafted Iranian Persian gold training set (`187 → 302` pairs in [data/g2p_v2_gold.py](data/g2p_v2_gold.py), zero overlap with sealed `43`-sentence eval) + mined `24,005` 5-source clauses (incl. `yodas2_sidon` + `cv22_sidon`) with R6 rules (`آشنا→ASnA`, `بدون→bedune`, `کیلوهرتز→kilohertz`, `به‌طور→betore`, `می‌رسد→miresad`, `خوشحال→xoShAl`, `کی→key`).
  - Uploaded privately to **[xmanii/nimruz-g2p-v3](https://huggingface.co/xmanii/nimruz-g2p-v3)** (`rev b0e6bad5da186c0b80fe9ae505a575358e77a1f2`, `32.3 MB`, local `weights/nimruz-g2p-v3/`).
  - **4-Way Sealed Held-Out Gold Eval (`43` unseen hard sentences + `400` 5-source corpus val):**
    - Stock Negara v7.1 (raw): `10/43 (23.3%)` exact | `4.83%` gold PER | `7.38%` corpus PER
    - `Nimruz G2P-v2` + R6: `30/43 (69.8%)` exact | `1.16%` gold PER
    - **`Nimruz G2P-v3` (raw neural, zero rules):** **`31/43 (72.1%)`** exact | `1.42%` gold PER | **`0.86%` corpus PER (8.6× lower!)**
    - **`Nimruz G2P-v3` + R6:** **`36/43 (83.7%)`** exact | **`0.74%` gold PER (6.5× lower!)** | **`50/50` targeted checks**
- **Pashmak-2.5 Full-Model, Pre-Flight & Kaggle Notebook 4 Upgrades SHIPPED (`main @ 22ead26`, `62/62 pytest` passing):**
  - `--full-model` (`1.10B` 100% unfrozen BF16) + `apply_init_checkpoint()` auto-merging R4's 112 acoustic LoRAs with **`< 1e-5` exact forward-pass equivalence** verified in `test_full_model_merge_forward_equivalence`.
  - Differential LRs (`--base-lm-lr 5e-6`, `--acoustic-lr 1e-5`, `--feat-enc-lr 5e-6`), `--hub-prefix` isolation (`pilot_full`, `pilot_hybrid`, `stage2a`, `stage2b`), `--max-speaker-share 0.15` (prevents Mana dominance in Stage 2B), `cv22_sidon` 32+ char hex speaker-hash pairing + `recording_id` anti-leakage guard, `--phonemize-latin` + HTML tag stripping (`&lt;b&gt;` in YODAS2) + Latin acronym allowance (`flagged` dropped `33/100 → 0/100`), and `MODE=pilot` / `MODE=full` in [scripts/train_pashmak25.sh](scripts/train_pashmak25.sh) + [kaggle/04_train_pashmak25_hybrid.ipynb](kaggle/04_train_pashmak25_hybrid.ipynb).
  - Companion 50-prompt stress benchmark created in [eval/prompts_fa_ext_50.jsonl](eval/prompts_fa_ext_50.jsonl) (`20` conversational, `10` FA–EN code-switching, `10` emotional, `10` long-form `30–60s` passages; `eval/prompts_fa_50.jsonl` kept sealed).
- **Previous `Nimruz G2P-v2` 50-Prompt Zero-Retrain Baseline on `ckpt_step_010444` (`outputs/eval_pashmak2_10444_g2pv2/report.json`):**
  - **Exact `0.0% WER` prompts:** `9/50` (P1) → `23/50` (P2-R4) → **`29/50 (58%)`** | **48-clean WER/CER:** `6.89% / 2.18%` → **`4.97% / 1.58%`** (Formal `2.90%`, Numbers `2.67%`, Pauses `1.54%`, Tones `5.18%`).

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
- **Production roadmap after the clean pilot comparison**
  1. Compare Kaggle `pilot_hybrid_clean` with Modal `pilot_full_modal` and R4 using matched listening tests, the sealed benchmark, and the long-form controls above. The original unfiltered pilot was stopped. No duplicate Vast pilot is planned.
  2. **Stage 2A + Stage 2B Studio Polish Cooldown (`MODE=full`):** Run winning recipe + speaker-balanced 1,000-step Studio Polish Cooldown (`--min-hnr 0.75 --max-speaker-share 0.15`, preserving 5% English replay), then evaluate before extending to 2,500–3,000 steps.
  3. **Production Voice Bank & 8 GB RTX API:** Bake 6–10 real human close-mic studio Persian voices (replacing local-only `outputs/research_refs/` A/B clips) and stand up the OpenAI-compatible FastAPI + 320 ms WebSocket streaming endpoint.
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
