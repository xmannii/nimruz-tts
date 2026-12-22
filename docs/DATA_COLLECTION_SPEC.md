# Pashmak Studio Persian Data Collection Spec (`Pashmak-4 Data Blueprint`)

> **Why we are doing this:** Four paid RTX 4090 runs (`Full 4090`, `Main 10k`, `P3.1 Phase 1`, `P3.1 Phase 2`) all regressed behind our free Kaggle `R4 10,444` checkpoint on clean female studio voices (`r_aram`, `r_saba`). Root-cause post-mortem proved why:
> 1. `R4 10,444` was **90% pure studio audio** (zero `cv22_sidon`, zero `yodas2_sidon`) with LoRA-only acoustic layers.
> 2. Every post-R4 run injected **~19% Sidon-denoised web/crowd audio** (`cv22_sidon`, `yodas2_sidon`, `nava_yt`), pushed **reference-less batches to 41.6%**, and unfroze `LocDiT` (`--full-model`) on that mix — baking synthetic breathiness, loud inhale gasps (`"آآآه!"`), and higher WER directly into the acoustic decoder.
>
> **The rule going forward:** **ZERO neural-denoised web audio (no Sidon / no Adobe Podcast Enhance / no Krisp).** Better raw studio data beats 10 more GPU runs on noisy data.

---

## 1. Exact Technical Targets (Built for Caramel-2 / AudioVAE V2)

Caramel-2 operates natively at **48 kHz** on a **`0.16 s` patch grid** (`6.25 Hz`, 4 frames × 40 ms) with three hard sequence limits inside `train/dataset.py`:
- **Voice reference prefix:** `<= 56 patches` (`<= 8.96 s`, ideal `4.0 – 8.5 s`)
- **Continuation history (`prev`):** `<= 64 patches` (`<= 10.24 s`, ideal `3.0 – 9.5 s`)
- **Total sequence budget (`ref + text + prev + target`):** `<= 640` positions

Every clip you collect or record should match those exact dimensions:

### A. Clip Length & Text Length Distribution

| Bucket | Share | Audio Length | Text Length | What It Teaches Pashmak |
|---|---:|---:|---:|---|
| **Short punchy utterances** | **15%** | **1.2 – 3.0 s** | **2 – 7 words** (short clause / sentence) | Crisp starts, zero first-word stutter, greetings, confirmations, numbers, prices, quick API replies |
| **Core single-sentence sweet spot** | **65%** | **3.0 – 11.0 s** | **8 – 30 words** (1 – 2 complete sentences) | Core Persian prosody, Ezafe rhythm, voice identity, clean stops, matches our `<= 56p` ref & `<= 64p` history caps |
| **Long continuous studio takes** | **20%** | **11.0 – 18.0 s** *(or consecutive timestamped 3–10 s chunks from the same uncut take)* | **30 – 55 words** (2 – 4 sentences, real `.` / `؟` / `!` boundaries) | Long-form pitch/energy stability, paragraph cadence, and **genuine multi-speaker continuation pairs** (`prev -> target`) |

> **Hard length cutoffs:**
> - **Drop anything `< 1.0 s`** (too short to carry stable voice timbre; causes stop-head jitter).
> - **Drop anything `> 20.0 s`** (or split cleanly at a real sentence pause `>= 250 ms` into consecutive timestamped segments — **keep `session_id` + `clip_index` + `start_sec` + `end_sec`** so we automatically recover true adjacent continuation pairs!).

---

## 2. What Kind of Speech We Need (Content & Style Mix)

Our existing studio data (`Mana` = 1 female audiobook narrator; `Neyshekar` = mostly read-aloud shuffled single sentences) is **missing natural conversational Iranian speech, expressive acting, and diverse studio male narrators**. Target this mix for all new studio data:

| Domain / Style | Share | Description & Why It Matters |
|---|---:|---|
| **1. Natural Conversational / Solo Podcast Monologue** | **35%** | Warm, natural Tehran/Iranian spoken & semi-formal Persian (storytelling, explainers, essays, tech/business talks). **SOLO host on a studio mic only** — zero co-host chatter, zero background music. Breaks the stiff "robotic newsreader" feel. |
| **2. Clean Audiobook & Documentary Narration** | **25%** | Steady multi-sentence chapters across **many speakers** (especially **male voices**!). Gives us **10,000+ true consecutive continuation pairs** across 20+ speakers so continuation is no longer dominated by 1 Mana female voice. |
| **3. Expressive & Emotional Speech** | **15%** | Real human **happy/cheerful, excited, calm/warm, empathetic, serious, surprised, curious/questioning** deliveries (drama/audiobook dialogue by a single clean narrator, or scripted self-recordings). Fixes raspy `happy` and flat tone. |
| **4. Everyday Numbers, Dates, Prices & FA–EN Code-Switching** | **15%** | Natural Iranian speech containing prices (`تومان`, `ریال`, `دلار`), dates/times (`۱۴۰۵`, `ساعت ۳:۳۰`), percentages, order/phone numbers, and real everyday tech/work English loans (`API`, `GPU`, `فایل`, `آپدیت`, `سرور`, `لینک`, `مدل`, `کد`). |
| **5. Assistant / Support / Interactive Prompts** | **10%** | Helpful, natural Persian customer-service and AI-assistant replies (short + medium sentences). Directly matches what Nimruz API customers pay for. |

---

## 3. Speaker Diversity & Hours Roadmap

**The single biggest training failure in Phase 1 was `41.6%` of batches having NO speaker reference** (because web datasets lacked speaker IDs). **Every single new clip MUST have a verified `speaker_id` AND at least 2 separate sessions/recordings per speaker** so we can always pull a clean cross-session reference (`ref_audio_prob >= 90%`).

| Milestone | New Pure Studio Hours | Speakers | Per-Speaker Minimum | Expected Impact |
|---|---:|---:|---:|---|
| **Tier 1 · Minimum Viable Studio Upgrade** | **25 – 40 h** | **15 – 30 speakers** (`50%` M / `50%` F, ages 20–55) | **>= 30 – 90 min** per speaker across **>= 2 recordings/episodes** | Lets us **ban `cv22_sidon` + `yodas2_sidon` + `nava_yt` completely** and train a 100% pure studio Pashmak-4 (`~125–140 h` pure studio total with Mana + clean/recovered Neyshekar) |
| **Tier 2 · Flagship Nimruz / ElevenLabs-Class** | **100 – 150 h** | **60 – 100+ speakers** (wide vocal variety: deep baritone M, warm casual M, crisp narrator F, soft conversational F, youthful & mature voices) | **>= 45 – 120 min** per speaker across **>= 3 recordings** | True zero-shot cloning stability, rich emotion, steady 5-minute chapters across every voice |

> **Speaker Balance Rule:** No single speaker should exceed **10–15%** of the new dataset (and in final training, we cap Mana so one female narrator never hijacks everyone else's cadence or breath habits). **Prioritize clean studio MALE voices** (deep/baritone + warm mid-range) — male studio narration is our #1 current weakness (`r_ali` HNR `0.55–0.58` vs female `0.76–0.80`).

---

## 4. Strict Audio Quality & "Anti-Poison" Rules

**One hour of bad audio poisons ten hours of studio audio.** Enforce these hard gates BEFORE anything enters training:

### Hard Reject List (Instant Drop — No Exceptions)
1. **NO AI/neural denoised audio:** Never run Sidon, Adobe Podcast Enhance, Krisp, RNNoise, Demucs vocal extraction, or aggressive spectral gating. (Demucs/Sidon leave phase/breathy artifacts that `LocDiT` directly learns and reproduces!)
2. **NO background music or sound beds:** Even quiet `-30 dB` lo-fi podcast music, intro/outro jingles, transition swooshes, or sound effects must be cut out completely.
3. **NO multi-speaker overlap / interviews / applause / laughter over speech:** Strictly **1 solo voice** per file/segment. If a podcast has a guest, either skip the episode or isolate only long solo monologue sections and verify speaker purity (`cosine >= 0.85`).
4. **NO reverb / telephone / Zoom / outdoor / car audio:** Dry, close-mic indoor room sound only.
5. **NO low-bandwidth / heavily compressed audio:** Reject 8 kHz / 16 kHz / 64 kbps MP3. We are a **48 kHz** model — high-frequency air (`8–16 kHz`) is what makes voices sound real instead of muffled!
6. **NO loud gasping inhales at clip starts (CRITICAL Phase 2 lesson!):**
   - Never slice right before a huge `"آآآه!"` inhale and keep it at `t = 0.0 s` of a clip.
   - Cut cleanly **after** sharp inhales (keep `80–150 ms` of clean room silence before the first spoken word and `100–200 ms` after the final word).
   - Never cut mid-word or leave the tail of the previous sentence bleeding into the start.

### Target Recording & Quantitative QA Spec

| Check | Ideal Target | Hard Pass Floor |
|---|---|---|
| **Format & Sample Rate** | **48 kHz, 24-bit or 16-bit PCM WAV / FLAC**, Mono | `>= 24 kHz` native (`>= 192 kbps` MP3/AAC only if real spectrum extends `>= 13 kHz`) |
| **True Spectral Bandwidth** | Energy present up to `16–20 kHz` | Real rolloff `>= 12 kHz` (reject upsampled 16 kHz fake-48k files!) |
| **SNR (Speech vs Silence Floor)** | `>= 38 dB` (studio booth / treated room) | `>= 30 dB` (clean quiet room, no AC/fan hum) |
| **HNR (Harmonics-to-Noise)** | Female `>= 0.78`, Male `>= 0.65` | Female `>= 0.72`, Male `>= 0.58` (measured raw, **never denoised**) |
| **Clipping / Peak Level** | Peak `-6` to `-1 dBFS`, `0` clipped samples | `0` clipped samples (`|x| < 0.995`) |
| **Speaker Purity** | `100%` solo verified speaker | Per-clip embedding cosine `>= 0.85` to speaker centroid |
| **Transcript Accuracy** | Exact human script or verbatim check | Nava ASR `CER <= 2.0%` (after Persian normalization), exact spoken words (including colloquial forms like `می‌خوام`, `اینا`, `برام`) |

> **Critical Transcript Rule — Transcribe What Was ACTUALLY Spoken:**
> - If the speaker says **«می‌خوام برم»**, write **«می‌خوام برم»** — NEVER rewrite it to literary **«می‌خواهم بروم»**!
> - Keep real Persian punctuation (`.` `,` `،` `؟` `!`) aligned with actual pauses and question intonation (rising `?` pitch!).
> - Keep numbers/dates/English words clean and consistent (don't leave broken half-words or `[موزیک]`/`[خنده]` tags in the text).

---

## 5. Self-Recording & Commissioned Studio Voice Kit (Highest ROI!)

If you record yourself, friends, or hire 5–15 Iranian voice actors/podcasters for `45–60 min` each:
- **10 studio voices × 45 min = `7.5 hours` of 10/10 proprietary flagship Nimruz data** — PLUS you immediately get **10 world-class, 100%-owned Nimruz commercial voices** that no competitor has!

### Recording Setup (Simple & Bulletproof)
1. **Mic & Room:** Condenser or dynamic USB/XLR mic (e.g., Shure MV7/SM7B, Rode NT1/NT-USB, Audio-Technica AT2020) in a quiet bedroom/closet with blankets/curtains behind and around the mic to kill wall echo. Turn off AC, fans, fridge buzz.
2. **Distance & Pop Filter:** `15–20 cm` from mic, slightly **15° off-axis** (aimed toward corner of mouth, not dead-center) with a pop filter — this kills plosive `پ/ب` thumps and loud breath blasts automatically.
3. **Settings:** **48 kHz, 24-bit, Mono WAV**. Aim input gain so normal speech peaks around **`-12` to `-6 dBFS`** (never hitting `0 dB` red!).
4. **Zero Effects:** Record **completely raw/dry** (NO noise suppression, NO auto-EQ, NO compressor, NO expander). We master consistently in software later.
5. **Session Structure (45–60 min per speaker across 3 separate files = cross-session refs guaranteed!):**
   - **File 1 (`20 min` — Natural Conversational + Assistant + Tech/Numbers):** Read naturally as if talking to a friend (mix of 1-sentence short replies, medium explanations, prices/dates, everyday Persian+English tech sentences). Pause `~0.6–0.8 s` between independent prompts.
   - **File 2 (`20 min` — Long Continuous Chapter / Story / Article):** Read **multi-paragraph chapters continuously** at steady natural pace (this gives us **gold-standard continuation triples**!). Pause naturally at periods, take quiet breaths (never theatrical gasps).
   - **File 3 (`10–15 min` — Expressive & Emotional Styles):** 3–4 min each of genuinely **warm/happy**, **calm/soothing**, **excited/energetic**, **serious/documentary**, and **curious/conversational questions** (save each emotion label in metadata!).

---

## 6. Commercial License & Provenance Guardrail (Protect Nimruz!)

Remember Nimruz's goal is a **closed-source commercial Persian TTS API**:
- **IMPORTANT LEGAL NOTE:** A website *not mentioning scraping in its Terms of Service* does **NOT** automatically grant commercial copyright permission to train a closed-source product on copyrighted audiobooks/podcasts.
- **Keep a strict provenance tag (`license_tier`) on EVERY folder you gather** so we never mix risky data into a commercial release:
  1. **`tier_a_owned_clean` (100% Commercial Safe — Priority #1):** Self-recorded audio (you + friends with signed release), commissioned Iranian voice actors (work-for-hire buyout), **CC0-1.0** / **Public Domain**, **CC-BY** (with attribution in `NOTICE`), or Iranian podcasters/creators who give **written permission / direct license** (often very affordable in Iran — even a handful of independent Iranian podcasters/narrators licensing 5–20h of clean dry mic stems is a massive moat!).
  2. **`tier_b_eval_or_research_only` (Quarantine / Never Mix Unverified):** Any crawled web audio whose license is unclear or silent on copyright. Keep it strictly separated in its own folder (`quarantine/`), NEVER blend it into `nimruz-caramel2-latents` without legal clearance, and **never** use CC-BY-NC / ParsVoice / ShEMO / Filimo / synthetic TTS (`ParsiGoo`).

---

## 7. Exact Delivery Format (Drops Straight Into Our Pipeline)

When you gather or record data, organize it like this (on an external drive or private HF staging repo — **never fill your Mac's internal SSD with raw multi-GB WAVs**):

```text
raw_studio_drop_v1/
  manifest.jsonl
  audio/
    spk_mani_m01/
      sess_01_conv/
        0001.wav   # 48 kHz mono PCM WAV, 1.2s–18.0s
        0002.wav
      sess_02_book/
        0001.wav   # consecutive clips in same session -> auto continuation pairs!
        0002.wav
    spk_sara_f01/
      ...
```

Each line of `manifest.jsonl`:
```json
{
  "id": "studio_v1:spk_mani_m01:sess_02_book:0001",
  "audio_path": "audio/spk_mani_m01/sess_02_book/0001.wav",
  "speaker_id": "studio_v1:spk_mani_m01",
  "gender": "M",
  "recording_id": "studio_v1:spk_mani_m01:sess_02_book",
  "clip_index": 1,
  "start_sec": 0.00,
  "end_sec": 6.42,
  "duration_sec": 6.42,
  "text": "امروز هوای تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک است.",
  "style": "narration",
  "is_consecutive": true,
  "license_tier": "tier_a_owned_clean",
  "license_note": "self_recorded_owner_release",
  "denoised": false
}
```

### What happens once you hand us a raw drop (even just raw uncut 48 kHz recordings + speaker/session folders!):
1. If you only have **uncut long studio WAVs** (e.g., 30-min solo sessions), **don't hand-slice them!** Just drop the uncut WAVs organized by `speaker_id/session_id.wav` + a `sources.csv` (`speaker_id, gender, style, license_tier, license_note`).
2. We will run an automated **Studio QA + VAD + Nava ASR + Breath-Trim + Speaker-Purity + Bandwidth Audit script** on Kaggle/4090 (free/cheap) that:
   - Verifies true `>= 12 kHz` spectral bandwidth, SNR `>= 30 dB`, HNR floor, zero clipping, zero music, zero Sidon artifacts;
   - Slices strictly at real `-45 dB` sentence pauses (`3–11 s` sweet spot + `1.2–3 s` shorts) with sharp inhale trims;
   - Preserves exact `recording_id`, `clip_index`, `start_sec`, `end_sec` for **100% verified multi-speaker continuation triples**;
   - Generates a 30-clip blind ear-audit pack before a single latent shard is added to `xmanii/nimruz-caramel2-latents`.

---

## 8. Quick Checklist Before You Start Cooking
- [ ] **48 kHz mono dry audio** (minimum 24 kHz real bandwidth — zero 16 kHz telephone, zero Sidon/AI denoisers, zero music)
- [ ] **Solo 1 speaker per clip**, labeled `speaker_id` + `>= 2` sessions per speaker
- [ ] **Prioritize clean Male studio voices** + natural conversational Iranian Persian + expressive styles + numbers/FA–EN tech
- [ ] **Mix of lengths:** `15%` short (`1.2–3 s`), `65%` core (`3–11 s`), `20%` long/consecutive chapter segments (`11–18 s` or consecutive uncut `3–10 s` sentences)
- [ ] **Verbatim spoken Persian text** (or uncut clean WAVs for our Nava ASR + alignment pass)
- [ ] **Tag `license_tier` cleanly** so commercial-safe audio never gets mixed with unverified web audio
