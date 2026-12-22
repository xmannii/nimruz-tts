# Nimruz G2P-v4 proposal

22 December 2026 · Codex for Mani and NEON · Design for review

**Reuse v3's existing encoder and train one small Ezafe classifier.** Keep the current Pashmak input format. No general-purpose LLM in serving or data preparation. Start with one measurable decision before adding other tasks.

## What v3 can see

I counted the [local training rows](../outputs/g2p_v3_data/train.jsonl) and inspected the [data builder](../data/build_g2p_v2_data.py#L55). The saved [ByT5 model](../weights/nimruz-g2p-v3/config.json) has two encoder and two decoder layers and 8,067,456 stored parameters. It already reads context inside a Persian span.

- Of 24,005 rows, 20,381 were machine-labeled. The remaining rows repeat 302 distinct hand-written examples 12 times each. Only 10 distinct examples carry the explicit Ezafe category. Other sentences also contain Ezafe.
- No training input contains a Latin letter. One contains digits, and its label renders `کووید-19` as `kovid yek`. Treat prior predictions as suggestions. The [serving path](../nimruz_tts/g2p_negara.py#L615) splits Persian, Latin and punctuation before neural pronunciation, then [rejoins](../nimruz_tts/g2p_negara.py#L397) with spaces. A better Persian-only decoder would still miss some boundaries.
- The 43 curated validation cases influence [epoch selection](../train/train_g2p_v2.py#L156). Keep them as regression tests. A fresh blind test is needed for release claims.
- The [hand-corrected A/B](../scripts/eval_hand_g2p_ab.py#L34) changed vowels, word joins, punctuation and number readings together. Mani preferred the result. It establishes a useful direction without identifying an 80/20 split or showing a fix for continuation drift.

## First experiment

In the five edited sentences of the first Persian passage, six of nine changed phoneme words differ only by adding or removing `e` or `ye` after ignoring punctuation. One of those words also acquired a comma. This motivates an isolated Ezafe test. The other three edits concern the pronunciations of شگفت‌انگیزی, برسد and چالش‌های. Keep those and the pauses fixed for this comparison.

1. Freeze v3. Use the existing 512-dimensional encoder states at each word boundary. Pool the bytes of the word and its neighbor using the tokenizer's actual input positions. For each boundary, compare a pair of approved readings with and without Ezafe. If word alignment fails or the base form is uncertain, keep the existing output. Never strip every final `e`.
2. Try a single two-layer classifier with 1,024 inputs, 32 hidden units and two outputs. That adds 32,866 trainable parameters, about 128 KiB in FP32. Reuse the encoder output for decoding. This is a proposed size, with latency and quality still to measure. No second encoder pass or new service.
3. Learn from reviewed contrasts. Consider «این خانه بزرگ است» and «این خانه بزرگ فروخته شد». The visible words «خانه بزرگ» are identical. The second sentence calls for «خانه‌ی بزرگ». Hard cases like this require evidence from the rest of the clause. Group by word and sentence family before splitting and include consonant-final nouns, spoken forms and ambiguous endings.
4. First score unmodified v3 and a simple word-boundary rule on independently reviewed cases. Compare the classifier on exactly those cases. Count fixed errors, new errors, missed candidates and abstentions. Only enable it if it improves on the simpler baseline without damaging correct readings. Test the change alone on matched audio before adding other features.

## One sentence through the proposed frontend

| Step | Decision | Implementation |
|---|---|---|
| Preserve source text | Where are the words and joins? | Before splitting, retain source offsets, punctuation, spaces, half-spaces and Persian suffixes attached to Latin stems. Identify model IDs, dates, measurements and ordinary quantities. Preserve explicit pronunciation overrides. |
| Generate valid readings | Which choices preserve the user's content? | Keep v3, the existing Latin converter, a small reviewed pronunciation dictionary and number rules. For example, offer «سی نود» for RTX 3090 and «سه هزار و نود» for ۳٬۰۹۰ تومان. Preserve the value and unit. Normalize digits before the v3 decoder. |
| Choose in context | Which reading fits here? | First use the shared encoder for Ezafe within Persian spans. Preserve cross-script joins in the parser. After this test, compare additional reading choices for homographs and a separate phrase-break predictor. Only score explicitly labeled decisions during training. |
| Render and verify | What reaches Pashmak? | Apply the selected edits once. Preserve word order, protected values, user punctuation and pause tags. Fall back to v3 for uncertain edits or failed alignment. Return the same phoneme alphabet and supported punctuation through the shared API and offline frontend. |

Example — «فناوریِ تبدیلِ متن به گفتار، پیشرفت کرده است» needs a link after «فناوری» and no link after «گفتار». In «گفتارِ او روشن بود» the same word takes the link. For «Featureهای محصول» the suffix attaches to Feature and the resulting group links to «محصول». A global replacement breaks legitimate readings.

Keep the first comparison within the current text budget. If failures come from missing context across split spans, test a compact representation of the neighboring words before increasing the model size. [Earlier input-length measurements](../outputs/p3_review/README.md) explain the constraint.

## Data for the first experiment

These counts are proposed starting budgets. A reviewer can choose between highlighted readings and supply a missing answer. Most items require no full-sentence phonetic transcription.

| Pool | Target | Use |
|---|---:|---|
| Development | 200 sentences | Identify missing choices, check hard negatives and calibrate when to keep v3's reading |
| Blind test | 500 new sentences | Freeze before tuning. Include everyday narration, unseen topics and difficult cases. Keep the two old passages and the hand-edited prompts in development only |
| Training | 1,500 reviewed sentences | 500 Ezafe and phrase boundaries, 300 homographs, 250 Persian–English joins, 250 colloquial forms and names, 200 numbers, dates, units and model IDs |

Store original text, target character offsets, possible readings, accepted variants, link and pause decisions, source ID, attribution, reviewer status and split. Group paraphrases, recording IDs and generated template families before splitting. Include correct v3 examples where the best decision is to retain the reading. Save an “other” choice so missing candidates are measurable.

**Existing material.** A scan of the [pre-09 cached manifests](../outputs/mana09/hub_base/) for Mana, Neyshekar, CV22 Sidon and YODAS2 Sidon found 99,201 distinct trimmed strings with Persian letters. Of these, 1,997 contained Latin letters and 128 contained digits. Only eight matched a Latin letter immediately followed by one of ها، های، مون، تون، شون، ام، اش، ات with an optional half-space and a word boundary. These are discovery counts before exclusions. Some text has already been normalized. Start from approved train IDs, preserve attribution, exclude validation and held-out recordings, and author fresh raw mixed-script and number examples.

**Audio check.** For available approved recordings, compare candidate phone sequences against the actual spoken words. [AvaSanj-v1](https://huggingface.co/Reza2kn/AvaSanj-v1) is a possible offline phoneme recognizer using the same alphabet. Validate its rankings on human-reviewed examples first. Keep disagreements for review. Ordinary transcript ASR can miss an incorrect unwritten vowel. No new recordings are required for the initial text test.

**Local discovery result.** The [mining script](../outputs/g2p_v4_probe/mine.py) produced [362 pairs for review](../outputs/g2p_v4_probe/review.jsonl) across 205 surface forms and 724 distinct clip IDs. It masks visible links such as خانه‌ی → خانه and کتاب‌های → کتاب‌ها and pairs them with the same word before «را». It checks cached label hashes and the 0.70 quality floor, removes frozen validation IDs and matching text, filters known development strings and deduplicates masked text. Recheck against current approved IDs before training. The labels are provisional.

**Shortcut warning.** All 362 potential no-link cases have «را» next. A one-rule system can recover the cue labels perfectly. Use those pairs for mining and review only. Do not claim accuracy on them. Include independently verified examples where the next word is identical across opposite readings. Missing written Ezafe alone is never sufficient evidence of a negative. Keep all generated spellings of a sentence in one split.

## Decision before another acoustic run

1. Score v3, then v3 with improved parsing and normalization, then that same system with the Ezafe classifier. Hold the voice, checkpoint, seed and playback rate fixed. Separate punctuation changes from pronunciation changes in listening tests.
2. Measure whether the correct answer was available, then how often it was selected. Track Ezafe precision and recall, homograph accuracy, suffix joins, errors introduced on previously correct examples and exact numeric values. Check warm and cold time to first audio and p95 frontend latency on the target device.
3. Listen blind on the same short and long examples in Aram, Ali and Saba. Require a repeatable improvement over parsing alone, no new value changes on the protected tests, and acceptable latency before switching. If the right reading is rarely an option, improve candidate generation first.
4. Keep the continuation issue separate. On the Ali hand-corrected passage, total duration increased from 55.09 to 59.26 seconds while the repeated closing line shrank from 45 to 42 audio patches. Compare identical corrected text with history on and off before spending on acoustic changes.

## Research behind the design

[Persian Ezafe recognition](https://aclanthology.org/2020.findings-emnlp.86/) supports testing a contextual classifier. [GE2PE](https://aclanthology.org/2024.findings-emnlp.196/) studied staged training with generated and human labels. [HomoRich, Table 3](https://aclanthology.org/2025.findings-emnlp.1218.pdf#page=8) reports 47.17% versus 76.89% homograph accuracy for GE2PE and its specialized variant on the authors' benchmark. None of those results predicts a Pashmak score.
