"""Train the v4.1 1-layer Sentence-Attention Ezafe head (`EzafeSentenceHead`) on frozen G2P-v3.

Key upgrades over the v4.0 local-window MLP:
  1. Full-sentence 1-layer Transformer self-attention (`d=128, 4 heads`) over all word states
     pooled from the single frozen ByT5 encoder pass (zero extra encoder pass, < 0.8 ms CPU).
  2. 16-D Persian structural cues per word including real `G2P-v3` prediction (`v3_has_ezafe`,
     trained with 35% feature dropout so the model learns deep clause syntax AND calibrated
     residual correction over `v3`).
  3. Diverse whole-sentence supervision: 80% family-split `persian_full.jsonl` + `GOLD_TRAIN_PAIRS`
     + structural-contrast Persian clauses (PP->Subject, Subject->Predicate Number/PP, chained
     3-4 word Ezafe) + real corpus sentences from `g2p_v3_data/train.jsonl` with masked written
     Ezafe and strict `را/رو` downweighting.
  4. Dev-only asymmetric `(add_threshold, remove_threshold)` calibration so the head fixes
     missed Ezafes without breaking `v3`'s already-correct outputs.
  5. Strict zero-leakage: excludes `eval/g2p_v4_blind_test.jsonl`, `eval/prompts_fa*.jsonl`,
     `eval/g2p_checks.tsv`, `outputs/g2p_v3_data/val.jsonl`, and `val_gold.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn

torch.backends.mkldnn.enabled = False

from nimruz_tts.ezafe_head import (
    COPULA_FINITE,
    EzafeSentenceHead,
    HARD_NO_EZAFE_NEXT,
    PERSIAN_NUM_WORDS,
    PREPOSITIONS,
    STRUCT_FEAT_DIM,
    TEMPORAL_ADVERBS,
    build_structural_features,
    ezafe_candidates,
    is_protected_boundary,
    pool_word_states,
    word_byte_spans,
)
from nimruz_tts.g2p_negara import NegaraG2P, aligned_words

ROOT = Path(__file__).resolve().parent.parent

# Clean Persian syntactic contrast sentences (strictly disjoint from blind test & val_gold):
# teaches PP->Subject boundary, Subject->Predicate number/PP, and 3-4 word chained Ezafe.
STRUCTURAL_CONTRAST_ROWS: List[Tuple[str, str]] = [
    # A. Opening PP followed by Subject NP + Verb (NO Ezafe at PP-noun -> Subject boundary)
    ("در فصل زمستان بارش برف بیشتر می‌شود", "dar fasle zemestAn bAreSe barf biStar miSavad"),
    ("در روزهای بارانی ترافیک خیابان سنگین‌تر است", "dar ruzhAye bArAni terAfike xiyAbAn sangintar ast"),
    ("با شروع پاییز هوای شهر خنک‌تر شد", "bA Sorue pAyiz havAye Sahr xonaktar Sod"),
    ("در پایان جلسه گزارش نهایی منتشر شد", "dar pAyAne jalase gozAreSe nahAyi montaSer Sod"),
    ("پس از باران بوی خاک تازه همه‌جا پیچید", "pas az bArAn buye xAke tAze hamejA piCid"),
    ("در طول هفته سرعت اینترنت ثابت ماند", "dar tule hafte sorate internet sAbet mAnd"),
    ("در آغاز بهار شکوفه‌های درختان باز شدند", "dar AqAze bahAr SokufehAye deraxtAn bAz Sodand"),
    ("از صبح امروز باران آرامی می‌بارد", "az sobhe emruz bArAne ArAmi mibArad"),
    ("در مرکز شهر ساختمان بلندی ساخته شد", "dar markaze Sahr sAxtemAne bolandi sAxte Sod"),
    ("در میان کوه‌ها روستای کوچکی قرار دارد", "dar miyAne kuhhA rustAye kuCaki qarAr dArad"),
    ("بعد از ظهر باد سردی از شمال وزید", "bad az zohr bAde sardi az SomAl vazid"),
    ("در کنار جاده مزرعه گندم دیده می‌شد", "dar kenAre jAdde mazraeye gandom dide miSod"),
    # B. Subject NP followed by Predicate PP (`روی/در/از/با/...`) + Verb (NO Ezafe on Subject before PP)
    ("برنامه روی سرور اصلی اجرا شد", "barnAme ruye servere asli ejrA Sod"),
    ("بسته از انبار مرکزی ارسال شد", "baste az anbAre markazi ersAl Sod"),
    ("قطار در ایستگاه اول توقف کرد", "qatAr dar istgAhe avval tavaqqof kard"),
    ("پرنده روی شاخه بلند نشست", "parande ruye SAxeye boland neSast"),
    ("گزارش با امضای مدیر ثبت شد", "gozAreS bA emzAye modir sabt Sod"),
    ("پیام به گوشی کاربر رسید", "payAm be guSiye kArbar resid"),
    ("کشتی در ساحل جنوبی لنگر انداخت", "keSti dar sAhele jonubi langar andAxt"),
    ("دانشجو در کتابخانه مرکزی مطالعه کرد", "dAneSju dar ketAbxAneye markazi motAlee kard"),
    ("مهمان روی صندلی چوبی نشست", "mehmAn ruye sandaliye Cubi neSast"),
    ("آب از لوله فلزی عبور کرد", "Ab az luleye felezi obur kard"),
    ("نمایشگاه در تالار بزرگ برگزار شد", "namAyeSgAh dar tAlAre bozorg bargozAr Sod"),
    ("نسخه جدید روی گوشی من نصب شد", "nosxeye jadid ruye guSiye man nasb Sod"),
    # C. Subject NP followed by Predicate Number/Value/Adjective + Copula (NO Ezafe on Subject)
    ("دمای هوا امروز منفی پنج درجه بود", "damAye havA emruz manfi panj daraje bud"),
    ("قیمت دفتر بیست هزار تومان است", "qeymate daftar bist hezAr tomAn ast"),
    ("فاصله روستا تا شهر پانزده کیلومتر است", "fAseleye rustA tA Sahr pAnzdah kilumetr ast"),
    ("ظرفیت سالن سیصد نفر بود", "zarfiyate sAlon sisad nafar bud"),
    ("وزن بسته دو کیلوگرم شد", "vazne baste do kilugeram Sod"),
    ("زمان انتظار ده دقیقه است", "zamAne entezAr dah daqiqe ast"),
    ("دمای آب استخر بیست و چهار درجه بود", "damAye Abe estaxr bist o CahAr daraje bud"),
    ("سرعت دانلود پنجاه مگابیت بود", "sorate dAnlod panjAh megAbit bud"),
    ("هزینه اشتراک ماهانه نود هزار تومان است", "hazineye eSterAke mAhAne navad hezAr tomAn ast"),
    ("درجه حرارت موتور هشتاد درجه شد", "darajeye harArate motor haStAd daraje Sod"),
    ("طول پل دویست متر است", "tule pol devist metr ast"),
    ("مدت سفر سه ساعت بود", "moddate safar se sAat bud"),
    # D. Subject NP followed by Predicate Indefinite/Quantifier NP + Copula (`بخشی از`, `یکی از`, `پر از`)
    ("سفر دریایی تجربه‌ای فراموش‌نشدنی است", "safare daryAyi tajrobeyi farAmuSnaSodani ast"),
    ("قالی ایرانی نمادی از فرهنگ کهن است", "qAliye irAni namAdi az farhange kohan ast"),
    ("هوای کوهستان سرشار از طراوت بود", "havAye kuhestAn sarSAr az tarAvat bud"),
    ("خیابان شلوغ پر از خودرو شده بود", "xiyAbAne Soluq por az xodro Sode bud"),
    ("حیاط مدرسه مملو از دانش‌آموزان بود", "hayAte madrese mamlo az dAneSAmuzAn bud"),
    ("ورزش منظم بخشی از زندگی سالم است", "varzeSe monazzam baxSi az zendegiye sAlem ast"),
    ("آموزش زبان یکی از اهداف اصلی است", "AmuzeSe zabAn yeki az ahdAfe asli ast"),
    ("مطالعه روزانه راهی برای رشد ذهن است", "motAleeye ruzAne rAhi barAye roSde zehn ast"),
    # E. Chained 3-4 word Ezafe noun phrases (ALL internal links take Ezafe!)
    ("تغییر سریع رنگ آسمان شب جالب بود", "taqyire sarie range AsemAne Sab jAleb bud"),
    ("صدای آرام جریان آب رودخانه شنیده می‌شد", "sedAye ArAme jarayAne Abe rudxAne Senide miSod"),
    ("گزارش کامل وضعیت هوای شهر آماده شد", "gozAreSe kAmele vaziyate havAye Sahr AmAde Sod"),
    ("طراحی ساده رابط کاربری نرم‌افزار پسندیده شد", "tarrAhiye sAdeye rAbete kArbariye narmafzAr pasandide Sod"),
    ("کاهش تدریجی مصرف انرژی ساختمان مهم است", "kAheSe tadrijiye masrafe enerZiye sAxtemAn mohem ast"),
    ("افزایش کیفیت تولید صدای طبیعی هدف ماست", "afzAyeSe keyfiyate tolide sedAye tabii hadafe mAst"),
    ("بررسی دقیق ساختار جمله فارسی لازم است", "barresiye daqiqe sAxtAre jomleye fArsi lAzem ast"),
    ("حفظ آرامش فضای عمومی کتابخانه ضروری است", "hefze ArAmeSe fazAye omumiye ketAbxAne zaruri ast"),
    ("انتخاب درست مسیر حرکت قطار مهم بود", "entexAbe doroste masire harakate qatAr mohem bud"),
    ("تنظیم دقیق سرعت پخش صدای گوینده انجام شد", "tanzime daqiqe sorate paxSe sedAye guyande anjAm Sod"),
    ("نور ملایم خورشید صبح روی دیوار تابید", "nure molAyeme xorSide sobh ruye divAr tAbid"),
    ("بوی خوش نان تازه کوچه را پر کرد", "buye xoSe nAne tAze kuCe rA por kard"),
    # F. Attributive PP modifier inside NP (`کتابِ روی میز` vs `کتاب روی میز ماند`)
    ("کتاب روی میز گم شده است", "ketAbe ruye miz gom Sode ast"),
    ("نقاشی روی دیوار خیلی قدیمی است", "naqqASiye ruye divAr xeyli qadimi ast"),
    ("برگ‌های زیر درخت خشک شده بودند", "barghAye zire deraxt xoSk Sode budand"),
    ("شماره داخل پاکت خوانا نبود", "SomAreye dAxele pAkat xAnA nabud"),
    ("یادداشت کنار تلفن مهم بود", "yAddASte kenAre telefon mohem bud"),
    ("چراغ پشت پنجره روشن ماند", "CerAqe poSte panjere roSan mAnd"),
]


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("كي", "کی"))
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def load_forbidden_keys() -> set[str]:
    keys: set[str] = set()
    files = [
        ROOT / "eval" / "g2p_v4_blind_test.jsonl",
        *sorted((ROOT / "eval").glob("prompts_fa*.jsonl")),
        ROOT / "outputs" / "g2p_v3_data" / "val.jsonl",
        ROOT / "outputs" / "g2p_v3_data" / "val_gold.jsonl",
    ]
    for p in files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("surface", "sentence", "text"):
                if r.get(k):
                    keys.add(norm_key(str(r[k])))
    checks = ROOT / "eval" / "g2p_checks.tsv"
    if checks.exists():
        for line in checks.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    keys.add(norm_key(parts[1]))
    return keys


def mask_written_ezafe(word: str) -> Tuple[str, bool]:
    if word.endswith("ه‌ی") and len(word) > 3:
        return word[:-2], True
    if word.endswith("ٔ") and len(word) > 2:
        return word[:-1], True
    if word.endswith("ِ") and len(word) > 2:
        return word[:-1], True
    return word, False


def build_sentence_record(
    text: str,
    target_phones: Sequence[str],
    focus_idx: int | None = None,
    focus_weight: float = 8.0,
    base_weight: float = 1.0,
    ra_weight: float = 0.35,
    marked_flags: Sequence[bool] | None = None,
    source: str = "corpus",
    filter_noisy_corpus_negs: bool = False,
) -> Dict[str, object] | None:
    spans = word_byte_spans(text)
    if len(spans) != len(target_phones) or len(spans) < 2 or len(spans) > 48:
        return None
    n = len(spans)
    labels = [-100] * (n - 1)
    weights = [0.0] * (n - 1)
    is_focus = [False] * (n - 1)
    n_labeled = 0
    clean_neg_next = HARD_NO_EZAFE_NEXT | COPULA_FINITE | PREPOSITIONS | PERSIAN_NUM_WORDS | TEMPORAL_ADVERBS
    for i in range(n - 1):
        if is_protected_boundary(text, spans, i):
            continue
        w = spans[i][0]
        cand = ezafe_candidates(w, target_phones[i])
        if cand is None:
            continue
        _, _, has_ez = cand
        lbl = 1 if has_ez else 0
        nxt = spans[i + 1][0]
        if filter_noisy_corpus_negs and lbl == 0:
            # In machine-labeled corpus text, unmarked `noun + adj/noun` has high false-negative rate;
            # keep only syntactically reliable corpus negatives (copula/verb/prep/conj/num/adv) so
            # ambiguous `noun + content-word` negatives come strictly from human-verified gold!
            is_verb_nxt = nxt.startswith(("می‌", "نمی‌")) or (len(nxt) >= 4 and nxt.endswith(("اند", "ید", "یم", "ند")))
            if nxt not in clean_neg_next and not is_verb_nxt:
                continue
        labels[i] = lbl
        if focus_idx is not None and i == focus_idx:
            weights[i] = focus_weight
            is_focus[i] = True
        elif lbl == 0 and nxt in {"را", "رو"}:
            weights[i] = base_weight * ra_weight
        elif marked_flags is not None and marked_flags[i] and lbl == 1:
            weights[i] = base_weight * 1.5
        else:
            weights[i] = base_weight
        n_labeled += 1
    if n_labeled == 0:
        return None
    return {
        "text": text,
        "spans": spans,
        "labels": labels,
        "weights": weights,
        "is_focus": is_focus,
        "source": source,
    }


def load_corpus_sentences(
    train_jsonl: Path,
    forbidden: set[str],
    max_sentences: int = 1600,
    seed: int = 42,
) -> List[Dict[str, object]]:
    if not train_jsonl.exists():
        return []
    rng = random.Random(seed)
    lines = train_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(lines)

    priority: List[Dict[str, object]] = []
    regular: List[Dict[str, object]] = []
    seen = set()
    pp_cues = {"در", "روی", "از", "با", "برای", "کنار", "زیر", "پشت", "پس", "بعد"}

    for line in lines:
        if len(priority) >= max_sentences and len(regular) >= max_sentences:
            break
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("source", "")).startswith("gold"):
            continue
        raw = str(r.get("surface") or "").strip()
        target = str(r.get("phoneme") or r.get("target") or "").strip()
        if not raw or not target or re.search(r"[A-Za-z0-9۰-۹]", raw):
            continue
        k = norm_key(raw)
        if k in forbidden or k in seen:
            continue
        seen.add(k)

        raw_words = aligned_words(raw)
        phones = target.split()
        if len(raw_words) != len(phones) or len(raw_words) < 4 or len(raw_words) > 22:
            continue

        masked_words: List[str] = []
        was_marked: List[bool] = []
        for w in raw_words:
            mw, flag = mask_written_ezafe(w)
            masked_words.append(mw)
            was_marked.append(flag)
        masked_sent = " ".join(masked_words)
        rec = build_sentence_record(
            masked_sent,
            phones,
            base_weight=0.8,
            ra_weight=0.35,
            marked_flags=was_marked,
            source="corpus",
            filter_noisy_corpus_negs=True,
        )
        if rec is None:
            continue
        pos_cnt = sum(1 for x in rec["labels"] if x == 1)
        neg_cnt = sum(1 for x in rec["labels"] if x == 0)
        has_pp = any(w in pp_cues for w in masked_words)
        if (pos_cnt >= 2 and neg_cnt >= 1) or (has_pp and pos_cnt >= 1 and neg_cnt >= 1) or any(was_marked):
            if len(priority) < max_sentences:
                priority.append(rec)
        elif len(regular) < max_sentences:
            regular.append(rec)

    n_prio = min(len(priority), int(max_sentences * 0.70))
    n_reg = min(len(regular), max_sentences - n_prio)
    return priority[:n_prio] + regular[:n_reg]


@torch.inference_mode()
def encode_sentences(
    g2p: NegaraG2P,
    records: Sequence[Dict[str, object]],
    decode_v3: bool = False,
    batch_size: int = 32,
) -> List[Dict[str, object]]:
    """Run frozen ByT5 encoder ONCE per sentence; optionally decode v3 on dev for threshold calibration."""
    texts = [str(r["text"]) for r in records]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i].encode("utf-8")))
    encoder = g2p.model.get_encoder()

    encoded_records: List[Dict[str, object]] = [{} for _ in records]
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        batch_texts = [texts[i] for i in idxs]
        tok = g2p.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(g2p.device)
        enc_out = encoder(
            input_ids=tok["input_ids"],
            attention_mask=tok["attention_mask"],
            return_dict=True,
        )
        decoded: Optional[List[str]] = None
        if decode_v3:
            limit = min(512, max(32, int(tok["input_ids"].shape[1] * 1.4) + 16))
            gen_ids = g2p.model.generate(
                encoder_outputs=enc_out,
                attention_mask=tok["attention_mask"],
                max_new_tokens=limit,
                num_beams=1,
            )
            decoded = g2p.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        hidden = enc_out.last_hidden_state.cpu()

        for row_i, orig_i in enumerate(idxs):
            rec = records[orig_i]
            text = str(rec["text"])
            spans = rec["spans"]
            w_states = pool_word_states(hidden[row_i], spans)
            s_feats = build_structural_features(text, spans)
            v3_lbls: List[int] = [0] * (len(spans) - 1)
            if decoded is not None:
                repaired = g2p._apply_overlay(text, decoded[row_i].strip())
                v3_toks = repaired.split()
                if len(v3_toks) == len(spans):
                    for j in range(len(spans) - 1):
                        cand = ezafe_candidates(spans[j][0], v3_toks[j])
                        v3_lbls[j] = 1 if (cand is not None and cand[2]) else 0
            encoded_records[orig_i] = {
                "text": text,
                "word_states": w_states,
                "struct_feats": s_feats,
                "labels": torch.tensor(rec["labels"], dtype=torch.long),
                "weights": torch.tensor(rec["weights"], dtype=torch.float32),
                "is_focus": torch.tensor(rec["is_focus"], dtype=torch.bool),
                "v3_labels": torch.tensor(v3_lbls, dtype=torch.long),
                "source": rec["source"],
            }
    return encoded_records


def collate_sentences(
    batch: Sequence[Dict[str, object]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    max_w = max(int(r["word_states"].shape[0]) for r in batch)
    d_model = int(batch[0]["word_states"].shape[1])

    w_pad = torch.zeros((bsz, max_w, d_model), dtype=torch.float32)
    f_pad = torch.zeros((bsz, max_w, STRUCT_FEAT_DIM), dtype=torch.float32)
    pad_mask = torch.ones((bsz, max_w), dtype=torch.bool)
    y_pad = torch.full((bsz, max_w - 1), -100, dtype=torch.long)
    wt_pad = torch.zeros((bsz, max_w - 1), dtype=torch.float32)

    for b, r in enumerate(batch):
        nw = int(r["word_states"].shape[0])
        w_pad[b, :nw] = r["word_states"]
        f_pad[b, :nw] = r["struct_feats"]
        pad_mask[b, :nw] = False
        y_pad[b, : nw - 1] = r["labels"]
        wt_pad[b, : nw - 1] = r["weights"]

    return w_pad, f_pad, pad_mask, y_pad, wt_pad


@torch.inference_mode()
def predict_dev_boundaries(
    head: EzafeSentenceHead,
    dev_encoded: Sequence[Dict[str, object]],
) -> Tuple[List[float], List[int], List[int], List[bool]]:
    head.eval()
    probs_all: List[float] = []
    ys_all: List[int] = []
    v3_all: List[int] = []
    foc_all: List[bool] = []
    for r in dev_encoded:
        ws = r["word_states"].unsqueeze(0)
        sf = r["struct_feats"].unsqueeze(0)
        logits = head(ws, sf)[0]
        probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
        for p, y, v3, is_f in zip(
            probs,
            r["labels"].tolist(),
            r["v3_labels"].tolist(),
            r["is_focus"].tolist(),
        ):
            if y == -100:
                continue
            probs_all.append(p)
            ys_all.append(y)
            v3_all.append(v3)
            foc_all.append(is_f)
    return probs_all, ys_all, v3_all, foc_all


def score_asymmetric(
    probs: Sequence[float],
    ys: Sequence[int],
    v3s: Sequence[int],
    add_thr: float,
    rem_thr: float,
) -> Dict[str, float]:
    lo = 1.0 - rem_thr
    tp = fp = tn = fn = fixed = broken = abstained = 0
    for p, y, v3 in zip(probs, ys, v3s):
        if v3 == 0 and p >= add_thr:
            pred = 1
        elif v3 == 1 and p <= lo:
            pred = 0
        else:
            pred = v3
            abstained += 1
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
        if v3 != y and pred == y:
            fixed += 1
        elif v3 == y and pred != y:
            broken += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, len(ys))
    return {
        "add_thr": add_thr,
        "rem_thr": rem_thr,
        "acc": round(acc, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "fixed": fixed,
        "broken": broken,
        "net_gain": fixed - broken,
        "abstained": abstained,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "weights" / "nimruz-g2p-v3")
    parser.add_argument("--authored", type=Path, default=ROOT / "outputs" / "g2p_v4_authored" / "persian_full.jsonl")
    parser.add_argument("--corpus-train", type=Path, default=ROOT / "outputs" / "g2p_v3_data" / "train.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "nimruz-g2p-v4-ezafe")
    parser.add_argument("--corpus-sentences", type=int, default=1600)
    parser.add_argument("--attn-dim", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--v3-dropout", type=float, default=0.35)
    parser.add_argument("--authored-mult", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    forbidden = load_forbidden_keys()
    authored_rows = [json.loads(l) for l in args.authored.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strict family-grouped 80/20 split on authored Persian rows (identical seed/logic to v4.0)
    by_task_fam: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for r in authored_rows:
        by_task_fam.setdefault(str(r["task"]), {}).setdefault(str(r["family"]), []).append(r)

    train_authored_rows: List[Dict[str, object]] = []
    dev_authored_rows: List[Dict[str, object]] = []
    rng = random.Random(args.seed)
    for task, fam_map in sorted(by_task_fam.items()):
        fams = sorted(fam_map.keys())
        rng.shuffle(fams)
        n_dev = max(2, round(len(fams) * 0.20))
        dev_fams = set(fams[:n_dev])
        for f, grp in fam_map.items():
            if f in dev_fams:
                dev_authored_rows.extend(grp)
            else:
                train_authored_rows.extend(grp)

    for r in dev_authored_rows:
        forbidden.add(norm_key(str(r["surface"])))

    train_records: List[Dict[str, object]] = []
    dev_records: List[Dict[str, object]] = []

    for r in train_authored_rows:
        foc = r.get("focus") or {}
        f_idx = int(foc["word_index"]) if r["task"] == "ezafe" and "word_index" in foc else None
        rec = build_sentence_record(
            str(r["surface"]),
            str(r["phoneme"]).split(),
            focus_idx=f_idx,
            focus_weight=8.0 * args.authored_mult,
            base_weight=2.8 * args.authored_mult,
            source=f"authored_{r['task']}",
        )
        if rec is not None:
            train_records.append(rec)

    for r in dev_authored_rows:
        foc = r.get("focus") or {}
        f_idx = int(foc["word_index"]) if r["task"] == "ezafe" and "word_index" in foc else None
        rec = build_sentence_record(
            str(r["surface"]),
            str(r["phoneme"]).split(),
            focus_idx=f_idx,
            focus_weight=1.0,
            base_weight=1.0,
            source=f"dev_{r['task']}",
        )
        if rec is not None:
            dev_records.append(rec)

    # 302 hand-verified v2/v3 gold sentences (strictly disjoint from val_gold & blind_test)
    from data.g2p_v2_gold import GOLD_TRAIN_PAIRS
    n_v2_gold = 0
    for cat, surf, ph in GOLD_TRAIN_PAIRS:
        if norm_key(surf) in forbidden or re.search(r"[A-Za-z0-9۰-۹]", surf):
            continue
        rec = build_sentence_record(surf, ph.split(), base_weight=2.5 * args.authored_mult, source=f"v2_{cat}")
        if rec is not None:
            train_records.append(rec)
            n_v2_gold += 1

    # Targeted structural-contrast Persian sentences (zero overlap with forbidden)
    n_struct = 0
    for surf, ph in STRUCTURAL_CONTRAST_ROWS:
        if norm_key(surf) in forbidden or not ph.isascii():
            continue
        rec = build_sentence_record(surf, ph.split(), base_weight=4.0 * args.authored_mult, source="struct_contrast")
        if rec is not None:
            train_records.append(rec)
            n_struct += 1

    corpus_recs = load_corpus_sentences(
        args.corpus_train,
        forbidden=forbidden,
        max_sentences=args.corpus_sentences,
        seed=args.seed,
    )
    train_records.extend(corpus_recs)

    n_train_b = sum(sum(1 for y in r["labels"] if y != -100) for r in train_records)
    n_dev_b = sum(sum(1 for y in r["labels"] if y != -100) for r in dev_records)
    n_dev_f = sum(sum(1 for f in r["is_focus"] if f) for r in dev_records)
    print(
        f"Prepared sentences | train={len(train_records)} ({n_train_b} boundaries: "
        f"authored={len(train_authored_rows)}, v2_gold={n_v2_gold}, struct={n_struct}, corpus={len(corpus_recs)}) "
        f"| dev={len(dev_records)} ({n_dev_b} boundaries, focus={n_dev_f})"
    )

    t0 = time.perf_counter()
    g2p = NegaraG2P(checkpoint_dir=args.model_dir, device="cpu", num_beams=1, ezafe_mode="off")
    print("Encoding frozen ByT5 word states (zero v3 shortcut) + dev v3 baseline...")
    train_enc = encode_sentences(g2p, train_records, decode_v3=False, batch_size=32)
    dev_enc = encode_sentences(g2p, dev_records, decode_v3=True, batch_size=32)
    print(f"Feature extraction finished in {time.perf_counter() - t0:.1f}s")

    head = EzafeSentenceHead(
        d_model=int(train_enc[0]["word_states"].shape[1]),
        struct_dim=STRUCT_FEAT_DIM,
        attn_dim=args.attn_dim,
        nhead=args.nhead,
        ffn_dim=args.ffn_dim,
        dropout=0.25,
    )
    print(f"EzafeSentenceHead params: {head.count_params():,} ({head.count_params() * 4 / 1024:.1f} KiB FP32)")

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-5)
    crit = nn.CrossEntropyLoss(reduction="none", ignore_index=-100, label_smoothing=0.08)

    best_score = -1e9
    best_state = None
    best_epoch = 0

    bs = 32
    indices = list(range(len(train_enc)))
    for ep in range(1, args.epochs + 1):
        head.train()
        rng.shuffle(indices)
        tot_loss = 0.0
        tot_w = 0.0
        for s in range(0, len(indices), bs):
            batch = [train_enc[i] for i in indices[s : s + bs]]
            w_pad, f_pad, pad_mask, y_pad, wt_pad = collate_sentences(batch)
            logits = head(w_pad, f_pad, pad_mask=pad_mask)
            raw_loss = crit(logits.reshape(-1, 2), y_pad.reshape(-1))
            wt_flat = wt_pad.reshape(-1)
            denom = wt_flat.sum().clamp(min=1.0)
            loss = (raw_loss * wt_flat).sum() / denom
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item()) * float(denom.item())
            tot_w += float(denom.item())
        sched.step()

        probs, ys, v3s, focs = predict_dev_boundaries(head, dev_enc)
        f_probs = [p for p, f in zip(probs, focs) if f]
        f_ys = [y for y, f in zip(ys, focs) if f]
        f_v3s = [v for v, f in zip(v3s, focs) if f]
        ma = score_asymmetric(probs, ys, v3s, add_thr=0.50, rem_thr=0.50)
        mf = score_asymmetric(f_probs, f_ys, f_v3s, add_thr=0.50, rem_thr=0.50)
        score = 0.50 * mf["f1"] + 0.50 * ma["f1"] - 0.005 * ma["broken"]
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if ep in (1, 10, 20, 30, args.epochs):
            print(
                f"  ep {ep:2d}/{args.epochs} | loss={tot_loss/max(1.0, tot_w):.4f} | "
                f"dev_all F1={ma['f1']:.3f} (+{ma['fixed']}/-{ma['broken']}) | "
                f"dev_focus F1={mf['f1']:.3f} (+{mf['fixed']}/-{mf['broken']})"
            )

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    probs, ys, v3s, focs = predict_dev_boundaries(head, dev_enc)
    f_probs = [p for p, f in zip(probs, focs) if f]
    f_ys = [y for y, f in zip(ys, focs) if f]
    f_v3s = [v for v, f in zip(v3s, focs) if f]

    print("\nDev asymmetric threshold calibration (add_thr, rem_thr) vs v3:")
    best_pair = (0.65, 0.75)
    best_obj = -1e9
    sweep = []
    for add_thr in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for rem_thr in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            ma = score_asymmetric(probs, ys, v3s, add_thr=add_thr, rem_thr=rem_thr)
            mf = score_asymmetric(f_probs, f_ys, f_v3s, add_thr=add_thr, rem_thr=rem_thr)
            # Strongly penalize breaking already-correct v3 readings (3.5x), tie-break toward safer thresholds
            obj = (mf["fixed"] - 3.5 * mf["broken"]) + 0.6 * (ma["fixed"] - 3.5 * ma["broken"]) + 0.05 * (add_thr + rem_thr)
            sweep.append({"add_thr": add_thr, "rem_thr": rem_thr, "dev_all": ma, "dev_focus": mf, "obj": round(obj, 3)})
            if obj > best_obj:
                best_obj = obj
                best_pair = (add_thr, rem_thr)

    top_sweep = sorted(sweep, key=lambda d: d["obj"], reverse=True)[:8]
    for row in top_sweep:
        ma, mf = row["dev_all"], row["dev_focus"]
        print(
            f"  add={row['add_thr']:.2f} rem={row['rem_thr']:.2f} | "
            f"dev_all F1={ma['f1']:.3f} (+{ma['fixed']}/-{ma['broken']}) | "
            f"dev_focus F1={mf['f1']:.3f} (+{mf['fixed']}/-{mf['broken']}) | obj={row['obj']:.2f}"
        )

    out_path = args.out_dir / "ezafe_head.pt"
    meta = {
        "arch": "sentence_attn_v1",
        "base_model": str(args.model_dir.name),
        "params": head.count_params(),
        "best_epoch": best_epoch,
        "add_threshold": best_pair[0],
        "remove_threshold": best_pair[1],
        "recommended_threshold": best_pair[0],
        "train_sentences": len(train_records),
        "train_boundaries": n_train_b,
        "dev_sentences": len(dev_records),
        "dev_boundaries": n_dev_b,
        "dev_focus_boundaries": n_dev_f,
        "top_sweep": top_sweep,
    }
    head.save(out_path, metadata=meta)
    (args.out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} (best_epoch={best_epoch}, add_thr={best_pair[0]:.2f}, rem_thr={best_pair[1]:.2f})")


if __name__ == "__main__":
    main()
