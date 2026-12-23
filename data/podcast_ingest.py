"""Podcast → Pashmak studio clips: music cut, pause slicing, speaker check, Nava ASR, upload.

Built for hand-picked 44.1 kHz / >=128 kbps Persian podcast MP3s (see
docs/DATA_COLLECTION_SPEC.md and docs/PODCAST_PIPELINE.md). Nothing here denoises or
separates audio: music, jingles and sound beds are detected and the whole region is
dropped, never "cleaned" (spec §4 rule 1–2).

    # 1. register files (writes/updates <input>/sources.csv; fill speaker + license columns)
    .venv/bin/python -m data.podcast_ingest init --input podcast-data
    # 2. process (resumable per recording; MPS on Mac, CUDA on Kaggle/pod)
    .venv/bin/python -m data.podcast_ingest run --input podcast-data --out outputs/podcast_ingest/batch01
    # 3. build manifest + blind listening pack (approved=False everywhere)
    .venv/bin/python -m data.podcast_ingest pack --out outputs/podcast_ingest/batch01
    # 4. upload review clips to a PRIVATE HF dataset
    .venv/bin/python -m data.podcast_ingest upload --out outputs/podcast_ingest/batch01 --repo xmanii/pashmak-podcast-studio
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy import signal

VERSION = "podcast-ingest-v1"
OUT_SR = 48000
AN_SR = 16000
HOP_S = 0.010  # analysis frame hop for pause detection

ASR_MODEL = "Nimruz/Nava"
ASR_REV = "9be99ea16642594c8978b7cdb657fa46d1f382ae"
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_REV = "f826b80d28226b62986cc218e5cec390b1096902"
SV_MODEL = "microsoft/wavlm-base-plus-sv"
SV_REV = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"

AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wav"}
SOURCE_COLUMNS = [
    "file", "recording_id", "show", "episode", "speakers", "gender", "style",
    "license_tier", "license_note", "skip_head_sec", "skip_tail_sec", "include",
    "sha256", "duration_sec", "sample_rate", "bit_rate_kbps", "channels", "notes",
]


@dataclass
class Cfg:
    # music / non-speech gate (AST AudioSet probabilities, 1 s grid)
    win_s: float = 2.0
    music_thr: float = 0.20     # any second with P(music-family) above this is music
    fx_thr: float = 0.25        # any second with P(SFX/ambience/noise) above this is dropped
    speech_thr: float = 0.50    # and P(speech) must exceed this to be usable
    music_guard_s: float = 1.5  # drop this much speech on each side of a music/FX second
    min_region_s: float = 2.0
    # pause slicing (spec §1 + §7)
    min_pause_s: float = 0.25
    min_clip_s: float = 1.2
    short_max_s: float = 3.0
    soft_max_s: float = 11.0
    hard_max_s: float = 18.0
    target_short_share: float = 0.15
    target_long_share: float = 0.20
    pre_pad_s: float = 0.12
    post_pad_s: float = 0.18
    # QA
    min_bandwidth_khz: float = 12.0
    max_clip_share: float = 1e-4
    min_snr_db: float = 20.0
    min_periodicity: float = 0.78     # pitch-unbiased studio clarity (matches NB08/NB10; safe for deep M)
    min_hnr: float = 0.55             # safety floor for severe breathiness/reverb (safe for deep M >= 0.58)
    min_purity: float = 0.80          # WavLM-SV cosine, clip half vs half
    min_spk_sim: float = 0.80         # WavLM-SV cosine to assigned speaker centroid
    cross_rec_spk_thr: float = 0.90   # WavLM-SV cosine to link same speaker across episodes of one show
    cross_show_spk_thr: float = 0.94  # stricter cosine before linking the same voice across different shows
    min_asr_logprob: float = -0.45
    cps_range: tuple[float, float] = (5.5, 24.0)


# --------------------------------------------------------------------------- utils

def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def slug(text: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    return s[:48] or hashlib.sha1(text.encode()).hexdigest()[:10]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ffprobe(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate:stream=sample_rate,channels,codec_name",
         "-of", "json", str(path)], capture_output=True, check=True, text=True).stdout
    j = json.loads(out)
    st = next((s for s in j.get("streams", []) if s.get("sample_rate")), {})
    fmt = j.get("format", {})
    return {
        "duration_sec": round(float(fmt.get("duration", 0.0)), 2),
        "sample_rate": int(st.get("sample_rate", 0)),
        "bit_rate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000),
        "channels": int(st.get("channels", 0)),
        "codec": st.get("codec_name", ""),
    }


def decode(path: Path, sr: int) -> np.ndarray:
    """Any audio → mono float32 at `sr` (ffmpeg soxr resampler, plain L+R downmix)."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-af", f"aresample={sr}:resampler=soxr:precision=28", "-f", "f32le", "pipe:1"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- music detection

MUSIC_LABELS = ("Music", "Musical instrument", "Singing", "Song", "Background music", "Theme music",
                "Jingle (music)", "Electronic music", "Pop music", "Ambient music", "Soundtrack music",
                "Piano", "Guitar", "Drum", "Synthesizer")
SPEECH_LABELS = ("Speech", "Narration, monologue", "Male speech, man speaking", "Female speech, woman speaking",
                 "Conversation")
# Exact MIT/ast-finetuned-audioset-10-10-0.4593 label2id keys. Speech / Silence stay out of this set.
FX_LABELS = (
    "Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
    "Applause", "Cheering", "Crowd", "Chatter", "Hubbub, speech noise, speech babble",
    "Children shouting", "Children playing",
    "Sound effect", "Whoosh, swoosh, swish", "Telephone", "Telephone bell ringing", "Ringtone",
    "Radio", "Static", "White noise", "Pink noise", "Noise", "Environmental noise",
    "Rain", "Raindrop", "Rain on surface", "Thunder", "Thunderstorm", "Wind", "Wind noise (microphone)",
    "Water", "Stream", "Fire", "Crackle",
    "Bird", "Bird vocalization, bird call, bird song", "Dog", "Bark", "Cat", "Meow",
    "Walk, footsteps", "Door", "Sliding door", "Doorbell", "Knock",
    "Bell", "Chime", "Clock", "Tick", "Tick-tock", "Alarm", "Alarm clock", "Siren",
    "Vehicle", "Traffic noise, roadway noise", "Car", "Car alarm",
    "Explosion", "Gunshot, gunfire", "Glass",
    "Crying, sobbing", "Screaming", "Shout", "Yell",
    "Cough", "Throat clearing", "Sneeze", "Gasp", "Sigh", "Whispering",
)
# Backward-compatible per-label keys written by MusicTagger._row().
OTHER_LABELS = ("Laughter", "Applause", "Sound effect", "Whoosh, swoosh, swish", "Telephone", "Silence")


def _move_model(obj: Any, device: str) -> None:
    if obj is None or not hasattr(obj, "model"):
        return
    obj.model.to(device)
    obj.device = device
    if device == "cpu":
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _is_low_vram_cuda(device: str) -> bool:
    if not str(device).startswith("cuda"):
        return False
    import torch
    if not torch.cuda.is_available():
        return False
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return total_gb <= 8.5


class MusicTagger:
    """AudioSet AST on sliding windows → per-second speech / music-family probabilities."""

    def __init__(self, device: str):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        self.torch = torch
        self.device = device
        self.fe = ASTFeatureExtractor.from_pretrained(AST_MODEL, revision=AST_REV)
        self.model = ASTForAudioClassification.from_pretrained(AST_MODEL, revision=AST_REV).to(device).eval()
        if device != "cpu":
            self.model = self.model.half()
        l2i = self.model.config.label2id
        self.music_ids = [l2i[k] for k in MUSIC_LABELS if k in l2i]
        self.speech_ids = [l2i[k] for k in SPEECH_LABELS if k in l2i]
        self.fx_ids = [l2i[k] for k in FX_LABELS if k in l2i]
        self.other_ids = {k: l2i[k] for k in OTHER_LABELS if k in l2i}
        missing_fx = [k for k in FX_LABELS if k not in l2i]
        if missing_fx:
            raise RuntimeError(f"AST label2id missing FX labels: {missing_fx}")

    def _probs(self, segs: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(segs), batch):
            chunk = [s if len(s) >= AN_SR // 2 else np.pad(s, (0, AN_SR // 2 - len(s))) for s in segs[i:i + batch]]
            feats = self.fe(chunk, sampling_rate=AN_SR, return_tensors="pt").input_values
            feats = feats.to(self.device, dtype=next(self.model.parameters()).dtype)
            with self.torch.inference_mode():
                out.append(self.torch.sigmoid(self.model(feats).logits.float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.num_labels), np.float32)

    def _row(self, t: int, pr: np.ndarray, src: str) -> dict[str, Any]:
        return {
            "t": t, "src": src,
            "speech": round(float(pr[self.speech_ids].max()), 4),
            "music": round(float(pr[self.music_ids].max()), 4),
            "fx": round(float(pr[self.fx_ids].max()) if self.fx_ids else 0.0, 4),
            **{k.split(",")[0].lower(): round(float(pr[v]), 4) for k, v in self.other_ids.items()},
        }

    def timeline(self, y16: np.ndarray, win_s: float = 2.0, coarse_win_s: float = 10.0, coarse_hop_s: float = 8.0,
                 refine_thr: float = 0.08, refine_pad_s: int = 4, batch: int = 32) -> list[dict[str, Any]]:
        """Coarse 10 s / 8 s-hop pass over the whole file, then a 1 s grid of `win_s` windows
        wherever any coarse window smelled of music/fx (± refine_pad_s). AST costs the same per
        window regardless of length (inputs pad to 10.24 s), so this is ~8–10× cheaper than a
        full 1 s grid and still exact around every jingle."""
        n = max(1, int(len(y16) // AN_SR))
        cw, ch = int(coarse_win_s * AN_SR), int(coarse_hop_s * AN_SR)
        c_starts = list(range(0, max(1, len(y16) - cw // 2), ch))
        print(f"  [ast] coarse pass: {len(c_starts)} windows", flush=True)
        cp = self._probs([y16[s:s + cw] for s in c_starts], batch=batch)
        sec_rows: list[dict[str, Any] | None] = [None] * n
        suspect = np.zeros(n, bool)
        for s, pr in zip(c_starts, cp):
            t0, t1 = s // AN_SR, min(n, (s + cw) // AN_SR + 1)
            row = self._row(0, pr, "coarse")
            hot = row["music"] >= refine_thr or row["fx"] >= 0.15 or row["speech"] < 0.6
            for t in range(t0, t1):
                prev = sec_rows[t]
                # conservative merge across overlapping coarse windows: max music, min speech
                if prev is None:
                    sec_rows[t] = dict(row, t=t)
                else:
                    prev["music"] = max(prev["music"], row["music"])
                    prev["fx"] = max(prev.get("fx", 0.0), row["fx"])
                    prev["speech"] = min(prev["speech"], row["speech"])
                    for k in row:
                        if k not in ("t", "src", "music", "speech", "fx"):
                            prev[k] = max(prev[k], row[k])
                if hot:
                    suspect[max(0, t - refine_pad_s): min(n, t + refine_pad_s + 1)] = True
        fine_t = np.flatnonzero(suspect).tolist()
        print(f"  [ast] fine pass: {len(fine_t)}/{n} suspect seconds", flush=True)
        win = int(win_s * AN_SR)
        segs = []
        for t in fine_t:
            c0 = max(0, int((t + 0.5 - win_s / 2) * AN_SR))
            segs.append(y16[c0:c0 + win])
        for t, pr in zip(fine_t, self._probs(segs, batch=batch)):
            sec_rows[t] = self._row(t, pr, "fine")
        return [r if r is not None else {"t": t, "src": "none", "speech": 0.0, "music": 1.0, "fx": 0.0} for t, r in enumerate(sec_rows)]


def _row_fx(r: dict[str, Any]) -> float:
    if "fx" in r and r["fx"] is not None:
        return float(r["fx"])
    return float(max(r.get("laughter", 0), r.get("applause", 0), r.get("sound effect", 0),
                     r.get("whoosh", 0), r.get("telephone", 0)))


def clean_regions(tl: list[dict[str, float]], total_s: float, cfg: Cfg,
                  skip_head: float = 0.0, skip_tail: float = 0.0) -> list[tuple[float, float]]:
    """Seconds that are confidently speech, not near music/SFX, and outside manual head/tail skips."""
    n = len(tl)
    music = np.array([r["music"] >= cfg.music_thr for r in tl], dtype=bool)
    fx = np.array([_row_fx(r) >= cfg.fx_thr for r in tl], dtype=bool)
    speech = np.array([r["speech"] >= cfg.speech_thr for r in tl], dtype=bool)
    bad = music | fx
    g = int(math.ceil(cfg.music_guard_s))
    if g and bad.any():
        k = np.convolve(bad.astype(int), np.ones(2 * g + 1, dtype=int), mode="same") > 0
        bad = k
    ok = speech & ~bad
    t = np.arange(n)
    ok &= (t >= skip_head) & (t + 1 <= total_s - skip_tail)
    regions, start = [], None
    for i, flag in enumerate(list(ok) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= cfg.min_region_s:
                regions.append((float(start), float(min(i, total_s))))
            start = None
    return regions


# ------------------------------------------------------------------ pause slicing

def frame_features(y16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """10 ms hop RMS (dB) and voicing (normalised autocorr peak 70–400 Hz) on 25 ms frames."""
    flen, hop = int(0.025 * AN_SR), int(HOP_S * AN_SR)
    if len(y16) < flen:
        return np.full(1, -120.0), np.zeros(1)
    fr = np.lib.stride_tricks.sliding_window_view(y16, flen)[::hop]
    n = len(fr)
    rms_db = np.empty(n, dtype=np.float32)
    voicing = np.empty(n, dtype=np.float32)
    window = np.hanning(flen)
    lo, hi = AN_SR // 400, AN_SR // 70
    # Chunk long episodes so 2–3 h files do not allocate a multi-GB FFT spectrogram.
    chunk = 8192
    for i in range(0, n, chunk):
        sl = fr[i:i + chunk]
        rms_db[i:i + chunk] = 20 * np.log10(np.sqrt(np.mean(sl.astype(np.float64) ** 2, axis=1)) + 1e-9)
        x = sl - sl.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(x * window, n=2 * flen, axis=1)
        ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :flen]
        voicing[i:i + chunk] = ac[:, lo:hi].max(axis=1) / (ac[:, 0] + 1e-12)
    return rms_db, voicing


def slice_region(
    rms_db: np.ndarray,
    voicing: np.ndarray,
    r0: float,
    r1: float,
    cfg: Cfg,
    bucket_counts: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Cut one clean region at real pauses, targeting Spec §1A 15% short / 65% core / 20% long."""
    if bucket_counts is None:
        bucket_counts = {"short": 0, "core": 0, "long": 0}
    a, b = int(r0 / HOP_S), min(int(r1 / HOP_S), len(rms_db))
    if b - a < int(cfg.min_clip_s / HOP_S):
        return []
    seg = rms_db[a:b]
    hi = float(np.percentile(seg, 95))
    floor = float(np.percentile(seg, 8))
    thr = max(floor + 0.30 * (hi - floor), hi - 38.0)
    active = seg > thr
    # pauses = runs of inactive frames >= min_pause
    pauses: list[tuple[int, int]] = []
    i, n = 0, len(active)
    while i < n:
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            if (j - i) * HOP_S >= cfg.min_pause_s and i > 0 and j < n:
                pauses.append((i, j))
            i = j
        else:
            i += 1
    # speech island bounds
    act_idx = np.flatnonzero(active)
    if not len(act_idx):
        return []
    first, last = int(act_idx[0]), int(act_idx[-1]) + 1
    cuts = [p for p in pauses if first < p[0] and p[1] < last]
    pause_before = {p[1]: p[1] - p[0] for p in cuts}
    pause_after = {p[0]: p[1] - p[0] for p in cuts}

    clips: list[tuple[int, int]] = []
    cur = first
    while cur < last:
        cands = [p for p in cuts if p[0] > cur]
        end = None
        rem_s = (last - cur) * HOP_S
        if not cands:
            end_frame = last
        else:
            short_cands = [p for p in cands if cfg.min_clip_s <= (p[0] - cur) * HOP_S < cfg.short_max_s]
            core_cands = [p for p in cands if cfg.short_max_s <= (p[0] - cur) * HOP_S <= cfg.soft_max_s]
            long_cands = [p for p in cands if cfg.soft_max_s < (p[0] - cur) * HOP_S <= cfg.hard_max_s]
            within_hard = [p for p in cands if (p[0] - cur) * HOP_S <= cfg.hard_max_s]

            tot_b = sum(bucket_counts.values())
            want_short = (tot_b >= 3) and (bucket_counts["short"] / max(1, tot_b) < cfg.target_short_share)
            want_long = (tot_b >= 2) and (bucket_counts["long"] / max(1, tot_b) < cfg.target_long_share)

            if rem_s <= cfg.soft_max_s:
                end_frame, end = last, None
            elif want_short and short_cands:
                end = max(short_cands, key=lambda p: (p[1] - p[0], p[0]))
                end_frame = end[0]
            elif want_long and long_cands:
                end = max(long_cands, key=lambda p: (p[1] - p[0], p[0]))
                end_frame = end[0]
            elif core_cands:
                # prefer longest pause in 3–11 s window (natural sentence boundary)
                end = max(core_cands, key=lambda p: (p[1] - p[0], p[0]))
                end_frame = end[0]
            elif within_hard:
                end = max(within_hard, key=lambda p: (p[1] - p[0], p[0]))
                end_frame = end[0]
            else:
                # no usable pause within hard max → skip to next pause and drop this stretch
                end = cands[0]
                clips.append((cur, -end[0]))
                cur = end[1]
                continue
        est_s = (end_frame - cur) * HOP_S
        if est_s >= cfg.min_clip_s:
            bkey = "short" if est_s < cfg.short_max_s else ("core" if est_s <= cfg.soft_max_s else "long")
            bucket_counts[bkey] += 1
        clips.append((cur, end_frame))
        if end is None:
            break
        cur = end[1]

    out = []
    for s, e in clips:
        if e < 0:
            continue
        # Available silence room before s and after e (in 10 ms frames).
        # Frame i spans [i*10ms, i*10ms + 25ms], so speech ends up to +2 frames past e.
        left_room = pause_before.get(s, s if s == first else 0)
        right_room = pause_after.get(e, len(seg) - e if e == last else 0)
        pre = int(cfg.pre_pad_s / HOP_S)
        post = int(cfg.post_pad_s / HOP_S)
        s_onset = s
        e_offset = min(len(seg), e + 2)
        # breath guard: unvoiced energetic run right before the first voiced frame
        lead = slice(s, min(e, s + int(0.6 / HOP_S)))
        lv = voicing[a + lead.start: a + lead.stop]
        breath_ms = 0.0
        voiced_rel = np.flatnonzero(lv > 0.45)
        if len(voiced_rel) and voiced_rel[0] * HOP_S >= 0.18:
            pre_gap = seg[s: s + voiced_rel[0]]
            dip = np.flatnonzero(pre_gap < thr - 3.0)
            if len(dip):
                s_onset = s + int(dip[-1])
                breath_ms = round(float(dip[-1]) * HOP_S * 1000, 1)
                pre = min(pre, 3)
        pad_l = min(pre, max(0, left_room // 2)) if s_onset == s else pre
        max_r = max(0, right_room - 3)  # keep clear of next word's onset
        pad_r = min(post, max(0, max_r // 2)) if e in pause_after else min(post, max_r)
        cs = max(0, s_onset - pad_l)
        ce = min(len(seg), e_offset + pad_r)
        dur = (ce - cs) * HOP_S
        if dur < cfg.min_clip_s or dur > cfg.hard_max_s + 1.0:
            continue
        out.append({
            "start_sec": round(r0 + cs * HOP_S, 3),
            "end_sec": round(r0 + ce * HOP_S, 3),
            "duration_sec": round(dur, 3),
            "length_bucket": "short" if dur < cfg.short_max_s else ("core" if dur <= cfg.soft_max_s else "long"),
            "lead_breath_ms": breath_ms,
            "pause_before_s": round(left_room * HOP_S, 3) if left_room > 0 else None,
            "pause_after_s": round(right_room * HOP_S, 3) if right_room > 0 else None,
        })
    return out


# --------------------------------------------------------------------- speakers

class SpeakerEmbedder:
    def __init__(self, device: str):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.torch = torch
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(SV_MODEL, revision=SV_REV)
        self.model = WavLMForXVector.from_pretrained(SV_MODEL, revision=SV_REV).to(device).eval()

    def embed(self, waves: list[np.ndarray], batch: int = 16) -> np.ndarray:
        outs = []
        for i in range(0, len(waves), batch):
            grp = [w[: 12 * AN_SR] for w in waves[i:i + batch]]
            inp = self.fe(grp, sampling_rate=AN_SR, return_tensors="pt", padding=True)
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with self.torch.inference_mode():
                e = self.model(**inp).embeddings
            e = self.torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
            outs.append(e)
        return np.concatenate(outs) if outs else np.zeros((0, 512), np.float32)


def cluster_speakers(emb: np.ndarray, thr: float = 0.80) -> np.ndarray:
    """Greedy centroid clustering (cosine). Largest clusters first; labels 0..k-1 by size."""
    if not len(emb):
        return np.zeros(0, int)
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(emb) == 1:
        return np.zeros(1, int)
    z = linkage(emb, method="average", metric="cosine")
    lab = fcluster(z, t=1.0 - thr, criterion="distance") - 1
    order = [c for c, _ in Counter(lab).most_common()]
    remap = {c: i for i, c in enumerate(order)}
    return np.array([remap[c] for c in lab], int)


# --------------------------------------------------------------------------- ASR

class Nava:
    def __init__(self, device: str):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.proc = WhisperProcessor.from_pretrained(ASR_MODEL, revision=ASR_REV)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            ASR_MODEL, revision=ASR_REV, dtype=self.dtype, use_safetensors=True).to(device).eval()

    def transcribe(self, waves: list[np.ndarray], beams: int = 1) -> list[tuple[str, float]]:
        feats = self.proc.feature_extractor(
            waves, sampling_rate=AN_SR, return_tensors="pt", return_attention_mask=True
        )
        x = feats.input_features.to(self.device, self.dtype)
        attn = feats.attention_mask.to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                x, attention_mask=attn, language="fa", task="transcribe",
                num_beams=beams, do_sample=False, max_new_tokens=224,
                return_dict_in_generate=True, output_scores=True,
            )
        texts = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
        # mean token log-prob of the generated text (excludes forced prompt tokens)
        scores = self.model.compute_transition_scores(out.sequences, out.scores,
                                                      out.beam_indices if beams > 1 else None,
                                                      normalize_logits=True).float().cpu().numpy()
        res = []
        eos = self.model.generation_config.eos_token_id
        gen = out.sequences[:, -scores.shape[1]:].cpu().numpy()
        for t, sc, g in zip(texts, scores, gen):
            mask = (g != eos) & np.isfinite(sc)
            lp = float(sc[mask].mean()) if mask.any() else -9.0
            res.append((t.strip(), round(lp, 4)))
        return res


def repetition_score(text: str) -> float:
    """Share of words belonging to an immediately repeated 1–4-gram (Whisper loop detector)."""
    w = text.split()
    if len(w) < 6:
        return 0.0
    rep = 0
    for n in (1, 2, 3, 4):
        for i in range(len(w) - 2 * n + 1):
            if w[i:i + n] == w[i + n:i + 2 * n]:
                rep = max(rep, n)
    loops = sum(1 for i in range(len(w) - 2) if w[i] == w[i + 1] == w[i + 2])
    return round(min(1.0, loops / len(w) + (0.2 if rep >= 3 else 0.0)), 3)


# ------------------------------------------------------------------------- QA

def bandwidth_khz(y48: np.ndarray) -> float:
    """Highest frequency within 50 dB of the 300–3000 Hz speech band median (MP3 lowpass detector)."""
    if len(y48) < 4096:
        return 0.0
    fr, psd = signal.welch(y48, OUT_SR, nperseg=4096)
    db = 10 * np.log10(psd + 1e-20)
    ref = np.median(db[(fr > 300) & (fr < 3000)])
    ok = np.flatnonzero(db > ref - 50.0)
    return round(float(fr[ok.max()]) / 1000.0, 2) if len(ok) else 0.0


def hard_clip_share(w: np.ndarray) -> float:
    """Detect real flat-top digital clipping (consecutive pegged samples), NOT harmless MP3 float overs."""
    if len(w) < 4:
        return 0.0
    mag = np.abs(w)
    flat = (mag[:-1] >= 0.995) & (mag[1:] >= 0.995) & (np.abs(np.diff(w)) < 1e-4)
    # 3+ consecutive identical pegged samples
    runs = flat[:-1] & flat[1:]
    return float(np.mean(runs))


PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
NUMBER_HINT_RE = re.compile(r"[0-9۰-۹٠-٩]|تومان|ریال|دلار|یورو|درصد|ساعت|میلیون|میلیارد|هزار")


def text_metadata(text: str) -> dict[str, Any]:
    """Extract Spec §2 content diversity tags (numbers, questions, FA-EN code-switching, Persian share)."""
    words = text.split()
    chars_nospace = len(text.replace(" ", ""))
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    fa_chars = len(PERSIAN_CHAR_RE.findall(text))
    return {
        "word_count": len(words),
        "char_count": chars_nospace,
        "has_numbers": bool(NUMBER_HINT_RE.search(text)),
        "has_question": ("؟" in text) or ("?" in text),
        "has_latin": bool(LATIN_WORD_RE.search(text)),
        "persian_ratio": round(fa_chars / max(1, alpha_chars), 3) if alpha_chars else 0.0,
    }


def infer_gender_from_f0(f0_values: list[float]) -> str:
    """Estimate M/F from speaker-level median F0 across clips (<165 Hz = M, >=165 Hz = F)."""
    valid = [float(x) for x in f0_values if x is not None and 60.0 <= float(x) <= 400.0]
    if not valid:
        return "U"
    med = float(np.median(valid))
    return "M" if med < 165.0 else "F"


def qa_reasons(r: dict[str, Any], cfg: Cfg) -> list[str]:
    reasons = []
    if r["bandwidth_khz"] < cfg.min_bandwidth_khz:
        reasons.append("bandwidth")
    if r["clip_share"] > cfg.max_clip_share:
        reasons.append("clipping")
    if r["snr_proxy_db"] < cfg.min_snr_db:
        reasons.append("snr")
    if r.get("periodicity") is not None and float(r["periodicity"]) < cfg.min_periodicity:
        reasons.append("periodicity")
    if r.get("hnr") is not None and float(r["hnr"]) < cfg.min_hnr:
        reasons.append("hnr")
    if r["music_max"] >= cfg.music_thr:
        reasons.append("music")
    if float(r.get("fx_max") or 0.0) >= cfg.fx_thr:
        reasons.append("fx")
    if r.get("purity") is not None and r["purity"] < cfg.min_purity:
        reasons.append("multi_speaker")
    if r["spk_sim"] < cfg.min_spk_sim:
        reasons.append("speaker_outlier")
    if r["asr_logprob"] < cfg.min_asr_logprob:
        reasons.append("asr_low_conf")
    if not r["text"]:
        reasons.append("empty_text")
    else:
        if not (cfg.cps_range[0] <= r["cps"] <= cfg.cps_range[1]):
            reasons.append("cps")
        if r.get("persian_ratio", 1.0) < 0.50:
            reasons.append("non_persian")
    if r["repetition"] >= 0.15:
        reasons.append("asr_loop")
    if r["lead_breath_ms"] >= 350:
        reasons.append("lead_breath")
    return reasons


# ------------------------------------------------------------------- sources.csv

def load_sources(input_dir: Path) -> list[dict[str, str]]:
    p = input_dir / "sources.csv"
    if not p.is_file():
        return []
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cmd_init(args: argparse.Namespace) -> None:
    input_dir = Path(args.input)
    existing = {r["file"]: r for r in load_sources(input_dir)}
    rows = []
    for path in sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS):
        rel = path.relative_to(input_dir).as_posix()
        row = {c: "" for c in SOURCE_COLUMNS}
        row.update(existing.get(rel, {}))
        row["file"] = rel
        if not row.get("sha256"):
            row["sha256"] = sha256_file(path)
        info = ffprobe(path)
        row.update({k: str(info[k]) for k in ("duration_sec", "sample_rate", "bit_rate_kbps", "channels")})
        row["recording_id"] = row["recording_id"] or f"pod:{slug(path.stem)}"
        row["show"] = row["show"] or slug(path.stem)
        row["license_tier"] = row["license_tier"] or "pending_review"
        row["include"] = row["include"] or "1"
        row["skip_head_sec"] = row["skip_head_sec"] or "0"
        row["skip_tail_sec"] = row["skip_tail_sec"] or "0"
        warn = []
        if info["sample_rate"] < 44100:
            warn.append("sr<44.1k")
        if info["bit_rate_kbps"] < 128:
            warn.append("bitrate<128k")
        if warn and not row["notes"]:
            row["notes"] = ";".join(warn)
        rows.append(row)
    with (input_dir / "sources.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {input_dir / 'sources.csv'} ({len(rows)} files). Fill show / speakers / gender / license_tier.")


# -------------------------------------------------------------------------- run

def process_recording(src: dict[str, str], input_dir: Path, out: Path, cfg: Cfg, models: dict[str, Any],
                      beams: int, asr_batch: int, max_clips: int = 0) -> dict[str, Any]:
    rid = src["recording_id"]
    rdir = out / "recordings" / slug(rid)
    rdir.mkdir(parents=True, exist_ok=True)
    done = rdir / "done.json"
    if done.is_file():
        return json.loads(done.read_text())
    t0 = time.time()
    path = input_dir / src["file"]
    y48 = decode(path, OUT_SR)
    y16 = signal.resample_poly(y48, 1, 3).astype(np.float32)
    total = len(y48) / OUT_SR
    log = lambda m: print(f"[{rid}] {m} ({time.time() - t0:.0f}s)", flush=True)
    log(f"decoded {total / 60:.1f} min")

    tl_path = rdir / "timeline.jsonl"
    tl = read_jsonl(tl_path)
    low_vram = bool(models.get("low_vram"))
    dev = str(models.get("device") or "cpu")
    if not tl:
        if low_vram:
            _move_model(models["ast"], dev)
        tl = models["ast"].timeline(y16, win_s=cfg.win_s, batch=int(models.get("ast_batch") or 32))
        if low_vram:
            _move_model(models["ast"], "cpu")
        write_jsonl(tl_path, tl)
    if models.get("timeline_only"):
        return {"recording_id": rid, "timeline_only": True}
    log("music timeline")
    regions = clean_regions(tl, total, cfg, float(src.get("skip_head_sec") or 0), float(src.get("skip_tail_sec") or 0))
    clean_s = sum(b - a for a, b in regions)

    rms_db, voicing = frame_features(y16)
    clips: list[dict[str, Any]] = []
    bucket_counts = {"short": 0, "core": 0, "long": 0}
    for ri, (a, b) in enumerate(regions):
        for c in slice_region(rms_db, voicing, a, b, cfg, bucket_counts=bucket_counts):
            c["region"] = ri
            clips.append(c)
    log(f"{len(regions)} clean regions = {clean_s / 60:.1f} min → {len(clips)} clips (buckets={bucket_counts})")
    if max_clips and len(clips) > max_clips:
        # Take evenly spaced consecutive pairs across start/middle/end so test runs cover the full episode
        step = max(1, len(clips) // max_clips)
        clips = clips[::step][:max_clips]
        log(f"sampled {len(clips)} clips (--max-clips={max_clips})")

    waves16 = [y16[int(c["start_sec"] * AN_SR): int(c["end_sec"] * AN_SR)] for c in clips]
    # speakers: whole clip + halves for purity
    sv_batch = int(models.get("sv_batch") or (8 if low_vram else 16))
    if low_vram:
        _move_model(models["sv"], dev)
    emb = models["sv"].embed(waves16, batch=sv_batch)
    halves_idx, halves = [], []
    for i, w in enumerate(waves16):
        if len(w) >= 4 * AN_SR:
            m = len(w) // 2
            halves_idx.append(i)
            halves += [w[:m], w[m:]]
    hemb = models["sv"].embed(halves, batch=sv_batch) if halves else np.zeros((0, 512))
    if low_vram:
        _move_model(models["sv"], "cpu")
    purity = {i: float(hemb[2 * k] @ hemb[2 * k + 1]) for k, i in enumerate(halves_idx)}
    labels = cluster_speakers(emb, thr=cfg.min_spk_sim)
    cents = {}
    for lab in sorted(set(labels.tolist())):
        c = emb[labels == lab].mean(axis=0)
        cents[lab] = c / (np.linalg.norm(c) + 1e-9)
    if cents:
        cl_ids = np.array(sorted(cents.keys()), dtype=np.int32)
        cl_vecs = np.stack([cents[k] for k in cl_ids]).astype(np.float32)
        cl_cnts = np.array([int(np.sum(labels == k)) for k in cl_ids], dtype=np.int32)
        np.savez(rdir / "centroids.npz", cluster_ids=cl_ids, centroids=cl_vecs, counts=cl_cnts)
    log(f"speakers: {dict(Counter(labels.tolist()).most_common(5))}")

    # ASR (sorted by length for efficient batching)
    order = sorted(range(len(clips)), key=lambda i: len(waves16[i]))
    asr: dict[int, tuple[str, float]] = {}
    if low_vram:
        _move_model(models["asr"], dev)
    for k in range(0, len(order), asr_batch):
        idx = order[k:k + asr_batch]
        for i, res in zip(idx, models["asr"].transcribe([waves16[i] for i in idx], beams=beams)):
            asr[i] = res
        if (k // asr_batch) % 20 == 0:
            log(f"asr {min(k + asr_batch, len(order))}/{len(order)}")
    if low_vram:
        _move_model(models["asr"], "cpu")

    from data.studio_harvester import studio_acoustics
    from nimruz_tts.textnorm import normalize_for_tts

    rows = []
    adir = rdir / "audio"
    adir.mkdir(exist_ok=True)
    music_s = np.array([r["music"] for r in tl])
    fx_s = np.array([_row_fx(r) for r in tl])
    for i, c in enumerate(clips):
        s48, e48 = int(c["start_sec"] * OUT_SR), int(c["end_sec"] * OUT_SR)
        w48 = y48[s48:e48]
        clip_share = hard_clip_share(w48)
        peak = float(np.abs(w48).max()) if len(w48) else 0.0
        gain = min(1.0, 0.891 / peak) if peak > 0 else 1.0  # attenuate only, to -1 dBFS
        energy_db = round(float(20 * math.log10(float(np.sqrt(np.mean((w48 * gain) ** 2))) + 1e-9)), 2) if len(w48) else -90.0
        w16 = waves16[i]
        try:
            ac = studio_acoustics(w16, sr=AN_SR, raw_clip_share=clip_share) if len(w16) >= AN_SR else {}
        except Exception:
            ac = {}
        t_lo, t_hi = int(c["start_sec"]), int(math.ceil(c["end_sec"]))
        text_raw, lp = asr[i]
        text = normalize_for_tts(text_raw, expand_numbers=False, keep_harakat=True) if text_raw else ""
        tmeta = text_metadata(text)
        lab = int(labels[i])
        name = f"{i + 1:05d}.flac"
        rec = {
            "id": f"{rid}:{i + 1:05d}",
            "recording_id": rid,
            "clip_index": i + 1,
            **c,
            "audio_file": f"recordings/{slug(rid)}/audio/{name}",
            "asr_text": text_raw,
            "text": text,
            **tmeta,
            "asr_logprob": lp,
            "cps": round(tmeta["char_count"] / max(c["duration_sec"], 0.1), 2),
            "repetition": repetition_score(text),
            "cluster": lab,
            "spk_sim": round(float(emb[i] @ cents[lab]), 4),
            "purity": round(purity[i], 4) if i in purity else None,
            "music_max": round(float(music_s[t_lo:t_hi].max()) if t_hi > t_lo else 0.0, 4),
            "fx_max": round(float(fx_s[t_lo:t_hi].max()) if t_hi > t_lo else 0.0, 4),
            "bandwidth_khz": bandwidth_khz(w48),
            "energy_db": energy_db,
            "peak_dbfs": round(20 * math.log10(peak + 1e-9), 2),
            "gain_db": round(20 * math.log10(gain), 2),
            "clip_share": round(clip_share, 6),
            "snr_proxy_db": ac.get("snr_proxy_db", 0.0),
            "hnr": ac.get("hnr", 0.0),
            "periodicity": ac.get("periodicity", 0.0),
            "f0_hz": ac.get("f0_hz"),
        }
        reasons = qa_reasons(rec, cfg)
        rec["status"] = "hold" if reasons else "review"
        rec["reason"] = ",".join(reasons)
        sf.write(adir / name, (w48 * gain).astype(np.float32), OUT_SR, subtype="PCM_24")
        rows.append(rec)
    # adjacency: same region, same speaker cluster, consecutive within 2.5 s
    for prev, cur in zip(rows, rows[1:]):
        if (
            cur["region"] == prev["region"]
            and cur["cluster"] == prev["cluster"]
            and cur["start_sec"] - prev["end_sec"] <= 2.5
        ):
            cur["prev_id"] = prev["id"]
    write_jsonl(rdir / "clips.jsonl", rows)
    rv = [r for r in rows if r["status"] == "review"]
    summary = {
        "recording_id": rid, "file": src["file"], "duration_min": round(total / 60, 2),
        "clean_region_min": round(clean_s / 60, 2), "clips": len(rows), "review_clips": len(rv),
        "review_min": round(sum(r["duration_sec"] for r in rv) / 60, 2),
        "clusters": {str(k): v for k, v in Counter(r["cluster"] for r in rows).most_common()},
        "hold_reasons": dict(Counter(x for r in rows for x in r["reason"].split(",") if x)),
        "seconds": round(time.time() - t0, 1), "version": VERSION,
    }
    done.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(json.dumps(summary, ensure_ascii=False))
    return summary


def cmd_run(args: argparse.Namespace) -> None:
    input_dir, out = Path(args.input), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    srcs = load_sources(input_dir)
    if not srcs:
        raise SystemExit(f"No {input_dir}/sources.csv — run `init` first.")
    srcs = [s for s in srcs if s.get("include", "1") not in ("0", "no", "false")]
    if args.files:
        srcs = [s for s in srcs if s["file"] in args.files or s["recording_id"] in args.files]
    cfg = Cfg(music_thr=args.music_thr, fx_thr=args.fx_thr, music_guard_s=args.music_guard)
    device = args.device or pick_device()
    low_vram = bool(args.low_vram or _is_low_vram_cuda(device))
    load_dev = "cpu" if low_vram else device
    if str(device).startswith("cuda"):
        import torch
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"device={device} low_vram={low_vram} files={len(srcs)} ast_batch={args.ast_batch} sv_batch={args.sv_batch} asr_batch={args.asr_batch}", flush=True)
    models: dict[str, Any] = {"ast": MusicTagger(load_dev), "device": device, "low_vram": low_vram,
                              "ast_batch": args.ast_batch, "sv_batch": args.sv_batch}
    if args.timeline_only:
        models["timeline_only"] = True
    else:
        models.update(sv=SpeakerEmbedder(load_dev), asr=Nava(load_dev))
        if low_vram and device.startswith("cuda"):
            # Keep AST/Nava in FP16 for VRAM safety when staged onto GPU
            models["ast"].model = models["ast"].model.half()
            models["asr"].dtype = models["asr"].torch.float16
            models["asr"].model = models["asr"].model.half()
    (out / "config.json").write_text(json.dumps({
        "version": VERSION, "cfg": cfg.__dict__, "asr": [ASR_MODEL, ASR_REV], "music": [AST_MODEL, AST_REV],
        "speaker": [SV_MODEL, SV_REV], "beams": args.beams, "input": str(input_dir)}, indent=2, default=list))
    for s in srcs:
        process_recording(s, input_dir, out, cfg, models, beams=args.beams, asr_batch=args.asr_batch,
                          max_clips=args.max_clips)


# ------------------------------------------------------------------------- pack

def _load_speaker_registry(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load persistent cross-batch speaker registry (`speaker_registry.npz`)."""
    if path is None or not path.is_file():
        return {}
    z = np.load(path, allow_pickle=False)
    ids = z["speaker_ids"].tolist()
    vecs = z["centroids"]
    counts = z["counts"].tolist()
    genders = z["genders"].tolist()
    gsources = z["gender_sources"].tolist()
    members_raw = json.loads(str(z["members_json"].item())) if "members_json" in z else {}
    shows_raw = json.loads(str(z["shows_json"].item())) if "shows_json" in z else {}
    reg: dict[str, dict[str, Any]] = {}
    for sid, vec, cnt, g, gs in zip(ids, vecs, counts, genders, gsources):
        v = np.asarray(vec, dtype=np.float32)
        v = v / (np.linalg.norm(v) + 1e-9)
        reg[str(sid)] = {
            "centroid": v,
            "count": int(cnt),
            "gender": str(g),
            "gender_source": str(gs),
            "members": set(members_raw.get(str(sid), [])),
            "shows": set(shows_raw.get(str(sid), [])),
        }
    return reg


def _save_speaker_registry(path: Path | None, reg: dict[str, dict[str, Any]]) -> None:
    if path is None or not reg:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sids = sorted(reg.keys())
    vecs = np.stack([reg[s]["centroid"] for s in sids]).astype(np.float32)
    counts = np.array([int(reg[s]["count"]) for s in sids], dtype=np.int32)
    genders = np.array([str(reg[s]["gender"]) for s in sids])
    gsources = np.array([str(reg[s]["gender_source"]) for s in sids])
    members_json = json.dumps({s: sorted(reg[s]["members"]) for s in sids}, ensure_ascii=False)
    shows_json = json.dumps({s: sorted(reg[s].get("shows") or []) for s in sids}, ensure_ascii=False)
    tmp = path.with_suffix(".partial.npz")
    np.savez(
        tmp,
        speaker_ids=np.array(sids),
        centroids=vecs,
        counts=counts,
        genders=genders,
        gender_sources=gsources,
        members_json=np.array(members_json),
        shows_json=np.array(shows_json),
    )
    tmp.replace(path)


def _next_auto_speaker_id(tag: str, used_ids: set[str]) -> str:
    prefix = f"pod:spk_{tag}"
    max_num = 0
    for sid in used_ids:
        if sid.startswith(prefix) and sid[len(prefix):].isdigit():
            max_num = max(max_num, int(sid[len(prefix):]))
    n = max_num + 1
    while f"{prefix}{n:02d}" in used_ids:
        n += 1
    return f"{prefix}{n:02d}"


def _recording_show(rid: str, srcs: dict[str, dict[str, str]]) -> str:
    return str((srcs.get(rid) or {}).get("show") or rid)


def _manual_speaker_id(rid: str, cid: int, srcs: dict[str, dict[str, str]]) -> str:
    s = srcs.get(rid) or {}
    spks = [x.strip() for x in (s.get("speakers") or "").split(";") if x.strip()]
    if spks and cid < len(spks):
        name = spks[cid]
        return name if name.startswith("pod:") else f"pod:{slug(name)}"
    return ""


def _group_centroid(idxs: list[int], vecs: list[np.ndarray], counts: list[int]) -> np.ndarray:
    wsum = sum(vecs[i] * counts[i] for i in idxs)
    return (wsum / (np.linalg.norm(wsum) + 1e-9)).astype(np.float32)


def _cluster_keys_show_aware(
    keys: list[tuple[str, int]],
    vecs: list[np.ndarray],
    counts: list[int],
    srcs: dict[str, dict[str, str]],
    same_show_thr: float,
    cross_show_thr: float,
) -> dict[tuple[str, int], int]:
    """Merge cluster centroids with a same-show threshold and a stricter cross-show threshold."""
    groups: list[list[int]] = [[i] for i in range(len(keys))]
    changed = True
    while changed and len(groups) > 1:
        changed = False
        best: tuple[float, int, int] | None = None
        cents = [_group_centroid(g, vecs, counts) for g in groups]
        shows = [{_recording_show(keys[i][0], srcs) for i in g} for g in groups]
        names = [{_manual_speaker_id(keys[i][0], keys[i][1], srcs) for i in g} - {""} for g in groups]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                sim = float(cents[i] @ cents[j])
                share_name = bool(names[i] & names[j])
                need = same_show_thr if (shows[i] & shows[j]) else cross_show_thr
                if share_name or sim >= need:
                    if best is None or sim > best[0]:
                        best = (sim, i, j)
        if best is not None:
            _, i, j = best
            groups[i] = groups[i] + groups[j]
            del groups[j]
            changed = True
    key_to_gid: dict[tuple[str, int], int] = {}
    for gid, idxs in enumerate(groups):
        for i in idxs:
            key_to_gid[keys[i]] = gid
    return key_to_gid


def link_speakers_across_recordings(
    out: Path,
    by_rec: dict[str, list[dict[str, Any]]],
    srcs: dict[str, dict[str, str]],
    thr: float = Cfg.cross_rec_spk_thr,
    registry_path: Path | None = None,
    cross_show_thr: float = Cfg.cross_show_spk_thr,
) -> tuple[dict[tuple[str, int], str], dict[str, tuple[str, str]], dict[str, float | None]]:
    """Link same-voice clusters across episodes (and across batches via `registry_path`).

    Same-show clusters link at `thr` (default 0.90). Different shows link only at
    `cross_show_thr` (default 0.94), unless they share an explicit manual speaker name.

    Returns:
      - key_to_spk: {(recording_id, local_cluster): global_speaker_id}
      - spk_gender: {global_speaker_id: (gender_MFU, source_manual_or_auto)}
      - spk_med_f0: {global_speaker_id: median_f0_hz}
    """
    keys: list[tuple[str, int]] = []
    vecs: list[np.ndarray] = []
    counts: list[int] = []
    key_vec: dict[tuple[str, int], tuple[np.ndarray, int]] = {}
    for rid in sorted(by_rec.keys()):
        cpath = out / "recordings" / slug(rid) / "centroids.npz"
        if cpath.is_file():
            z = np.load(cpath)
            cnts = z["counts"].tolist() if "counts" in z else [1] * len(z["cluster_ids"])
            for cid, vec, cnt in zip(z["cluster_ids"].tolist(), z["centroids"], cnts):
                v = np.asarray(vec, dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-9)
                k = (rid, int(cid))
                keys.append(k)
                vecs.append(v)
                counts.append(max(1, int(cnt)))
                key_vec[k] = (v, max(1, int(cnt)))
    key_to_gid: dict[tuple[str, int], int] = {}
    if vecs:
        key_to_gid = _cluster_keys_show_aware(keys, vecs, counts, srcs, thr, cross_show_thr)

    # Group clips by global cluster ID (fallback: per-recording local cluster if centroids.npz missing)
    next_gid = (max(key_to_gid.values()) + 1) if key_to_gid else 0
    gid_clips: dict[int, list[dict[str, Any]]] = defaultdict(list)
    gid_keys: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for rid, rr in by_rec.items():
        for r in rr:
            k = (rid, int(r["cluster"]))
            if k not in key_to_gid:
                key_to_gid[k] = next_gid
                next_gid += 1
            gid = key_to_gid[k]
            gid_clips[gid].append(r)
            if k not in gid_keys[gid]:
                gid_keys[gid].append(k)

    # Order global speakers by total reviewable duration descending
    ordered_gids = sorted(
        gid_clips.keys(),
        key=lambda g: sum(r["duration_sec"] for r in gid_clips[g] if r["status"] == "review"),
        reverse=True,
    )

    registry = _load_speaker_registry(registry_path)
    member_to_sid = {mk: sid for sid, entry in registry.items() for mk in entry["members"]}
    used_ids: set[str] = set(registry.keys())

    key_to_spk: dict[tuple[str, int], str] = {}
    spk_gender: dict[str, tuple[str, str]] = {}
    spk_med_f0: dict[str, float | None] = {}

    for gid in ordered_gids:
        rr = gid_clips[gid]
        f0s = [float(r["f0_hz"]) for r in rr if r.get("f0_hz") is not None and 60.0 <= float(r["f0_hz"]) <= 400.0]
        med_f0 = round(float(np.median(f0s)), 1) if f0s else None
        auto_g = infer_gender_from_f0(f0s)

        # Weighted mean centroid for this global cluster (for cross-batch linking)
        g_vecs = [key_vec[k] for k in gid_keys[gid] if k in key_vec]
        g_cent: np.ndarray | None = None
        g_cnt = 0
        if g_vecs:
            wsum = sum(v * cnt for v, cnt in g_vecs)
            g_cnt = sum(cnt for _, cnt in g_vecs)
            g_cent = (wsum / (np.linalg.norm(wsum) + 1e-9)).astype(np.float32)

        # Check if any recording in this global cluster supplied manual speaker names / genders
        # Supports both single-speaker (`pegah`) and semicolon-separated multi-speaker (`ali;sara`)
        manual_name, manual_g = "", ""
        for rid, cid in gid_keys[gid]:
            s = srcs.get(rid, {})
            spks = [x.strip() for x in (s.get("speakers") or "").split(";") if x.strip()]
            gends = [x.strip().upper() for x in (s.get("gender") or "").split(";") if x.strip()]
            if spks and cid < len(spks):
                manual_name = spks[cid]
                if gends and cid < len(gends) and gends[cid] in ("M", "F"):
                    manual_g = gends[cid]
                elif len(gends) == 1 and gends[0] in ("M", "F"):
                    manual_g = gends[0]
                break

        g = manual_g or auto_g
        g_src = "manual" if manual_g else "auto_f0"
        mkeys = [f"{rid}#{cid}" for rid, cid in gid_keys[gid]]

        if manual_name:
            spk_id = manual_name if manual_name.startswith("pod:") else f"pod:{slug(manual_name)}"
        else:
            # 1) Idempotent re-pack: reuse existing registry ID if any member key is already registered
            reused = next((member_to_sid[mk] for mk in mkeys if mk in member_to_sid), "")
            # 2) Cross-batch centroid match: same show >= thr, different show >= cross_show_thr
            if not reused and g_cent is not None and registry:
                g_shows = {_recording_show(rid, srcs) for rid, _cid in gid_keys[gid]}
                best_sid, best_sim = "", -1.0
                for r_sid, entry in registry.items():
                    sim = float(g_cent @ entry["centroid"])
                    entry_shows = set(entry.get("shows") or [])
                    need = thr if (g_shows & entry_shows) else cross_show_thr
                    if sim >= need and sim > best_sim:
                        best_sim, best_sid = sim, r_sid
                if best_sid:
                    reused = best_sid
            if reused:
                spk_id = reused
                if not manual_g and registry[reused]["gender_source"] == "manual":
                    g = registry[reused]["gender"]
                    g_src = "manual"
            else:
                tag = g.lower() if g in ("M", "F") else "u"
                spk_id = _next_auto_speaker_id(tag, used_ids)

        used_ids.add(spk_id)
        for k in gid_keys[gid]:
            key_to_spk[k] = spk_id
        spk_gender[spk_id] = (g, g_src)
        spk_med_f0[spk_id] = med_f0

        # Update persistent cross-batch speaker registry (skip re-weighting already-registered members)
        g_shows = {_recording_show(rid, srcs) for rid, _cid in gid_keys[gid]}
        if g_cent is not None:
            if spk_id in registry:
                entry = registry[spk_id]
                new_mkeys = [mk for mk in mkeys if mk not in entry["members"]]
                if new_mkeys:
                    tot_c = entry["count"] + g_cnt
                    merged = entry["centroid"] * entry["count"] + g_cent * g_cnt
                    entry["centroid"] = (merged / (np.linalg.norm(merged) + 1e-9)).astype(np.float32)
                    entry["count"] = tot_c
                    entry["members"].update(new_mkeys)
                entry.setdefault("shows", set()).update(g_shows)
                if g_src == "manual" or entry["gender"] == "U":
                    entry["gender"] = g
                    entry["gender_source"] = g_src
            else:
                registry[spk_id] = {
                    "centroid": g_cent,
                    "count": max(1, g_cnt),
                    "gender": g,
                    "gender_source": g_src,
                    "members": set(mkeys),
                    "shows": set(g_shows),
                }

    _save_speaker_registry(registry_path, registry)
    return key_to_spk, spk_gender, spk_med_f0


def _stratified_sample(rows: list[dict[str, Any]], k: int, rng: random.Random, key: str = "recording_id") -> list[dict[str, Any]]:
    if len(rows) <= k:
        out = list(rows)
        rng.shuffle(out)
        return out
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key, ""))].append(r)
    for v in groups.values():
        rng.shuffle(v)
    picked: list[dict[str, Any]] = []
    gnames = sorted(groups.keys())
    while len(picked) < k:
        progressed = False
        for g in gnames:
            if groups[g] and len(picked) < k:
                picked.append(groups[g].pop())
                progressed = True
        if not progressed:
            break
    return picked


def cmd_pack(args: argparse.Namespace) -> None:
    from data.studio_harvester import is_excluded_text, load_frozen_validation_hashes

    out = Path(args.out)
    cfgj = json.loads((out / "config.json").read_text())
    input_dir = Path(args.input or cfgj["input"])
    srcs = {s["recording_id"]: s for s in load_sources(input_dir)}
    frozen_hashes = load_frozen_validation_hashes()

    rows: list[dict[str, Any]] = []
    for clips in sorted((out / "recordings").glob("*/clips.jsonl")):
        rows += read_jsonl(clips)

    by_rec: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_rec[r["recording_id"]].append(r)

    cat_dir = Path(args.catalog_dir) if args.catalog_dir else out.parent
    key_to_spk, spk_gender, spk_med_f0 = link_speakers_across_recordings(
        out,
        by_rec,
        srcs,
        thr=Cfg.cross_rec_spk_thr,
        registry_path=cat_dir / "speaker_registry.npz",
        cross_show_thr=Cfg.cross_show_spk_thr,
    )
    auto_shows: dict[str, set[str]] = defaultdict(set)
    for rid, rr in by_rec.items():
        show = srcs.get(rid, {}).get("show") or rid
        for r in rr:
            spk = key_to_spk[(rid, int(r["cluster"]))]
            if str(spk).startswith("pod:spk_"):
                auto_shows[spk].add(str(show))
    for spk, shows in sorted(auto_shows.items()):
        if len(shows) > 1:
            print(
                f"WARNING: auto speaker {spk} spans {len(shows)} shows: {', '.join(sorted(shows))}",
                flush=True,
            )

    manifest: list[dict[str, Any]] = []
    val_leaks = 0
    for rid, rr in by_rec.items():
        s = srcs.get(rid, {})
        speakers = [x.strip() for x in (s.get("speakers") or "").split(";") if x.strip()]
        show = s.get("show") or rid
        episode = s.get("episode") or ""
        for r in rr:
            spk = key_to_spk[(rid, int(r["cluster"]))]
            g, g_src = spk_gender[spk]
            status, reason = r["status"], r["reason"]
            if speakers and int(r["cluster"]) >= len(speakers) and status == "review":
                status, reason = "hold", "not_main_speaker"
            if r.get("text") and frozen_hashes:
                excl = is_excluded_text(r["text"], frozen_hashes)
                if excl == "validation_leak":
                    val_leaks += 1
                    status = "hold"
                    reason = ",".join(x for x in (reason, "validation_leak") if x)
            dur = float(r["duration_sec"])
            lb = r.get("length_bucket") or ("short" if dur < 3.0 else ("core" if dur <= 11.0 else "long"))
            tmeta = text_metadata(r.get("text", ""))
            manifest.append({
                "id": r["id"],
                "audio_path": r["audio_file"],
                "speaker_id": spk,
                "gender": g,
                "gender_source": g_src,
                "recording_id": rid,
                "show": show,
                "episode": episode,
                "clip_index": r["clip_index"],
                "start_sec": r["start_sec"],
                "end_sec": r["end_sec"],
                "duration_sec": dur,
                "length_bucket": lb,
                "text": r["text"],
                "asr_text": r["asr_text"],
                "word_count": r.get("word_count", tmeta["word_count"]),
                "char_count": r.get("char_count", tmeta["char_count"]),
                "has_numbers": r.get("has_numbers", tmeta["has_numbers"]),
                "has_question": r.get("has_question", tmeta["has_question"]),
                "has_latin": r.get("has_latin", tmeta["has_latin"]),
                "style": s.get("style") or "conversational",
                "is_consecutive": False,  # recomputed below strictly on reviewable same-speaker pairs
                "prev_id": r.get("prev_id"),
                "license_tier": s.get("license_tier") or "pending_review",
                "license_note": s.get("license_note") or "",
                "source_sha256": s.get("sha256", ""),
                "denoised": False,
                "approved": False,
                "status": status,
                "reason": reason,
                "asr_model": f"{ASR_MODEL}@{ASR_REV[:8]}",
                **{k: r.get(k) for k in ("asr_logprob", "cps", "spk_sim", "purity", "music_max", "fx_max", "bandwidth_khz",
                                         "energy_db", "snr_proxy_db", "hnr", "periodicity", "f0_hz",
                                         "peak_dbfs", "gain_db", "lead_breath_ms", "pause_before_s", "pause_after_s")},
            })

    # Verified consecutive pairs: prev_id exists, both review, same speaker_id
    by_id = {m["id"]: m for m in manifest}
    for m in manifest:
        pid = m.get("prev_id")
        if pid and pid in by_id:
            pm = by_id[pid]
            if m["status"] == "review" and pm["status"] == "review" and m["speaker_id"] == pm["speaker_id"]:
                m["is_consecutive"] = True

    write_jsonl(out / "manifest.jsonl", manifest)
    review = [m for m in manifest if m["status"] == "review"]
    hold = [m for m in manifest if m["status"] == "hold"]

    # Stratified blind listening pack: 30 review + 10 hold spread across recordings/speakers
    rng = random.Random(args.seed)
    pack = _stratified_sample(review, 30, rng, key="speaker_id") + _stratified_sample(hold, 10, rng, key="recording_id")
    rng.shuffle(pack)
    ldir = out / "listening"
    ldir.mkdir(exist_ok=True)
    key_rows = []
    with (ldir / "listening.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "speaker_id", "gender", "dur_s", "text", "verdict(PASS/BORDER/REJECT)", "notes"])
        for k, m in enumerate(pack):
            name = f"{k + 1:03d}.flac"
            data, sr = sf.read(out / m["audio_path"])
            sf.write(ldir / name, data, sr, subtype="PCM_24")
            w.writerow([name, m["speaker_id"], m["gender"], round(m["duration_sec"], 2), m["text"], "", ""])
            key_rows.append({"file": name, **m})
    write_jsonl(ldir / "listening_key.jsonl", key_rows)

    # Speaker roster & Spec §1–§3 diversity audit
    total_rev_s = sum(m["duration_sec"] for m in review) or 1e-9
    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in review:
        by_spk[m["speaker_id"]].append(m)

    speakers_roster = []
    for spk_id, items in sorted(by_spk.items(), key=lambda kv: sum(x["duration_sec"] for x in kv[1]), reverse=True):
        dur_s = sum(x["duration_sec"] for x in items)
        recs = sorted({x["recording_id"] for x in items})
        bc = Counter(x["length_bucket"] for x in items)
        g, g_src = spk_gender[spk_id]
        speakers_roster.append({
            "speaker_id": spk_id,
            "gender": g,
            "gender_source": g_src,
            "median_f0_hz": spk_med_f0.get(spk_id),
            "sessions_count": len(recs),
            "recordings": recs,
            "review_clips": len(items),
            "review_min": round(dur_s / 60.0, 2),
            "share": round(dur_s / total_rev_s, 4),
            "buckets": {b: bc.get(b, 0) for b in ("short", "core", "long")},
            "consecutive_pairs": sum(1 for x in items if x["is_consecutive"]),
            "mean_hnr": round(float(np.mean([x["hnr"] for x in items if x.get("hnr") is not None] or [0.0])), 3),
            "mean_snr_db": round(float(np.mean([x["snr_proxy_db"] for x in items if x.get("snr_proxy_db") is not None] or [0.0])), 1),
        })
    (out / "speakers.json").write_text(json.dumps(speakers_roster, indent=2, ensure_ascii=False) + "\n")

    gender_balance = {}
    for g in ("M", "F", "U"):
        g_spks = [s for s in speakers_roster if s["gender"] == g]
        if g_spks:
            g_sec = sum(x["duration_sec"] for x in review if x["gender"] == g)
            gender_balance[g] = {
                "speakers": len(g_spks),
                "review_min": round(g_sec / 60.0, 2),
                "share": round(g_sec / total_rev_s, 4),
            }

    bucket = Counter(m["length_bucket"] for m in review)
    max_share = speakers_roster[0]["share"] if speakers_roster else 0.0
    summ = {
        "version": VERSION,
        "clips": len(manifest),
        "review_clips": len(review),
        "review_hours": round(sum(m["duration_sec"] for m in review) / 3600, 3),
        "hold_hours": round(sum(m["duration_sec"] for m in hold) / 3600, 3),
        "length_buckets": {k: round(bucket.get(k, 0) / max(1, len(review)), 3) for k in ("short", "core", "long")},
        "length_target_spec": {"short": 0.15, "core": 0.65, "long": 0.20},
        "speakers_count": len(speakers_roster),
        "multi_session_speakers": sum(1 for s in speakers_roster if s["sessions_count"] >= 2),
        "max_speaker_share": max_share,
        "gender_balance": gender_balance,
        "speakers_review_min": {s["speaker_id"]: s["review_min"] for s in speakers_roster},
        "content_tags": {
            "has_numbers": sum(1 for m in review if m["has_numbers"]),
            "has_question": sum(1 for m in review if m["has_question"]),
            "has_latin": sum(1 for m in review if m["has_latin"]),
        },
        "consecutive_pairs": sum(1 for m in review if m["is_consecutive"]),
        "frozen_validation_leaks_blocked": val_leaks,
        "hold_reasons": dict(Counter(x for m in manifest for x in m["reason"].split(",") if x)),
        "approved": 0,
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False) + "\n")
    _export_batch_csvs(out, manifest, speakers_roster)
    from data.podcast_catalog import update_catalog
    update_catalog(out, catalog_dir=cat_dir)
    print(f"catalog updated: {cat_dir / 'catalog.json'} & {cat_dir / 'dashboard.html'}")
    print(json.dumps(summ, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------------- upload

DATASET_CARD = """---
license: other
private: true
language: [fa]
task_categories: [text-to-speech]
pretty_name: Pashmak podcast studio clips
---
# Pashmak podcast studio clips (private, quarantine)

Hand-picked Persian podcasts, processed by `data/podcast_ingest.py` ({version}).
48 kHz mono 24-bit FLAC, music/jingle regions dropped (never denoised), pause-sliced,
WavLM-SV speaker check, transcripts from `{asr}`. Every row is `approved=false` until
human listening; per-row `license_tier` comes from the uploader's sources.csv.
Not for redistribution.
"""


def _export_batch_csvs(out: Path, manifest: list[dict[str, Any]], speakers_roster: list[dict[str, Any]]) -> None:
    """Write flat Excel/Pandas-friendly CSVs (`clips.csv`, `speakers.csv`, `recordings.csv`) for PC↔Kaggle sync."""
    clip_cols = [
        "id", "status", "reason", "speaker_id", "gender", "show", "episode", "recording_id",
        "clip_index", "start_sec", "end_sec", "duration_sec", "length_bucket", "is_consecutive",
        "prev_id", "hnr", "periodicity", "snr_proxy_db", "bandwidth_khz", "music_max", "fx_max",
        "spk_sim", "purity", "asr_logprob", "cps", "lead_breath_ms", "style", "license_tier",
        "license_note", "audio_path", "text",
    ]
    with (out / "clips.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=clip_cols)
        w.writeheader()
        for m in manifest:
            w.writerow({k: m.get(k, "") for k in clip_cols})

    spk_cols = [
        "speaker_id", "gender", "gender_source", "median_f0_hz", "sessions_count",
        "review_min", "share", "review_clips", "short", "core", "long",
        "consecutive_pairs", "mean_hnr", "mean_snr_db", "recordings",
    ]
    with (out / "speakers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=spk_cols)
        w.writeheader()
        for s in speakers_roster:
            bk = s.get("buckets") or {}
            w.writerow({
                **{k: s.get(k, "") for k in spk_cols if k not in ("short", "core", "long", "recordings")},
                "short": bk.get("short", 0),
                "core": bk.get("core", 0),
                "long": bk.get("long", 0),
                "recordings": ";".join(s.get("recordings") or []),
            })

    by_rec: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in manifest:
        by_rec[m["recording_id"]].append(m)
    rec_cols = ["recording_id", "show", "episode", "license_tier", "clips", "review_clips", "review_min", "hold_clips", "hold_reasons"]
    with (out / "recordings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rec_cols)
        w.writeheader()
        for rid, items in sorted(by_rec.items()):
            rev = [x for x in items if x.get("status") == "review"]
            hld = [x for x in items if x.get("status") != "review"]
            first = items[0] if items else {}
            hr = Counter(r for x in hld for r in str(x.get("reason") or "").split(",") if r)
            w.writerow({
                "recording_id": rid,
                "show": first.get("show", ""),
                "episode": first.get("episode", ""),
                "license_tier": first.get("license_tier", ""),
                "clips": len(items),
                "review_clips": len(rev),
                "review_min": round(sum(float(x.get("duration_sec", 0.0)) for x in rev) / 60.0, 2),
                "hold_clips": len(hld),
                "hold_reasons": ";".join(f"{k}:{v}" for k, v in hr.most_common()),
            })


def _merge_registries(local_path: Path, remote_path: Path) -> None:
    """Merge remote HF `speaker_registry.npz` into local registry without losing local entries."""
    rem = _load_speaker_registry(remote_path)
    loc = _load_speaker_registry(local_path)
    if not rem:
        return
    if not loc:
        _save_speaker_registry(local_path, rem)
        return
    for sid, r_ent in rem.items():
        if sid not in loc:
            loc[sid] = r_ent
        else:
            l_ent = loc[sid]
            new_m = r_ent["members"] - l_ent["members"]
            if new_m:
                tot = l_ent["count"] + r_ent["count"]
                merged = l_ent["centroid"] * l_ent["count"] + r_ent["centroid"] * r_ent["count"]
                l_ent["centroid"] = (merged / (np.linalg.norm(merged) + 1e-9)).astype(np.float32)
                l_ent["count"] = tot
                l_ent["members"].update(new_m)
            l_ent.setdefault("shows", set()).update(r_ent.get("shows") or set())
            if r_ent["gender_source"] == "manual" and l_ent["gender_source"] != "manual":
                l_ent["gender"] = r_ent["gender"]
                l_ent["gender_source"] = "manual"
    _save_speaker_registry(local_path, loc)


def pull_registry_from_hf(repo_id: str, cat_dir: Path) -> bool:
    """Download `registry/speaker_registry.npz` from private HF repo and merge locally."""
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except Exception:
        return False
    if not getattr(info, "private", False):
        raise SystemExit(f"Refusing to sync: {repo_id} is not private")
    siblings = {f.rfilename for f in (info.siblings or [])}
    if "registry/speaker_registry.npz" not in siblings:
        return False
    tmp_dir = cat_dir / "_hf_reg_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        dl = Path(api.hf_hub_download(repo_id=repo_id, filename="registry/speaker_registry.npz", repo_type="dataset", local_dir=str(tmp_dir)))
        _merge_registries(cat_dir / "speaker_registry.npz", dl)
        return True
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_sync(args: argparse.Namespace) -> None:
    """Sync PC & Kaggle batches via private HF (`speaker_registry.npz` + CSVs + unified catalog/dashboard)."""
    from huggingface_hub import HfApi
    from data.podcast_catalog import update_catalog

    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.repo_info(args.repo, repo_type="dataset")
    if not getattr(info, "private", False):
        raise SystemExit(f"Refusing to sync: {args.repo} is not private")
    siblings = sorted(f.rfilename for f in (info.siblings or []))

    # 1. Pull & merge global speaker_registry.npz
    reg_pulled = pull_registry_from_hf(args.repo, root)
    print(f"[sync] speaker_registry.npz merged={reg_pulled}", flush=True)

    # 2. Pull lightweight metadata + CSVs + listening.csv for all remote batches (NO multi-GB FLACs!)
    remote_batches = sorted({
        p.split("/")[1] for p in siblings
        if p.startswith("data/") and len(p.split("/")) >= 3 and p.endswith(("/summary.json", "/metadata.jsonl"))
    })
    synced_dir = root / "_synced_hf"
    synced_dir.mkdir(parents=True, exist_ok=True)
    want_suffixes = ("/summary.json", "/speakers.json", "/config.json", "/clips.csv", "/speakers.csv", "/recordings.csv", "/listening/listening.csv")

    all_clip_rows: list[dict[str, str]] = []
    all_spk_rows: list[dict[str, Any]] = []
    all_batch_rows: list[dict[str, Any]] = []

    for bname in remote_batches:
        local_bdir = root / bname
        target_bdir = local_bdir if (local_bdir / "summary.json").is_file() else (synced_dir / bname)
        target_bdir.mkdir(parents=True, exist_ok=True)
        prefix = f"data/{bname}/"
        for fn in siblings:
            if fn.startswith(prefix) and any(fn.endswith(sfx) for sfx in want_suffixes):
                rel_sub = fn[len(prefix):]
                dst = target_bdir / rel_sub
                if not dst.is_file() or target_bdir == synced_dir / bname:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dl = Path(api.hf_hub_download(repo_id=args.repo, filename=fn, repo_type="dataset"))
                    dst.write_bytes(dl.read_bytes())
        # Ensure synced remote batch appears in catalog.json & dashboard.html
        if (target_bdir / "summary.json").is_file():
            update_catalog(target_bdir, catalog_dir=root, uploaded_repo=args.repo, batch_name=bname)
        cpath = target_bdir / "clips.csv"
        if cpath.is_file():
            with cpath.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    all_clip_rows.append({"batch": bname, **row})

    # Rebuild catalog cleanly across local + synced HF batches and export global CSVs
    cat_path = root / "catalog.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8")) if cat_path.is_file() else {}
    for sp in cat.get("speakers") or []:
        bk = sp.get("buckets") or {}
        all_spk_rows.append({
            "speaker_id": sp["speaker_id"], "gender": sp["gender"], "median_f0_hz": sp.get("median_f0_hz", ""),
            "sessions_count": sp["sessions_count"], "review_min": sp["review_min"], "share": sp["share"],
            "review_clips": sp["review_clips"], "short": bk.get("short", 0), "core": bk.get("core", 0),
            "long": bk.get("long", 0), "consecutive_pairs": sp["consecutive_pairs"],
            "mean_hnr": sp["mean_hnr"], "mean_snr_db": sp["mean_snr_db"],
            "batches": ";".join(sp.get("batches") or []), "recordings": ";".join(sp.get("recordings") or []),
        })
    for bname, b in sorted((cat.get("batches") or {}).items()):
        bs = b.get("summary") or {}
        all_batch_rows.append({
            "batch": bname, "recordings": len(b.get("recordings") or []),
            "review_clips": bs.get("review_clips", 0), "total_clips": bs.get("clips", 0),
            "review_hours": bs.get("review_hours", 0.0), "hold_hours": bs.get("hold_hours", 0.0),
            "speakers_count": bs.get("speakers_count", 0), "consecutive_pairs": bs.get("consecutive_pairs", 0),
            "uploaded_repo": b.get("uploaded_repo", ""), "updated_at": b.get("updated_at", ""),
        })

    if all_spk_rows:
        with (root / "all_speakers.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_spk_rows[0].keys()))
            w.writeheader()
            w.writerows(all_spk_rows)
    if all_batch_rows:
        with (root / "all_batches.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_batch_rows[0].keys()))
            w.writeheader()
            w.writerows(all_batch_rows)
    if all_clip_rows:
        with (root / "all_clips.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_clip_rows[0].keys()))
            w.writeheader()
            w.writerows(all_clip_rows)

    print(
        f"[sync] synced {len(remote_batches)} remote batch(es) from {args.repo} -> "
        f"{root / 'all_batches.csv'}, {root / 'all_speakers.csv'}, {root / 'dashboard.html'}",
        flush=True,
    )


def cmd_upload(args: argparse.Namespace) -> None:
    import shutil
    from huggingface_hub import HfApi
    out = Path(args.out)
    manifest = read_jsonl(out / "manifest.jsonl")
    keep = [m for m in manifest if m["status"] in args.status]
    stage = out / "_hf_stage"
    if stage.exists():
        shutil.rmtree(stage)
    batch = args.batch_name or out.name
    try:
        (stage / "data" / batch).mkdir(parents=True)
        meta = []
        for m in keep:
            rel = Path("data") / batch / m["audio_path"].replace("recordings/", "").replace("/audio/", "/")
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.hardlink_to((out / m["audio_path"]).resolve())
            meta.append({
                "file_name": rel.relative_to(Path("data") / batch).as_posix(),
                **m,
                "audio_path": rel.as_posix(),
            })
        write_jsonl(stage / "data" / batch / "metadata.jsonl", meta)
        for f in ("summary.json", "speakers.json", "config.json", "clips.csv", "speakers.csv", "recordings.csv"):
            if (out / f).is_file():
                (stage / "data" / batch / f).write_text((out / f).read_text(encoding="utf-8"), encoding="utf-8")
        # Include blind listening pack so Kaggle batches can be ear-audited locally
        ldir = out / "listening"
        if ldir.is_dir():
            dst_l = stage / "data" / batch / "listening"
            dst_l.mkdir(parents=True, exist_ok=True)
            for lf in sorted(ldir.iterdir()):
                if lf.is_file():
                    (dst_l / lf.name).hardlink_to(lf.resolve())
        # Sync updated cross-batch speaker registry into private HF registry/
        cat_dir = Path(args.catalog_dir) if args.catalog_dir else out.parent
        reg_file = cat_dir / "speaker_registry.npz"
        if reg_file.is_file():
            (stage / "registry").mkdir(parents=True, exist_ok=True)
            (stage / "registry" / "speaker_registry.npz").write_bytes(reg_file.read_bytes())
        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(args.repo, repo_type="dataset")
        if not getattr(info, "private", False):
            raise SystemExit(f"Refusing to upload: {args.repo} is not private")
        readme = stage / "README.md"
        readme.write_text(DATASET_CARD.format(version=VERSION, asr=f"{ASR_MODEL}@{ASR_REV[:8]}"))
        api.upload_folder(folder_path=str(stage), repo_id=args.repo, repo_type="dataset",
                          commit_message=f"{batch}: {len(keep)} clips ({','.join(args.status)})")
        from data.podcast_catalog import update_catalog
        update_catalog(out, catalog_dir=cat_dir, uploaded_repo=args.repo, batch_name=batch)
        print(f"uploaded {len(keep)} clips → https://huggingface.co/datasets/{args.repo} (private)")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--input", required=True)
    p = sub.add_parser("run")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--files", nargs="*", default=[])
    p.add_argument("--device", default="")
    p.add_argument("--beams", type=int, default=1)
    p.add_argument("--asr-batch", type=int, default=8)
    p.add_argument("--ast-batch", type=int, default=32, help="AST music-tagger window batch (raise to fill GPU)")
    p.add_argument("--sv-batch", type=int, default=16, help="WavLM speaker-embedding batch (raise to fill GPU)")
    p.add_argument("--low-vram", action="store_true", help="stage AST/WavLM/Nava on GPU one at a time (auto-enabled on <=8.5 GB CUDA)")
    p.add_argument("--music-thr", type=float, default=Cfg.music_thr)
    p.add_argument("--fx-thr", type=float, default=Cfg.fx_thr)
    p.add_argument("--music-guard", type=float, default=Cfg.music_guard_s)
    p.add_argument("--max-clips", type=int, default=0, help="cap clips per recording (fast smoke test)")
    p.add_argument("--timeline-only", action="store_true", help="only compute music timelines (calibration)")
    p = sub.add_parser("pack")
    p.add_argument("--out", required=True)
    p.add_argument("--input", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--catalog-dir", default="", help="universal catalog dir (default: parent of --out)")
    p = sub.add_parser("upload")
    p.add_argument("--out", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--batch-name", default="")
    p.add_argument("--status", nargs="+", default=["review"])
    p.add_argument("--catalog-dir", default="", help="universal catalog dir (default: parent of --out)")
    p = sub.add_parser("catalog", help="rebuild universal catalog.json + dashboard.html from all packed batches")
    p.add_argument("--root", required=True, help="folder containing batch subdirectories")
    p = sub.add_parser("sync", help="sync speaker_registry.npz, CSVs, and unified dashboard across PC & Kaggle via private HF")
    p.add_argument("--repo", required=True, help="private HF dataset repo (e.g. xmanii/pashmak-podcast-studio)")
    p.add_argument("--root", required=True, help="universal podcast_ingest root (e.g. outputs/podcast_ingest)")
    args = ap.parse_args()
    if args.cmd == "catalog":
        from data.podcast_catalog import update_catalog
        root = Path(args.root).resolve()
        cat_path = root / "catalog.json"
        prev_repos: dict[str, str] = {}
        if cat_path.is_file():
            old = json.loads(cat_path.read_text(encoding="utf-8"))
            prev_repos = {k: str(v.get("uploaded_repo") or "") for k, v in (old.get("batches") or {}).items()}
            cat_path.unlink()
        for summ in sorted(root.glob("*/summary.json")):
            bname = summ.parent.name
            update_catalog(summ.parent, catalog_dir=root, uploaded_repo=prev_repos.get(bname, ""))
        print(f"rebuilt {root / 'catalog.json'} & {root / 'dashboard.html'}")
        return
    {"init": cmd_init, "run": cmd_run, "pack": cmd_pack, "upload": cmd_upload, "sync": cmd_sync}[args.cmd](args)


if __name__ == "__main__":
    main()
