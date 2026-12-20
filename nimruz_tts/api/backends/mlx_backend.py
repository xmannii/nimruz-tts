"""Apple Silicon MLX inference backend for Caramel-2 / Pashmak (dev & local demo)."""

from __future__ import annotations

import importlib.util
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nimruz_tts.api.audio import master_audio
from nimruz_tts.api.backends.base import (
    AUDIO_START_ID,
    SAMPLE_RATE,
    SCHEDULES,
    STYLES,
    CaramelTokenizer,
    SynthesisResult,
    TTSBackend,
    guidance_schedule,
    score_candidates,
)
from nimruz_tts.api.voices import inspect_voices_safetensors
from nimruz_tts.pashmak3 import STYLE_VECTOR_DIM, build_style_vector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class MLXStyleEncoder(nn.Module):
    """Exact Apple Silicon MLX mirror of `ContinuousStyleEncoder` for Pashmak-3 inference."""

    def __init__(self, style_dim: int = STYLE_VECTOR_DIM, hidden_dim: int = 256, lm_hidden: int = 2048, dit_hidden: int = 1024):
        super().__init__()
        self.in_proj = nn.Linear(style_dim, hidden_dim, bias=True)
        self.mid_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.to_lm = nn.Linear(hidden_dim, lm_hidden, bias=True)
        self.to_dit = nn.Linear(hidden_dim, dit_hidden, bias=True)

    def __call__(self, style_vec: mx.array) -> Tuple[mx.array, mx.array]:
        h = nn.silu(self.in_proj(style_vec))
        h = nn.silu(self.mid_proj(h))
        return self.to_lm(h), self.to_dit(h)


def _load_caramel_module(weights_dir: Path):
    """Import Caramel-2 MLX module without mutating sys.path."""
    candidates = [
        weights_dir / "caramel.py",
        REPO_ROOT / "weights" / "caramel-2" / "caramel.py",
    ]
    caramel_py = next((p for p in candidates if p.exists()), None)
    if caramel_py is None:
        raise FileNotFoundError(f"caramel.py not found in {weights_dir} or weights/caramel-2/")
    spec = importlib.util.spec_from_file_location("_pashmak_caramel_mlx", str(caramel_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {caramel_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _combine_continuation_prompt(prev_text: str, curr_text: str) -> str:
    """Combine previous and current chunk prompts while keeping Option 2A `<text>/<phon>` tags unified."""
    p = prev_text.strip()
    c = curr_text.strip()
    marker = "</text><phon>"
    if (
        p.startswith("<text>")
        and p.endswith("</phon>")
        and marker in p
        and c.startswith("<text>")
        and c.endswith("</phon>")
        and marker in c
    ):
        p_raw, p_ph = p[len("<text>") : -len("</phon>")].split(marker, 1)
        c_raw, c_ph = c[len("<text>") : -len("</phon>")].split(marker, 1)
        return f"<text>{p_raw} {c_raw}</text><phon>{p_ph} {c_ph}</phon>"
    return f"{p} {c}".strip()


class MLXTTSBackend(TTSBackend):
    """Caramel-2 / Pashmak MLX backend supporting arbitrary pre-baked voices and 320 ms streaming."""

    backend_name = "mlx"
    device = "apple-silicon-mlx"
    sample_rate = SAMPLE_RATE

    def __init__(self, weights_dir: Path, voices_path: Optional[Path] = None) -> None:
        self.weights_dir = Path(weights_dir).resolve()
        self.voices_path = (voices_path or (self.weights_dir / "voices.safetensors")).resolve()
        # MLX compiled Metal graphs and streams are thread-local; pin all MLX work
        # (init, voice reload, synthesize, stream) to one dedicated worker thread.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pashmak-mlx")
        self._lock = threading.Lock()
        self._executor.submit(self._init_on_worker).result()

    def _init_on_worker(self) -> None:
        mx.set_memory_limit(6 * 1024**3)
        mx.set_cache_limit(256 * 1024**2)

        caramel_mod = _load_caramel_module(self.weights_dir)
        self.cfg = json.loads((self.weights_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.sample_rate = int(self.cfg.get("sample_rate", SAMPLE_RATE))

        self.tokenizer = CaramelTokenizer(self.weights_dir / "tokenizer.json")
        self.model = caramel_mod.CaramelAcousticModel(self.cfg)
        self.style_encoder: Optional[MLXStyleEncoder] = None
        p3_meta = self.cfg.get("pashmak3") or {}
        if p3_meta.get("style_encoder"):
            sc = p3_meta["style_encoder"]
            self.style_encoder = MLXStyleEncoder(
                style_dim=int(sc.get("style_dim", STYLE_VECTOR_DIM)),
                hidden_dim=int(sc.get("hidden_dim", 256)),
                lm_hidden=int(self.cfg["backbone"]["hidden_size"]),
                dit_hidden=int(self.cfg["flow"]["hidden_size"]),
            )
            self._load_pashmak3_checkpoint(self.weights_dir / "model.safetensors")
        else:
            self.model.load_checkpoint(self.weights_dir / "model.safetensors")
        self.vocoder = caramel_mod.CaramelVocoder(
            self.weights_dir / "vocoder.safetensors",
            self.cfg["vocoder_rates"],
        )

        self.voices: Dict[str, Dict[str, object]] = {}
        self._flow_steps: Dict[int, object] = {}
        self._ar_steps: Dict[tuple[int, int], object] = {}
        self._sched_cache: Dict[tuple[int, str], tuple[mx.array, mx.array, mx.array, int]] = {}
        self._reload_voices_on_worker(self.voices_path)

    def _load_pashmak3_checkpoint(self, path: Path) -> None:
        raw = mx.load(str(path))
        style_weights = []
        acoustic_raw = {}
        for k, v in raw.items():
            if k.startswith("style_encoder."):
                style_weights.append((k[len("style_encoder.") :], v.astype(mx.bfloat16)))
            else:
                acoustic_raw[k] = v
        renamed = {
            (k[len("feat_decoder.") :] if k.startswith("feat_decoder.estimator.") else k): v.astype(mx.bfloat16)
            for k, v in acoustic_raw.items()
        }
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[: -len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = mx.concatenate([renamed[qk], renamed[kk], renamed[vk]], axis=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[: -len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = mx.concatenate([renamed[gk], renamed[uk]], axis=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.model.load_weights(list(fused.items()), strict=True)
        if self.style_encoder is not None and style_weights:
            self.style_encoder.load_weights(style_weights, strict=True)
            mx.eval(self.style_encoder.parameters())
        mx.eval(self.model.parameters())

    def _style_embs(self, style: str) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        if self.style_encoder is None:
            return None, None
        vec = mx.array([build_style_vector(tone=style, studio_cleanliness=1.0)], dtype=mx.bfloat16)
        s_lm, s_dit = self.style_encoder(vec)
        return s_lm, s_dit

    def list_voice_ids(self) -> List[str]:
        return list(self.voices.keys())

    def _reload_voices_on_worker(self, voices_path: Path) -> List[str]:
        resolved = Path(voices_path).resolve()
        voice_ids = list(inspect_voices_safetensors(resolved).keys())
        raw_voices = mx.load(str(resolved))
        loaded: Dict[str, Dict[str, object]] = {}
        for vid in voice_ids:
            for key, stack in (
                ("bk", self.model.base_lm),
                ("bv", self.model.base_lm),
                ("rk", self.model.residual_lm),
                ("rv", self.model.residual_lm),
            ):
                depth = int(raw_voices[f"{vid}.{key}"].shape[0])
                if depth != len(stack.layers):
                    raise ValueError(
                        f"Voice {vid!r} cache {key} has {depth} layers, expected {len(stack.layers)}. "
                        "Rebake the voice bank against this checkpoint."
                    )
            loaded[vid] = {
                "bk": raw_voices[f"{vid}.bk"].astype(mx.bfloat16),
                "bv": raw_voices[f"{vid}.bv"].astype(mx.bfloat16),
                "rk": raw_voices[f"{vid}.rk"].astype(mx.bfloat16),
                "rv": raw_voices[f"{vid}.rv"].astype(mx.bfloat16),
                "vec": np.array(raw_voices[f"{vid}.vec"], dtype=np.float32),
            }
        self.voices = loaded
        self.voices_path = resolved
        return list(loaded.keys())

    def reload_voices(self, voices_path: Path) -> List[str]:
        return self._executor.submit(self._reload_voices_on_worker, voices_path).result()

    def _get_schedule(self, n_steps: int, schedule: str):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = guidance_schedule(n_steps, schedule)
            dts = mx.array(t_span[:-1] - t_span[1:], dtype=mx.float32)
            ws = mx.array(w_np, dtype=mx.float32)
            t_embs = self.model.estimator.time_table(t_span)
            mx.eval(dts, ws, t_embs)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _get_flow_step(self, batch_size: int = 1):
        if batch_size not in self._flow_steps:
            est = self.model.estimator
            b = int(batch_size)

            def step(x, both_mu, t_emb, both_cond, w_s, dt_s):
                vel = est.velocity(x, both_mu, t_emb, both_cond)
                pos_v, neg_v = vel[:b], vel[b:]
                pf, nf = pos_v.astype(mx.float32).reshape(b, -1), neg_v.astype(mx.float32).reshape(b, -1)
                st = mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8)
                base = neg_v * st.reshape(b, 1, 1).astype(pos_v.dtype)
                guided = base + (w_s * (pos_v - base).astype(mx.float32)).astype(pos_v.dtype)
                return x - dt_s.astype(x.dtype) * guided

            self._flow_steps[batch_size] = mx.compile(step)
        return self._flow_steps[batch_size]

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)

            def step(lm_h, pred_feat, pos, style_lm_bias, *caches):
                bk, bv = list(caches[:nb]), list(caches[nb : 2 * nb])
                rk, rv = list(caches[2 * nb : 2 * nb + nr]), list(caches[2 * nb + nr :])
                stop = mx.argmax(m.stop_head(nn.silu(m.stop_proj(lm_h))), axis=-1)
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                lm_in = emb + style_lm_bias
                idx = mx.arange(cache_len, dtype=mx.int32)
                mask = mx.where(
                    idx <= pos,
                    mx.array(0.0, dtype=mx.bfloat16),
                    mx.array(-1e9, dtype=mx.bfloat16),
                )[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(lm_in, bk, bv, pos, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos, mask)
                return (stop, nlm_q[:, 0, :], nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[key] = mx.compile(step)
        return self._ar_steps[key]

    def _prepare_prefix(
        self,
        text: str,
        voice: str,
        style: str,
        schedule: str,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ):
        if voice not in self.voices:
            raise KeyError(f"Unknown voice {voice!r}. Available: {', '.join(self.voices)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        use_cont = prev_text is not None and prev_patches is not None and prev_patches.size > 0
        combined_text = _combine_continuation_prompt(prev_text, text) if use_cont else text  # type: ignore[arg-type]
        prompt_text = f"({STYLES[style]}){combined_text}" if STYLES[style] else combined_text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        curr_only_ids = self.tokenizer.encode(text) if use_cont else text_ids[:-1]

        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])  # type: ignore[union-attr]

        prev_mx: Optional[mx.array] = None
        n_prev = 0
        if use_cont:
            arr = np.asarray(prev_patches, dtype=np.float32)
            if arr.ndim == 3:
                # (1, T_frames, 64) -> reshape into (1, n_patches, patch_size, 64)
                n_frames = arr.shape[1] - (arr.shape[1] % self.patch_size)
                arr = arr[:, :n_frames, :].reshape(1, n_frames // self.patch_size, self.patch_size, self.feat_dim)
            elif arr.ndim == 2:
                n_frames = arr.shape[0] - (arr.shape[0] % self.patch_size)
                arr = arr[:n_frames, :].reshape(1, n_frames // self.patch_size, self.patch_size, self.feat_dim)
            n_prev = int(arr.shape[1])
            if n_prev > 0:
                prev_mx = mx.array(arr, dtype=mx.bfloat16)

        prefix_len = ref_prefix_len + len(text_ids) + n_prev
        cap = min(4096, 6 * max(1, len(curr_only_ids)) + 12)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        style_lm, style_dit = self._style_embs(style)
        style_lm_bias = (
            style_lm[:, None, :]
            if style_lm is not None
            else mx.zeros((1, 1, int(self.cfg["backbone"]["hidden_size"])), dtype=mx.bfloat16)
        )
        tok_mx = mx.array(np.array(text_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        text_emb = m.base_lm.embed_tokens(tok_mx) + style_lm_bias
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        res_h = res_out[:, -1, :]
        prefix_cond = mx.zeros((1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)

        if prev_mx is not None and n_prev > 0:
            # Teacher-force previous chunk audio patches right after AUDIO_START (exact Caramel-2/Pashmak-3 layout)
            prev_emb = m.enc_to_lm_proj(m.feat_encoder(prev_mx))
            bk_prev = mx.stack([kv[0] for kv in base_kvs], axis=0)
            bv_prev = mx.stack([kv[1] for kv in base_kvs], axis=0)
            rk_prev = mx.stack([kv[0] for kv in res_kvs], axis=0)
            rv_prev = mx.stack([kv[1] for kv in res_kvs], axis=0)

            audio_offset = ref_prefix_len + len(text_ids)
            p_enc, base_kvs = m.base_lm(
                prev_emb + style_lm_bias, causal=True, past_kvs=(bk_prev, bv_prev), pos_offset=audio_offset
            )
            p_enc_q = m.fsq_layer(p_enc)
            p_rin = m.fusion_concat_proj(mx.concatenate([p_enc_q, prev_emb], axis=-1))
            p_res, res_kvs = m.residual_lm(p_rin, causal=True, past_kvs=(rk_prev, rv_prev), pos_offset=audio_offset)
            lm_h = p_enc_q[:, -1, :]
            res_h = p_res[:, -1, :]
            prefix_cond = prev_mx[:, -1, :, :]

        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len, style_lm_bias, style_dit

    def _patches(
        self,
        text: str,
        voice: str,
        seed: int,
        steps: int,
        style: str,
        schedule: str,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ) -> Iterator[mx.array]:
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len, style_lm_bias, style_dit = self._prepare_prefix(
            text, voice, style, schedule, prev_text=prev_text, prev_patches=prev_patches
        )
        m = self.model
        mx.random.seed(int(seed))
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        if style_dit is not None:
            # Apply style_dit to positive CFG branch (index 0) and zeros to negative branch (index 1)
            pos_t = t_embs + style_dit[None, :, None, :]
            neg_t = t_embs
            t_embs = mx.concatenate([pos_t, neg_t], axis=1)
        flow_step = self._get_flow_step(1)
        ar_step = self._get_ar_step(cache_len, 1)
        noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        mx.eval(lm_h, res_h, prefix_cond, noise, style_lm_bias, t_embs, *caches)

        for i in range(cap):
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), style_lm_bias, *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    def _patches_batch(
        self,
        text: str,
        voice: str,
        seed: int,
        steps: int,
        style: str,
        schedule: str,
        batch_size: int,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ) -> list:
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(
                self._patches(
                    text, voice, seed, steps, style, schedule, prev_text=prev_text, prev_patches=prev_patches
                )
            )
            return [(mx.concatenate(seq, axis=1), True)]

        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len, style_lm_bias, style_dit = self._prepare_prefix(
            text, voice, style, schedule, prev_text=prev_text, prev_patches=prev_patches
        )
        m = self.model
        lm_h = mx.repeat(lm_h, b, axis=0)
        res_h = mx.repeat(res_h, b, axis=0)
        prefix_cond = mx.repeat(prefix_cond, b, axis=0)
        style_lm_bias = mx.repeat(style_lm_bias, b, axis=0)
        caches = tuple(mx.repeat(c, b, axis=0) for c in caches)

        noises = []
        for k in range(b):
            mx.random.seed(int(seed) + k)
            noises.append(mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16))
        noise = mx.concatenate(noises, axis=1)

        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        if style_dit is not None:
            pos_t = mx.repeat(t_embs + style_dit[None, :, None, :], b, axis=1)
            neg_t = mx.repeat(t_embs, b, axis=1)
            t_embs = mx.concatenate([pos_t, neg_t], axis=1)
        flow_step = self._get_flow_step(b)
        ar_step = self._get_ar_step(cache_len, b)
        mx.eval(lm_h, res_h, prefix_cond, noise, style_lm_bias, t_embs, *caches)

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens: List[int] = []
        runaway_cap = cap

        for i in range(cap):
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(b, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), style_lm_bias, *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)

            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k : k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)

            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

        return [(mx.concatenate(seqs[k], axis=1), done[k]) for k in range(b)]

    def stream(
        self,
        text: str,
        voice: str,
        style: str = "normal",
        steps: int = 8,
        seed: int = 697,
        schedule: str = "cosine125_180",
        chunk_patches: int = 2,
    ) -> Iterator[np.ndarray]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        chunk_n = max(1, int(chunk_patches))
        out_q: queue.Queue[object] = queue.Queue(maxsize=4)
        cancel = threading.Event()
        sentinel = object()

        def _worker() -> None:
            state: dict = {}
            pending: List[mx.array] = []
            try:
                for patch in self._patches(text, voice, seed, steps, style, schedule):
                    if cancel.is_set():
                        return
                    pending.append(patch)
                    if len(pending) == chunk_n:
                        wav = self.vocoder.decode(mx.concatenate(pending, axis=1), state)
                        pending.clear()
                        out_q.put(wav)
                if pending and not cancel.is_set():
                    out_q.put(self.vocoder.decode(mx.concatenate(pending, axis=1), state))
            except Exception as exc:
                out_q.put(exc)
            finally:
                mx.clear_cache()
                out_q.put(sentinel)

        fut = self._executor.submit(_worker)
        try:
            while True:
                item = out_q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item  # type: ignore[misc]
        finally:
            cancel.set()
            # Drain queue so worker never blocks on a full queue when cancelled
            while not fut.done():
                try:
                    out_q.get(timeout=0.05)
                except queue.Empty:
                    pass

    def _synthesize_on_worker(
        self,
        text: str,
        voice: str,
        style: str,
        steps: int,
        best_of: int,
        seed: int,
        schedule: str,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        try:
            raw_cands = self._patches_batch(
                text,
                voice,
                seed,
                steps,
                style,
                schedule,
                best_of,
                prev_text=prev_text,
                prev_patches=prev_patches,
            )
            decoded = []
            for patches_mx, stopped in raw_cands:
                wav = self.vocoder.decode(patches_mx)
                decoded.append((np.array(patches_mx.astype(mx.float32), dtype=np.float32), wav, stopped))
            best_idx = score_candidates(decoded, self.voices[voice]["vec"], self.sample_rate)  # type: ignore[arg-type]
            return decoded[best_idx][1], decoded[best_idx][0]
        finally:
            mx.clear_cache()

    def synthesize_with_patches(
        self,
        text: str,
        voice: str,
        style: str = "normal",
        steps: int = 16,
        best_of: int = 2,
        seed: int = 697,
        schedule: str = "cosine125_180",
        master: bool = True,
        voip_conditioning: bool = False,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ) -> Tuple[SynthesisResult, np.ndarray]:
        """Synthesize an utterance (optionally continuing from previous chunk's latents) and return `(result, patches)`."""
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        wav, patches_np = self._executor.submit(
            self._synthesize_on_worker,
            text,
            voice,
            style,
            steps,
            best_of,
            seed,
            schedule,
            prev_text,
            prev_patches,
        ).result()

        if master:
            wav = master_audio(wav, rate=self.sample_rate, voip_conditioning=voip_conditioning)
        elapsed = time.perf_counter() - t0
        res = SynthesisResult(
            audio=wav.astype(np.float32, copy=False),
            sample_rate=self.sample_rate,
            duration_s=len(wav) / self.sample_rate,
            elapsed_s=elapsed,
            ttfa_s=elapsed,
        )
        return res, patches_np

    def synthesize(
        self,
        text: str,
        voice: str,
        style: str = "normal",
        steps: int = 16,
        best_of: int = 2,
        seed: int = 697,
        schedule: str = "cosine125_180",
        master: bool = True,
        voip_conditioning: bool = False,
    ) -> SynthesisResult:
        res, _ = self.synthesize_with_patches(
            text=text,
            voice=voice,
            style=style,
            steps=steps,
            best_of=best_of,
            seed=seed,
            schedule=schedule,
            master=master,
            voip_conditioning=voip_conditioning,
        )
        return res
