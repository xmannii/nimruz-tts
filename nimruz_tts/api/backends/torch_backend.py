"""Production PyTorch inference backend for 8 GB NVIDIA RTX GPUs (with CPU fallback).

Includes an exact PyTorch mirror of Caramel-2's causal 48 kHz AudioVAE V2 vocoder
(`CaramelTorchVocoder`) so full-utterance and 320 ms streaming decode run natively
in CUDA BF16/FP16 or CPU FP32 with zero MLX dependency.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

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
from nimruz_tts.model_torch import CaramelTorchModel


def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _causal_conv1d(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    pad: int,
    dil: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    if pad > 0:
        x = F.pad(x, (pad, 0))
    return F.conv1d(x, w, b, stride=1, padding=0, dilation=dil, groups=groups)


class CaramelTorchVocoder:
    """Exact PyTorch mirror of Caramel-2's causal AudioVAE V2 decoder (`vocoder.safetensors`).

    Supports both full-utterance decoding (`state=None`) and zero-seam causal
    streaming (`state={}`) across 2-patch (320 ms) chunks.
    """

    def __init__(self, path: Path, rates: List[int], device: torch.device) -> None:
        if device.type == "cpu":
            # Invariant: avoid Apple Silicon PyTorch ARM64 Xbyak depthwise dilated conv1d crash.
            torch.backends.mkldnn.enabled = False

        self.device = device
        self.rates = list(rates)
        raw = load_file(str(path))

        def _conv_w(key: str) -> torch.Tensor:
            # MLX layout: (C_out, K, C_in/groups) -> PyTorch: (C_out, C_in/groups, K)
            return raw[key].float().permute(0, 2, 1).contiguous().to(device)

        def _conv_t_w(key: str) -> torch.Tensor:
            # MLX layout: (C_out, K, C_in) -> PyTorch conv_transpose1d: (C_in, C_out, K)
            return raw[key].float().permute(2, 0, 1).contiguous().to(device)

        def _vec(key: str) -> torch.Tensor:
            return raw[key].float().contiguous().to(device)

        def _param_c(key: str) -> torch.Tensor:
            # MLX layout: (1, 1, C) -> PyTorch channels-first: (1, C, 1)
            return raw[key].float().permute(0, 2, 1).contiguous().to(device)

        self.in0_w = _conv_w("in0.w")
        self.in0_b = _vec("in0.b")
        self.in0_g = int(self.in0_w.shape[0])
        self.in1_w = _conv_w("in1.w")
        self.in1_b = _vec("in1.b")

        self.blocks = []
        for bi, stride in enumerate(self.rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            trim = pad * 2 - (stride % 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                w1 = _conv_w(f"{rp}.w1")
                rus.append(
                    (
                        _param_c(f"{rp}.a0"),
                        w1,
                        _vec(f"{rp}.b1"),
                        int(w1.shape[0]),
                        dil,
                        6 * dil,
                        _param_c(f"{rp}.a2"),
                        _conv_w(f"{rp}.w3"),
                        _vec(f"{rp}.b3"),
                    )
                )
            self.blocks.append(
                (
                    _param_c(f"{bp}.sr_scale"),
                    _param_c(f"{bp}.sr_bias"),
                    _param_c(f"{bp}.up_a"),
                    _conv_t_w(f"{bp}.up_w"),
                    _vec(f"{bp}.up_b").view(1, -1, 1),
                    stride,
                    trim,
                    rus,
                )
            )
        self.out_a = _param_c("out.a")
        self.out_w = _conv_w("out.w")
        self.out_b = _vec("out.b")

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        """Decode ``latents`` of shape ``(1, T_frames, 64)`` into mono 48 kHz float32 waveform."""

        def causal(key, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int, groups: int = 1, dil: int = 1):
            if state is not None:
                if key in state:
                    x = torch.cat([state[key], x], dim=2)
                else:
                    x = F.pad(x, (pad, 0))
                state[key] = x[:, :, -pad:].clone()
                pad = 0
            return _causal_conv1d(x, w, b, pad=pad, dil=dil, groups=groups)

        # (1, T, 64) -> (1, 64, T)
        x = latents.to(device=self.device, dtype=torch.float32).transpose(1, 2).contiguous()
        x = causal("in", x, self.in0_w, self.in0_b, 6, self.in0_g)
        x = _causal_conv1d(x, self.in1_w, self.in1_b, pad=0)

        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                tail = x[:, :, -trim:].clone()
                x = x[:, :, :-trim]
                if i in state:
                    x = torch.cat([x[:, :, :trim] + state[i], x[:, :, trim:]], dim=2)
                state[i] = tail
            elif trim:
                x = x[:, :, :-trim]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _causal_conv1d(_snake(y, a2), w3, b3, pad=0)

        x = torch.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, 0, :].detach().cpu().numpy().astype(np.float32)


def _resolve_torch_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_spec)


def _resolve_torch_dtype(dtype_spec: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype_spec not in mapping:
        raise ValueError(f"Unsupported torch_dtype={dtype_spec!r}")
    dtype = mapping[dtype_spec]
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype


class TorchTTSBackend(TTSBackend):
    """Production PyTorch inference backend (CUDA BF16/FP16 for 8 GB RTX, CPU fallback)."""

    backend_name = "torch"
    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        weights_dir: Path,
        voices_path: Optional[Path] = None,
        device: str = "auto",
        dtype: str = "bf16",
        compile_mode: Optional[str] = None,
    ) -> None:
        self.weights_dir = Path(weights_dir).resolve()
        self.voices_path = (voices_path or (self.weights_dir / "voices.safetensors")).resolve()
        self._torch_device = _resolve_torch_device(device)
        self._torch_dtype = _resolve_torch_dtype(dtype, self._torch_device)
        self.device = str(self._torch_device)
        self._voices_lock = threading.Lock()

        if self._torch_device.type == "cuda":
            # Enable TF32 on Ampere / Ada / Hopper (RTX 30xx/40xx, L4, A100, H100) for free throughput.
            major, _ = torch.cuda.get_device_capability(self._torch_device)
            if major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        self.cfg = json.loads((self.weights_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.sample_rate = int(self.cfg.get("sample_rate", SAMPLE_RATE))

        self.tokenizer = CaramelTokenizer(self.weights_dir / "tokenizer.json")
        self.model = CaramelTorchModel.from_pretrained(
            self.weights_dir,
            device=self._torch_device,
            dtype=self._torch_dtype,
        ).eval()
        if compile_mode and self._torch_device.type == "cuda":
            self.model.feat_decoder.estimator = torch.compile(
                self.model.feat_decoder.estimator, mode=compile_mode
            )
            self.model.feat_encoder = torch.compile(self.model.feat_encoder, mode=compile_mode)

        self.vocoder = CaramelTorchVocoder(
            self.weights_dir / "vocoder.safetensors",
            self.cfg["vocoder_rates"],
            device=self._torch_device,
        )

        self.voices: Dict[str, Dict[str, object]] = {}
        self.reload_voices(self.voices_path)

    def list_voice_ids(self) -> List[str]:
        return list(self.voices.keys())

    def reload_voices(self, voices_path: Path) -> List[str]:
        resolved = Path(voices_path).resolve()
        voice_ids = list(inspect_voices_safetensors(resolved).keys())
        raw_voices = load_file(str(resolved))
        loaded: Dict[str, Dict[str, object]] = {}
        for vid in voice_ids:
            loaded[vid] = {
                "bk": raw_voices[f"{vid}.bk"].to(device=self._torch_device, dtype=self._torch_dtype),
                "bv": raw_voices[f"{vid}.bv"].to(device=self._torch_device, dtype=self._torch_dtype),
                "rk": raw_voices[f"{vid}.rk"].to(device=self._torch_device, dtype=self._torch_dtype),
                "rv": raw_voices[f"{vid}.rv"].to(device=self._torch_device, dtype=self._torch_dtype),
                "vec": raw_voices[f"{vid}.vec"].float().cpu().numpy(),
            }
        with self._voices_lock:
            self.voices = loaded
            self.voices_path = resolved
        return list(loaded.keys())

    @torch.inference_mode()
    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str):
        with self._voices_lock:
            v = self.voices.get(voice)
        if v is None:
            raise KeyError(f"Unknown voice {voice!r}. Available: {', '.join(self.voices)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        bk_ref: torch.Tensor = v["bk"]  # type: ignore[assignment]
        bv_ref: torch.Tensor = v["bv"]  # type: ignore[assignment]
        rk_ref: torch.Tensor = v["rk"]  # type: ignore[assignment]
        rv_ref: torch.Tensor = v["rv"]  # type: ignore[assignment]

        ref_prefix_len = int(bk_ref.shape[3])
        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cap = min(cap, max(1, self.max_length - prefix_len - 1))

        tok = torch.tensor([text_ids], device=self._torch_device, dtype=torch.long)
        text_emb = self.model.base_lm.embed_tokens(tok).to(self._torch_dtype)
        enc_out, base_kvs = self.model.base_lm(
            text_emb, causal=True, past_kvs=(bk_ref, bv_ref), pos_offset=ref_prefix_len
        )
        lm_h = enc_out[:, -1, :]

        res_in = self.model.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = self.model.residual_lm(
            res_in, causal=True, past_kvs=(rk_ref, rv_ref), pos_offset=ref_prefix_len
        )
        res_h = res_out[:, -1, :]

        base_k = [kv[0] for kv in base_kvs]
        base_v = [kv[1] for kv in base_kvs]
        res_k = [kv[0] for kv in res_kvs]
        res_v = [kv[1] for kv in res_kvs]
        prefix_cond = torch.zeros(
            (1, self.patch_size, self.feat_dim), device=self._torch_device, dtype=self._torch_dtype
        )
        return lm_h, res_h, prefix_cond, base_k, base_v, res_k, res_v, prefix_len, cap

    @torch.inference_mode()
    def _flow_sample(
        self,
        noise_x: torch.Tensor,
        lm_h: torch.Tensor,
        res_h: torch.Tensor,
        prefix_cond: torch.Tensor,
        t_span: np.ndarray,
        w_np: np.ndarray,
        zero: int,
        steps: int,
    ) -> torch.Tensor:
        b = lm_h.shape[0]
        m = self.model
        mu = torch.stack([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=1)
        both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        both_cond = torch.cat([prefix_cond, prefix_cond], dim=0)

        x = noise_x
        dts = t_span[:-1] - t_span[1:]
        for j in range(zero, steps):
            t_val = torch.full((2 * b,), float(t_span[j]), device=self._torch_device, dtype=torch.float32)
            vel = m.estimator(torch.cat([x, x], dim=0), both_mu, t_val, both_cond)
            pos_v, neg_v = vel[:b], vel[b:]
            pf, nf = pos_v.float().reshape(b, -1), neg_v.float().reshape(b, -1)
            st = (pf * nf).sum(dim=1, keepdim=True) / ((nf * nf).sum(dim=1, keepdim=True) + 1e-8)
            base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
            guided = base + (float(w_np[j]) * (pos_v - base).float()).to(pos_v.dtype)
            x = x - float(dts[j]) * guided
        return x

    @torch.inference_mode()
    def _ar_step(
        self,
        lm_h: torch.Tensor,
        pred_feat: torch.Tensor,
        pos: int,
        base_k: List[torch.Tensor],
        base_v: List[torch.Tensor],
        res_k: List[torch.Tensor],
        res_v: List[torch.Tensor],
    ):
        m = self.model
        stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
        emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
        nlm, nb_kvs = m.base_lm(emb, causal=True, past_kvs=(base_k, base_v), pos_offset=pos)  # type: ignore[arg-type]
        nlm_q = m.fsq_layer(nlm)
        rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
        nres, nr_kvs = m.residual_lm(rin, causal=True, past_kvs=(res_k, res_v), pos_offset=pos)  # type: ignore[arg-type]
        return (
            stop,
            nlm_q[:, 0, :],
            nres[:, 0, :],
            [kv[0] for kv in nb_kvs],
            [kv[1] for kv in nb_kvs],
            [kv[0] for kv in nr_kvs],
            [kv[1] for kv in nr_kvs],
        )

    @torch.inference_mode()
    def _patches(
        self, text: str, voice: str, seed: int, steps: int, style: str, schedule: str
    ) -> Iterator[torch.Tensor]:
        lm_h, res_h, prefix_cond, bk, bv, rk, rv, prefix_len, cap = self._prepare_prefix(
            text, voice, style, schedule
        )
        t_span, w_np, zero = guidance_schedule(steps, schedule)
        gen = torch.Generator(device=self._torch_device).manual_seed(int(seed))
        noise = torch.randn(
            (cap, 1, self.patch_size, self.feat_dim),
            generator=gen,
            device=self._torch_device,
            dtype=self._torch_dtype,
        )

        for i in range(cap):
            pred = self._flow_sample(noise[i], lm_h, res_h, prefix_cond, t_span, w_np, zero, steps)
            stop, lm_h, res_h, bk, bv, rk, rv = self._ar_step(lm_h, pred, prefix_len + i, bk, bv, rk, rv)
            prefix_cond = pred
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    @torch.inference_mode()
    def _patches_batch(
        self, text: str, voice: str, seed: int, steps: int, style: str, schedule: str, batch_size: int
    ) -> List[Tuple[torch.Tensor, bool]]:
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(self._patches(text, voice, seed, steps, style, schedule))
            return [(torch.cat(seq, dim=1), True)]

        lm_h, res_h, prefix_cond, bk, bv, rk, rv, prefix_len, cap = self._prepare_prefix(
            text, voice, style, schedule
        )
        lm_h = lm_h.repeat(b, 1)
        res_h = res_h.repeat(b, 1)
        prefix_cond = prefix_cond.repeat(b, 1, 1)
        bk = [c.repeat(b, 1, 1, 1) for c in bk]
        bv = [c.repeat(b, 1, 1, 1) for c in bv]
        rk = [c.repeat(b, 1, 1, 1) for c in rk]
        rv = [c.repeat(b, 1, 1, 1) for c in rv]

        noises = []
        for k in range(b):
            gen = torch.Generator(device=self._torch_device).manual_seed(int(seed) + k)
            noises.append(
                torch.randn(
                    (cap, 1, self.patch_size, self.feat_dim),
                    generator=gen,
                    device=self._torch_device,
                    dtype=self._torch_dtype,
                )
            )
        noise = torch.cat(noises, dim=1)
        t_span, w_np, zero = guidance_schedule(steps, schedule)

        seqs: List[List[torch.Tensor]] = [[] for _ in range(b)]
        done = [False] * b
        finish_lens: List[int] = []
        runaway_cap = cap

        for i in range(cap):
            pred = self._flow_sample(noise[i], lm_h, res_h, prefix_cond, t_span, w_np, zero, steps)
            stop, lm_h, res_h, bk, bv, rk, rv = self._ar_step(lm_h, pred, prefix_len + i, bk, bv, rk, rv)
            prefix_cond = pred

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

        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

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
        state: dict = {}
        pending: List[torch.Tensor] = []
        for patch in self._patches(text, voice, seed, steps, style, schedule):
            pending.append(patch)
            if len(pending) == chunk_n:
                yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(torch.cat(pending, dim=1), state)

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
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        raw_cands = self._patches_batch(text, voice, seed, steps, style, schedule, best_of)
        decoded = []
        for patches_t, stopped in raw_cands:
            wav = self.vocoder.decode(patches_t)
            decoded.append((patches_t.float().cpu().numpy(), wav, stopped))
        with self._voices_lock:
            ref_vec = self.voices[voice]["vec"]
        best_idx = score_candidates(decoded, ref_vec, self.sample_rate)  # type: ignore[arg-type]
        wav = decoded[best_idx][1]

        if master:
            wav = master_audio(wav, rate=self.sample_rate, voip_conditioning=voip_conditioning)
        elapsed = time.perf_counter() - t0
        return SynthesisResult(
            audio=wav.astype(np.float32, copy=False),
            sample_rate=self.sample_rate,
            duration_s=len(wav) / self.sample_rate,
            elapsed_s=elapsed,
            ttfa_s=elapsed,
        )
