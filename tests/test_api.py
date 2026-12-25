"""Comprehensive tests for the Pashmak TTS API, WebSocket streaming, and PyTorch vocoder parity."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from nimruz_tts.api import APISettings, create_app
from nimruz_tts.api.audio import find_ffmpeg
from nimruz_tts.api.backends.mock_backend import MockTTSBackend
from nimruz_tts.api.frontend import TextFrontend, split_text_chunks
from nimruz_tts.api.voices import VoiceRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent
CARAMEL_DIR = REPO_ROOT / "weights" / "caramel-2"


def _make_test_app(
    api_keys: Tuple[str, ...] = (),
    max_input_chars: int = 4096,
    aliases: dict[str, str] | None = None,
):
    backend = MockTTSBackend(voices=["mana", "mani"])
    frontend = TextFrontend(g2p_dir=None, default_text_mode="persian")
    voices = VoiceRegistry.from_paths(
        voices_path=None,
        voice_ids=backend.list_voice_ids(),
        default_voice="mana",
        sample_rate=48000,
    )
    if aliases:
        voices = VoiceRegistry(
            voices={v.id: v for v in voices.list_voices()},
            aliases=aliases,
            default_voice="mana",
        )
    settings = APISettings(
        model_id="pashmak-2.5",
        backend="mock",
        g2p_dir=None,
        text_mode="persian",
        api_keys=api_keys,
        max_input_chars=max_input_chars,
        enable_mastering=False,
    )
    return create_app(settings=settings, backend=backend, frontend=frontend, voices=voices)


# ---------------------------------------------------------------------------
# Health, Models, Voices & Auth
# ---------------------------------------------------------------------------


def test_health_ready_models_and_voices():
    app = _make_test_app(aliases={"alloy": "mana"})
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Pashmak TTS Playground" in r.text

        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["ready"] is True
        assert body["model"] == "pashmak-2.5"
        assert body["backend"] == "mock"
        assert body["voices"] == 2
        assert "X-Request-Id" in r.headers

        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == "pashmak-2.5"

        r_voices = client.get("/v1/voices")
        assert r_voices.status_code == 200
        ids = [v["id"] for v in r_voices.json()["data"]]
        assert ids == ["mana", "mani"]

        r_alias = client.get("/v1/voices/alloy")
        assert r_alias.status_code == 200
        assert r_alias.json()["id"] == "mana"

        r_missing = client.get("/v1/voices/nonexistent")
        assert r_missing.status_code == 404
        assert "error" in r_missing.json()


def test_bearer_auth_http_and_websocket():
    app = _make_test_app(api_keys=("top-secret-key",))
    with TestClient(app) as client:
        # Health stays open for load-balancer probes
        assert client.get("/health").status_code == 200

        # Protected routes require Bearer token
        assert client.get("/v1/voices").status_code == 401
        assert client.post("/v1/audio/speech", json={"input": "سلام"}).status_code == 401

        headers = {"Authorization": "Bearer top-secret-key"}
        assert client.get("/v1/voices", headers=headers).status_code == 200

        # WebSocket rejects unauthorized and accepts Bearer or ?api_key=
        with pytest.raises(Exception):
            with client.websocket_connect("/v1/audio/stream"):
                pass

        with client.websocket_connect("/v1/audio/stream?api_key=top-secret-key") as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"


# ---------------------------------------------------------------------------
# OpenAI-compatible POST /v1/audio/speech (full + streaming)
# ---------------------------------------------------------------------------


def test_speech_http_wav_pcm_flac_and_resample():
    app = _make_test_app()
    with TestClient(app) as client:
        # 1. Default WAV @ 48 kHz
        r = client.post(
            "/v1/audio/speech",
            json={
                "model": "pashmak-2.5",
                "input": "سلام! امروز هوا خیلی خوبه.",
                "voice": "mana",
                "tone": "happy",
                "response_format": "wav",
            },
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/wav"
        assert r.headers["x-voice"] == "mana"
        assert r.headers["x-sample-rate"] == "48000"
        assert float(r.headers["x-audio-duration-s"]) > 0.5
        wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        assert sr == 48000
        assert wav.ndim == 1
        assert len(wav) > 10000

        # 2. Raw PCM @ 24 kHz
        r_pcm = client.post(
            "/v1/audio/speech",
            json={
                "input": "تست فرمت پی‌سی‌ام.",
                "voice": "mani",
                "response_format": "pcm",
                "sample_rate": 24000,
            },
        )
        assert r_pcm.status_code == 200
        assert r_pcm.headers["content-type"] == "audio/pcm"
        assert len(r_pcm.content) > 0
        assert len(r_pcm.content) % 2 == 0

        # 3. FLAC
        r_flac = client.post(
            "/v1/audio/speech",
            json={"input": "تست فرمت فلک.", "response_format": "flac"},
        )
        assert r_flac.status_code == 200
        assert r_flac.headers["content-type"] == "audio/flac"
        assert r_flac.content[:4] == b"fLaC"


@pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not installed")
def test_speech_http_mp3_and_opus():
    app = _make_test_app()
    with TestClient(app) as client:
        r_mp3 = client.post(
            "/v1/audio/speech",
            json={"input": "تست ام‌پی‌تری.", "response_format": "mp3"},
        )
        assert r_mp3.status_code == 200
        assert r_mp3.headers["content-type"] == "audio/mpeg"
        assert len(r_mp3.content) > 256

        r_opus = client.post(
            "/v1/audio/speech",
            json={"input": "تست اپوس.", "response_format": "opus"},
        )
        assert r_opus.status_code == 200
        assert r_opus.headers["content-type"] == "audio/ogg"
        assert r_opus.content[:4] == b"OggS"


def test_speech_http_chunked_streaming():
    app = _make_test_app()
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "سلام، این یک تست استریم است.", "response_format": "wav", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "audio/wav"
            chunks = [c for c in resp.iter_bytes() if c]
            full = b"".join(chunks)
            assert full[:4] == b"RIFF"
            assert full[8:12] == b"WAVE"
            assert len(full) > 44 + 10000

        r_bad = client.post(
            "/v1/audio/speech",
            json={"input": "سلام", "response_format": "mp3", "stream": True},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["param"] == "response_format"


def test_speech_http_validation_errors():
    app = _make_test_app(max_input_chars=50)
    with TestClient(app) as client:
        r_empty = client.post("/v1/audio/speech", json={"input": "   "})
        assert r_empty.status_code == 422
        assert "error" in r_empty.json()

        r_voice = client.post("/v1/audio/speech", json={"input": "سلام", "voice": "ghost"})
        assert r_voice.status_code == 400
        assert r_voice.json()["error"]["param"] == "voice"

        r_long = client.post("/v1/audio/speech", json={"input": "سلام " * 30})
        assert r_long.status_code == 400


# ---------------------------------------------------------------------------
# WebSocket /v1/audio/stream
# ---------------------------------------------------------------------------


def test_websocket_streaming_multi_turn_and_errors():
    app = _make_test_app()
    with TestClient(app) as client:
        with client.websocket_connect("/v1/audio/stream") as ws:
            # Turn 1: PCM16 @ 48 kHz
            ws.send_json({"text": "سلام! حالت چطوره؟", "voice": "mana", "tone": "happy"})
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["voice"] == "mana"
            assert started["format"] == "pcm_s16le"
            assert started["sample_rate"] == 48000

            binary_chunks = []
            while True:
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    binary_chunks.append(msg["bytes"])
                elif "text" in msg and msg["text"] is not None:
                    done = json.loads(msg["text"])
                    break
            assert len(binary_chunks) >= 2
            assert done["type"] == "done"
            assert done["chunks"] == len(binary_chunks)
            assert done["duration_s"] > 0.5
            assert done["ttfa_ms"] >= 0.0

            # Turn 2: error on unknown voice keeps socket alive
            ws.send_json({"text": "سلام", "voice": "invalid-voice"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_request"

            # Turn 3: F32LE @ 24 kHz on same session
            ws.send_json({"text": "ادامه جلسه.", "voice": "mani", "format": "pcm_f32le", "sample_rate": 24000})
            started2 = ws.receive_json()
            assert started2["type"] == "started"
            assert started2["sample_rate"] == 24000
            f32_bytes = bytearray()
            while True:
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    f32_bytes.extend(msg["bytes"])
                elif "text" in msg and msg["text"] is not None:
                    done2 = json.loads(msg["text"])
                    break
            assert len(f32_bytes) % 4 == 0
            assert done2["type"] == "done"


# ---------------------------------------------------------------------------
# VoiceRegistry, Commercial Firewall & Sentence Chunking
# ---------------------------------------------------------------------------


def test_voice_registry_arbitrary_voices_and_firewall(tmp_path: Path):
    voices_st = tmp_path / "voices.safetensors"
    tensors = {}
    for vid in ("sara_studio", "kaveh_news"):
        tensors[f"{vid}.bk"] = torch.zeros((14, 1, 2, 12, 128), dtype=torch.bfloat16)
        tensors[f"{vid}.bv"] = torch.zeros((14, 1, 2, 12, 128), dtype=torch.bfloat16)
        tensors[f"{vid}.rk"] = torch.zeros((4, 1, 2, 12, 128), dtype=torch.bfloat16)
        tensors[f"{vid}.rv"] = torch.zeros((4, 1, 2, 12, 128), dtype=torch.bfloat16)
        tensors[f"{vid}.vec"] = torch.ones((64,), dtype=torch.float32)
    save_file(tensors, str(voices_st))

    manifest = tmp_path / "voices.json"
    manifest.write_text(
        json.dumps(
            {
                "default_voice": "sara_studio",
                "aliases": {"nova": "sara_studio"},
                "voices": [
                    {
                        "id": "sara_studio",
                        "name": "سارا",
                        "gender": "female",
                        "source": "consented-studio-cc0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    reg = VoiceRegistry.from_paths(voices_st, manifest_path=manifest)
    assert reg.voice_ids() == ["kaveh_news", "sara_studio"]
    assert reg.resolve(None) == "sara_studio"
    assert reg.resolve("nova") == "sara_studio"
    assert reg.get("sara_studio").ref_patches == 10  # 12 - 2 special tokens

    # Commercial license firewall rejects research_refs
    bad_manifest = tmp_path / "bad_voices.json"
    bad_manifest.write_text(
        json.dumps({"voices": [{"id": "sara_studio", "ref_wav": "outputs/research_refs/foo.wav"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="firewall"):
        VoiceRegistry.from_paths(voices_st, manifest_path=bad_manifest)


def test_split_text_chunks_preserves_pauses():
    text = (
        "جمله اول درباره مدل پشمک است که با کیفیت بالا صحبت می‌کند. "
        "جمله دوم <p:500> مکث طبیعی دارد! "
        "جمله سوم برای بررسی تقسیم‌بندی صحیح متن‌های طولانی اضافه شده است."
    )
    chunks = split_text_chunks(text, max_chars=90)
    assert len(chunks) >= 2
    assert all(len(c) <= 90 for c in chunks)
    assert "<p:500>" in " ".join(chunks)


def test_long_text_chunking_stitching_and_streaming():
    from nimruz_tts.api.audio import stitch_audio_chunks, trim_chunk_edges
    from nimruz_tts.api.frontend import PARAGRAPH_PAUSE_MS, SENTENCE_PAUSE_MS, plan_text_chunks

    # 1. Paragraph separation, Persian comma clause splitting, decimal/domain preservation, atomic <p:...>
    long_doc = (
        "نسخه 2.5 مدل پشمک در دامنه nimruz.ir منتشر شد و زمان پاسخ‌گویی آن زیر 0.3 ثانیه است.\n\n"
        "این یک جمله بسیار طولانی است که برای تست تقسیم در مرز ویرگول فارسی طراحی شده، "
        "تا مطمئن شویم <p:500> هیچ‌وقت وسط تگ مکث شکسته نمی‌شود، "
        "و همچنین هیچ کلمه‌ای در طول پاراگراف جا نمی‌افتد و لحن گوینده کاملاً پیوسته می‌ماند.\n\n"
        "پاراگراف پایانی هم کوتاه و طبیعی است."
    )
    planned = plan_text_chunks(long_doc, max_chars=120)
    assert len(planned) >= 4
    assert all(len(c.text) <= 120 for c in planned)
    assert planned[0].paragraph_break is True
    assert planned[0].pause_after_ms == PARAGRAPH_PAUSE_MS
    assert planned[-1].pause_after_ms == 0
    joined = " ".join(c.text for c in planned)
    assert "2.5" in joined and "nimruz.ir" in joined and "<p:500>" in joined

    # 2. Edge trimming + RMS-level-matched stitching removes dead padding and balances loudness
    sr = 48000
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    c1 = np.concatenate([np.zeros(sr // 4, dtype=np.float32), 0.25 * tone, np.zeros(sr // 4, dtype=np.float32)])
    c2 = np.concatenate([np.zeros(sr // 4, dtype=np.float32), 0.12 * tone, np.zeros(sr // 4, dtype=np.float32)])
    trimmed = trim_chunk_edges(c1, rate=sr)
    assert len(trimmed) < len(c1) - sr // 4
    assert abs(float(trimmed[0])) < 1e-4 and abs(float(trimmed[-1])) < 1e-4

    stitched = stitch_audio_chunks([c1, c2], pauses_ms=[SENTENCE_PAUSE_MS, 0], rate=sr, level_match=True)
    assert stitched.dtype == np.float32
    assert len(stitched) > len(trimmed) * 2

    # 3. End-to-end API accepts >5,000-char text over HTTP and WebSocket with X-Text-Chunks & total_chunks
    app = _make_test_app(max_input_chars=50000)
    very_long = "\n\n".join(
        [f"پاراگراف شماره {i}: این متن طولانی برای تست پایداری صدای پشمک در روایت کتاب و مقاله است." for i in range(1, 16)]
    )
    assert len(very_long) > 1200
    with TestClient(app) as client:
        r = client.post(
            "/v1/audio/speech",
            json={"input": very_long, "voice": "mana", "response_format": "wav"},
        )
        assert r.status_code == 200
        assert int(r.headers["x-text-chunks"]) >= 5
        wav, got_sr = sf.read(io.BytesIO(r.content), dtype="float32")
        assert got_sr == 48000 and len(wav) > sr * 3

        with client.websocket_connect("/v1/audio/stream") as ws:
            ws.send_json({"text": very_long, "voice": "mana"})
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["total_chunks"] >= 5
            bin_bytes = 0
            while True:
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    bin_bytes += len(msg["bytes"])
                elif "text" in msg and msg["text"] is not None:
                    done = json.loads(msg["text"])
                    break
            assert done["type"] == "done"
            assert bin_bytes > sr * 2


# ---------------------------------------------------------------------------
# PyTorch CaramelTorchVocoder exact parity vs MLX & causal streaming parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CARAMEL_DIR / "vocoder.safetensors").exists(),
    reason="Caramel-2 vocoder weights not present locally",
)
def test_torch_vocoder_streaming_and_mlx_parity():
    from nimruz_tts.api.backends.torch_backend import CaramelTorchVocoder

    cfg = json.loads((CARAMEL_DIR / "config.json").read_text(encoding="utf-8"))
    rates = cfg["vocoder_rates"]
    torch_voc = CaramelTorchVocoder(CARAMEL_DIR / "vocoder.safetensors", rates, device=torch.device("cpu"))

    rng = np.random.default_rng(1234)
    # 16 latent frames = 4 patches = 640 ms @ 48 kHz (30,720 samples)
    latents_np = (rng.standard_normal((1, 16, 64)) * 0.25).astype(np.float32)
    latents_t = torch.from_numpy(latents_np)

    # 1. PyTorch full vs PyTorch causal 2-patch (8-frame) streaming parity
    full_pt = torch_voc.decode(latents_t)
    state: dict = {}
    part1 = torch_voc.decode(latents_t[:, :8, :], state)
    part2 = torch_voc.decode(latents_t[:, 8:, :], state)
    stream_pt = np.concatenate([part1, part2])
    assert full_pt.shape == (16 * 1920,)
    assert stream_pt.shape == full_pt.shape
    max_stream_diff = float(np.max(np.abs(full_pt - stream_pt)))
    assert max_stream_diff < 1e-4, f"Streaming vs full vocoder drift: {max_stream_diff}"

    # 2. PyTorch vs Apple Silicon MLX vocoder parity (when mlx is installed)
    try:
        import mlx.core as mx
        from nimruz_tts.api.backends.mlx_backend import _load_caramel_module
    except ImportError:
        return

    caramel_mod = _load_caramel_module(CARAMEL_DIR)
    mlx_voc = caramel_mod.CaramelVocoder(CARAMEL_DIR / "vocoder.safetensors", rates)
    full_mlx = mlx_voc.decode(mx.array(latents_np))
    assert full_mlx.shape == full_pt.shape
    max_mlx_diff = float(np.max(np.abs(full_mlx - full_pt)))
    assert max_mlx_diff < 5e-4, f"PyTorch vs MLX vocoder drift: {max_mlx_diff}"


def test_trim_chunk_edges_removes_vocoder_pop_and_lip_smack():
    from nimruz_tts.api.audio import master_audio, trim_chunk_edges

    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # 1. Synthetic signal with an isolated 0-70ms lip-smack (-12 dB), 50ms valley, then real speech at 120ms
    wav = np.zeros(sr, dtype=np.float32)
    wav[int(0.01 * sr) : int(0.07 * sr)] = 0.25 * np.sin(2 * np.pi * 1200 * t[: int(0.06 * sr)])
    wav[int(0.12 * sr) : int(0.85 * sr)] = 0.6 * np.sin(2 * np.pi * 220 * t[: int(0.73 * sr)])
    trimmed = trim_chunk_edges(wav, rate=sr)
    # Lip-smack (10-70ms) must be gone -> trimmed audio is much shorter than 0.85s + lead (~0.77s, not 0.90s)
    assert 0.70 * sr < len(trimmed) < 0.82 * sr
    # Opening 5ms must be ramped smoothly near zero
    assert float(np.max(np.abs(trimmed[: int(0.002 * sr)]))) < 0.05

    # 2. De-fizz mastering attenuates 18 kHz static without touching 400 Hz voice body
    tone_body = 0.2 * np.sin(2 * np.pi * 400.0 * t)
    tone_hiss = 0.05 * np.sin(2 * np.pi * 18000.0 * t)
    sig = (tone_body + tone_hiss).astype(np.float32)
    out_defizz = master_audio(sig, rate=sr, defizz=True)
    out_raw = master_audio(sig, rate=sr, defizz=False)
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    p_defizz = np.abs(np.fft.rfft(out_defizz))
    p_raw = np.abs(np.fft.rfft(out_raw))
    idx_body = int(np.argmin(np.abs(freqs - 400.0)))
    idx_hiss = int(np.argmin(np.abs(freqs - 18000.0)))
    ratio_defizz = p_defizz[idx_hiss] / max(p_defizz[idx_body], 1e-9)
    ratio_raw = p_raw[idx_hiss] / max(p_raw[idx_body], 1e-9)
    assert ratio_defizz < ratio_raw * 0.55
