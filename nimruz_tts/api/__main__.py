"""CLI entry point: ``python -m nimruz_tts.api``."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import uvicorn

from nimruz_tts.api.app import create_app
from nimruz_tts.api.config import APISettings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the Pashmak Persian TTS API server.")
    p.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0 or PASHMAK_HOST).")
    p.add_argument("--port", type=int, default=None, help="Bind port (default: 8000 or PASHMAK_PORT).")
    p.add_argument("--model-id", default=None, help="Advertised model ID (default: pashmak-2).")
    p.add_argument("--backend", choices=("auto", "mlx", "torch", "mock"), default=None)
    p.add_argument("--weights-dir", type=Path, default=None, help="Exported Caramel-2 / Pashmak model dir.")
    p.add_argument(
        "--extra-model",
        action="append",
        default=None,
        help="Additional selectable model as id=path (repeatable, e.g. --extra-model pashmak-4-6000=outputs/serve_pashmak4_6000).",
    )
    p.add_argument("--voices-path", type=Path, default=None, help="Override path to voices.safetensors.")
    p.add_argument("--voices-manifest", type=Path, default=None, help="Optional voices metadata JSON.")
    p.add_argument("--g2p-dir", type=Path, default=None, help="Path to Nimruz G2P-v3 / Negara checkpoint.")
    p.add_argument("--g2p-device", default=None, help="G2P device (cpu, cuda, mps).")
    p.add_argument("--text-mode", choices=("phoneme", "persian", "tagged", "hybrid"), default=None)
    p.add_argument("--device", default=None, help="PyTorch device (auto, cuda, cuda:0, cpu).")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default=None, help="PyTorch weight dtype.")
    p.add_argument(
        "--torch-compile",
        choices=("default", "reduce-overhead", "max-autotune"),
        default=None,
        help="Optional torch.compile mode on CUDA (recommended on RTX 4090 / A100 / H100).",
    )
    p.add_argument("--max-concurrent-jobs", type=int, default=None, help="Concurrent inference slots.")
    p.add_argument("--default-voice", default=None, help="Default voice ID when omitted in requests.")
    p.add_argument("--warmup", action="store_true", help="Run a short warmup synthesis on startup.")
    p.add_argument("--log-level", default="info", choices=("debug", "info", "warning", "error"))
    return p


def main() -> None:
    args = build_parser().parse_args()
    settings = APISettings.from_env()

    updates = {}
    if args.host is not None:
        updates["host"] = args.host
    if args.port is not None:
        updates["port"] = args.port
    if args.model_id is not None:
        updates["model_id"] = args.model_id
    if args.backend is not None:
        updates["backend"] = args.backend
    if args.weights_dir is not None:
        updates["weights_dir"] = args.weights_dir
    if args.extra_model:
        extras = list(settings.extra_models)
        for spec in args.extra_model:
            if "=" not in spec:
                raise SystemExit(f"Expected --extra-model id=path, got {spec!r}")
            mid, p = spec.split("=", 1)
            extras.append((mid.strip(), Path(p.strip()).expanduser().resolve()))
        updates["extra_models"] = tuple(extras)
    if args.voices_path is not None:
        updates["voices_path"] = args.voices_path
    if args.voices_manifest is not None:
        updates["voices_manifest"] = args.voices_manifest
    if args.g2p_dir is not None:
        updates["g2p_dir"] = args.g2p_dir
    if args.g2p_device is not None:
        updates["g2p_device"] = args.g2p_device
    if args.text_mode is not None:
        updates["text_mode"] = args.text_mode
    if args.device is not None:
        updates["torch_device"] = args.device
    if args.dtype is not None:
        updates["torch_dtype"] = args.dtype
    if args.torch_compile is not None:
        updates["torch_compile"] = args.torch_compile
    if args.max_concurrent_jobs is not None:
        updates["max_concurrent_jobs"] = args.max_concurrent_jobs
    if args.default_voice is not None:
        updates["default_voice"] = args.default_voice
    if args.warmup:
        updates["warmup_on_startup"] = True

    if updates:
        settings = replace(settings, **updates)

    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    api_logger = logging.getLogger("nimruz_tts.api")
    api_logger.setLevel(log_level)
    if not api_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%H:%M:%S")
        )
        api_logger.addHandler(handler)
    api_logger.propagate = False

    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
