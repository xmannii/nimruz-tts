"""FastAPI application for Pashmak Persian TTS (OpenAI HTTP + 320 ms WebSocket streaming)."""

from __future__ import annotations

import asyncio
import gc
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import AsyncIterator, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from nimruz_tts.api.audio import (
    MEDIA_TYPES,
    float32_to_f32le,
    float32_to_pcm16,
    wav_header_streaming,
)
from nimruz_tts.api.backends import TTSBackend, create_backend
from nimruz_tts.api.config import APISettings
from nimruz_tts.api.frontend import TextFrontend
from nimruz_tts.api.schemas import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    ModelListResponse,
    SpeechRequest,
    VoiceInfo,
    VoiceListResponse,
    WSStreamRequest,
)
from nimruz_tts.api.service import TTSService
from nimruz_tts.api.voices import VoiceRegistry

logger = logging.getLogger("nimruz_tts.api")


def _error_response(
    status_code: int,
    message: str,
    error_type: str = "invalid_request_error",
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(message=message, type=error_type, code=code, param=param)
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


def _is_authorized(api_keys: tuple[str, ...], token: Optional[str]) -> bool:
    if not api_keys:
        return True
    if not token:
        return False
    return any(secrets.compare_digest(token, expected) for expected in api_keys)


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def create_app(
    settings: Optional[APISettings] = None,
    backend: Optional[TTSBackend] = None,
    frontend: Optional[TextFrontend] = None,
    voices: Optional[VoiceRegistry] = None,
) -> FastAPI:
    """Create and configure the Pashmak TTS FastAPI application.

    Pass explicit ``backend``, ``frontend``, or ``voices`` for dependency
    injection in tests or custom deployments; otherwise they are initialized
    automatically during FastAPI lifespan startup from ``settings``.
    """
    cfg = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ready = False
        app.state.settings = cfg

        active_backend = backend or create_backend(cfg)
        active_frontend = frontend or TextFrontend(
            g2p_dir=cfg.g2p_dir,
            device=cfg.g2p_device,
            default_text_mode=cfg.text_mode,
            default_phonemize_latin=cfg.phonemize_latin,
            ezafe_head_path=cfg.ezafe_head_path,
            parsbert_dir=cfg.parsbert_dir,
        )
        if voices is not None:
            active_voices = voices
        else:
            voices_path = cfg.resolved_voices_path if cfg.resolved_voices_path.exists() else None
            active_voices = VoiceRegistry.from_paths(
                voices_path=voices_path,
                manifest_path=cfg.resolved_voices_manifest,
                voice_ids=active_backend.list_voice_ids(),
                default_voice=cfg.default_voice,
                sample_rate=active_backend.sample_rate,
            )

        service = TTSService(
            settings=cfg,
            backend=active_backend,
            frontend=active_frontend,
            voices=active_voices,
        )
        model_dirs: Dict[str, Path] = {cfg.model_id: cfg.weights_dir}
        voice_registries: Dict[str, VoiceRegistry] = {cfg.model_id: active_voices}
        for mid, mdir in cfg.extra_models:
            if mid not in model_dirs and mdir.exists():
                model_dirs[mid] = mdir
                vp = mdir / "voices.safetensors"
                vm = mdir / "voices.json"
                voice_registries[mid] = VoiceRegistry.from_paths(
                    voices_path=vp if vp.exists() else None,
                    manifest_path=vm if vm.exists() else None,
                    voice_ids=None,
                    default_voice=None,
                    sample_rate=active_backend.sample_rate,
                )

        app.state.service = service
        app.state.active_model_id = cfg.model_id
        app.state.model_dirs = model_dirs
        app.state.voice_registries = voice_registries
        app.state.frontend = active_frontend
        app.state.model_switch_lock = asyncio.Lock()
        if cfg.warmup_on_startup:
            await service.warmup()
        app.state.ready = True
        logger.info(
            "Pashmak TTS ready | models=%s active=%s backend=%s device=%s voices=%s g2p=%s parsbert=%s",
            list(model_dirs.keys()),
            cfg.model_id,
            active_backend.backend_name,
            active_backend.device,
            active_voices.voice_ids(),
            cfg.g2p_dir if active_frontend.g2p_loaded else "off",
            cfg.parsbert_dir if cfg.parsbert_dir else "off",
        )
        try:
            yield
        finally:
            app.state.ready = False

    app = FastAPI(
        title="Pashmak Persian TTS API",
        version="0.1.0",
        description="OpenAI-compatible 48 kHz real-time streaming Persian TTS by Nimruz.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:16]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers.setdefault("X-Request-Id", req_id)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(_request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {"msg": "Invalid request payload"}
        loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return _error_response(
            status_code=422,
            message=first.get("msg", "Invalid request payload"),
            error_type="invalid_request_error",
            code="validation_error",
            param=loc or None,
        )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        err_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
        return _error_response(status_code=exc.status_code, message=detail, error_type=err_type)

    def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
        token = _extract_bearer(authorization)
        if not _is_authorized(cfg.api_keys, token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer API key.",
            )

    def get_service(request: Request) -> TTSService:
        svc: Optional[TTSService] = getattr(request.app.state, "service", None)
        if svc is None or not getattr(request.app.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS engine is still starting up.",
            )
        return svc

    # ------------------------------------------------------------------
    # Interactive Test Playground & Health / Readiness
    # ------------------------------------------------------------------

    playground_path = Path(__file__).resolve().parent / "playground.html"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/playground", response_class=HTMLResponse, include_in_schema=False)
    async def playground() -> HTMLResponse:
        return HTMLResponse(playground_path.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        svc: Optional[TTSService] = getattr(request.app.state, "service", None)
        ready = bool(getattr(request.app.state, "ready", False)) and svc is not None
        return HealthResponse(
            status="ok" if ready else "loading",
            ready=ready,
            model=cfg.model_id,
            backend=svc.backend.backend_name if svc else cfg.backend,
            device=svc.backend.device if svc else "uninitialized",
            sample_rate=svc.backend.sample_rate if svc else 48000,
            voices=len(svc.voices) if svc else 0,
            g2p_loaded=svc.frontend.g2p_loaded if svc else False,
            text_mode=cfg.text_mode,
        )

    @app.get("/ready", tags=["system"])
    async def ready(request: Request):
        svc: Optional[TTSService] = getattr(request.app.state, "service", None)
        is_ready = bool(getattr(request.app.state, "ready", False)) and svc is not None and len(svc.voices) > 0
        if not is_ready:
            return _error_response(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                message="Service not ready.",
                error_type="service_unavailable",
            )
        return {"ready": True, "voices": len(svc.voices), "model": cfg.model_id}

    # ------------------------------------------------------------------
    # OpenAI-compatible Models & Voices
    # ------------------------------------------------------------------

    async def resolve_service(target_app: FastAPI, requested_model: Optional[str]) -> TTSService:
        svc: Optional[TTSService] = getattr(target_app.state, "service", None)
        if svc is None or not getattr(target_app.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS engine is still starting up.",
            )
        model_dirs: Dict[str, Path] = getattr(target_app.state, "model_dirs", {})
        if not requested_model or requested_model not in model_dirs:
            return svc
        if getattr(target_app.state, "active_model_id", None) == requested_model:
            return svc

        # Swap active backend cleanly under lock so 16 GB unified memory stays lean
        lock: asyncio.Lock = target_app.state.model_switch_lock
        async with lock:
            if getattr(target_app.state, "active_model_id", None) == requested_model:
                return target_app.state.service
            old_svc: TTSService = target_app.state.service
            new_dir = model_dirs[requested_model]
            logger.info("Switching active TTS model: %s -> %s (%s)", target_app.state.active_model_id, requested_model, new_dir)

            def _swap() -> TTSService:
                exec_obj = getattr(old_svc.backend, "_executor", None)
                if exec_obj is not None:
                    try:
                        exec_obj.shutdown(wait=True)
                    except Exception:
                        pass
                new_cfg = replace(
                    cfg,
                    model_id=requested_model,
                    weights_dir=new_dir,
                    voices_path=None,
                    voices_manifest=None,
                    default_voice=None,
                )
                new_backend = create_backend(new_cfg)
                new_voices = target_app.state.voice_registries.get(requested_model) or VoiceRegistry.from_paths(
                    voices_path=(new_dir / "voices.safetensors") if (new_dir / "voices.safetensors").exists() else None,
                    manifest_path=(new_dir / "voices.json") if (new_dir / "voices.json").exists() else None,
                    voice_ids=new_backend.list_voice_ids(),
                    default_voice=None,
                    sample_rate=new_backend.sample_rate,
                )
                target_app.state.voice_registries[requested_model] = new_voices
                return TTSService(
                    settings=new_cfg,
                    backend=new_backend,
                    frontend=target_app.state.frontend,
                    voices=new_voices,
                )

            new_svc = await asyncio.to_thread(_swap)
            target_app.state.service = new_svc
            target_app.state.active_model_id = requested_model
            gc.collect()
            return new_svc

    @app.get("/v1/models", response_model=ModelListResponse, dependencies=[Depends(require_auth)], tags=["models"])
    async def list_models(request: Request, service: TTSService = Depends(get_service)) -> ModelListResponse:
        model_dirs: Dict[str, Path] = getattr(request.app.state, "model_dirs", {cfg.model_id: cfg.weights_dir})
        return ModelListResponse(
            data=[
                ModelInfo(
                    id=mid,
                    sample_rate=service.backend.sample_rate,
                )
                for mid in model_dirs
            ]
        )

    @app.get("/v1/voices", response_model=VoiceListResponse, dependencies=[Depends(require_auth)], tags=["voices"])
    async def list_voices(
        request: Request,
        model: Optional[str] = None,
        service: TTSService = Depends(get_service),
    ) -> VoiceListResponse:
        regs: Dict[str, VoiceRegistry] = getattr(request.app.state, "voice_registries", {})
        if model and model in regs:
            return VoiceListResponse(data=regs[model].list_voices())
        return VoiceListResponse(data=service.voices.list_voices())

    @app.get("/v1/voices/{voice_id}", response_model=VoiceInfo, dependencies=[Depends(require_auth)], tags=["voices"])
    async def get_voice(
        voice_id: str,
        request: Request,
        model: Optional[str] = None,
        service: TTSService = Depends(get_service),
    ) -> VoiceInfo:
        regs: Dict[str, VoiceRegistry] = getattr(request.app.state, "voice_registries", {})
        reg = regs[model] if (model and model in regs) else service.voices
        info = reg.get(voice_id)
        if info is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Voice {voice_id!r} not found.")
        return info

    # ------------------------------------------------------------------
    # OpenAI-compatible Speech Synthesis (Full & HTTP Chunked Streaming)
    # ------------------------------------------------------------------

    @app.post("/v1/audio/speech", dependencies=[Depends(require_auth)], tags=["audio"])
    async def create_speech(
        req: SpeechRequest,
        request: Request,
        service: TTSService = Depends(get_service),
    ):
        service = await resolve_service(request.app, req.model)
        req_id = getattr(request.state, "request_id", "-")
        preview = req.input if len(req.input) <= 120 else req.input[:117] + "..."
        if req.stream:
            if req.response_format not in {"pcm", "wav"}:
                return _error_response(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    message="HTTP streaming (`stream=true`) supports `pcm` or `wav` response_format.",
                    param="response_format",
                )
            if abs(req.speed - 1.0) > 1e-3:
                return _error_response(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    message="HTTP streaming (`stream=true`) requires speed=1.0.",
                    param="speed",
                )
            try:
                resolved_voice, norm_text, total_chunks, chunk_iter = await service.stream_audio(
                    text=req.input,
                    voice=req.voice,
                    tone=req.tone or "normal",
                    steps=req.steps,
                    seed=req.seed,
                    schedule=req.schedule,
                    sample_rate=req.sample_rate,
                    text_mode=req.text_mode,
                    phonemize_latin=req.phonemize_latin,
                )
            except KeyError as exc:
                return _error_response(status.HTTP_400_BAD_REQUEST, str(exc.args[0]), param="voice")
            except ValueError as exc:
                return _error_response(status.HTTP_400_BAD_REQUEST, str(exc))

            logger.info(
                "[HTTP-STREAM] %s START | voice=%s tone=%s fmt=%s sr=%d steps=%s chunks=%d | text=%r | g2p=%r",
                req_id,
                resolved_voice,
                req.tone or "normal",
                req.response_format,
                req.sample_rate,
                req.steps or cfg.default_stream_steps,
                total_chunks,
                preview,
                norm_text,
            )

            async def _byte_stream() -> AsyncIterator[bytes]:
                t_start = time.perf_counter()
                n_chunks = 0
                n_samples = 0
                ttfa_ms: Optional[float] = None
                if req.response_format == "wav":
                    yield wav_header_streaming(sample_rate=req.sample_rate, channels=1, bits_per_sample=16)
                async for chunk in chunk_iter:
                    if ttfa_ms is None and chunk.ttfa_ms is not None:
                        ttfa_ms = chunk.ttfa_ms
                    n_chunks += 1
                    n_samples += len(chunk.samples)
                    yield float32_to_pcm16(chunk.samples)
                total_ms = (time.perf_counter() - t_start) * 1000.0
                dur_s = n_samples / float(req.sample_rate)
                logger.info(
                    "[HTTP-STREAM] %s DONE  | chunks=%d dur=%.2fs ttfa=%.0fms total=%.0fms",
                    req_id,
                    n_chunks,
                    dur_s,
                    ttfa_ms or total_ms,
                    total_ms,
                )

            return StreamingResponse(
                _byte_stream(),
                media_type=MEDIA_TYPES[req.response_format],
                headers={
                    "X-Voice": resolved_voice,
                    "X-Sample-Rate": str(req.sample_rate),
                    "X-Audio-Format": req.response_format,
                    "X-Text-Chunks": str(total_chunks),
                    "Cache-Control": "no-store",
                },
            )

        logger.info(
            "[HTTP] %s START | voice=%s tone=%s fmt=%s sr=%d steps=%s best_of=%s | text=%r",
            req_id,
            req.voice or cfg.default_voice or "default",
            req.tone or "normal",
            req.response_format,
            req.sample_rate,
            req.steps or cfg.default_steps,
            req.best_of or cfg.default_best_of,
            preview,
        )
        try:
            result = await service.synthesize_http(req)
        except KeyError as exc:
            logger.warning("[HTTP] %s ERR   | %s", req_id, exc.args[0])
            return _error_response(status.HTTP_400_BAD_REQUEST, str(exc.args[0]), param="voice")
        except ValueError as exc:
            logger.warning("[HTTP] %s ERR   | %s", req_id, exc)
            return _error_response(status.HTTP_400_BAD_REQUEST, str(exc))
        except TimeoutError:
            logger.warning("[HTTP] %s TIMEOUT", req_id)
            return _error_response(
                status.HTTP_504_GATEWAY_TIMEOUT,
                "Synthesis timed out. Try streaming mode (`stream=true` or WebSocket) for very long texts.",
                error_type="timeout_error",
            )
        except RuntimeError as exc:
            logger.exception("[HTTP] %s FAIL  | %s", req_id, exc)
            return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc), error_type="server_error")

        rtf = (result.total_ms / 1000.0) / max(result.duration_s, 1e-6)
        logger.info(
            "[HTTP] %s DONE  | voice=%s chunks=%d dur=%.2fs g2p=%.0fms total=%.0fms rtf=%.2f bytes=%d | g2p=%r",
            req_id,
            result.voice,
            result.num_chunks,
            result.duration_s,
            result.g2p_ms,
            result.total_ms,
            rtf,
            len(result.data),
            result.normalized_text if len(result.normalized_text) <= 240 else result.normalized_text[:237] + "...",
        )
        return Response(
            content=result.data,
            media_type=result.media_type,
            headers={
                "X-Voice": result.voice,
                "X-Sample-Rate": str(result.sample_rate),
                "X-Audio-Duration-S": f"{result.duration_s:.3f}",
                "X-Text-Chunks": str(result.num_chunks),
                "X-G2P-Ms": f"{result.g2p_ms:.1f}",
                "X-Processing-Ms": f"{result.total_ms:.1f}",
                "X-RTF": f"{rtf:.3f}",
                "Cache-Control": "no-store",
            },
        )

    # ------------------------------------------------------------------
    # Low-Latency Bidirectional WebSocket Streaming (~320 ms chunks)
    # ------------------------------------------------------------------

    @app.websocket("/v1/audio/stream")
    async def stream_speech_ws(websocket: WebSocket):
        token = _extract_bearer(websocket.headers.get("authorization")) or websocket.query_params.get("api_key")
        if not _is_authorized(cfg.api_keys, token):
            await websocket.close(code=1008, reason="Unauthorized")
            return

        svc: Optional[TTSService] = getattr(websocket.app.state, "service", None)
        if svc is None or not getattr(websocket.app.state, "ready", False):
            await websocket.close(code=1013, reason="Service not ready")
            return

        await websocket.accept()
        try:
            while True:
                raw_msg = await websocket.receive_json()
                try:
                    msg = WSStreamRequest.model_validate(raw_msg)
                except ValidationError as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "validation_error",
                            "message": exc.errors()[0].get("msg", "Invalid message"),
                        }
                    )
                    continue

                if msg.type == "ping":
                    await websocket.send_json({"type": "pong", "ts": time.time()})
                    continue

                req_id = msg.request_id or f"ws_{uuid.uuid4().hex[:12]}"
                t0 = time.perf_counter()
                try:
                    assert msg.text is not None
                    active_svc = await resolve_service(websocket.app, msg.model)
                    resolved_voice, normalized_text, total_chunks, chunk_iter = await active_svc.stream_audio(
                        text=msg.text,
                        voice=msg.voice,
                        tone=msg.tone or "normal",
                        steps=msg.steps,
                        seed=msg.seed,
                        schedule=msg.schedule,
                        chunk_patches=msg.chunk_patches,
                        sample_rate=msg.sample_rate,
                        text_mode=msg.text_mode,
                        phonemize_latin=msg.phonemize_latin,
                    )
                except (KeyError, ValueError) as exc:
                    err_text = exc.args[0] if isinstance(exc, KeyError) else str(exc)
                    await websocket.send_json(
                        {
                            "type": "error",
                            "request_id": req_id,
                            "code": "invalid_request",
                            "message": err_text,
                        }
                    )
                    continue

                logger.info(
                    "[WS]   %s START | voice=%s tone=%s fmt=%s sr=%d steps=%s chunks=%d | text=%r | g2p=%r",
                    req_id,
                    resolved_voice,
                    msg.tone or "normal",
                    msg.format,
                    msg.sample_rate,
                    msg.steps or cfg.default_stream_steps,
                    total_chunks,
                    msg.text if len(msg.text) <= 120 else msg.text[:117] + "...",
                    normalized_text,
                )

                await websocket.send_json(
                    {
                        "type": "started",
                        "request_id": req_id,
                        "voice": resolved_voice,
                        "tone": msg.tone or "normal",
                        "format": msg.format,
                        "sample_rate": msg.sample_rate,
                        "channels": 1,
                        "total_chunks": total_chunks,
                        "normalized_text": normalized_text,
                    }
                )

                total_samples = 0
                chunks_sent = 0
                ttfa_ms: Optional[float] = None
                try:
                    async for chunk in chunk_iter:
                        if ttfa_ms is None and chunk.ttfa_ms is not None:
                            ttfa_ms = chunk.ttfa_ms
                        payload = (
                            float32_to_pcm16(chunk.samples)
                            if msg.format == "pcm_s16le"
                            else float32_to_f32le(chunk.samples)
                        )
                        await websocket.send_bytes(payload)
                        total_samples += len(chunk.samples)
                        chunks_sent += 1
                except Exception as exc:
                    logger.exception("[WS]   %s FAIL  | %s", req_id, exc)
                    await websocket.send_json(
                        {
                            "type": "error",
                            "request_id": req_id,
                            "code": "synthesis_error",
                            "message": str(exc),
                        }
                    )
                    continue

                total_ms = (time.perf_counter() - t0) * 1000.0
                duration_s = total_samples / float(msg.sample_rate)
                rtf = (total_ms / 1000.0) / max(duration_s, 1e-6)
                logger.info(
                    "[WS]   %s DONE  | chunks=%d dur=%.2fs ttfa=%.0fms total=%.0fms rtf=%.2f",
                    req_id,
                    chunks_sent,
                    duration_s,
                    ttfa_ms or total_ms,
                    total_ms,
                    rtf,
                )
                await websocket.send_json(
                    {
                        "type": "done",
                        "request_id": req_id,
                        "chunks": chunks_sent,
                        "duration_s": round(duration_s, 4),
                        "ttfa_ms": round(ttfa_ms or total_ms, 2),
                        "total_ms": round(total_ms, 2),
                    }
                )
        except WebSocketDisconnect:
            return

    return app
