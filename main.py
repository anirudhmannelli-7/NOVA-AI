"""NOVA AI - FastAPI Backend Server for Local AI Voice Assistant."""

from __future__ import annotations

import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import STATIC_DIR, UPLOADS_DIR, settings
from database import db
from models.schemas import (
    ChatRequest,
    ChatResponse,
    CreateConversationRequest,
    RegenerateRequest,
    RenameConversationRequest,
    SettingsUpdateRequest,
    SpeakRequest,
    TranscribeResponse,
)
from services.ollama_service import OllamaServiceError, ollama_service
from services.openai_service import OpenAIServiceError, openai_service
from services.speech_service import SpeechServiceError, get_gpu_info, speech_service
from services.tts_service import TTSServiceError, tts_service


def _get_active_provider() -> str:
    mode = settings.AI_PROVIDER
    if mode == "openai":
        return "openai"
    if mode == "ollama":
        return "ollama"
    return "openai" if openai_service.configured else "ollama"


def _get_active_service():
    return openai_service if _get_active_provider() == "openai" else ollama_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("nova_ai")

_CHAT_ID_PATTERN = re.compile(r"^[a-fA-F0-9]{16,64}$")


def _validate_chat_id(chat_id: str) -> str:
    if not _CHAT_ID_PATTERN.match(chat_id):
        raise HTTPException(status_code=400, detail="Invalid conversation ID format.")
    return chat_id


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await db.init()
    logger.info("NOVA AI initialized (SQLite ready at %s)", settings.DATABASE_PATH)
    yield
    speech_service.unload()
    logger.info("NOVA AI shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(OllamaServiceError)
async def ollama_error_handler(_request, exc: OllamaServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.code, "detail": exc.message},
    )


@app.exception_handler(OpenAIServiceError)
async def openai_error_handler(_request, exc: OpenAIServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.code, "detail": exc.message},
    )


@app.exception_handler(SpeechServiceError)
async def speech_error_handler(_request, exc: SpeechServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.code, "detail": exc.message},
    )


@app.exception_handler(TTSServiceError)
async def tts_error_handler(_request, exc: TTSServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.code, "detail": exc.message},
    )


# ---------- Static Frontend ----------

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


# ---------- Health & Discovery ----------

@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    db_status = await db.health_check()
    active_provider = _get_active_provider()
    ollama_status = await ollama_service.health_check()
    openai_status = openai_service.health_check()
    whisper_status = speech_service.status()
    piper_status = tts_service.status()
    gpu_info = get_gpu_info()

    llm_ready = (
        openai_status["configured"] if active_provider == "openai" else ollama_status["status"] == "online"
    )
    overall = "healthy" if (db_status["status"] == "ok" and llm_ready) else "degraded"
    return {
        "status": overall,
        "provider": active_provider,
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "database": db_status,
        "ollama": ollama_status,
        "openai": openai_status,
        "whisper": whisper_status,
        "piper": piper_status,
        "gpu": gpu_info,
        "languages": settings.SUPPORTED_LANGUAGES,
    }


@app.get("/api/models")
async def api_models() -> dict[str, Any]:
    active_provider = _get_active_provider()
    try:
        installed = await ollama_service.list_models()
        ollama_online = True
        error = None
    except OllamaServiceError as exc:
        installed = []
        ollama_online = False
        error = exc.message

    recommended = [
        {"name": "qwen2.5:3b", "label": "Qwen 2.5 3B (Recommended - Fast, Multilingual)", "vram": "~2.2 GB"},
        {"name": "qwen2.5:7b", "label": "Qwen 2.5 7B (Higher Quality - Tight on 6GB)", "vram": "~4.7 GB"},
        {"name": "llama3.2:3b", "label": "Llama 3.2 3B (Fast English Chat)", "vram": "~2.0 GB"},
        {"name": "gemma2:2b", "label": "Gemma 2 2B (Ultra-lightweight)", "vram": "~1.6 GB"},
    ]
    if openai_service.configured:
        recommended = [
            {"name": settings.OPENAI_MODEL, "label": f"OpenAI {settings.OPENAI_MODEL} (Cloud API)", "vram": "Cloud"},
            {"name": "gpt-4o", "label": "OpenAI GPT-4o (Cloud API)", "vram": "Cloud"},
            *recommended,
        ]
    return {
        "provider": active_provider,
        "online": ollama_online or openai_service.configured,
        "default_model": settings.OPENAI_MODEL if active_provider == "openai" else settings.DEFAULT_MODEL,
        "installed": installed,
        "recommended": recommended,
        "error": error if active_provider != "openai" else None,
    }


@app.get("/api/voices")
async def api_voices() -> dict[str, Any]:
    return tts_service.list_voices()


# ---------- Settings ----------

@app.get("/api/settings")
async def api_get_settings() -> dict[str, Any]:
    return await db.get_settings()


@app.put("/api/settings")
async def api_update_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
    return await db.update_settings(payload.model_dump(exclude_none=True))


# ---------- Chat Endpoints ----------

async def _resolve_conversation_for_chat(
    chat_id: Optional[str],
    model: str,
    language: str,
) -> dict[str, Any]:
    if chat_id:
        _validate_chat_id(chat_id)
        existing = await db.get_conversation(chat_id)
        if existing:
            return existing
    return await db.create_conversation(title="New Conversation", model=model, language=language)


@app.post("/api/chat", response_model=ChatResponse)
async def api_chat(payload: ChatRequest) -> ChatResponse:
    user_settings = await db.get_settings()
    chosen_model = (payload.model or user_settings.get("model") or settings.DEFAULT_MODEL).strip()
    chosen_language = payload.language or user_settings.get("language") or "auto"

    conversation = await _resolve_conversation_for_chat(payload.chat_id, chosen_model, chosen_language)
    conv_id = conversation["id"]

    user_msg = await db.add_message(
        chat_id=conv_id,
        role="user",
        content=payload.message,
        language=chosen_language,
        model=chosen_model,
        auto_title=True,
    )

    history = await db.get_recent_messages(conv_id, limit=settings.MAX_HISTORY_MESSAGES)

    try:
        result = await _get_active_service().chat(
            history=history,
            model=chosen_model,
            language=chosen_language,
            temperature=payload.temperature,
            custom_prompt=payload.system_prompt,
        )
    except (OllamaServiceError, OpenAIServiceError):
        raise

    assistant_msg = await db.add_message(
        chat_id=conv_id,
        role="assistant",
        content=result["reply"] or "I couldn't generate a response. Please try again.",
        language=chosen_language,
        model=result["model"],
    )

    refreshed = await db.get_conversation(conv_id)
    title = refreshed["title"] if refreshed else conversation["title"]

    return ChatResponse(
        chat_id=conv_id,
        title=title,
        model=result["model"],
        language=chosen_language,
        user_message_id=user_msg["id"],
        assistant_message_id=assistant_msg["id"],
        reply=assistant_msg["content"],
        duration_ms=result["duration_ms"],
        eval_count=result.get("eval_count"),
    )


@app.post("/api/chat/stream")
async def api_chat_stream(payload: ChatRequest):
    """Stream real-time tokens via Server-Sent Events (SSE)."""
    user_settings = await db.get_settings()
    chosen_model = (payload.model or user_settings.get("model") or settings.DEFAULT_MODEL).strip()
    chosen_language = payload.language or user_settings.get("language") or "auto"

    conversation = await _resolve_conversation_for_chat(payload.chat_id, chosen_model, chosen_language)
    conv_id = conversation["id"]

    user_msg = await db.add_message(
        chat_id=conv_id,
        role="user",
        content=payload.message,
        language=chosen_language,
        model=chosen_model,
        auto_title=True,
    )
    refreshed = await db.get_conversation(conv_id)
    title = refreshed["title"] if refreshed else conversation["title"]
    history = await db.get_recent_messages(conv_id, limit=settings.MAX_HISTORY_MESSAGES)

    async def event_generator():
        meta_event = {
            "type": "meta",
            "chat_id": conv_id,
            "title": title,
            "model": chosen_model,
            "user_message_id": user_msg["id"],
        }
        yield f"data: {json.dumps(meta_event)}\n\n"

        full_parts: list[str] = []
        used_model = chosen_model
        eval_count = None
        try:
            async for chunk in _get_active_service().stream_chat(
                history=history,
                model=chosen_model,
                language=chosen_language,
                temperature=payload.temperature,
                custom_prompt=payload.system_prompt,
            ):
                token = chunk.get("token") or ""
                if token:
                    full_parts.append(token)
                    yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
                if chunk.get("model"):
                    used_model = chunk["model"]
                if chunk.get("eval_count") is not None:
                    eval_count = chunk["eval_count"]

            reply_text = "".join(full_parts).strip() or "I couldn't generate a response. Please try again."
            assistant_msg = await db.add_message(
                chat_id=conv_id,
                role="assistant",
                content=reply_text,
                language=chosen_language,
                model=used_model,
            )
            yield f"data: {json.dumps({'type': 'done', 'assistant_message_id': assistant_msg['id'], 'model': used_model, 'eval_count': eval_count})}\n\n"
        except (OllamaServiceError, OpenAIServiceError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': exc.code, 'detail': exc.message})}\n\n"
        except Exception as exc:
            logger.exception("Unexpected streaming error")
            yield f"data: {json.dumps({'type': 'error', 'error': 'stream_error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/history/{chat_id}/regenerate", response_model=ChatResponse)
async def api_regenerate(chat_id: str, payload: RegenerateRequest) -> ChatResponse:
    _validate_chat_id(chat_id)
    conversation = await db.get_conversation(chat_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    messages = conversation.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="Conversation has no messages to regenerate.")

    user_settings = await db.get_settings()
    chosen_model = (payload.model or conversation.get("model") or user_settings.get("model") or settings.DEFAULT_MODEL).strip()
    chosen_language = payload.language or conversation.get("language") or "auto"

    # Keep backup in case Ollama fails
    removed_id = None
    last_msg = messages[-1]
    history_for_model = list(messages)
    if last_msg["role"] == "assistant":
        history_for_model = messages[:-1]
        if not history_for_model:
            raise HTTPException(status_code=400, detail="No user prompt found to regenerate from.")

    result = await _get_active_service().chat(
        history=history_for_model[-settings.MAX_HISTORY_MESSAGES :],
        model=chosen_model,
        language=chosen_language,
        temperature=payload.temperature,
    )

    if last_msg["role"] == "assistant":
        removed_id = await db.delete_last_assistant_message(chat_id)

    assistant_msg = await db.add_message(
        chat_id=chat_id,
        role="assistant",
        content=result["reply"] or "I couldn't generate a response.",
        language=chosen_language,
        model=result["model"],
    )
    last_user_id = next((m["id"] for m in reversed(history_for_model) if m["role"] == "user"), removed_id or "")

    return ChatResponse(
        chat_id=chat_id,
        title=conversation["title"],
        model=result["model"],
        language=chosen_language,
        user_message_id=last_user_id,
        assistant_message_id=assistant_msg["id"],
        reply=assistant_msg["content"],
        duration_ms=result["duration_ms"],
        eval_count=result.get("eval_count"),
    )


# ---------- History Management ----------

@app.get("/api/history")
async def api_list_history(
    q: str = Query(default="", max_length=200, description="Optional search query"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    items = await db.list_conversations(search=q, limit=limit)
    return {"conversations": items, "total": len(items), "query": q}


@app.post("/api/history", status_code=201)
async def api_create_history(payload: CreateConversationRequest) -> dict[str, Any]:
    user_settings = await db.get_settings()
    model = payload.model or user_settings.get("model") or settings.DEFAULT_MODEL
    return await db.create_conversation(
        title=payload.title or "New Conversation",
        model=model,
        language=payload.language,
    )


@app.get("/api/history/{chat_id}")
async def api_get_history(chat_id: str) -> dict[str, Any]:
    _validate_chat_id(chat_id)
    conversation = await db.get_conversation(chat_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.patch("/api/history/{chat_id}")
async def api_rename_history(chat_id: str, payload: RenameConversationRequest) -> dict[str, Any]:
    _validate_chat_id(chat_id)
    updated = await db.rename_conversation(chat_id, payload.title)
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return updated


@app.delete("/api/history/{chat_id}")
async def api_delete_history(chat_id: str) -> dict[str, Any]:
    _validate_chat_id(chat_id)
    deleted = await db.delete_conversation(chat_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "chat_id": chat_id}


@app.delete("/api/history")
async def api_clear_history() -> dict[str, Any]:
    count = await db.clear_all_conversations()
    return {"cleared": True, "deleted_count": count}


# ---------- Voice Endpoints ----------

@app.post("/api/voice/transcribe", response_model=TranscribeResponse)
async def api_voice_transcribe(
    audio: UploadFile = File(...),
    language: str = Form(default="auto"),
) -> TranscribeResponse:
    if language not in ("auto", "en", "hi", "te"):
        language = "auto"

    original_name = Path(audio.filename or "recording.webm").name
    ext = Path(original_name).suffix.lower() or ".webm"
    if ext not in settings.ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Allowed: {', '.join(sorted(settings.ALLOWED_AUDIO_EXTENSIONS))}",
        )

    temp_path = UPLOADS_DIR / f"{uuid.uuid4().hex}{ext}"
    total_bytes = 0
    try:
        with temp_path.open("wb") as out_file:
            while True:
                chunk = await audio.read(1024 * 256)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Audio file exceeds maximum size of {settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        result = await speech_service.transcribe(temp_path, language=language)
        return TranscribeResponse(**result)
    finally:
        await audio.close()
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            logger.warning("Could not delete temporary audio file: %s", temp_path)


@app.post("/api/voice/speak")
async def api_voice_speak(payload: SpeakRequest):
    user_settings = await db.get_settings()
    voice_id = payload.voice or user_settings.get("voice") or settings.DEFAULT_VOICE
    language = payload.language or user_settings.get("language") or "en"
    if language == "auto":
        language = "en"

    wav_bytes = await tts_service.speak(
        text=payload.text,
        voice_id=voice_id,
        speed=payload.speed,
        language=language,
    )
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-NOVA-TTS-Engine": "piper-local",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
