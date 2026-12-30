"""Optional OpenAI-compatible cloud LLM service for remote/cloud deployments."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, AsyncIterator, Optional

import httpx

from config import settings


class OpenAIServiceError(Exception):
    """Structured error raised when OpenAI API requests fail."""

    def __init__(self, message: str, status_code: int = 502, code: str = "openai_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class OpenAIService:
    """Calls OpenAI Chat Completions using OPENAI_API_KEY from environment only."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or settings.OPENAI_BASE_URL).rstrip("/")

    @property
    def configured(self) -> bool:
        return bool(settings.OPENAI_API_KEY)

    def _headers(self) -> dict[str, str]:
        if not self.configured:
            raise OpenAIServiceError(
                "OPENAI_API_KEY is not configured. Add it to your local .env file or hosting environment variables.",
                status_code=503,
                code="openai_not_configured",
            )
        return {
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }

    def _build_system_prompt(self, language: str = "auto", custom_prompt: Optional[str] = None) -> str:
        base = (custom_prompt or settings.SYSTEM_PROMPT).strip()
        if language == "hi":
            base += "\n\nLanguage instruction: Respond primarily in Hindi (हिन्दी, Devanagari script). Keep code snippets and technical identifiers in English."
        elif language == "te":
            base += "\n\nLanguage instruction: Respond primarily in Telugu (తెలుగు script). Keep code snippets and technical identifiers in English."
        elif language == "en":
            base += "\n\nLanguage instruction: Respond clearly in English."
        return base

    def _build_messages(
        self,
        history: list[dict[str, Any]],
        language: str = "auto",
        custom_prompt: Optional[str] = None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt(language, custom_prompt)}
        ]
        for msg in history:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        return messages

    def _resolve_model(self, model: Optional[str]) -> str:
        # If UI still passes an Ollama model tag like "qwen2.5:3b", map safely to OPENAI_MODEL.
        candidate = (model or "").strip()
        if not candidate or ":" in candidate:
            return settings.OPENAI_MODEL
        return candidate

    def _friendly_http_error(self, status_code: int, raw_text: str) -> OpenAIServiceError:
        if status_code == 401:
            return OpenAIServiceError(
                "OpenAI authentication failed (401). Check that OPENAI_API_KEY is valid and not revoked.",
                status_code=401,
                code="openai_auth_error",
            )
        if status_code == 429:
            return OpenAIServiceError(
                "OpenAI rate limit or billing quota reached (429). Check your OpenAI usage dashboard.",
                status_code=429,
                code="openai_rate_limit",
            )
        detail = raw_text[:250]
        try:
            err_obj = json.loads(raw_text).get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                detail = str(err_obj["message"])[:250]
        except Exception:
            pass
        # Never accidentally echo bearer tokens or sk- secrets
        if "sk-" in detail:
            detail = "Upstream API error (redacted)."
        return OpenAIServiceError(
            f"OpenAI API error ({status_code}): {detail}",
            status_code=502,
            code="openai_api_error",
        )

    def health_check(self) -> dict[str, Any]:
        """Return safe status metadata WITHOUT ever exposing the API key."""
        return {
            "status": "configured" if self.configured else "unconfigured",
            "configured": self.configured,
            "default_model": settings.OPENAI_MODEL,
        }

    async def chat(
        self,
        history: list[dict[str, Any]],
        model: Optional[str] = None,
        language: str = "auto",
        temperature: float = 0.7,
        custom_prompt: Optional[str] = None,
    ) -> dict[str, Any]:
        chosen_model = self._resolve_model(model)
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": chosen_model,
            "messages": self._build_messages(history, language, custom_prompt),
            "temperature": float(temperature),
            "stream": False,
        }

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=settings.OPENAI_TIMEOUT_SECONDS) as client:
                response = await client.post(url, headers=self._headers(), json=payload)
        except httpx.TimeoutException as exc:
            raise OpenAIServiceError(
                f"OpenAI request timed out for model '{chosen_model}'.",
                status_code=504,
                code="openai_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenAIServiceError(
                f"Network error contacting OpenAI: {exc}",
                status_code=502,
                code="openai_network_error",
            ) from exc

        if response.status_code >= 400:
            raise self._friendly_http_error(response.status_code, response.text)

        data = response.json()
        choices = data.get("choices") or []
        reply = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""
        usage = data.get("usage") or {}
        duration_ms = int((time.perf_counter() - started) * 1000)

        return {
            "reply": reply.strip(),
            "model": data.get("model", chosen_model),
            "duration_ms": duration_ms,
            "eval_count": usage.get("completion_tokens"),
        }

    async def stream_chat(
        self,
        history: list[dict[str, Any]],
        model: Optional[str] = None,
        language: str = "auto",
        temperature: float = 0.7,
        custom_prompt: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        chosen_model = self._resolve_model(model)
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": chosen_model,
            "messages": self._build_messages(history, language, custom_prompt),
            "temperature": float(temperature),
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=settings.OPENAI_TIMEOUT_SECONDS) as client:
                async with client.stream("POST", url, headers=self._headers(), json=payload) as response:
                    if response.status_code >= 400:
                        raw = (await response.aread()).decode("utf-8", errors="replace")
                        raise self._friendly_http_error(response.status_code, raw)

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            yield {"token": "", "done": True, "model": chosen_model, "eval_count": None}
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        token = delta.get("content") or ""
                        finish = choices[0].get("finish_reason") if choices else None
                        yield {
                            "token": token,
                            "done": bool(finish),
                            "model": chunk.get("model", chosen_model),
                            "eval_count": None,
                        }
        except httpx.TimeoutException as exc:
            raise OpenAIServiceError(
                f"OpenAI streaming timed out for model '{chosen_model}'.",
                status_code=504,
                code="openai_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenAIServiceError(
                f"Network error streaming from OpenAI: {exc}",
                status_code=502,
                code="openai_network_error",
            ) from exc

    async def transcribe(self, audio_path: Path, language: Optional[str] = "auto") -> dict[str, Any]:
        """Transcribe audio via Groq (whisper-large-v3-turbo) or OpenAI (whisper-1) Whisper API."""
        if not self.configured:
            raise OpenAIServiceError(
                "Cloud transcription API key is not configured.",
                status_code=503,
                code="openai_not_configured",
            )

        is_groq = "groq.com" in self.base_url.lower()
        stt_model = "whisper-large-v3-turbo" if is_groq else "whisper-1"
        url = f"{self.base_url}/audio/transcriptions"
        mime_map = {
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".mp4": "audio/mp4",
            ".flac": "audio/flac",
        }
        ext = audio_path.suffix.lower()
        content_type = mime_map.get(ext, "audio/webm")
        headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}
        form_data: dict[str, str] = {"model": stt_model}
        if language and language in ("en", "hi", "te"):
            form_data["language"] = language

        started = time.perf_counter()
        try:
            audio_bytes = audio_path.read_bytes()
            files = {"file": (audio_path.name, audio_bytes, content_type)}
            async with httpx.AsyncClient(timeout=settings.OPENAI_TIMEOUT_SECONDS) as client:
                response = await client.post(url, headers=headers, data=form_data, files=files)
        except httpx.TimeoutException as exc:
            raise OpenAIServiceError(
                "Audio transcription timed out. Please try a shorter recording.",
                status_code=504,
                code="stt_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenAIServiceError(
                f"Network error during cloud transcription: {exc}",
                status_code=502,
                code="stt_network_error",
            ) from exc

        if response.status_code >= 400:
            raise self._friendly_http_error(response.status_code, response.text)

        data = response.json()
        duration = round(time.perf_counter() - started, 2)
        detected_lang = (
            data.get("language")
            or (language if language in ("en", "hi", "te") else "en")
        )
        return {
            "text": (data.get("text") or "").strip(),
            "language": str(detected_lang),
            "language_probability": 0.95,
            "duration_seconds": float(data.get("duration") or duration),
            "engine": f"{'groq' if is_groq else 'openai'}:{stt_model}",
        }


openai_service = OpenAIService()
