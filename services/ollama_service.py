"""Async Ollama local LLM service optimized for NVIDIA RTX 4050 (6GB VRAM)."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Optional

import httpx

from config import settings


class OllamaServiceError(Exception):
    """Structured error raised when Ollama is unreachable or model fails."""

    def __init__(self, message: str, status_code: int = 503, code: str = "ollama_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class OllamaService:
    """Communicates with the local Ollama HTTP API without any paid cloud APIs."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")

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

    def _build_options(self, temperature: float = 0.7) -> dict[str, Any]:
        return {
            "temperature": float(temperature),
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "num_gpu": settings.OLLAMA_NUM_GPU,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        """Return locally downloaded Ollama models."""
        url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError as exc:
            raise OllamaServiceError(
                "Ollama server is not running. Start it with 'ollama serve' or open the Ollama app.",
                status_code=503,
                code="ollama_offline",
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaServiceError(
                "Timed out connecting to Ollama at localhost:11434.",
                status_code=504,
                code="ollama_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(
                f"Failed to query Ollama models: {exc}",
                status_code=502,
                code="ollama_http_error",
            ) from exc

        models: list[dict[str, Any]] = []
        for item in payload.get("models", []):
            size_bytes = item.get("size") or 0
            models.append(
                {
                    "name": item.get("name", ""),
                    "size_gb": round(size_bytes / (1024**3), 2) if size_bytes else 0.0,
                    "modified_at": item.get("modified_at", ""),
                    "family": (item.get("details") or {}).get("family", ""),
                    "parameter_size": (item.get("details") or {}).get("parameter_size", ""),
                    "quantization": (item.get("details") or {}).get("quantization_level", ""),
                }
            )
        return models

    async def health_check(self) -> dict[str, Any]:
        """Check Ollama connectivity and whether the default model is pulled."""
        try:
            models = await self.list_models()
            names = [m["name"] for m in models]
            default_ready = any(
                n == settings.DEFAULT_MODEL or n.startswith(f"{settings.DEFAULT_MODEL}:")
                for n in names
            )
            # Also match exact tag like qwen2.5:3b against qwen2.5:3b-instruct-q4_K_M
            if not default_ready:
                base_prefix = settings.DEFAULT_MODEL.split(":")[0]
                default_ready = any(n == settings.DEFAULT_MODEL or n.startswith(f"{base_prefix}:3b") for n in names)
            return {
                "status": "online",
                "base_url": self.base_url,
                "default_model": settings.DEFAULT_MODEL,
                "default_model_available": default_ready,
                "models": names,
                "model_count": len(names),
            }
        except OllamaServiceError as exc:
            return {
                "status": "offline",
                "base_url": self.base_url,
                "default_model": settings.DEFAULT_MODEL,
                "default_model_available": False,
                "models": [],
                "model_count": 0,
                "error": exc.message,
            }

    async def chat(
        self,
        history: list[dict[str, Any]],
        model: Optional[str] = None,
        language: str = "auto",
        temperature: float = 0.7,
        custom_prompt: Optional[str] = None,
    ) -> dict[str, Any]:
        """Send a non-streaming chat completion request to Ollama."""
        chosen_model = (model or settings.DEFAULT_MODEL).strip()
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": chosen_model,
            "messages": self._build_messages(history, language, custom_prompt),
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": self._build_options(temperature),
        }

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
                response = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaServiceError(
                "Cannot reach Ollama. Make sure Ollama is installed and running ('ollama serve').",
                status_code=503,
                code="ollama_offline",
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaServiceError(
                f"Ollama timed out while generating a response with '{chosen_model}'.",
                status_code=504,
                code="ollama_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaServiceError(
                f"Network error communicating with Ollama: {exc}",
                status_code=502,
                code="ollama_http_error",
            ) from exc

        if response.status_code == 404:
            raise OllamaServiceError(
                f"Model '{chosen_model}' is not installed locally. Run: ollama pull {chosen_model}",
                status_code=404,
                code="model_not_found",
            )
        if response.status_code >= 400:
            detail = response.text[:300]
            try:
                detail = response.json().get("error", detail)
            except Exception:
                pass
            raise OllamaServiceError(
                f"Ollama returned an error ({response.status_code}): {detail}",
                status_code=502,
                code="ollama_generation_error",
            )

        data = response.json()
        reply = ((data.get("message") or {}).get("content") or "").strip()
        duration_ms = int((time.perf_counter() - started) * 1000)

        return {
            "reply": reply,
            "model": data.get("model", chosen_model),
            "duration_ms": duration_ms,
            "eval_count": data.get("eval_count"),
        }

    async def stream_chat(
        self,
        history: list[dict[str, Any]],
        model: Optional[str] = None,
        language: str = "auto",
        temperature: float = 0.7,
        custom_prompt: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream token chunks from Ollama's /api/chat NDJSON endpoint."""
        chosen_model = (model or settings.DEFAULT_MODEL).strip()
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": chosen_model,
            "messages": self._build_messages(history, language, custom_prompt),
            "stream": True,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": self._build_options(temperature),
        }

        try:
            async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code == 404:
                        raise OllamaServiceError(
                            f"Model '{chosen_model}' is not installed locally. Run: ollama pull {chosen_model}",
                            status_code=404,
                            code="model_not_found",
                        )
                    if response.status_code >= 400:
                        raw = (await response.aread()).decode("utf-8", errors="replace")
                        detail = raw[:300]
                        try:
                            detail = json.loads(raw).get("error", detail)
                        except Exception:
                            pass
                        raise OllamaServiceError(
                            f"Ollama error ({response.status_code}): {detail}",
                            status_code=502,
                            code="ollama_generation_error",
                        )

                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            raise OllamaServiceError(
                                str(chunk["error"]),
                                status_code=502,
                                code="ollama_stream_error",
                            )
                        token = (chunk.get("message") or {}).get("content") or ""
                        done = bool(chunk.get("done", False))
                        yield {
                            "token": token,
                            "done": done,
                            "model": chunk.get("model", chosen_model),
                            "eval_count": chunk.get("eval_count"),
                        }
        except httpx.ConnectError as exc:
            raise OllamaServiceError(
                "Cannot reach Ollama. Make sure Ollama is installed and running ('ollama serve').",
                status_code=503,
                code="ollama_offline",
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaServiceError(
                f"Ollama timed out while streaming from '{chosen_model}'.",
                status_code=504,
                code="ollama_timeout",
            ) from exc


ollama_service = OllamaService()
