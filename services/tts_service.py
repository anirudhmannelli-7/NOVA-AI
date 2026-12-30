"""Local Piper TTS service for offline neural speech synthesis."""

from __future__ import annotations

import asyncio
import io
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, Optional

from config import BASE_DIR, VOICES_DIR, settings


class TTSServiceError(Exception):
    """Structured error raised when Piper TTS cannot synthesize audio."""

    def __init__(self, message: str, status_code: int = 503, code: str = "tts_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown syntax and code blocks so spoken responses sound natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " Code block omitted. ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[#*_~>|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[: settings.MAX_TTS_CHARS]


def _import_piper_voice():
    """Import PiperVoice preferring the renamed piper_tts package."""
    try:
        from piper_tts import PiperVoice
        from piper_tts.config import SynthesisConfig
        return PiperVoice, SynthesisConfig
    except ImportError:
        from piper import PiperVoice
        from piper.config import SynthesisConfig
        return PiperVoice, SynthesisConfig


class PiperTTSService:
    """Synthesizes speech locally using Piper Python bindings or the piper CLI binary."""

    def __init__(self, voices_dir: Optional[Path] = None) -> None:
        self.voices_dir = Path(voices_dir or VOICES_DIR)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._loaded_voices: dict[str, Any] = {}

    def _has_piper_python(self) -> bool:
        try:
            _import_piper_voice()
            return True
        except ImportError:
            return False

    def _find_piper_binary(self) -> Optional[str]:
        found = shutil.which(settings.PIPER_BINARY)
        if found:
            return found
        # Check common local folder inside project
        local_candidates = [
            BASE_DIR / "models" / "piper" / "piper.exe",
            BASE_DIR / "models" / "piper" / "piper",
        ]
        for candidate in local_candidates:
            if candidate.is_file():
                return str(candidate)
        return None

    def discover_installed_voices(self) -> list[dict[str, Any]]:
        """Scan models/voices for installed Piper .onnx voice models."""
        installed: list[dict[str, Any]] = []
        if not self.voices_dir.exists():
            return installed

        for onnx_file in sorted(self.voices_dir.glob("*.onnx")):
            voice_id = onnx_file.stem
            config_file = self.voices_dir / f"{voice_id}.onnx.json"
            if not config_file.is_file():
                # Some archives use .json alongside .onnx
                alt_config = self.voices_dir / f"{voice_id}.json"
                if alt_config.is_file():
                    config_file = alt_config
            language = voice_id.split("_")[0].split("-")[0].lower()
            installed.append(
                {
                    "id": voice_id,
                    "label": voice_id.replace("_", " ").replace("-", " - ").title(),
                    "language": language if language in ("en", "hi", "te") else "en",
                    "installed": True,
                    "model_path": onnx_file.name,
                    "config_present": config_file.is_file(),
                }
            )
        return installed

    def list_voices(self) -> dict[str, Any]:
        installed = self.discover_installed_voices()
        installed_ids = {v["id"] for v in installed}
        recommendations = []
        for rec in settings.RECOMMENDED_VOICES:
            recommendations.append({**rec, "installed": rec["id"] in installed_ids})

        return {
            "installed": installed,
            "recommended": recommendations,
            "voices_dir": str(self.voices_dir),
            "default_voice": settings.DEFAULT_VOICE,
        }

    def status(self) -> dict[str, Any]:
        has_py = self._has_piper_python()
        binary = self._find_piper_binary()
        installed = self.discover_installed_voices()
        engine = "piper-python" if has_py else ("piper-cli" if binary else "none")
        return {
            "available": bool((has_py or binary) and installed),
            "engine_installed": bool(has_py or binary),
            "engine": engine,
            "installed_voices": len(installed),
            "voices": [v["id"] for v in installed],
            "voices_dir": str(self.voices_dir),
        }

    def _resolve_voice_path(self, voice_id: Optional[str], language: str = "en") -> Path:
        installed = self.discover_installed_voices()
        if not installed:
            raise TTSServiceError(
                f"No Piper voice models found in {self.voices_dir}. Download an .onnx and .onnx.json voice file (see README).",
                status_code=503,
                code="piper_voices_missing",
            )

        # Reject path traversal characters
        if voice_id:
            safe_id = Path(voice_id).name
            if safe_id != voice_id or ".." in voice_id or "/" in voice_id or "\\" in voice_id:
                raise TTSServiceError("Invalid voice identifier.", status_code=400, code="invalid_voice_id")
            candidate = self.voices_dir / f"{safe_id}.onnx"
            if candidate.is_file():
                return candidate

        # Match requested language if preferred voice isn't installed
        lang_match = next((v for v in installed if v["language"] == language), None)
        if lang_match:
            return self.voices_dir / lang_match["model_path"]

        return self.voices_dir / installed[0]["model_path"]

    def _synthesize_with_python(self, text: str, model_path: Path, speed: float) -> bytes:
        PiperVoice, SynthesisConfig = _import_piper_voice()

        voice_key = str(model_path)
        with self._lock:
            voice = self._loaded_voices.get(voice_key)
            if voice is None:
                # Keep memory small: cache at most 2 loaded voices
                if len(self._loaded_voices) >= 2:
                    oldest_key = next(iter(self._loaded_voices))
                    self._loaded_voices.pop(oldest_key, None)
                voice = PiperVoice.load(voice_key)
                self._loaded_voices[voice_key] = voice

        length_scale = round(1.0 / max(0.5, min(speed, 2.0)), 3)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            try:
                syn_cfg = SynthesisConfig(length_scale=length_scale)
                voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
            except TypeError:
                # Older piper-tts API compatibility
                voice.synthesize(text, wav_file, length_scale=length_scale)
        return buf.getvalue()

    def _synthesize_with_cli(self, text: str, model_path: Path, speed: float, binary: str) -> bytes:
        length_scale = round(1.0 / max(0.5, min(speed, 2.0)), 3)
        cmd = [
            binary,
            "--model",
            str(model_path),
            "--length_scale",
            str(length_scale),
            "--output_file",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=45,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TTSServiceError("Piper TTS synthesis timed out.", status_code=504, code="tts_timeout") from exc
        except Exception as exc:
            raise TTSServiceError(f"Failed to execute Piper binary: {exc}", status_code=500, code="tts_exec_error") from exc

        if proc.returncode != 0 or not proc.stdout:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()[:250]
            raise TTSServiceError(
                f"Piper TTS failed: {err_msg or 'No audio generated.'}",
                status_code=500,
                code="tts_failed",
            )
        return proc.stdout

    def _speak_sync(self, text: str, voice_id: Optional[str], speed: float, language: str) -> bytes:
        cleaned = clean_text_for_speech(text)
        if not cleaned:
            raise TTSServiceError("Nothing speakable left after removing formatting.", status_code=400, code="empty_speech_text")

        model_path = self._resolve_voice_path(voice_id, language)

        if self._has_piper_python():
            try:
                return self._synthesize_with_python(cleaned, model_path, speed)
            except TTSServiceError:
                raise
            except Exception as exc:
                # Fall back to CLI if python package hits a runtime issue
                binary = self._find_piper_binary()
                if binary:
                    return self._synthesize_with_cli(cleaned, model_path, speed, binary)
                raise TTSServiceError(f"Piper synthesis failed: {exc}", status_code=500, code="tts_failed") from exc

        binary = self._find_piper_binary()
        if binary:
            return self._synthesize_with_cli(cleaned, model_path, speed, binary)

        raise TTSServiceError(
            "Piper TTS is not installed. Run 'pip install piper-tts' and place voice .onnx files in models/voices/.",
            status_code=503,
            code="piper_not_installed",
        )

    async def speak(
        self,
        text: str,
        voice_id: Optional[str] = None,
        speed: float = 1.0,
        language: str = "en",
    ) -> bytes:
        return await asyncio.to_thread(self._speak_sync, text, voice_id, speed, language)


tts_service = PiperTTSService()
