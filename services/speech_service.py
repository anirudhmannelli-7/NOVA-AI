"""Local Whisper speech-to-text service supporting English, Hindi, and Telugu."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

from config import settings


class SpeechServiceError(Exception):
    """Structured error raised when Whisper transcription fails or is unavailable."""

    def __init__(self, message: str, status_code: int = 503, code: str = "speech_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def _detect_cuda_available() -> bool:
    """Detect CUDA availability without importing heavy libraries unnecessarily."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except Exception:
        return False


def get_gpu_info() -> dict[str, Any]:
    """Query local NVIDIA GPU name and VRAM usage via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            parts = [p.strip() for p in result.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return {
                    "available": True,
                    "name": parts[0],
                    "vram_total_mb": int(float(parts[1])),
                    "vram_used_mb": int(float(parts[2])),
                    "vram_free_mb": int(float(parts[3])),
                }
    except Exception:
        pass
    return {"available": False, "name": "CPU Mode", "vram_total_mb": 0, "vram_used_mb": 0, "vram_free_mb": 0}


def _decode_audio_to_16k_mono(audio_path: Path):
    """Decode any audio format (WebM/OGG/WAV/MP3/M4A) to 16kHz mono float32 numpy array.

    Avoids faster-whisper's internal av.open(..., metadata_errors='ignore') crash on PyAV 19+.
    """
    import numpy as np

    # Primary: PyAV without deprecated metadata_errors kwarg
    try:
        import av

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(str(audio_path), mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("No audio stream found in file.")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32, copy=False))
            # Flush resampler
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
        if chunks:
            return np.concatenate(chunks)
    except Exception:
        pass

    # Fallback: ffmpeg CLI -> 16kHz mono f32le PCM (checks PATH + common WinGet path)
    import shutil

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        candidates = list(Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/**/ffmpeg.exe"))
        if candidates:
            ffmpeg_bin = str(candidates[0])
    if ffmpeg_bin:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-threads",
                "0",
                "-i",
                str(audio_path),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()

    # Final fallback: soundfile (great for WAV/FLAC/OGG)
    import soundfile as sf

    data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sample_rate != 16000 and len(data) > 0:
        new_len = int(round(len(data) * 16000.0 / sample_rate))
        old_idx = np.linspace(0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0, len(data) - 1, num=new_len)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
    return data.astype(np.float32, copy=False)


class SpeechService:
    """Lazy-loading local Whisper STT engine (prefers faster-whisper on CUDA/CPU)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Optional[str] = None
        self._model: Any = None
        self._loaded_model_name: Optional[str] = None
        self._loaded_device: Optional[str] = None

    def _check_backends(self) -> dict[str, bool]:
        has_faster = False
        has_openai = False
        try:
            import faster_whisper  # noqa: F401
            has_faster = True
        except ImportError:
            pass
        try:
            import whisper  # noqa: F401
            has_openai = True
        except ImportError:
            pass
        return {"faster_whisper": has_faster, "openai_whisper": has_openai}

    def status(self) -> dict[str, Any]:
        backends = self._check_backends()
        available = backends["faster_whisper"] or backends["openai_whisper"]
        preferred = (
            "faster-whisper"
            if backends["faster_whisper"]
            else ("openai-whisper" if backends["openai_whisper"] else "none")
        )
        return {
            "available": available,
            "engine": self._engine or preferred,
            "model": self._loaded_model_name or settings.WHISPER_MODEL,
            "loaded": self._model is not None,
            "device": self._loaded_device or settings.WHISPER_DEVICE,
            "supported_languages": ["auto", "en", "hi", "te"],
        }

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        device = settings.WHISPER_DEVICE.lower()
        compute = settings.WHISPER_COMPUTE_TYPE.lower()

        if device == "auto":
            device = "cuda" if _detect_cuda_available() else "cpu"

        if compute == "auto":
            # int8_float16 balances speed and low VRAM on RTX 4050 6GB alongside Qwen 2.5 3B
            compute = "int8_float16" if device == "cuda" else "int8"

        return device, compute

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            backends = self._check_backends()
            model_name = settings.WHISPER_MODEL

            if backends["faster_whisper"]:
                from faster_whisper import WhisperModel

                device, compute_type = self._resolve_device_and_compute()
                try:
                    self._model = WhisperModel(model_name, device=device, compute_type=compute_type)
                    self._loaded_device = device
                except Exception:
                    # Safe fallback to CPU INT8 if CUDA libs (cuDNN/cuBLAS) are missing
                    self._model = WhisperModel(model_name, device="cpu", compute_type="int8")
                    self._loaded_device = "cpu"
                self._engine = "faster-whisper"
                self._loaded_model_name = model_name
                return

            if backends["openai_whisper"]:
                import whisper

                device = "cuda" if (settings.WHISPER_DEVICE == "cuda" or (settings.WHISPER_DEVICE == "auto" and _detect_cuda_available())) else "cpu"
                try:
                    self._model = whisper.load_model(model_name, device=device)
                    self._loaded_device = device
                except Exception:
                    self._model = whisper.load_model(model_name, device="cpu")
                    self._loaded_device = "cpu"
                self._engine = "openai-whisper"
                self._loaded_model_name = model_name
                return

            raise SpeechServiceError(
                "Local Whisper is not installed. Install it with: pip install faster-whisper",
                status_code=503,
                code="whisper_not_installed",
            )

    def _transcribe_sync(self, audio_path: Path, language: Optional[str] = None) -> dict[str, Any]:
        started = time.perf_counter()
        self._ensure_model_loaded()

        lang_hint = None if (not language or language == "auto") else language

        if self._engine == "faster-whisper":
            try:
                audio_input = _decode_audio_to_16k_mono(audio_path)
            except Exception as decode_err:
                raise SpeechServiceError(
                    f"Could not decode uploaded audio: {decode_err}",
                    status_code=400,
                    code="audio_decode_failed",
                ) from decode_err

            def _run_faster(use_vad: bool):
                segments, info = self._model.transcribe(
                    audio_input,
                    language=lang_hint,
                    vad_filter=use_vad,
                    vad_parameters={"min_silence_duration_ms": 400} if use_vad else None,
                    beam_size=3,
                )
                return list(segments), info

            try:
                try:
                    segments, info = _run_faster(use_vad=True)
                except Exception as first_err:
                    err_text = str(first_err).lower()
                    # Runtime CUDA DLL error (e.g. cublas64_12.dll / cudnn missing on Windows)
                    if self._loaded_device == "cuda" and (
                        "cublas" in err_text or "cudnn" in err_text or "cuda" in err_text or "library" in err_text
                    ):
                        from faster_whisper import WhisperModel

                        with self._lock:
                            self._model = WhisperModel(
                                self._loaded_model_name or settings.WHISPER_MODEL,
                                device="cpu",
                                compute_type="int8",
                            )
                            self._loaded_device = "cpu"
                        segments, info = _run_faster(use_vad=False)
                    else:
                        # Retry once without VAD filter (handles short clips or missing onnxruntime VAD)
                        segments, info = _run_faster(use_vad=False)

                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                detected_lang = getattr(info, "language", lang_hint or "en") or "en"
                prob = float(getattr(info, "language_probability", 1.0) or 0.0)
                duration = float(getattr(info, "duration", 0.0) or 0.0)
            except Exception as exc:
                raise SpeechServiceError(
                    f"Transcription failed: {exc}. Ensure FFmpeg is installed if using WebM/MP3 audio.",
                    status_code=500,
                    code="transcription_failed",
                ) from exc
        else:
            try:
                result = self._model.transcribe(str(audio_path), language=lang_hint, fp16=(self._loaded_device == "cuda"))
                text = (result.get("text") or "").strip()
                detected_lang = str(result.get("language") or lang_hint or "en")
                prob = 1.0 if lang_hint else 0.9
                duration = round(time.perf_counter() - started, 2)
            except Exception as exc:
                raise SpeechServiceError(
                    f"Whisper transcription failed: {exc}",
                    status_code=500,
                    code="transcription_failed",
                ) from exc

        return {
            "text": text,
            "language": detected_lang,
            "language_probability": round(prob, 3),
            "duration_seconds": round(duration, 2),
            "engine": self._engine or "faster-whisper",
        }

    async def transcribe(self, audio_path: Path, language: Optional[str] = "auto") -> dict[str, Any]:
        return await asyncio.to_thread(self._transcribe_sync, audio_path, language)

    def unload(self) -> None:
        """Free model memory/VRAM when requested."""
        with self._lock:
            self._model = None
            self._engine = None
            self._loaded_model_name = None
            self._loaded_device = None
        gc.collect()


speech_service = SpeechService()
