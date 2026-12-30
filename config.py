"""Configuration settings for NOVA AI Local Voice Assistant."""

from pathlib import Path
import os

# Base directories
BASE_DIR = Path(__file__).resolve().parent

# Load local .env file if python-dotenv is installed (never committed to git)
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env", override=False)
except ImportError:
    pass

DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
MODELS_DIR = BASE_DIR / "models"
VOICES_DIR = MODELS_DIR / "voices"

# Ensure runtime directories exist
for _dir in (DATA_DIR, UPLOADS_DIR, STATIC_DIR, STATIC_DIR / "assets", TEMPLATES_DIR, VOICES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


class Settings:
    """Application settings with sensible defaults for RTX 4050 6GB VRAM."""

    APP_NAME: str = "NOVA AI"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Advanced Local AI Voice Chatbot powered by Ollama, Whisper & Piper TTS"

    # Server (respects cloud platform PORT env var automatically)
    HOST: str = os.getenv("NOVA_HOST", "127.0.0.1")
    PORT: int = _env_int("PORT", _env_int("NOVA_PORT", 8000))
    DEBUG: bool = os.getenv("NOVA_DEBUG", "false").lower() in ("1", "true", "yes")
    ALLOWED_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "NOVA_ALLOWED_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:8000",
        ).split(",")
        if origin.strip()
    ]

    # AI Provider Routing: "auto" | "ollama" | "openai"
    # "auto" uses OpenAI when OPENAI_API_KEY is configured, otherwise local Ollama.
    AI_PROVIDER: str = os.getenv("AI_PROVIDER", "auto").strip().lower()

    # Optional OpenAI Cloud Provider (never exposed in API responses or logs)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    OPENAI_TIMEOUT_SECONDS: float = _env_float("OPENAI_TIMEOUT", 60.0)

    # Supabase Authentication (keys MUST come from env vars; never exposed in frontend code)
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "").strip()
    SUPABASE_TIMEOUT_SECONDS: float = _env_float("SUPABASE_TIMEOUT", 20.0)
    # "true" = always require Supabase login for protected APIs
    # "false" = bypass auth gate (for pure local offline testing)
    # "auto" = require auth whenever Supabase env vars are configured
    AUTH_REQUIRED: str = os.getenv("AUTH_REQUIRED", "true").strip().lower()
    # Set to "true" on HTTPS deployments (auto-detected per request as well)
    AUTH_COOKIE_SECURE: str = os.getenv("AUTH_COOKIE_SECURE", "auto").strip().lower()
    AUTH_GOOGLE_ENABLED: bool = os.getenv("AUTH_GOOGLE_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    AUTH_ACCESS_COOKIE: str = "nova_access_token"
    AUTH_REFRESH_COOKIE: str = "nova_refresh_token"

    # SQLite Database
    DATABASE_PATH: Path = Path(os.getenv("NOVA_DB_PATH", str(DATA_DIR / "nova_ai.db")))

    # Ollama Local LLM
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    DEFAULT_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    OLLAMA_TIMEOUT_SECONDS: float = _env_float("OLLAMA_TIMEOUT", 120.0)
    OLLAMA_NUM_CTX: int = _env_int("OLLAMA_NUM_CTX", 4096)
    OLLAMA_NUM_GPU: int = _env_int("OLLAMA_NUM_GPU", 99)  # Let Ollama offload layers to RTX 4050
    OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
    MAX_HISTORY_MESSAGES: int = _env_int("NOVA_MAX_HISTORY_MESSAGES", 20)

    # Whisper STT (optimized for 6GB VRAM alongside Qwen 2.5 3B)
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "small")
    WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "auto")  # auto | cuda | cpu
    WHISPER_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "auto")  # auto | int8_float16 | float16 | int8
    MAX_UPLOAD_BYTES: int = _env_int("NOVA_MAX_UPLOAD_MB", 25) * 1024 * 1024
    ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
        {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac", ".mp4"}
    )

    # Piper TTS
    PIPER_BINARY: str = os.getenv("PIPER_BINARY", "piper")
    DEFAULT_VOICE: str = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
    DEFAULT_SPEECH_SPEED: float = _env_float("NOVA_SPEECH_SPEED", 1.0)
    MAX_TTS_CHARS: int = _env_int("NOVA_MAX_TTS_CHARS", 2500)

    # Recommended Piper voices for English, Hindi & Telugu
    RECOMMENDED_VOICES: list[dict[str, str]] = [
        {
            "id": "en_US-lessac-medium",
            "label": "English (US) - Lessac",
            "language": "en",
            "quality": "medium",
            "hint": "Natural, balanced English voice",
        },
        {
            "id": "en_US-amy-medium",
            "label": "English (US) - Amy",
            "language": "en",
            "quality": "medium",
            "hint": "Warm, clear English assistant voice",
        },
        {
            "id": "en_GB-alba-medium",
            "label": "English (UK) - Alba",
            "language": "en",
            "quality": "medium",
            "hint": "Crisp British English voice",
        },
        {
            "id": "hi_IN-rohan-medium",
            "label": "Hindi (India) - Rohan",
            "language": "hi",
            "quality": "medium",
            "hint": "Natural Hindi voice",
        },
        {
            "id": "hi_IN-priyamvada-medium",
            "label": "Hindi (India) - Priyamvada",
            "language": "hi",
            "quality": "medium",
            "hint": "Clear Hindi female voice",
        },
        {
            "id": "te_IN-maya-medium",
            "label": "Telugu (India) - Maya",
            "language": "te",
            "quality": "medium",
            "hint": "Telugu voice (Maya)",
        },
        {
            "id": "te_IN-venkatesh-medium",
            "label": "Telugu (India) - Venkatesh",
            "language": "te",
            "quality": "medium",
            "hint": "Telugu voice (Venkatesh)",
        },
    ]

    # Supported Languages
    SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
        "auto": {"name": "Auto Detect", "native": "Auto"},
        "en": {"name": "English", "native": "English"},
        "hi": {"name": "Hindi", "native": "हिन्दी"},
        "te": {"name": "Telugu", "native": "తెలుగు"},
    }

    # Assistant System Prompt
    SYSTEM_PROMPT: str = (
        "You are NOVA AI, an intelligent, helpful, and friendly personal AI assistant "
        "running locally on the user's computer. "
        "You understand and respond fluently in English, Hindi (हिन्दी), and Telugu (తెలుగు). "
        "Always respond in the same language the user writes in, unless they explicitly ask "
        "you to translate or switch languages. "
        "Adapt your depth to the question: give concise, direct answers for simple queries, "
        "and clear, well-structured explanations with Markdown formatting and fenced code blocks "
        "(with language tags) for technical, programming, learning, or research questions. "
        "Maintain conversation context carefully and never fabricate facts you are uncertain about. "
        "Keep spoken-friendly clarity: avoid unnecessary filler."
    )


settings = Settings()
