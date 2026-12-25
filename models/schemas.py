"""Request and response schemas for the NOVA AI API."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


LanguageCode = Literal["auto", "en", "hi", "te"]
ThemeMode = Literal["midnight", "nebula", "obsidian"]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=12000, description="User prompt text")
    chat_id: Optional[str] = Field(default=None, max_length=64, description="Existing conversation ID")
    model: Optional[str] = Field(default=None, max_length=128, description="Ollama model name")
    language: LanguageCode = Field(default="auto", description="Preferred response language")
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    chat_id: str
    title: str
    model: str
    language: str
    user_message_id: str
    assistant_message_id: str
    reply: str
    duration_ms: int
    eval_count: Optional[int] = None


class RegenerateRequest(BaseModel):
    model: Optional[str] = Field(default=None, max_length=128)
    language: LanguageCode = Field(default="auto")
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default="New Conversation", max_length=120)
    model: Optional[str] = Field(default=None, max_length=128)
    language: LanguageCode = Field(default="auto")


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title cannot be empty.")
        return cleaned


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500, description="Text to synthesize")
    voice: Optional[str] = Field(default=None, max_length=128, description="Piper voice model ID")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed multiplier")
    language: LanguageCode = Field(default="en")

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text to speak cannot be empty.")
        return cleaned


class TranscribeResponse(BaseModel):
    text: str
    language: str
    language_probability: float
    duration_seconds: float
    engine: str


class SettingsUpdateRequest(BaseModel):
    model: Optional[str] = Field(default=None, max_length=128)
    voice: Optional[str] = Field(default=None, max_length=128)
    speech_speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    language: Optional[LanguageCode] = None
    theme: Optional[ThemeMode] = None
    auto_speak: Optional[bool] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    browser_tts_fallback: Optional[bool] = None
