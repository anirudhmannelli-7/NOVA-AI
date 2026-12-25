"""Verification suite for NOVA AI database, services, schemas, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

# Isolate test database before importing app modules
_TEMP_DB = Path(tempfile.gettempdir()) / "nova_ai_test_suite.db"
os.environ["NOVA_DB_PATH"] = str(_TEMP_DB)

from config import settings  # noqa: E402
from database import Database  # noqa: E402
from models.schemas import ChatRequest, RenameConversationRequest, SpeakRequest  # noqa: E402
from services.tts_service import PiperTTSService, clean_text_for_speech  # noqa: E402


class TestNovaAICore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test.db"
        self.db = Database(self.db_path)
        asyncio.run(self.db.init())

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_conversation_crud_and_search(self) -> None:
        async def run():
            conv = await self.db.create_conversation(model="qwen2.5:3b", language="en")
            self.assertEqual(conv["title"], "New Conversation")

            await self.db.add_message(
                conv["id"],
                "user",
                "Explain Python async await clearly",
                language="en",
                model="qwen2.5:3b",
                auto_title=True,
            )
            await self.db.add_message(
                conv["id"],
                "assistant",
                "Async/await lets Python handle I/O concurrently.",
                language="en",
                model="qwen2.5:3b",
            )

            all_convs = await self.db.list_conversations()
            self.assertEqual(len(all_convs), 1)
            self.assertEqual(all_convs[0]["message_count"], 2)
            self.assertIn("Explain Python", all_convs[0]["title"])

            # Search by message body
            hits = await self.db.list_conversations(search="concurrently")
            self.assertEqual(len(hits), 1)
            misses = await self.db.list_conversations(search="nonexistentkeyword")
            self.assertEqual(len(misses), 0)

            # Rename
            renamed = await self.db.rename_conversation(conv["id"], "Python Async Notes")
            self.assertEqual(renamed["title"], "Python Async Notes")

            # Delete last assistant message (regenerate flow)
            removed = await self.db.delete_last_assistant_message(conv["id"])
            self.assertIsNotNone(removed)
            fetched = await self.db.get_conversation(conv["id"])
            self.assertEqual(len(fetched["messages"]), 1)

            # Delete conversation cascades messages
            deleted = await self.db.delete_conversation(conv["id"])
            self.assertTrue(deleted)
            self.assertIsNone(await self.db.get_conversation(conv["id"]))

        asyncio.run(run())

    def test_settings_persistence(self) -> None:
        async def run():
            defaults = await self.db.get_settings()
            self.assertEqual(defaults["model"], settings.DEFAULT_MODEL)
            updated = await self.db.update_settings({"language": "te", "speech_speed": 1.25, "theme": "nebula"})
            self.assertEqual(updated["language"], "te")
            self.assertEqual(updated["speech_speed"], 1.25)
            self.assertEqual(updated["theme"], "nebula")

        asyncio.run(run())

    def test_schema_validation(self) -> None:
        req = ChatRequest(message="  Hello NOVA  ", language="hi")
        self.assertEqual(req.message, "Hello NOVA")
        self.assertEqual(req.language, "hi")

        with self.assertRaises(ValueError):
            ChatRequest(message="   ")

        with self.assertRaises(ValueError):
            RenameConversationRequest(title="   ")

        speak = SpeakRequest(text="Hello", speed=1.2)
        self.assertEqual(speak.speed, 1.2)

    def test_tts_markdown_cleaning_and_path_safety(self) -> None:
        cleaned = clean_text_for_speech("Here is code:\n```python\nprint('hi')\n```\n**Great!**")
        self.assertNotIn("```", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn("Great!", cleaned)

        voices_dir = Path(self.tmp_dir.name) / "voices"
        tts = PiperTTSService(voices_dir=voices_dir)
        status = tts.status()
        self.assertEqual(status["installed_voices"], 0)

        # Create dummy onnx file and verify path traversal is blocked
        (voices_dir / "en_US-test.onnx").write_bytes(b"fake")
        with self.assertRaises(Exception) as ctx:
            tts._resolve_voice_path("../secret", "en")
        self.assertIn("Invalid voice identifier", str(ctx.exception))

    def test_ollama_prompt_multilingual(self) -> None:
        try:
            from services.ollama_service import OllamaService
        except ImportError:
            self.skipTest("httpx not installed in this Python environment yet")
        svc = OllamaService("http://127.0.0.1:11434")
        msgs_hi = svc._build_messages([{"role": "user", "content": "नमस्ते"}], language="hi")
        self.assertIn("Hindi", msgs_hi[0]["content"])
        msgs_te = svc._build_messages([{"role": "user", "content": "నమస్కారం"}], language="te")
        self.assertIn("Telugu", msgs_te[0]["content"])

    def test_no_hardcoded_secrets_and_env_template(self) -> None:
        import re

        root = Path(__file__).resolve().parent
        self.assertTrue((root / ".gitignore").is_file())
        gitignore_text = (root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", gitignore_text)

        secret_pattern = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
        env_example = (root / ".env.example").read_text(encoding="utf-8")
        self.assertIsNone(secret_pattern.search(env_example))

        for path in root.rglob("*"):
            if any(part in {".venv", "venv", "__pycache__", "node_modules"} for part in path.parts):
                continue
            if path.is_file() and path.suffix in {".py", ".js", ".html", ".css", ".md", ".txt", ".example"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(secret_pattern.search(content), f"Found possible API key in {path}")

        # Verify OpenAI health_check never leaks key material
        from services.openai_service import OpenAIService

        svc = OpenAIService()
        health = svc.health_check()
        self.assertNotIn("api_key", health)
        self.assertIn("configured", health)


class TestFastAPIEndpointsIfInstalled(unittest.TestCase):
    def test_fastapi_routes(self) -> None:
        try:
            from fastapi.testclient import TestClient
            import main
        except ImportError:
            self.skipTest("fastapi / httpx not installed in this Python environment yet")

        with TestClient(main.app) as client:
            # Index HTML
            r = client.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("NOVA AI", r.text)

            # Health endpoint
            r = client.get("/api/health")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertIn("ollama", body)
            self.assertIn("whisper", body)
            self.assertIn("piper", body)
            self.assertIn("gpu", body)

            # Voices & Settings
            self.assertEqual(client.get("/api/voices").status_code, 200)
            self.assertEqual(client.get("/api/settings").status_code, 200)

            # History CRUD
            created = client.post("/api/history", json={"title": "Test Chat", "language": "en"})
            self.assertEqual(created.status_code, 201)
            chat_id = created.json()["id"]

            r = client.get("/api/history")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(any(c["id"] == chat_id for c in r.json()["conversations"]))

            r = client.patch(f"/api/history/{chat_id}", json={"title": "Renamed Test"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["title"], "Renamed Test")

            # Mocked /api/chat round-trip
            mock_result = {"reply": "Hello from mocked Qwen!", "model": "qwen2.5:3b", "duration_ms": 42, "eval_count": 6}
            with patch.object(main.ollama_service, "chat", new=AsyncMock(return_value=mock_result)):
                r = client.post("/api/chat", json={"message": "Hi NOVA", "chat_id": chat_id, "language": "en"})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["reply"], "Hello from mocked Qwen!")

            # Delete test chat
            r = client.delete(f"/api/history/{chat_id}")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["deleted"])

            # Invalid chat ID rejected
            self.assertEqual(client.get("/api/history/bad-id").status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
