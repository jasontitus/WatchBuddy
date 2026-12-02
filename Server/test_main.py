"""
Unit tests for WatchAI server endpoints.

Mocks all heavy ML dependencies (Whisper, Gemini, Kokoro) to test
endpoint logic: validation, error handling, auth, and success paths.
"""

import sys
from unittest.mock import MagicMock, patch

# Mock heavy ML modules before importing main
_mock_whisper = MagicMock()
_mock_google = MagicMock()
_mock_google_genai = MagicMock()
_mock_google_genai_types = MagicMock()
_mock_kokoro = MagicMock()

sys.modules["faster_whisper"] = _mock_whisper
sys.modules["google"] = _mock_google
sys.modules["google.genai"] = _mock_google_genai
sys.modules["google.genai.types"] = _mock_google_genai_types
sys.modules["kokoro"] = _mock_kokoro

# Set required env vars before importing main
import os

os.environ.setdefault("ACCESS_KEY", "test-secret-key")
os.environ.setdefault("GOOGLE_API_KEY", "fake-key")

import io
import json
import pathlib
from urllib.parse import unquote
import pytest
from fastapi.testclient import TestClient

from main import app, MAX_UPLOAD_BYTES

client = TestClient(app)

VALID_KEY = os.environ["ACCESS_KEY"]
FAKE_AUDIO = b"\x00\x01\x02\x03" * 100  # 400 bytes of fake audio


class FakeAPIError(Exception):
    """Stands in for google.genai.errors.APIError, which carries `.code`."""

    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


# ──────────────────────────────────────────────
# GET /health
# ──────────────────────────────────────────────

class TestHealth:
    def test_health_returns_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "access_key_hash" in data

    def test_health_hash_is_sha256(self):
        r = client.get("/health")
        h = r.json()["access_key_hash"]
        assert len(h) == 64  # SHA-256 hex digest


# ──────────────────────────────────────────────
# POST /v1/chat
# ──────────────────────────────────────────────

class TestChat:
    def test_chat_bad_key_returns_401(self):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": "wrong-key"},
        )
        assert r.status_code == 401
        assert "error" in r.json()

    def test_chat_empty_file_returns_400(self):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(b""), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 400
        assert "Empty" in r.json()["error"]

    def test_chat_oversized_file_returns_400(self):
        big = b"\x00" * (MAX_UPLOAD_BYTES + 1)
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(big), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 400
        assert "too large" in r.json()["error"]

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Hello there!")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_success_returns_audio(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mpeg"
        assert unquote(r.headers["x-response-text"]) == "Hello there!"
        assert len(r.content) > 0

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Hello there!")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_success_returns_question_text_header(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        assert unquote(r.headers["x-question-text"]) == "Hi"

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Paris is the capital.")
    @patch("main.transcribe", return_value="What is the capital of France?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_with_context_passes_history_to_llm(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        context = json.dumps([
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello! How can I help?"},
        ])
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY, "context": context},
        )
        assert r.status_code == 200
        # Verify ask_gemini was called with history
        mock_llm.assert_called_once()
        call_kwargs = mock_llm.call_args
        assert call_kwargs[1]["history"] is not None
        assert len(call_kwargs[1]["history"]) == 2

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Sure!")
    @patch("main.transcribe", return_value="Tell me more")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_with_empty_context_works(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY, "context": ""},
        )
        assert r.status_code == 200
        mock_llm.assert_called_once()
        assert mock_llm.call_args[1]["history"] is None

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Sure!")
    @patch("main.transcribe", return_value="Tell me more")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_with_invalid_context_json_ignores_it(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY, "context": "not valid json{{{"},
        )
        assert r.status_code == 200
        mock_llm.assert_called_once()
        assert mock_llm.call_args[1]["history"] is None

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Response after multi-turn")
    @patch("main.transcribe", return_value="And what about dessert?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_with_multi_turn_context(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        context = json.dumps([
            {"role": "user", "content": "What should I eat?"},
            {"role": "assistant", "content": "Try pasta."},
            {"role": "user", "content": "What kind?"},
            {"role": "assistant", "content": "Carbonara is great."},
        ])
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY, "context": context},
        )
        assert r.status_code == 200
        assert unquote(r.headers["x-question-text"]) == "And what about dessert?"
        assert unquote(r.headers["x-response-text"]) == "Response after multi-turn"
        call_kwargs = mock_llm.call_args
        assert len(call_kwargs[1]["history"]) == 4

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Café — 30°C, naïve résumé 🌞")
    @patch("main.transcribe", return_value="Comment ça va?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_non_ascii_headers_round_trip(self, mock_transcode, mock_stt, mock_llm, mock_tts):
        """Non-Latin-1 text must survive the response headers intact."""
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        # Raw header is ASCII-safe (percent-encoded)...
        assert r.headers["x-response-text"].isascii()
        # ...and decodes losslessly.
        assert unquote(r.headers["x-response-text"]) == "Café — 30°C, naïve résumé 🌞"
        assert unquote(r.headers["x-question-text"]) == "Comment ça va?"

    @patch("main.transcribe", return_value="   ")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_empty_transcription_returns_empty_audio(self, mock_transcode, mock_stt):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        assert len(r.content) == 0

    @patch("main.transcode_to_wav", side_effect=RuntimeError("ffmpeg exploded"))
    def test_chat_pipeline_error_returns_500(self, mock_transcode):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 500
        assert "error" in r.json()
        # Error should contain type name, not the raw message (PII safety)
        assert "RuntimeError" in r.json()["error"]

    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    @patch("main.ask_gemini", side_effect=Exception("Gemini API down"))
    def test_chat_gemini_error_returns_500(self, mock_gemini, mock_transcode, mock_stt):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 500
        # Should NOT leak the raw error message, only the type
        assert "Exception" in r.json()["error"]
        assert "Gemini API down" not in r.json()["error"]

    @patch("main.ask_gemini", return_value="Hello!")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    @patch("main.synthesize_speech", side_effect=RuntimeError("TTS produced no audio"))
    def test_chat_tts_error_returns_500(self, mock_tts, mock_transcode, mock_stt, mock_llm):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 500
        assert "RuntimeError" in r.json()["error"]


# ──────────────────────────────────────────────
# POST /v1/stt
# ──────────────────────────────────────────────

class TestSTT:
    def test_stt_empty_file_returns_400(self):
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(b""), "audio/mp4")},
        )
        assert r.status_code == 400
        assert "Empty" in r.json()["error"]

    def test_stt_oversized_file_returns_400(self):
        big = b"\x00" * (MAX_UPLOAD_BYTES + 1)
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(big), "audio/mp4")},
        )
        assert r.status_code == 400
        assert "too large" in r.json()["error"]

    @patch("main.transcribe", return_value="Hello world")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_stt_success_returns_text(self, mock_transcode, mock_stt):
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 200
        assert r.json()["text"] == "Hello world"

    @patch("main.transcode_to_wav", side_effect=RuntimeError("ffmpeg not found"))
    def test_stt_pipeline_error_returns_500(self, mock_transcode):
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 500
        assert "error" in r.json()
        assert "STT failed" in r.json()["error"]
        assert "RuntimeError" in r.json()["error"]

    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    @patch("main.transcribe", side_effect=Exception("Whisper crashed"))
    def test_stt_transcribe_error_returns_500(self, mock_stt, mock_transcode):
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 500
        # Should NOT leak raw error message
        assert "Exception" in r.json()["error"]
        assert "Whisper crashed" not in r.json()["error"]


# ──────────────────────────────────────────────
# POST /v1/tts
# ──────────────────────────────────────────────

class TestTTS:
    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    def test_tts_success_returns_audio(self, mock_tts):
        r = client.post("/v1/tts", json={"text": "Hello world"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mpeg"
        assert len(r.content) > 0

    @patch("main.synthesize_speech", side_effect=RuntimeError("TTS produced no audio"))
    def test_tts_error_returns_500(self, mock_tts):
        r = client.post("/v1/tts", json={"text": "Hello"})
        assert r.status_code == 500
        assert "TTS failed" in r.json()["error"]
        assert "RuntimeError" in r.json()["error"]

    def test_tts_missing_text_returns_422(self):
        r = client.post("/v1/tts", json={})
        assert r.status_code == 422  # Pydantic validation error


# ──────────────────────────────────────────────
# Input validation edge cases
# ──────────────────────────────────────────────

class TestInputValidation:
    def test_chat_missing_file_returns_422(self):
        r = client.post("/v1/chat", data={"api_key": VALID_KEY})
        assert r.status_code == 422

    def test_stt_missing_file_returns_422(self):
        r = client.post("/v1/stt")
        assert r.status_code == 422

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Response")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_exactly_at_size_limit_succeeds(self, mock_t, mock_s, mock_g, mock_tts):
        data = b"\x00" * MAX_UPLOAD_BYTES  # exactly at limit
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(data), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200


# ──────────────────────────────────────────────
# PII safety: error responses must not leak user content
# ──────────────────────────────────────────────

class TestPIISafety:
    @patch("main.transcribe", return_value="My SSN is 123-45-6789")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    @patch("main.ask_gemini", side_effect=Exception("failed processing: My SSN is 123-45-6789"))
    def test_chat_error_does_not_leak_user_text(self, mock_gemini, mock_transcode, mock_stt):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 500
        error_msg = r.json()["error"]
        assert "123-45-6789" not in error_msg
        assert "SSN" not in error_msg

    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    @patch("main.transcribe", side_effect=Exception("error with user input: call me at 555-1234"))
    def test_stt_error_does_not_leak_user_text(self, mock_stt, mock_transcode):
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 500
        error_msg = r.json()["error"]
        assert "555-1234" not in error_msg

    @patch("main.synthesize_speech", side_effect=RuntimeError("failed on text: my password is hunter2"))
    def test_tts_error_does_not_leak_user_text(self, mock_tts):
        r = client.post("/v1/tts", json={"text": "my password is hunter2"})
        assert r.status_code == 500
        error_msg = r.json()["error"]
        assert "hunter2" not in error_msg
        assert "password" not in error_msg


# ──────────────────────────────────────────────
# HEAD /health
# ──────────────────────────────────────────────

class TestHealthHEAD:
    def test_head_health_returns_200(self):
        r = client.head("/health")
        assert r.status_code == 200

    def test_head_health_has_no_body(self):
        r = client.head("/health")
        assert r.status_code == 200
        # HEAD responses should have empty body
        assert len(r.content) == 0


# ──────────────────────────────────────────────
# Chat auth edge cases
# ──────────────────────────────────────────────

class TestChatAuth:
    def test_chat_missing_api_key_returns_422(self):
        """Missing api_key form field entirely."""
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 422

    def test_chat_empty_api_key_is_rejected(self):
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": ""},
        )
        # An empty key is never valid: rejected as 401 (handler) or 422 (form
        # validation, depending on python-multipart version). Either way it must
        # not reach the pipeline.
        assert r.status_code in (401, 422)

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Response")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_without_context_field_succeeds(self, mock_t, mock_s, mock_g, mock_tts):
        """Chat request with no context form field at all (not even empty)."""
        r = client.post(
            "/v1/chat",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        # ask_gemini should be called with history=None
        mock_g.assert_called_once()
        assert mock_g.call_args[1]["history"] is None


# ──────────────────────────────────────────────
# STT no-auth verification
# ──────────────────────────────────────────────

class TestSTTNoAuth:
    @patch("main.transcribe", return_value="No key needed")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_stt_requires_no_api_key(self, mock_transcode, mock_stt):
        """STT endpoint works without any api_key."""
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
        )
        assert r.status_code == 200
        assert r.json()["text"] == "No key needed"


class TestOptionalSTTTTSAuth:
    """REQUIRE_AUTH_STT_TTS=1 gates /v1/stt and /v1/tts behind the access key."""

    def test_stt_rejects_missing_key_when_required(self):
        with patch("main.REQUIRE_AUTH_STT_TTS", True):
            r = client.post(
                "/v1/stt",
                files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
            )
        assert r.status_code == 401

    @patch("main.transcribe", return_value="Authed")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_stt_accepts_valid_key_when_required(self, mock_t, mock_s):
        with patch("main.REQUIRE_AUTH_STT_TTS", True):
            r = client.post(
                "/v1/stt",
                files={"file": ("test.m4a", io.BytesIO(FAKE_AUDIO), "audio/mp4")},
                data={"api_key": VALID_KEY},
            )
        assert r.status_code == 200

    def test_tts_rejects_missing_key_when_required(self):
        with patch("main.REQUIRE_AUTH_STT_TTS", True):
            r = client.post("/v1/tts", json={"text": "Hello"})
        assert r.status_code == 401

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    def test_tts_accepts_valid_key_when_required(self, mock_tts):
        with patch("main.REQUIRE_AUTH_STT_TTS", True):
            r = client.post("/v1/tts", json={"text": "Hello", "api_key": VALID_KEY})
        assert r.status_code == 200


# ──────────────────────────────────────────────
# TTS edge cases
# ──────────────────────────────────────────────

class TestTTSEdgeCases:
    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 10)
    def test_tts_with_whitespace_only_text_returns_400(self, mock_tts):
        """Whitespace-only text has no speech to synthesize and is rejected."""
        r = client.post("/v1/tts", json={"text": "   "})
        assert r.status_code == 400
        mock_tts.assert_not_called()

    def test_tts_no_body_returns_422(self):
        r = client.post("/v1/tts")
        assert r.status_code == 422

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    def test_tts_response_has_content_disposition(self, mock_tts):
        r = client.post("/v1/tts", json={"text": "Hello"})
        assert r.status_code == 200
        assert "response.mp3" in r.headers.get("content-disposition", "")

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    def test_tts_truncates_overly_long_text(self, mock_tts):
        from main import MAX_TTS_CHARS
        r = client.post("/v1/tts", json={"text": "a" * (MAX_TTS_CHARS + 500)})
        assert r.status_code == 200
        # synthesize_speech is called with text capped at MAX_TTS_CHARS
        called_text = mock_tts.call_args[0][0]
        assert len(called_text) == MAX_TTS_CHARS


# ──────────────────────────────────────────────
# ask_gemini unit tests
# ──────────────────────────────────────────────

class TestAskGemini:
    @patch("main.gemini_client")
    def test_ask_gemini_no_history(self, mock_client):
        from main import ask_gemini
        mock_response = MagicMock()
        mock_response.text = "  Test response  "
        mock_client.models.generate_content.return_value = mock_response

        result = ask_gemini("Hello")
        assert result == "Test response"

        call_args = mock_client.models.generate_content.call_args
        contents = call_args[1]["contents"]
        assert len(contents) == 1
        assert contents[0]["role"] == "user"
        assert contents[0]["parts"][0]["text"] == "Hello"

    @patch("main.gemini_client")
    def test_ask_gemini_with_history_maps_roles(self, mock_client):
        """Verify assistant role maps to 'model' for Gemini API."""
        from main import ask_gemini
        mock_response = MagicMock()
        mock_response.text = "Response"
        mock_client.models.generate_content.return_value = mock_response

        history = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        ask_gemini("Q3", history=history)

        call_args = mock_client.models.generate_content.call_args
        contents = call_args[1]["contents"]
        assert len(contents) == 5  # 4 history + 1 current
        assert contents[0]["role"] == "user"
        assert contents[1]["role"] == "model"  # assistant -> model
        assert contents[2]["role"] == "user"
        assert contents[3]["role"] == "model"  # assistant -> model
        assert contents[4]["role"] == "user"
        assert contents[4]["parts"][0]["text"] == "Q3"

    @patch("main.gemini_client")
    def test_ask_gemini_with_empty_history(self, mock_client):
        """Empty history list should behave like no history."""
        from main import ask_gemini
        mock_response = MagicMock()
        mock_response.text = "Response"
        mock_client.models.generate_content.return_value = mock_response

        ask_gemini("Hello", history=[])

        call_args = mock_client.models.generate_content.call_args
        contents = call_args[1]["contents"]
        assert len(contents) == 1  # empty list is falsy, no history added

    @patch("main.gemini_client")
    def test_ask_gemini_none_text_returns_fallback(self, mock_client):
        """A blocked/empty Gemini response (text=None) must not crash."""
        from main import ask_gemini
        mock_response = MagicMock()
        mock_response.text = None  # Gemini returns None when content is blocked
        mock_client.models.generate_content.return_value = mock_response

        result = ask_gemini("Hello")
        assert isinstance(result, str)
        assert result  # non-empty fallback

    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_ask_gemini_retries_transient_failure(self, mock_client, _sleep):
        """A first-attempt failure should be retried and succeed."""
        from main import ask_gemini
        ok = MagicMock()
        ok.text = "recovered"
        mock_client.models.generate_content.side_effect = [
            FakeAPIError(503),
            ok,
        ]
        result = ask_gemini("Hello")
        assert result == "recovered"
        assert mock_client.models.generate_content.call_count == 2

    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_ask_gemini_raises_after_exhausting_retries(self, mock_client, _sleep):
        """Persistent failure should propagate (endpoint maps it to 500)."""
        from main import ask_gemini, LLM_MAX_ATTEMPTS
        mock_client.models.generate_content.side_effect = FakeAPIError(503)
        with pytest.raises(FakeAPIError):
            ask_gemini("Hello")
        assert mock_client.models.generate_content.call_count == LLM_MAX_ATTEMPTS

    @patch("main.gemini_client")
    def test_ask_gemini_skips_malformed_history_entries(self, mock_client):
        """History entries missing content should be skipped, not crash."""
        from main import ask_gemini
        mock_response = MagicMock()
        mock_response.text = "ok"
        mock_client.models.generate_content.return_value = mock_response

        history = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant"},          # missing content
            {"role": "user", "content": ""},  # empty content
            {"role": "assistant", "content": "A1"},
        ]
        ask_gemini("Q2", history=history)
        contents = mock_client.models.generate_content.call_args[1]["contents"]
        # Q1, A1, then current Q2 — malformed entries dropped
        assert len(contents) == 3


# ──────────────────────────────────────────────
# parse_history validation
# ──────────────────────────────────────────────

class TestParseHistory:
    def test_none_for_empty_string(self):
        from main import parse_history
        assert parse_history("") is None

    def test_none_for_invalid_json(self):
        from main import parse_history
        assert parse_history("not json{{{") is None

    def test_none_for_non_list(self):
        from main import parse_history
        assert parse_history(json.dumps({"role": "user", "content": "hi"})) is None

    def test_drops_malformed_entries(self):
        from main import parse_history
        ctx = json.dumps([
            {"role": "user", "content": "keep"},
            "a string, not a dict",
            {"role": "assistant"},        # no content
            {"content": "  "},            # blank content
            {"role": "assistant", "content": "keep2"},
        ])
        result = parse_history(ctx)
        assert result == [
            {"role": "user", "content": "keep"},
            {"role": "assistant", "content": "keep2"},
        ]

    def test_caps_history_length(self):
        from main import parse_history, MAX_HISTORY_TURNS
        msgs = [{"role": "user", "content": f"m{i}"} for i in range(100)]
        result = parse_history(json.dumps(msgs))
        assert len(result) == MAX_HISTORY_TURNS * 2
        # Most recent messages are kept
        assert result[-1]["content"] == "m99"


# ──────────────────────────────────────────────
# verify_access_key
# ──────────────────────────────────────────────

class TestVerifyAccessKey:
    def test_correct_key(self):
        from main import verify_access_key
        assert verify_access_key(VALID_KEY) is True

    def test_wrong_key(self):
        from main import verify_access_key
        assert verify_access_key("nope") is False

    def test_empty_key(self):
        from main import verify_access_key
        assert verify_access_key("") is False


# ──────────────────────────────────────────────
# Boundary / edge cases
# ──────────────────────────────────────────────

class TestBoundaryEdgeCases:
    def test_stt_oversized_file_at_exact_boundary(self):
        """File exactly 1 byte over the limit."""
        data = b"\x00" * (MAX_UPLOAD_BYTES + 1)
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(data), "audio/mp4")},
        )
        assert r.status_code == 400

    @patch("main.transcribe", return_value="Boundary test")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_stt_exactly_at_size_limit_succeeds(self, mock_t, mock_s):
        data = b"\x00" * MAX_UPLOAD_BYTES
        r = client.post(
            "/v1/stt",
            files={"file": ("test.m4a", io.BytesIO(data), "audio/mp4")},
        )
        assert r.status_code == 200

    def test_oversized_declared_body_returns_413(self):
        """The middleware rejects an oversized Content-Length before parsing."""
        from main import MAX_BODY_BYTES
        r = client.post(
            "/v1/stt",
            content=b"x",
            headers={
                "Content-Length": str(MAX_BODY_BYTES + 1),
                "Content-Type": "application/octet-stream",
            },
        )
        assert r.status_code == 413

    @patch("main.ask_gemini", return_value="ok")
    def test_text_chat_too_long_returns_400(self, mock_llm):
        from main import MAX_TEXT_CHARS
        r = client.post(
            "/v1/text",
            json={"text": "a" * (MAX_TEXT_CHARS + 1), "api_key": VALID_KEY},
        )
        assert r.status_code == 400
        mock_llm.assert_not_called()

    def test_parse_history_truncates_long_messages(self):
        from main import parse_history, MAX_HISTORY_MSG_CHARS
        ctx = json.dumps([{"role": "user", "content": "x" * (MAX_HISTORY_MSG_CHARS * 3)}])
        history = parse_history(ctx)
        assert history is not None
        assert len(history[0]["content"]) == MAX_HISTORY_MSG_CHARS

    def test_unknown_endpoint_returns_404(self):
        r = client.get("/v1/nonexistent")
        assert r.status_code in (404, 405)

    def test_chat_wrong_method_returns_405(self):
        r = client.get("/v1/chat")
        assert r.status_code == 405


# ──────────────────────────────────────────────
# Answer length, Gemini retries, voice + photo
# ──────────────────────────────────────────────

FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 200


class TestAnswerStyle:
    @patch("main.gemini_client")
    def test_text_answers_use_long_form_prompt(self, mock_client):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        with patch("main.types.GenerateContentConfig") as cfg:
            main.ask_gemini("Explain tides")
        prompt = cfg.call_args.kwargs["system_instruction"]
        assert prompt == main.TEXT_SYSTEM_PROMPT
        assert "1-2 short sentences" not in prompt

    @patch("main.gemini_client")
    def test_voice_answers_use_spoken_prompt(self, mock_client):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        with patch("main.types.GenerateContentConfig") as cfg:
            main.ask_gemini("Explain tides", voice=True)
        assert cfg.call_args.kwargs["system_instruction"] == main.VOICE_SYSTEM_PROMPT

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Hi!")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_requests_voice_style(self, _t, _s, mock_llm, _tts):
        client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                    data={"api_key": VALID_KEY})
        assert mock_llm.call_args.kwargs["voice"] is True

    @patch("main.ask_gemini", return_value="A longer answer.")
    def test_text_chat_requests_text_style(self, mock_llm):
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY})
        assert r.status_code == 200
        assert not mock_llm.call_args.kwargs.get("voice", False)


class TestGeminiBackoff:
    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_survives_two_consecutive_503s(self, mock_client, mock_sleep):
        from main import ask_gemini
        mock_client.models.generate_content.side_effect = [
            FakeAPIError(503), FakeAPIError(503), MagicMock(text="finally"),
        ]
        assert ask_gemini("Hello") == "finally"
        # Exponential backoff between attempts: 1s then 2s
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1.0, 2.0]


class TestChatWithPhoto:
    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="That's a red bike.")
    @patch("main.transcribe", return_value="What color is this?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_passes_photo_to_llm(self, _t, _s, mock_llm, _tts):
        r = client.post(
            "/v1/chat",
            files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4"),
                   "image": ("photo.jpg", FAKE_JPEG, "image/jpeg")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 200
        assert mock_llm.call_args.args[0] == "What color is this?"
        assert mock_llm.call_args.kwargs["images"] == [(FAKE_JPEG, "image/jpeg")]

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Hi")
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_without_photo_sends_no_image(self, _t, _s, mock_llm, _tts):
        client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                    data={"api_key": VALID_KEY})
        assert mock_llm.call_args.kwargs["images"] == []

    @patch("main.ask_gemini")
    @patch("main.transcode_to_wav")
    def test_chat_rejects_non_image_photo(self, mock_transcode, mock_llm):
        r = client.post(
            "/v1/chat",
            files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4"),
                   "image": ("x.pdf", b"%PDF", "application/pdf")},
            data={"api_key": VALID_KEY},
        )
        assert r.status_code == 400
        mock_transcode.assert_not_called()
        mock_llm.assert_not_called()


class TestGeminiRetryPolicy:
    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_bad_request_is_not_retried(self, mock_client, mock_sleep):
        from main import ask_gemini
        mock_client.models.generate_content.side_effect = FakeAPIError(400)
        with pytest.raises(FakeAPIError):
            ask_gemini("Hello")
        assert mock_client.models.generate_content.call_count == 1
        mock_sleep.assert_not_called()

    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_plain_exception_is_not_retried(self, mock_client, _sleep):
        from main import ask_gemini
        mock_client.models.generate_content.side_effect = ValueError("bad config")
        with pytest.raises(ValueError):
            ask_gemini("Hello")
        assert mock_client.models.generate_content.call_count == 1

    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_timeout_is_retried(self, mock_client, _sleep):
        from main import ask_gemini
        mock_client.models.generate_content.side_effect = [TimeoutError(), MagicMock(text="ok")]
        assert ask_gemini("Hello") == "ok"

    @patch("main.time.sleep", return_value=None)
    @patch("main.gemini_client")
    def test_no_new_attempt_after_retry_cutoff(self, mock_client, _sleep):
        """A slow first failure must not start another attempt that would
        push the reply past the apps' request timeout."""
        import main
        mock_client.models.generate_content.side_effect = FakeAPIError(503)
        clock = iter([0.0, main.LLM_RETRY_CUTOFF_SECONDS + 1])
        with patch("main.time.monotonic", side_effect=lambda: next(clock)):
            with pytest.raises(FakeAPIError):
                main.ask_gemini("Hello")
        assert mock_client.models.generate_content.call_count == 1

    def test_worst_case_llm_time_fits_client_timeout(self):
        """Requests without an effort (the watch, older builds) still fit the
        60s those apps wait."""
        import main
        worst = (main.LLM_RETRY_CUTOFF_SECONDS
                 + main.LLM_BACKOFF_SECONDS * 2 ** (main.LLM_MAX_ATTEMPTS - 2)
                 + main.LLM_ATTEMPT_TIMEOUT_SECONDS)
        assert worst <= 50  # leaves ~10s of the apps' 60s timeout for TTS


class TestSpeechClip:
    def test_short_text_unchanged(self):
        from main import clip_for_speech
        assert clip_for_speech("Hi there.") == "Hi there."

    def test_long_text_ends_on_sentence(self):
        from main import clip_for_speech
        text = "One sentence here. " * 200
        out = clip_for_speech(text, limit=100)
        assert len(out) <= 100 and out.endswith(".")

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Word. " * 1000)
    @patch("main.transcribe", return_value="Hi")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_caps_tts_input(self, _t, _s, _llm, mock_tts):
        from main import MAX_TTS_CHARS
        client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                    data={"api_key": VALID_KEY})
        assert len(mock_tts.call_args.args[0]) <= MAX_TTS_CHARS


class TestClientPromptsMatchServer:
    """BYOK clients call the LLM directly with their own copy of the prompts."""

    def _swift_prompt(self, name):
        import re
        swift = (pathlib.Path(__file__).parent.parent / "Shared/Managers/NetworkManager.swift").read_text()
        m = re.search(rf'static let {name} = "((?:[^"\\]|\\.)*)"', swift)
        assert m, f"{name} not found in NetworkManager.swift"
        return m.group(1).replace('\\"', '"')

    def test_voice_prompt_in_sync(self):
        import main
        assert self._swift_prompt("voicePrompt") == main.VOICE_SYSTEM_PROMPT

    def test_text_prompt_in_sync(self):
        import main
        assert self._swift_prompt("textPrompt") == main.TEXT_SYSTEM_PROMPT



# --- Model / effort chooser -------------------------------------------------

AI_CHOICE_SWIFT = pathlib.Path(__file__).parent.parent / "Shared/AIChoice.swift"


def _swift_switch(var_name: str) -> dict:
    """`case .low: return 512` pairs from the Swift computed property `var_name`."""
    import re
    swift = AI_CHOICE_SWIFT.read_text()
    start = swift.index(f"var {var_name}:")
    block = swift[start:swift.index("\n    }\n", start)]
    return {k: float(v) for k, v in re.findall(r"case \.(\w+): return (-?[\d.]+)", block)}


def _swift_code(src):
    """Swift source without // comments (not touching "https://" in strings),
    so a commented-out line can't satisfy a check."""
    import re
    return re.sub(r"(^|[ \t])//[^\n]*", r"\1", src, flags=re.M)


class TestModelChoiceInSyncWithApp:
    """The iPhone sends these values (and BYOK uses them directly), so the
    Swift lists must match the server's allowlist exactly."""

    def test_models_match(self):
        import re
        import main
        swift = AI_CHOICE_SWIFT.read_text()
        models = re.findall(r'case \w+ = "(gemini-[^"]+)"', swift)
        assert tuple(models) == main.ALLOWED_MODELS

    def test_thinking_budgets_match(self):
        import main
        assert _swift_switch("thinkingBudget") == {k: float(v) for k, v in main.EFFORT_THINKING_BUDGET.items()}

    def test_app_defaults_match_server_defaults(self):
        """The watch never picks, so it sends the defaults; they must give the
        same model and thinking as a request with no choice at all. (Only the
        time limit differs: a blank effort keeps 25s for builds from before the
        model menu, whose request timeout is 60s.)"""
        import re
        import main
        swift = AI_CHOICE_SWIFT.read_text()
        default_case = re.search(r"static let defaultModel: AIModel = \.(\w+)", swift).group(1)
        default_model = re.search(rf'case {default_case} = "([^"]+)"', swift).group(1)
        default_effort = re.search(r"static let defaultEffort: AIEffort = \.(\w+)", swift).group(1)
        sent, blank = main.resolve_llm_choice(default_model, default_effort), main.resolve_llm_choice()
        assert (sent.model, sent.thinking_budget) == (blank.model, blank.thinking_budget)
        assert blank.attempt_timeout == main.LLM_ATTEMPT_TIMEOUT_SECONDS

    def test_each_conversation_starts_on_the_defaults(self):
        """A model picked for one conversation must not stick to later ones
        (or to other iPad windows): the choice lives on each NetworkManager,
        starts at the defaults, is never saved, every request uses it, and New
        Conversation puts it back."""
        import re
        root = AI_CHOICE_SWIFT.parent.parent
        code = lambda rel: _swift_code((root / rel).read_text())
        choice, network = code("Shared/AIChoice.swift"), code("Shared/Managers/NetworkManager.swift")
        content = code("WatchAI/ContentView.swift")
        for src in (choice, network, content):
            assert not re.search(r"(UserDefaults|AppStorage|SceneStorage)[^\n]*(AIModel|AIEffort|ai_model|ai_effort)", src)
        assert not re.search(r"(storageKey|static var current)", choice)
        assert re.search(r"@Published var model: AIModel = \.defaultModel\b", network)
        assert re.search(r"@Published var effort: AIEffort = \.defaultEffort\b", network)
        # Every request reads the locked copy, which every change refreshes.
        uses = re.findall(r"let choice = ([^\n]+)", network)
        assert len(uses) >= 5 and set(uses) == {"currentChoice"}, uses
        for name in ("model", "effort"):
            assert re.search(rf"@Published var {name}: \w+ = [^\n]*\{{ didSet {{ storeChoice\(\) }} }}", network)
        store = re.search(r"func storeChoice\(\) \{.*?\n    \}", network, re.S).group(0)
        assert "LLMChoice(model: model, effort: effort)" in store and "choiceSnapshot = latest" in store
        new_chat = re.search(r"func newConversation\(\) \{.*?\n    \}", content, re.S).group(0)
        assert re.search(r"network\.model = (AIModel)?\.defaultModel\b", new_chat)
        assert re.search(r"network\.effort = (AIEffort)?\.defaultEffort\b", new_chat)
        assert "selection: $network.model" in content and "selection: $network.effort" in content

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_app_waits_longer_than_server_worst_case(self, effort):
        """Worst case on the server: a failure just before the retry cutoff,
        the longest backoff, then a full attempt at this effort, plus
        transcribing a spoken question (Whisper runs one at a time) and
        speaking the answer. The app must still be waiting."""
        import main
        stt_allowance, tts_allowance = 15, 10
        worst = (main.LLM_RETRY_CUTOFF_SECONDS
                 + main.LLM_BACKOFF_SECONDS * 2 ** (main.LLM_MAX_ATTEMPTS - 2)
                 + main.EFFORT_ATTEMPT_TIMEOUT_SECONDS[effort]
                 + stt_allowance + tts_allowance)
        assert worst <= _swift_switch("requestTimeout")[effort]

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_each_request_goes_to_a_session_that_allows_it(self, effort):
        """URLSession's resource timeout caps a whole task (a request's own
        timeoutInterval does not lift it), so whichever session
        session(for:) picks for this effort must allow its requestTimeout
        plus time to upload (5 photos on a slow connection)."""
        import re
        swift = (pathlib.Path(__file__).parent.parent / "Shared/Managers/NetworkManager.swift").read_text()
        short_session = swift[swift.index("private let urlSession"):swift.index("private let longURLSession")]
        long_session = swift[swift.index("private let longURLSession"):]
        resource = lambda src: float(re.search(r"timeoutIntervalForResource = (\d+)", src).group(1))
        threshold = float(re.search(r"request\.timeoutInterval > (\d+) \? longURLSession : urlSession", swift).group(1))
        timeout = _swift_switch("requestTimeout")[effort]
        chosen = long_session if timeout > threshold else short_session
        upload_allowance = 25
        assert timeout + upload_allowance <= resource(chosen)

    def test_largest_photo_request_fits_the_body_limit(self):
        """5 photos plus 5 earlier ones, each at the app's JPEG size cap,
        plus audio and history text, must fit MAX_BODY_BYTES; /v1/text sends
        the earlier photos as base64 (4/3 larger). The app must use the caps."""
        import re
        import main
        root = pathlib.Path(__file__).parent.parent
        network = _swift_code((root / "Shared/Managers/NetworkManager.swift").read_text())
        content = _swift_code((root / "WatchAI/ContentView.swift").read_text())
        const = lambda name: int(re.search(rf"static let {name} = ([\d_]+)", network).group(1).replace("_", ""))
        photos = const("maxPhotosPerMessage") * const("maxPhotoBytes")
        history = const("maxHistoryPhotos") * const("maxHistoryPhotoBytes")
        audio_and_text = 1_500_000
        assert photos + history + audio_and_text <= main.MAX_BODY_BYTES
        assert history * 4 / 3 + audio_and_text <= main.MAX_BODY_BYTES
        upload = re.search(r"func jpegForUpload\(.*?\n    \}", content, re.S).group(0)
        assert "maxBytes: NetworkManager.maxPhotoBytes" in upload
        past = re.search(r"func historyPhotos\(.*?\n    \}", content, re.S).group(0)
        assert "maxBytes: NetworkManager.maxHistoryPhotoBytes" in past
        assert not re.search(r"jpegData\(compressionQuality", upload + past)

    def test_field_names_and_history_cap_match_server(self):
        """A renamed field is silently ignored (photos dropped, only a log
        line), so the names the app sends must be the server's parameters."""
        import inspect
        import re
        import main
        root = pathlib.Path(__file__).parent.parent
        network = _swift_code((root / "Shared/Managers/NetworkManager.swift").read_text())
        content = _swift_code((root / "WatchAI/ContentView.swift").read_text())
        sent_files = set(re.findall(r'appendFormFile\(boundary: boundary, name: "(\w+)"', network))
        sent_fields = set(re.findall(r'appendFormField\(boundary: boundary, name: "(\w+)"', network))
        chat = set(inspect.signature(main.chat).parameters)
        image = set(inspect.signature(main.image_chat).parameters)
        assert sent_files <= chat | image and sent_fields <= chat | image
        assert {"image", "history_image", "file"} <= sent_files
        assert {"image", "history_image", "file"} <= chat and {"file", "history_image"} <= image
        assert '"history_images"' in network and "history_images" in main.TextChatRequest.model_fields
        assert 'question["images"]' in network and 'msg.get("images"' in inspect.getsource(main.parse_history)
        turns = int(re.search(r"private let maxHistoryTurns = (\d+)", content).group(1))
        assert turns == main.MAX_HISTORY_TURNS


class TestResolveLLMChoice:
    def test_blank_means_server_default(self):
        import main
        c = main.resolve_llm_choice()
        assert c == main.LLMChoice(main.GEMINI_MODEL, main.GEMINI_THINKING_BUDGET,
                                   main.LLM_ATTEMPT_TIMEOUT_SECONDS)
        assert main.resolve_llm_choice("  ", "") == c

    @pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"])
    @pytest.mark.parametrize("effort,budget,timeout", [("low", 512, 45), ("medium", 4096, 120), ("high", 16384, 240)])
    def test_allowed_choices(self, model, effort, budget, timeout):
        import main
        assert main.resolve_llm_choice(model, effort) == main.LLMChoice(model, budget, timeout)

    def test_effort_is_case_insensitive(self):
        import main
        assert main.resolve_llm_choice("", "HIGH").thinking_budget == 16384

    @pytest.mark.parametrize("model", ["gemini-4-argon", "gemini-3.8-flash", "gpt-4o", "../x"])
    def test_unknown_model_rejected(self, model):
        import main
        with pytest.raises(ValueError):
            main.resolve_llm_choice(model, "low")

    @pytest.mark.parametrize("effort", ["max", "dynamic", "-1", "16384"])
    def test_unknown_effort_rejected(self, effort):
        import main
        with pytest.raises(ValueError):
            main.resolve_llm_choice("gemini-4-neon", effort)


class TestAskGeminiUsesChoice:
    @patch("main.types")
    @patch("main.gemini_client")
    def test_model_budget_and_timeout_reach_the_api_call(self, mock_client, mock_types):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        main.ask_gemini("Hi", choice=main.resolve_llm_choice("gemini-4-carbon", "high"))
        assert mock_client.models.generate_content.call_args.kwargs["model"] == "gemini-4-carbon"
        mock_types.ThinkingConfig.assert_called_once_with(thinking_budget=16384)
        mock_types.HttpOptions.assert_called_once_with(timeout=240_000)

    @patch("main.types")
    @patch("main.gemini_client")
    def test_no_choice_uses_server_default(self, mock_client, mock_types):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        main.ask_gemini("Hi")
        assert mock_client.models.generate_content.call_args.kwargs["model"] == main.GEMINI_MODEL
        mock_types.ThinkingConfig.assert_called_once_with(thinking_budget=main.GEMINI_THINKING_BUDGET)


class TestEndpointsPassChoice:
    CARBON_HIGH = {"model": "gemini-4-carbon", "effort": "high"}

    @patch("main.ask_gemini", return_value="Answer")
    def test_text(self, mock_llm):
        import main
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY, **self.CARBON_HIGH})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["choice"] == main.LLMChoice("gemini-4-carbon", 16384, 240)

    @patch("main.ask_gemini", return_value="Answer")
    def test_text_without_choice_uses_default(self, mock_llm):
        import main
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["choice"] == main.resolve_llm_choice()

    @patch("main.ask_gemini")
    def test_text_rejects_unknown_model(self, mock_llm):
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY, "model": "gemini-4-argon"})
        assert r.status_code == 400
        assert "Unknown model" in r.json()["error"]
        mock_llm.assert_not_called()

    @patch("main.ask_gemini")
    def test_bad_choice_with_bad_key_is_401_not_400(self, mock_llm):
        """Auth first: an unauthenticated caller learns nothing about the allowlist."""
        r = client.post("/v1/text", json={"text": "Hi", "api_key": "wrong", "model": "nope"})
        assert r.status_code == 401

    @patch("main.ask_gemini", return_value="Answer")
    def test_image(self, mock_llm):
        import main
        r = client.post("/v1/image", files={"file": ("p.jpg", FAKE_JPEG, "image/jpeg")},
                        data={"api_key": VALID_KEY, "text": "What?", **self.CARBON_HIGH})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["choice"] == main.LLMChoice("gemini-4-carbon", 16384, 240)

    @patch("main.ask_gemini")
    def test_image_rejects_unknown_effort(self, mock_llm):
        r = client.post("/v1/image", files={"file": ("p.jpg", FAKE_JPEG, "image/jpeg")},
                        data={"api_key": VALID_KEY, "effort": "max"})
        assert r.status_code == 400
        mock_llm.assert_not_called()

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Hi there")
    @patch("main.transcribe", return_value="Hello")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat(self, _t, _s, mock_llm, _tts):
        import main
        r = client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                        data={"api_key": VALID_KEY, **self.CARBON_HIGH})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["choice"] == main.LLMChoice("gemini-4-carbon", 16384, 240)

    @patch("main.ask_gemini")
    @patch("main.transcode_to_wav")
    def test_chat_rejects_bad_choice_before_transcribing(self, mock_transcode, mock_llm):
        r = client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                        data={"api_key": VALID_KEY, "model": "gemini-4-argon"})
        assert r.status_code == 400
        mock_transcode.assert_not_called()
        mock_llm.assert_not_called()


class TestMultiplePhotos:
    """Several photos in one message, with or without text."""

    JPEG2 = b"\xff\xd8\xff\xe1" + b"\x01" * 200

    @patch("main.ask_gemini", return_value="Front and back of the shirt.")
    def test_image_passes_all_photos_in_order(self, mock_llm):
        r = client.post("/v1/image",
                        files=[("file", ("1.jpg", FAKE_JPEG, "image/jpeg")),
                               ("file", ("2.png", self.JPEG2, "image/png"))],
                        data={"api_key": VALID_KEY, "text": "Which is nicer?"})
        assert r.status_code == 200
        assert mock_llm.call_args.args[0] == "Which is nicer?"
        assert mock_llm.call_args.kwargs["images"] == [(FAKE_JPEG, "image/jpeg"), (self.JPEG2, "image/png")]

    @patch("main.ask_gemini", return_value="ok")
    def test_photos_without_text_are_not_asked_whats_in_this_photo(self, mock_llm):
        """A photo sent alone often continues the conversation, so the stand-in
        prompt points the model at the context instead of asking for a
        description of the photo."""
        import main
        r = client.post("/v1/image",
                        files=[("file", ("1.jpg", FAKE_JPEG, "image/jpeg")),
                               ("file", ("2.jpg", self.JPEG2, "image/jpeg"))],
                        data={"api_key": VALID_KEY, "text": "   "})
        assert r.status_code == 200
        prompt = mock_llm.call_args.args[0]
        assert prompt == main.photo_only_prompt(2)
        assert "2 photos" in prompt and "context of the conversation" in prompt
        assert "What's in this photo" not in prompt

    def test_photo_only_prompt_wording(self):
        import main
        assert "sent a photo with no message" in main.photo_only_prompt(1)
        assert "sent 3 photos with no message" in main.photo_only_prompt(3)

    @patch("main.ask_gemini")
    def test_too_many_photos_rejected(self, mock_llm):
        import main
        files = [("file", (f"{i}.jpg", FAKE_JPEG, "image/jpeg")) for i in range(main.MAX_IMAGES + 1)]
        r = client.post("/v1/image", files=files, data={"api_key": VALID_KEY})
        assert r.status_code == 400
        assert "Too many photos" in r.json()["error"]
        mock_llm.assert_not_called()

    @patch("main.ask_gemini", return_value="ok")
    def test_max_photos_accepted(self, mock_llm):
        import main
        files = [("file", (f"{i}.jpg", FAKE_JPEG, "image/jpeg")) for i in range(main.MAX_IMAGES)]
        r = client.post("/v1/image", files=files, data={"api_key": VALID_KEY})
        assert r.status_code == 200
        assert len(mock_llm.call_args.kwargs["images"]) == main.MAX_IMAGES

    @patch("main.ask_gemini")
    def test_one_bad_photo_rejects_the_message(self, mock_llm):
        r = client.post("/v1/image",
                        files=[("file", ("1.jpg", FAKE_JPEG, "image/jpeg")),
                               ("file", ("x.pdf", b"%PDF", "application/pdf"))],
                        data={"api_key": VALID_KEY})
        assert r.status_code == 400
        mock_llm.assert_not_called()

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="Both are blue.")
    @patch("main.transcribe", return_value="What color are these?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_voice_question_with_several_photos(self, _t, _s, mock_llm, _tts):
        r = client.post("/v1/chat",
                        files=[("file", ("a.m4a", FAKE_AUDIO, "audio/mp4")),
                               ("image", ("1.jpg", FAKE_JPEG, "image/jpeg")),
                               ("image", ("2.jpg", self.JPEG2, "image/jpeg"))],
                        data={"api_key": VALID_KEY})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["images"] == [(FAKE_JPEG, "image/jpeg"), (self.JPEG2, "image/jpeg")]

    @patch("main.ask_gemini")
    @patch("main.transcode_to_wav")
    def test_voice_with_too_many_photos_rejected_before_transcoding(self, mock_transcode, mock_llm):
        import main
        files = [("file", ("a.m4a", FAKE_AUDIO, "audio/mp4"))]
        files += [("image", (f"{i}.jpg", FAKE_JPEG, "image/jpeg")) for i in range(main.MAX_IMAGES + 1)]
        r = client.post("/v1/chat", files=files, data={"api_key": VALID_KEY})
        assert r.status_code == 400
        mock_transcode.assert_not_called()
        mock_llm.assert_not_called()

    @patch("main.gemini_client")
    def test_ask_gemini_puts_photos_before_the_text(self, mock_client):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        main.ask_gemini("Compare", images=[(FAKE_JPEG, "image/jpeg"), (self.JPEG2, "image/png")])
        last = mock_client.models.generate_content.call_args.kwargs["contents"][-1]
        assert last["role"] == "user"
        assert last["parts"] == [
            {"inline_data": {"mime_type": "image/jpeg", "data": FAKE_JPEG}},
            {"inline_data": {"mime_type": "image/png", "data": self.JPEG2}},
            {"text": "Compare"},
        ]


class FakeHttpxReadTimeout(Exception):
    """Stands in for httpx.ReadTimeout (what google-genai raises when the
    HTTP client's own timeout fires)."""


FakeHttpxReadTimeout.__name__ = "ReadTimeout"
FakeHttpxReadTimeout.__module__ = "httpx"


class TestTooSlowError:
    """A model that runs past its time limit gets a message saying what to do,
    not a bare 'ServerError'."""

    @pytest.mark.parametrize("error", [FakeAPIError(504), FakeHttpxReadTimeout("read timed out")])
    def test_text_deadline_message(self, error):
        with patch("main.ask_gemini", side_effect=error):
            r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY,
                                              "model": "gemini-4-carbon", "effort": "high"})
        assert r.status_code == 500
        msg = r.json()["error"]
        assert "240s" in msg and "faster model or lower effort" in msg

    @patch("main.ask_gemini", side_effect=FakeAPIError(504))
    def test_image_deadline_message(self, _llm):
        r = client.post("/v1/image", files={"file": ("p.jpg", FAKE_JPEG, "image/jpeg")},
                        data={"api_key": VALID_KEY, "model": "gemini-4-neon", "effort": "medium"})
        assert r.status_code == 500
        assert "120s" in r.json()["error"]

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", side_effect=FakeAPIError(504))
    @patch("main.transcribe", return_value="Hello")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_chat_deadline_message(self, _t, _s, _llm, _tts):
        r = client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                        data={"api_key": VALID_KEY, "effort": "low"})
        assert r.status_code == 500
        assert "45s" in r.json()["error"]

    @patch("main.ask_gemini", side_effect=FakeAPIError(503))
    def test_other_failures_keep_the_generic_message(self, _llm):
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY})
        assert r.status_code == 500
        assert r.json()["error"] == "TextChat failed: FakeAPIError"

    def test_real_gemini_deadline_error_is_recognized(self):
        """google.genai is mocked in this module, so ask the real package (in
        a subprocess) what the error the server logged on 2026-11-30 looks
        like, and check that shape; and that httpx's timeouts count too."""
        import subprocess
        import main
        probe = subprocess.run([sys.executable, "-c", (
            "from google.genai import errors\n"
            "for code, status in ((504, 'DEADLINE_EXCEEDED'), (503, 'UNAVAILABLE')):\n"
            "    e = errors.ServerError(code, {'error': {'code': code, 'status': status, 'message': 'm'}})\n"
            "    print(repr((e.code, str(e))))\n"
            "import httpx; print(repr((httpx.ReadTimeout.__module__, httpx.ReadTimeout.__name__)))\n"
            "print(repr((httpx.ConnectTimeout.__module__, httpx.ConnectTimeout.__name__)))\n")],
            capture_output=True, text=True, check=True)
        import ast
        (code504, msg504), (code503, msg503), read_timeout, connect_timeout = [
            ast.literal_eval(line) for line in probe.stdout.splitlines()]

        def httpx_like(module_and_name):
            module, name = module_and_name
            return type(name, (Exception,), {"__module__": module})("timed out")

        class Real(Exception):
            def __init__(self, code, msg):
                super().__init__(msg)
                self.code = code

        assert main.is_deadline_error(Real(code504, msg504))
        assert not main.is_deadline_error(Real(code503, msg503))
        assert main.is_deadline_error(httpx_like(read_timeout))
        # A connection that never opened isn't a slow model.
        assert not main.is_deadline_error(httpx_like(connect_timeout))

    def test_other_timeouts_are_not_blamed_on_the_model(self):
        """ffmpeg hanging (subprocess.TimeoutExpired) inside /v1/chat must not
        tell the user to pick a faster model."""
        import subprocess
        import main
        assert not main.is_deadline_error(subprocess.TimeoutExpired(["ffmpeg"], 30))
        assert not main.is_deadline_error(TimeoutError("socket"))

    @patch("main.transcode_to_wav")
    def test_chat_transcode_timeout_gets_generic_message(self, mock_transcode):
        import subprocess
        mock_transcode.side_effect = subprocess.TimeoutExpired(["ffmpeg"], 30)
        r = client.post("/v1/chat", files={"file": ("a.m4a", FAKE_AUDIO, "audio/mp4")},
                        data={"api_key": VALID_KEY})
        assert r.status_code == 500
        assert r.json()["error"] == "Chat failed: TimeoutExpired"


class TestPhotoLimitsInSyncWithApp:
    NETWORK_SWIFT = pathlib.Path(__file__).parent.parent / "Shared/Managers/NetworkManager.swift"

    def test_max_photos_match(self):
        import re
        import main
        swift = self.NETWORK_SWIFT.read_text()
        assert int(re.search(r"static let maxPhotosPerMessage = (\d+)", swift).group(1)) == main.MAX_IMAGES

    def test_photo_only_prompt_matches_byok(self):
        """BYOK calls Gemini directly, so it carries its own copy."""
        import main
        swift = self.NETWORK_SWIFT.read_text()
        for count in (1, 3):
            server = main.photo_only_prompt(count)
            photos = "a photo" if count == 1 else f"{count} photos"
            # The Swift template interpolates \(photos) where the server has {photos}.
            swift_template = main.PHOTO_ONLY_PROMPT.replace("{photos}", r"\(photos)")
            assert swift_template in swift, "photoOnlyPrompt text differs from PHOTO_ONLY_PROMPT"
            assert server == main.PHOTO_ONLY_PROMPT.format(photos=photos)


class TestEarlierPhotosInHistory:
    """The app resends recent photos with the history, so photos sent in
    separate messages can be compared ("here's the front... here's the back,
    which fits better?")."""

    A = (b"\xff\xd8A" + b"\x00" * 50, "image/jpeg")
    B = (b"\xff\xd8B" + b"\x00" * 50, "image/jpeg")
    C = (b"\xff\xd8C" + b"\x00" * 50, "image/jpeg")

    def _ctx(self, *messages):
        return json.dumps(list(messages))

    def test_photos_go_to_the_messages_that_claim_them(self):
        from main import parse_history
        ctx = self._ctx({"role": "user", "content": "[Photo] front", "images": 1},
                        {"role": "assistant", "content": "Nice shirt."},
                        {"role": "user", "content": "[2 photos]", "images": 2},
                        {"role": "assistant", "content": "The back and a detail."})
        h = parse_history(ctx, [self.A, self.B, self.C])
        assert h[0]["images"] == [self.A]
        assert "images" not in h[1]
        assert h[2]["images"] == [self.B, self.C]

    def test_without_photos_history_is_unchanged(self):
        from main import parse_history
        ctx = self._ctx({"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"})
        assert parse_history(ctx) == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    def test_a_dropped_message_still_uses_up_its_photos(self):
        """Otherwise every later photo would shift onto the wrong message."""
        from main import parse_history
        ctx = self._ctx({"role": "user", "content": "   ", "images": 1},
                        {"role": "user", "content": "second", "images": 1})
        h = parse_history(ctx, [self.A, self.B])
        assert h == [{"role": "user", "content": "second", "images": [self.B]}]

    def test_trimmed_turns_take_their_photos_with_them(self):
        from main import parse_history, MAX_HISTORY_TURNS
        msgs = [{"role": "user", "content": "old", "images": 1}, {"role": "assistant", "content": "a"}]
        for i in range(MAX_HISTORY_TURNS):
            msgs += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
        msgs[-2]["images"] = 1
        h = parse_history(json.dumps(msgs), [self.A, self.B])
        assert all(m["content"] != "old" for m in h)
        assert h[-2]["images"] == [self.B]
        assert sum(len(m.get("images", [])) for m in h) == 1

    @pytest.mark.parametrize("bad", [True, -1, "2", 1.5, None])
    def test_bad_counts_claim_nothing(self, bad):
        from main import parse_history
        h = parse_history(self._ctx({"role": "user", "content": "q", "images": bad}), [self.A])
        assert h == [{"role": "user", "content": "q"}]

    def test_photos_on_answers_are_not_kept(self):
        from main import parse_history
        h = parse_history(self._ctx({"role": "assistant", "content": "a", "images": 1}), [self.A])
        assert h == [{"role": "assistant", "content": "a"}]

    @patch("main.gemini_client")
    def test_ask_gemini_shows_earlier_photos_on_their_turn(self, mock_client):
        import main
        mock_client.models.generate_content.return_value = MagicMock(text="ok")
        history = [{"role": "user", "content": "[Photo] front", "images": [self.A]},
                   {"role": "assistant", "content": "Nice."}]
        main.ask_gemini("Which fits better?", history=history, images=[self.B])
        contents = mock_client.models.generate_content.call_args.kwargs["contents"]
        assert contents[0] == {"role": "user", "parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": self.A[0]}}, {"text": "[Photo] front"}]}
        assert contents[1] == {"role": "model", "parts": [{"text": "Nice."}]}
        assert contents[2]["parts"][0] == {"inline_data": {"mime_type": "image/jpeg", "data": self.B[0]}}

    @patch("main.ask_gemini", return_value="The first one.")
    def test_text_question_about_earlier_photos(self, mock_llm):
        """The tester's case: photos sent one at a time, then a typed question."""
        import base64
        ctx = self._ctx({"role": "user", "content": "[Photo]", "images": 1}, {"role": "assistant", "content": "a"},
                        {"role": "user", "content": "[Photo]", "images": 1}, {"role": "assistant", "content": "b"})
        r = client.post("/v1/text", json={"text": "Which fits better?", "api_key": VALID_KEY, "context": ctx,
                                          "history_images": [base64.b64encode(self.A[0]).decode(),
                                                             base64.b64encode(self.B[0]).decode()]})
        assert r.status_code == 200
        history = mock_llm.call_args.kwargs["history"]
        assert history[0]["images"] == [self.A] and history[2]["images"] == [self.B]

    @pytest.mark.parametrize("bad", ["not base64!!", ""])
    @patch("main.ask_gemini")
    def test_text_rejects_bad_history_photo(self, mock_llm, bad):
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY, "history_images": [bad]})
        assert r.status_code == 400
        mock_llm.assert_not_called()

    @patch("main.ask_gemini")
    def test_text_rejects_too_many_history_photos(self, mock_llm):
        import base64
        import main
        r = client.post("/v1/text", json={"text": "Hi", "api_key": VALID_KEY,
                                          "history_images": [base64.b64encode(b"x").decode()] * (main.MAX_HISTORY_IMAGES + 1)})
        assert r.status_code == 400
        mock_llm.assert_not_called()

    @patch("main.ask_gemini", return_value="ok")
    def test_image_message_with_earlier_photos(self, mock_llm):
        ctx = self._ctx({"role": "user", "content": "[Photo] front", "images": 1}, {"role": "assistant", "content": "a"})
        r = client.post("/v1/image",
                        files=[("file", ("now.jpg", self.B[0], "image/jpeg")),
                               ("history_image", ("earlier1.jpg", self.A[0], "image/jpeg"))],
                        data={"api_key": VALID_KEY, "context": ctx})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["images"] == [self.B]
        assert mock_llm.call_args.kwargs["history"][0]["images"] == [self.A]

    @patch("main.ask_gemini")
    def test_image_rejects_too_many_history_photos(self, mock_llm):
        import main
        files = [("file", ("now.jpg", self.B[0], "image/jpeg"))]
        files += [("history_image", (f"e{i}.jpg", self.A[0], "image/jpeg")) for i in range(main.MAX_HISTORY_IMAGES + 1)]
        r = client.post("/v1/image", files=files, data={"api_key": VALID_KEY})
        assert r.status_code == 400
        mock_llm.assert_not_called()

    @patch("main.synthesize_speech", return_value=b"\xff\xfb\x90\x00" * 100)
    @patch("main.ask_gemini", return_value="The first.")
    @patch("main.transcribe", return_value="Which fits better?")
    @patch("main.transcode_to_wav", return_value=b"RIFF" + b"\x00" * 100)
    def test_voice_question_about_earlier_photos(self, _t, _s, mock_llm, _tts):
        ctx = self._ctx({"role": "user", "content": "[Photo]", "images": 1}, {"role": "assistant", "content": "a"})
        r = client.post("/v1/chat",
                        files=[("file", ("a.m4a", FAKE_AUDIO, "audio/mp4")),
                               ("history_image", ("earlier1.jpg", self.A[0], "image/jpeg"))],
                        data={"api_key": VALID_KEY, "context": ctx})
        assert r.status_code == 200
        assert mock_llm.call_args.kwargs["history"][0]["images"] == [self.A]
        assert mock_llm.call_args.kwargs["images"] == []

    def test_history_photo_limit_matches_app(self):
        import re
        import main
        swift = (pathlib.Path(__file__).parent.parent / "Shared/Managers/NetworkManager.swift").read_text()
        assert int(re.search(r"static let maxHistoryPhotos = (\d+)", swift).group(1)) == main.MAX_HISTORY_IMAGES
