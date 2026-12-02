import asyncio
import base64
import binascii
import hashlib
import hmac
import io
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
import subprocess
import time
from urllib.parse import quote

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from kokoro import KPipeline

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("watchai")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
# Clients downscale photos before upload; reject anything that suggests a raw
# camera dump or abuse.
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
# Photos per message; keep in sync with NetworkManager.maxPhotosPerMessage (tested).
MAX_IMAGES = 5
# Earlier photos the apps resend with the conversation history, so "here's the
# front... here's the back, which fits better?" works across messages. Keep in
# sync with NetworkManager.maxHistoryPhotos (tested).
MAX_HISTORY_IMAGES = 5
MAX_HISTORY_TURNS = 10  # cap conversation context sent to the LLM
MAX_TTS_CHARS = 2000  # guard against runaway synthesis
MAX_TEXT_CHARS = 4000  # cap /v1/text input sent to the LLM
MAX_HISTORY_MSG_CHARS = 4000  # cap each history message sent to the LLM
# Reject request bodies larger than the upload cap plus multipart/JSON overhead,
# before the framework buffers them to disk/RAM. Budget for the biggest normal
# request: up to MAX_IMAGES photos (1536px JPEG, ~0.3-1 MB each) plus
# MAX_HISTORY_IMAGES earlier ones (768px, ~0.1 MB) plus audio (~0.25 MB/min).
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024
FFMPEG_TIMEOUT = int(os.getenv("FFMPEG_TIMEOUT", "30"))
# Gemini returns "503 UNAVAILABLE: high demand" in bursts; nearly every 500
# this server logged came from that. Up to three attempts with 1s/2s backoff,
# but never a new attempt after LLM_RETRY_CUTOFF_SECONDS, and each attempt is
# cut off at LLM_ATTEMPT_TIMEOUT_SECONDS. Worst case: 20s + 2s + 25s = 47s
# of LLM time, plus TTS, inside the apps' 60s request timeout.
LLM_MAX_ATTEMPTS = 3
LLM_BACKOFF_SECONDS = 1.0
LLM_ATTEMPT_TIMEOUT_SECONDS = 25
LLM_RETRY_CUTOFF_SECONDS = 20
# HTTP codes worth another attempt; 400s (bad request, safety block) are not.
LLM_RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}

DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

app = FastAPI(title="WatchAI Voice Server")

# --- Model Initialization ---

whisper_model = WhisperModel("distil-small.en", device=DEVICE, compute_type=COMPUTE_TYPE)

# faster-whisper (CTranslate2) and Kokoro (torch) models are not safe to call
# from multiple threads at once. FastAPI offloads blocking work to a threadpool,
# so guard each model with its own lock to serialize inference per model while
# still allowing STT and TTS to run concurrently.
_whisper_lock = threading.Lock()
_kokoro_lock = threading.Lock()

gemini_client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY"),
    # Milliseconds. Without it httpx waits forever on a hung connection.
    http_options=types.HttpOptions(timeout=LLM_ATTEMPT_TIMEOUT_SECONDS * 1000),
)
# Gemini 4 Hydrogen: the fast tier of Gemini 4 (Hydrogen < Neon < Carbon), the
# successor to 3.8-flash. Measured 2026-11-23 (capital / live weather / "why do
# onions make you cry"): 2.5s / 6.2s / 3.0s with thinking capped at 512, vs
# 3.3s / 8.8s / 6.1s on 3.8-flash and 5.0s / 17.2s / 8.3s on gemini-4-neon.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
# Hydrogen over-thinks with dynamic thinking (-1): 2,500 thought tokens and 27s
# on the onion question. 512 keeps voice replies fast; -1 restores dynamic.
GEMINI_THINKING_BUDGET = int(os.getenv("GEMINI_THINKING_BUDGET", "512"))

# Model and thinking effort the iPhone app can pick (its pulldown). Requests
# without them (the watch, older builds) get GEMINI_MODEL at
# GEMINI_THINKING_BUDGET. Measured 2026-11-25 with search grounding, all
# answers correct (one-line fact / clock-hands puzzle / magic-square puzzle):
#   hydrogen  low 1.7 / 3.9 / 4.2s     high  8.2s on the magic square
#   neon      medium 3.5 / 8.8 / 9.2s  high 12.1s
#   carbon    low 5.7 / 5.2s   medium 9.3 / 11.5 / 17.6s   high 11.2s fact, 36.9s magic square
# Uncapped thinking (-1) is not offered: Carbon spent 36-95s on the one-line fact.
# Keep in sync with AIModel / AIEffort in Shared/AIChoice.swift (tested).
ALLOWED_MODELS = ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")
EFFORT_THINKING_BUDGET = {"low": 512, "medium": 4096, "high": 16384}
# A slower answer needs a longer per-attempt timeout; the apps wait longer to
# match (AIEffort.requestTimeout). Gemini enforces this as the request's
# deadline (504 DEADLINE_EXCEEDED). Measured 2026-11-30 with real chats: Carbon
# at medium took 17-56s and once passed 60s; Carbon at high with a photo and
# 20 messages of history passed 120s three times running; Neon at high took
# 75s. The old 60s/120s limits failed exactly those requests.
EFFORT_ATTEMPT_TIMEOUT_SECONDS = {"low": 45, "medium": 120, "high": 240}


@dataclass(frozen=True)
class LLMChoice:
    model: str
    thinking_budget: int
    attempt_timeout: int


def resolve_llm_choice(model: str = "", effort: str = "") -> LLMChoice:
    """Model and effort for a request; blank means the server default.
    Raises ValueError for anything not on the allowlist, so a client can't run
    up the bill on an arbitrary (or unbounded-thinking) configuration."""
    model = (model or "").strip()
    effort = (effort or "").strip().lower()
    if model and model not in ALLOWED_MODELS:
        raise ValueError(f"Unknown model {model!r}")
    if effort and effort not in EFFORT_THINKING_BUDGET:
        raise ValueError(f"Unknown effort {effort!r}")
    if not effort:
        return LLMChoice(model or GEMINI_MODEL, GEMINI_THINKING_BUDGET, LLM_ATTEMPT_TIMEOUT_SECONDS)
    return LLMChoice(model or GEMINI_MODEL, EFFORT_THINKING_BUDGET[effort],
                     EFFORT_ATTEMPT_TIMEOUT_SECONDS[effort])

# Voice replies are read aloud by TTS, so they stay short enough to listen to
# (TTS time also grows with length). Text replies are read on screen and can
# carry real detail.
VOICE_SYSTEM_PROMPT = (
    "You are a helpful voice assistant on an Apple Watch and iPhone. Your reply is "
    "read aloud, so answer in 2-4 natural spoken sentences: enough to actually answer "
    "the question, never padded. Never use markdown, lists, or special formatting."
)
TEXT_SYSTEM_PROMPT = (
    "You are a helpful assistant in a chat app on an iPhone and Apple Watch. Lead with "
    "the direct answer, then give the useful detail: usually one to three short "
    "paragraphs, longer only when the question genuinely needs it (step-by-step "
    "instructions, comparisons). Use plain text only: no markdown symbols such as ** "
    "or #. For a list, put each item on its own line starting with \"- \"."
)
# Stands in for the message when photos arrive with no text. Not "What's in
# this photo?": a photo sent on its own often continues the conversation
# ("here's the front, I'll send the back next"). Mirrored in NetworkManager
# for BYOK (tested).
PHOTO_ONLY_PROMPT = (
    "(The user sent {photos} with no message. Respond in the context of the "
    "conversation so far: if they continue something already being discussed, "
    "answer with them in mind. With no such context, briefly say what you see "
    "and what stands out. Don't mention that there was no message.)"
)


def photo_only_prompt(count: int) -> str:
    return PHOTO_ONLY_PROMPT.format(photos="a photo" if count == 1 else f"{count} photos")


def gemini_config(voice: bool, choice: LLMChoice):
    return types.GenerateContentConfig(
        system_instruction=VOICE_SYSTEM_PROMPT if voice else TEXT_SYSTEM_PROMPT,
        thinking_config=types.ThinkingConfig(thinking_budget=choice.thinking_budget),
        # Per-request override of the client-wide timeout (milliseconds).
        http_options=types.HttpOptions(timeout=choice.attempt_timeout * 1000),
        # Search grounding: the model searches only when the question needs live
        # info (weather, scores, news). Gemini 3.x includes 5k searches/month free.
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )

kokoro_pipeline = KPipeline(lang_code="a")

SYSTEM_SAMPLE_RATE = 24000

ACCESS_KEY = os.getenv("ACCESS_KEY", "")
ACCESS_KEY_HASH = hashlib.sha256(ACCESS_KEY.encode()).hexdigest() if ACCESS_KEY else ""

# /v1/stt and /v1/tts ship unauthenticated for BYOK clients. Set
# REQUIRE_AUTH_STT_TTS=1 to demand the access key on them too (breaks BYOK
# voice mode on clients that don't send it).
REQUIRE_AUTH_STT_TTS = os.getenv("REQUIRE_AUTH_STT_TTS", "0").lower() in ("1", "true", "yes")

if not ACCESS_KEY:
    logger.warning("ACCESS_KEY is not set — trusted-mode endpoints (/v1/chat, /v1/text) will reject all requests.")
if not os.getenv("GOOGLE_API_KEY"):
    logger.warning("GOOGLE_API_KEY is not set — LLM calls will fail.")


def verify_access_key(provided: str) -> bool:
    """Constant-time comparison of the provided access key against the server's."""
    if not ACCESS_KEY or not provided:
        return False
    return hmac.compare_digest(provided, ACCESS_KEY)


@app.middleware("http")
async def limit_body_size(request, call_next):
    """Reject oversized requests up front, before multipart parsing buffers them."""
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"error": "Request body too large"})
    return await call_next(request)


async def read_upload_capped(file: UploadFile) -> bytes | None:
    """Read an upload in chunks, returning None once it exceeds MAX_UPLOAD_BYTES.

    Avoids buffering the whole (attacker-controlled) body into memory before
    the size check.
    """
    chunks = []
    total = 0
    while chunk := await file.read(256 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def parse_history(context: str, images: list[tuple[bytes, str]] | None = None) -> list | None:
    """Parse and validate conversation history JSON.

    Returns a list of {"role", "content"} dicts (most recent MAX_HISTORY_TURNS*2
    messages), or None if absent/invalid. Malformed entries are dropped rather
    than crashing the request.

    `images` are earlier photos resent by the app, in message order. A user
    message with "images": n owns the next n of them (kept as "images" on the
    returned message). Photos of messages trimmed off the front are dropped
    with them.
    """
    if not context:
        return None
    try:
        raw = json.loads(context)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Invalid context JSON, ignoring")
        return None
    if not isinstance(raw, list):
        logger.warning("Context is not a list, ignoring")
        return None

    pending = list(images or [])
    cleaned = []
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        claimed = msg.get("images", 0)
        claimed = claimed if isinstance(claimed, int) and not isinstance(claimed, bool) and claimed > 0 else 0
        # Taken even if the message itself is dropped below, so the photos
        # after it still line up with their own messages.
        own, pending = pending[:claimed], pending[claimed:]
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        role = "assistant" if msg.get("role") == "assistant" else "user"
        entry = {"role": role, "content": content[:MAX_HISTORY_MSG_CHARS]}
        if own and role == "user":
            entry["images"] = own
        cleaned.append(entry)
    if pending:
        logger.warning(f"{len(pending)} history photo(s) not claimed by any message, ignoring")

    if not cleaned:
        return None
    # Keep only the most recent turns to bound latency/cost.
    return cleaned[-(MAX_HISTORY_TURNS * 2):]


def decode_history_images(encoded: list[str]) -> list[tuple[bytes, str]] | JSONResponse:
    """Base64 JPEGs from /v1/text's JSON body (the multipart endpoints get
    them as 'history_image' files instead)."""
    if len(encoded) > MAX_HISTORY_IMAGES:
        return JSONResponse(status_code=400, content={"error": f"Too many history photos. Max {MAX_HISTORY_IMAGES}."})
    photos = []
    for item in encoded:
        try:
            data = base64.b64decode(item, validate=True)
        except (binascii.Error, ValueError, TypeError):
            return JSONResponse(status_code=400, content={"error": "Invalid history photo"})
        if not data or len(data) > MAX_UPLOAD_BYTES:
            return JSONResponse(status_code=400, content={"error": "Invalid history photo"})
        photos.append((data, "image/jpeg"))
    return photos


class TTSRequest(BaseModel):
    text: str
    api_key: str = ""  # only checked when REQUIRE_AUTH_STT_TTS is set


class TextChatRequest(BaseModel):
    text: str
    api_key: str
    context: str = ""
    # Base64 JPEGs: earlier photos, claimed by "images" counts in `context`.
    history_images: list[str] = []
    model: str = ""
    effort: str = ""


def llm_choice_or_400(model: str, effort: str) -> LLMChoice | JSONResponse:
    try:
        return resolve_llm_choice(model, effort)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


def transcode_to_wav(input_bytes: bytes) -> bytes:
    """Convert uploaded M4A to 16kHz mono WAV using ffmpeg subprocess."""
    with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp_in:
        tmp_in.write(input_bytes)
        tmp_in_path = tmp_in.name

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", tmp_in_path,
                "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
            ],
            capture_output=True,
            timeout=FFMPEG_TIMEOUT,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg error: {result.stderr.decode()}")
        return result.stdout
    finally:
        os.unlink(tmp_in_path)


def transcribe(wav_bytes: bytes) -> str:
    """Transcribe WAV audio using Faster-Whisper."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        # vad_filter drops silence/noise so Whisper doesn't hallucinate filler
        # words ("Thank you.", "you") on quiet or empty recordings.
        # condition_on_previous_text=False avoids repetition loops on short clips.
        with _whisper_lock:
            segments, _ = whisper_model.transcribe(
                tmp_path,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments)
        return text.strip()
    finally:
        os.unlink(tmp_path)


def is_retryable_llm_error(e: Exception) -> bool:
    """503/429-style API errors and network timeouts; not 4xx request errors."""
    code = getattr(e, "code", None)
    if isinstance(code, int):
        return code in LLM_RETRYABLE_CODES
    # httpx timeouts/connection drops surface as these (or subclasses).
    return isinstance(e, (TimeoutError, ConnectionError)) or type(e).__module__.startswith("httpx")


def is_deadline_error(e: Exception) -> bool:
    """The model ran out of time: Gemini's 504 DEADLINE_EXCEEDED for the
    deadline we set, or the HTTP client giving up waiting for the reply
    (httpx.ReadTimeout). Not other timeouts: an ffmpeg TimeoutExpired or a
    connect timeout isn't fixed by picking a faster model."""
    if getattr(e, "code", None) == 504 or "DEADLINE_EXCEEDED" in str(e):
        return True
    return type(e).__name__ == "ReadTimeout" and type(e).__module__.startswith("httpx")


def llm_failure_response(e: Exception, choice: LLMChoice, label: str) -> JSONResponse:
    """500 for a failed answer, saying what to do when it was just too slow
    (the apps show this text instead of a bare "ServerError")."""
    if is_deadline_error(e):
        logger.warning(f"[{label}] {choice.model} budget {choice.thinking_budget} "
                       f"ran past its {choice.attempt_timeout}s limit")
        return JSONResponse(status_code=500, content={
            "error": f"No answer after {choice.attempt_timeout}s, so it was stopped. "
                     "Try again, or pick a faster model or lower effort."})
    logger.exception(f"[{label}] Pipeline failed ({choice.model} budget {choice.thinking_budget})")
    return JSONResponse(status_code=500, content={"error": f"{label} failed: {type(e).__name__}"})


def ask_gemini(text: str, history: list = None, images: list[tuple[bytes, str]] | None = None,
               voice: bool = False, choice: LLMChoice | None = None) -> str:
    """Get a response from Gemini, optionally with conversation history and
    (image_bytes, mime_type) photos on the final user message, in the order
    given. `voice` selects the short, spoken-style prompt used when the reply
    goes to TTS; `choice` the model and effort (default: the server's)."""
    choice = choice or resolve_llm_choice()
    contents = []
    if history:
        for msg in history:
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            role = "model" if msg.get("role") == "assistant" else "user"
            parts = [{"inline_data": {"mime_type": mime_type, "data": image_bytes}}
                     for image_bytes, mime_type in msg.get("images") or []]
            parts.append({"text": content})
            contents.append({"role": role, "parts": parts})
    parts = [{"inline_data": {"mime_type": mime_type, "data": image_bytes}}
             for image_bytes, mime_type in images or []]
    parts.append({"text": text})
    contents.append({"role": "user", "parts": parts})

    config = gemini_config(voice, choice)
    # Retry transient failures (network blips, 503 high demand) with backoff.
    started = time.monotonic()
    for attempt in range(LLM_MAX_ATTEMPTS):
        try:
            response = gemini_client.models.generate_content(
                model=choice.model,
                contents=contents,
                config=config,
            )
            break
        except Exception as e:  # noqa: BLE001 - classified below
            elapsed = time.monotonic() - started
            if (attempt < LLM_MAX_ATTEMPTS - 1 and is_retryable_llm_error(e)
                    and elapsed < LLM_RETRY_CUTOFF_SECONDS):
                logger.warning(f"[LLM] Attempt {attempt + 1} failed ({type(e).__name__}), retrying...")
                time.sleep(LLM_BACKOFF_SECONDS * (2 ** attempt))
            else:
                # Not retryable, out of attempts, or out of time: the endpoint
                # turns this into a 500.
                raise

    # What the time went on: thinking vs. the answer itself, and whether search
    # ran. (A slow answer that thought far less than its budget points at
    # search or the model, not the effort setting.)
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        grounding = getattr((getattr(response, "candidates", None) or [None])[0], "grounding_metadata", None)
        searches = len(getattr(grounding, "web_search_queries", None) or []) if grounding is not None else 0
        logger.info(f"[LLM] {choice.model}: {getattr(usage, 'thoughts_token_count', None)} thinking tokens, "
                    f"{getattr(usage, 'candidates_token_count', None)} answer tokens, {searches} searches, "
                    f"{time.monotonic() - started:.1f}s")

    # response.text is None when the model returns no/blocked content.
    reply = (response.text or "").strip()
    if not reply:
        logger.warning("[LLM] Empty/blocked response from Gemini")
        return "Sorry, I couldn't come up with a response. Please try again."
    return reply


def clip_for_speech(text: str, limit: int = MAX_TTS_CHARS) -> str:
    """Cap TTS input (CPU time grows with length), ending on a sentence."""
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    end = max(clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
    return clipped[: end + 1] if end > 0 else clipped


def synthesize_speech(text: str) -> bytes:
    """Generate speech audio using Kokoro TTS, return MP3 bytes."""
    with _kokoro_lock:
        generator = kokoro_pipeline(text, voice="af_heart", speed=1.1)

        all_audio = []
        for _, _, audio_chunk in generator:
            all_audio.append(audio_chunk)

    if not all_audio:
        raise RuntimeError("TTS produced no audio")

    audio = np.concatenate(all_audio)

    # Normalize and boost volume
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.95

    # Convert float32 numpy array to MP3 via ffmpeg
    pcm_bytes = (audio * 32767).astype(np.int16).tobytes()

    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "s16le", "-ar", str(SYSTEM_SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
            "-codec:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "pipe:1",
        ],
        input=pcm_bytes,
        capture_output=True,
        timeout=FFMPEG_TIMEOUT,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg MP3 encode error: {result.stderr.decode()}")

    return result.stdout


async def read_image_upload(image: UploadFile) -> tuple[bytes, str] | JSONResponse:
    """Validate and read a photo upload; returns (bytes, mime) or a 400 response."""
    mime_type = (image.content_type or "").lower()
    if mime_type not in ALLOWED_IMAGE_TYPES:
        return JSONResponse(status_code=400, content={"error": f"Unsupported image type {mime_type!r}"})
    image_bytes = await read_upload_capped(image)
    if image_bytes is None:
        return JSONResponse(status_code=400, content={"error": f"File too large. Max {MAX_UPLOAD_BYTES} bytes."})
    if not image_bytes:
        return JSONResponse(status_code=400, content={"error": "Empty image file"})
    return image_bytes, mime_type


async def read_image_uploads(images: list[UploadFile], limit: int = MAX_IMAGES,
                             what: str = "photos") -> list[tuple[bytes, str]] | JSONResponse:
    """Validate and read up to `limit` photos, keeping their order."""
    if len(images) > limit:
        return JSONResponse(status_code=400, content={"error": f"Too many {what}. Max {limit}."})
    photos = []
    for image in images:
        photo = await read_image_upload(image)
        if isinstance(photo, JSONResponse):
            return photo
        photos.append(photo)
    return photos


@app.post("/v1/chat")
async def chat(
    file: UploadFile = File(...),
    api_key: str = Form(...),
    context: str = Form(""),
    image: list[UploadFile] | None = File(None),
    model: str = Form(""),
    effort: str = Form(""),
    history_image: list[UploadFile] | None = File(None),
):
    """
    Full pipeline for trusted users (family/testers).
    Validates the shared access key, then runs STT -> LLM -> TTS.
    Optional 'context' field: JSON array of [{role, content}] for conversation history.
    Optional 'image' files (repeat the field, up to MAX_IMAGES): photos the
    spoken question is about.
    Optional 'history_image' files: earlier photos (see parse_history).
    Optional 'model' / 'effort': see resolve_llm_choice.
    """
    if not verify_access_key(api_key):
        return JSONResponse(status_code=401, content={"error": "Invalid access key"})
    choice = llm_choice_or_400(model, effort)
    if isinstance(choice, JSONResponse):
        return choice

    try:
        input_bytes = await read_upload_capped(file)
        if input_bytes is None:
            return JSONResponse(status_code=400, content={"error": f"File too large. Max {MAX_UPLOAD_BYTES} bytes."})
        if not input_bytes:
            return JSONResponse(status_code=400, content={"error": "Empty audio file"})
        logger.info(f"[Chat] Received {len(input_bytes)} bytes: {file.filename!r}")

        photos = await read_image_uploads(image or [])
        if isinstance(photos, JSONResponse):
            return photos
        if photos:
            logger.info(f"[Chat] With {len(photos)} photo(s): {sum(len(b) for b, _ in photos)} bytes")
        history_photos = await read_image_uploads(history_image or [], MAX_HISTORY_IMAGES, "history photos")
        if isinstance(history_photos, JSONResponse):
            return history_photos

        # Parse conversation history if provided
        history = parse_history(context, history_photos)
        if history:
            logger.info(f"[Chat] Conversation history: {len(history)} messages")

        t0 = time.time()
        wav_bytes = await asyncio.to_thread(transcode_to_wav, input_bytes)
        logger.info(f"[Transcode] WAV size: {len(wav_bytes)} bytes ({time.time() - t0:.2f}s)")

        t0 = time.time()
        user_text = await asyncio.to_thread(transcribe, wav_bytes)
        logger.info(f"[STT] Transcribed {len(user_text.split())} words ({time.time() - t0:.2f}s)")

        if not user_text.strip():
            return StreamingResponse(
                io.BytesIO(b""),
                media_type="audio/mpeg",
                status_code=200,
            )

        t0 = time.time()
        assistant_text = await asyncio.to_thread(
            ask_gemini, user_text, history=history, images=photos, voice=True, choice=choice
        )
        logger.info(f"[LLM] {choice.model} budget {choice.thinking_budget}: Response {len(assistant_text)} chars ({time.time() - t0:.2f}s)")

        t0 = time.time()
        mp3_bytes = await asyncio.to_thread(synthesize_speech, clip_for_speech(assistant_text))
        logger.info(f"[TTS] MP3 size: {len(mp3_bytes)} bytes ({time.time() - t0:.2f}s)")

        # HTTP headers are limited to Latin-1; arbitrary LLM/transcript text may
        # contain em-dashes, accented letters, or emoji. Percent-encode to keep
        # the values ASCII-safe and lossless (the watch percent-decodes them).
        return StreamingResponse(
            io.BytesIO(mp3_bytes),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=response.mp3",
                "X-Response-Text": quote(assistant_text),
                "X-Question-Text": quote(user_text),
            },
        )
    except Exception as e:
        return llm_failure_response(e, choice, "Chat")


@app.post("/v1/text")
async def text_chat(req: TextChatRequest):
    """
    Text-only chat for trusted users. Validates access key, runs LLM only (no STT/TTS).
    """
    if not verify_access_key(req.api_key):
        return JSONResponse(status_code=401, content={"error": "Invalid access key"})
    choice = llm_choice_or_400(req.model, req.effort)
    if isinstance(choice, JSONResponse):
        return choice

    try:
        if not req.text.strip():
            return JSONResponse(status_code=400, content={"error": "Empty text"})
        if len(req.text) > MAX_TEXT_CHARS:
            return JSONResponse(status_code=400, content={"error": f"Text too long. Max {MAX_TEXT_CHARS} characters."})
        logger.info(f"[TextChat] Received {len(req.text)} chars")

        history_photos = decode_history_images(req.history_images)
        if isinstance(history_photos, JSONResponse):
            return history_photos
        history = parse_history(req.context, history_photos)
        if history:
            logger.info(f"[TextChat] Conversation history: {len(history)} messages")

        t0 = time.time()
        assistant_text = await asyncio.to_thread(ask_gemini, req.text, history=history, choice=choice)
        logger.info(f"[TextChat] {choice.model} budget {choice.thinking_budget}: Response {len(assistant_text)} chars ({time.time() - t0:.2f}s)")

        return {"response_text": assistant_text}
    except Exception as e:
        return llm_failure_response(e, choice, "TextChat")


@app.post("/v1/image")
async def image_chat(
    file: list[UploadFile] = File(...),
    api_key: str = Form(...),
    text: str = Form(""),
    context: str = Form(""),
    model: str = Form(""),
    effort: str = Form(""),
    history_image: list[UploadFile] | None = File(None),
):
    """
    Photo message for trusted users: one or more 'file' photos (up to
    MAX_IMAGES, in order) and optional text. Validates the access key, sends
    them to the LLM, returns text (no TTS). With no text, the photos are
    answered in the context of the conversation (photo_only_prompt).
    """
    if not verify_access_key(api_key):
        return JSONResponse(status_code=401, content={"error": "Invalid access key"})
    choice = llm_choice_or_400(model, effort)
    if isinstance(choice, JSONResponse):
        return choice

    try:
        photos = await read_image_uploads(file)
        if isinstance(photos, JSONResponse):
            return photos

        history_photos = await read_image_uploads(history_image or [], MAX_HISTORY_IMAGES, "history photos")
        if isinstance(history_photos, JSONResponse):
            return history_photos

        question = text.strip()[:MAX_TEXT_CHARS] or photo_only_prompt(len(photos))
        logger.info(f"[Image] Received {len(photos)} photo(s), {sum(len(b) for b, _ in photos)} bytes, "
                    f"{'question ' + str(len(text.strip())) + ' chars' if text.strip() else 'no text'}")

        history = parse_history(context, history_photos)
        if history:
            logger.info(f"[Image] Conversation history: {len(history)} messages, {len(history_photos)} earlier photo(s)")

        t0 = time.time()
        assistant_text = await asyncio.to_thread(
            ask_gemini, question, history=history, images=photos, choice=choice
        )
        logger.info(f"[Image] {choice.model} budget {choice.thinking_budget}: Response {len(assistant_text)} chars ({time.time() - t0:.2f}s)")

        return {"response_text": assistant_text}
    except Exception as e:
        return llm_failure_response(e, choice, "Image")


@app.post("/v1/stt")
async def stt(file: UploadFile = File(...), api_key: str = Form("")):
    """Speech-to-text only. Auth optional (BYOK mode) unless REQUIRE_AUTH_STT_TTS."""
    if REQUIRE_AUTH_STT_TTS and not verify_access_key(api_key):
        return JSONResponse(status_code=401, content={"error": "Invalid access key"})
    try:
        input_bytes = await read_upload_capped(file)
        if input_bytes is None:
            return JSONResponse(status_code=400, content={"error": f"File too large. Max {MAX_UPLOAD_BYTES} bytes."})
        if not input_bytes:
            return JSONResponse(status_code=400, content={"error": "Empty audio file"})
        logger.info(f"[STT] Received {len(input_bytes)} bytes: {file.filename!r}")

        t0 = time.time()
        wav_bytes = await asyncio.to_thread(transcode_to_wav, input_bytes)
        logger.info(f"[Transcode] WAV size: {len(wav_bytes)} bytes ({time.time() - t0:.2f}s)")

        t0 = time.time()
        user_text = await asyncio.to_thread(transcribe, wav_bytes)
        logger.info(f"[STT] Transcribed {len(user_text.split())} words ({time.time() - t0:.2f}s)")

        return {"text": user_text}
    except Exception as e:
        logger.exception("[STT] Pipeline failed")
        return JSONResponse(status_code=500, content={"error": f"STT failed: {type(e).__name__}"})


@app.post("/v1/tts")
async def tts(req: TTSRequest):
    """Text-to-speech only. Auth optional (BYOK mode) unless REQUIRE_AUTH_STT_TTS."""
    if REQUIRE_AUTH_STT_TTS and not verify_access_key(req.api_key):
        return JSONResponse(status_code=401, content={"error": "Invalid access key"})
    try:
        if not req.text.strip():
            return JSONResponse(status_code=400, content={"error": "Empty text"})
        text = req.text[:MAX_TTS_CHARS]
        logger.info(f"[TTS] Synthesizing {len(text)} chars...")

        t0 = time.time()
        mp3_bytes = await asyncio.to_thread(synthesize_speech, text)
        logger.info(f"[TTS] MP3 size: {len(mp3_bytes)} bytes ({time.time() - t0:.2f}s)")

        return StreamingResponse(
            io.BytesIO(mp3_bytes),
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"},
        )
    except Exception as e:
        logger.exception("[TTS] Pipeline failed")
        return JSONResponse(status_code=500, content={"error": f"TTS failed: {type(e).__name__}"})


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok", "access_key_hash": ACCESS_KEY_HASH}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
