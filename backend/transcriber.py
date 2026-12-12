"""
transcriber.py — Whisper ASR integration for the Meeting Summarizer.

Pipeline overview:
  1. Validate that the uploaded file has a supported audio extension.
  2. Load the Whisper model once (cached at module level to avoid reload overhead).
  3. Call model.transcribe(audio_path) → returns {text, segments, ...}
  4. Extract and return the full text + timestamped segments.

The model size is controlled by the WHISPER_MODEL env var (default: "tiny").
Supported sizes (speed ↓ / accuracy ↑): tiny, base, small, medium, large, turbo
"""

import logging
import os
from typing import Any

import whisper
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Supported audio formats ───────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# ── Model configuration ───────────────────────────────────────────────────────
WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL", "tiny")

# Global model cache — loaded once on first use to avoid per-request overhead.
_model: whisper.Whisper | None = None


def _get_model() -> whisper.Whisper:
    """
    Return the cached Whisper model, loading it on first call.
    Thread-safe for practical purposes because Python's GIL serialises the
    load; a lock would be needed only under heavy concurrent load.
    """
    global _model
    if _model is None:
        logger.info("Loading Whisper model '%s' …", WHISPER_MODEL_SIZE)
        _model = whisper.load_model(WHISPER_MODEL_SIZE)
        logger.info("Whisper model '%s' loaded successfully.", WHISPER_MODEL_SIZE)
    return _model


def validate_audio_file(filename: str) -> None:
    """
    Raise ValueError if the file extension is not in SUPPORTED_EXTENSIONS.

    Args:
        filename: Original filename from the upload (e.g. 'meeting.mp3').

    Raises:
        ValueError: With a user-friendly message describing allowed formats.
    """
    ext = os.path.splitext(filename)[-1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Allowed formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )


def transcribe_audio(audio_path: str) -> dict[str, Any]:
    """
    Transcribe an audio file using Whisper and return structured output.

    This is the core ASR → LLM handoff point: the returned dict is passed
    directly to summarizer.py, which feeds `text` into the Gemini prompt.

    Args:
        audio_path: Absolute or relative path to the audio file on disk.

    Returns:
        A dict with:
          - "text"     (str)  : Full transcript as a single string.
          - "segments" (list) : List of segment dicts, each containing:
                                  id (int), start (float), end (float), text (str)

    Raises:
        FileNotFoundError: If audio_path does not exist.
        RuntimeError: If Whisper fails to process the audio (e.g. corrupt file).
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_model()

    logger.info("Starting Whisper transcription: %s", audio_path)
    try:
        # fp16=False avoids a warning on CPU-only machines; set to True for GPU.
        result = model.transcribe(audio_path, fp16=False, verbose=False)
    except Exception as exc:
        raise RuntimeError(
            f"Whisper transcription failed for '{audio_path}': {exc}"
        ) from exc

    # Extract only the fields we need from each segment (discard internal state).
    segments = [
        {
            "id": seg["id"],
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip(),
        }
        for seg in result.get("segments", [])
    ]

    full_text = result.get("text", "").strip()
    logger.info(
        "Transcription complete. Length: %d chars, %d segments.",
        len(full_text),
        len(segments),
    )

    return {"text": full_text, "segments": segments}
