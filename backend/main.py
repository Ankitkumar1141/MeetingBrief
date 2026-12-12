"""
main.py — FastAPI application for the Meeting Summarizer.

Endpoints:
  POST /meetings          — Upload audio file, kick off background processing
  GET  /meetings          — List all meetings (lightweight)
  GET  /meetings/{id}     — Retrieve meeting detail (status + transcript + summary)

Background processing pipeline (per meeting):
  1. Validate audio extension
  2. Transcribe with Whisper  → store Transcript in DB
  3. Summarize with Gemini    → store Summary in DB
  4. Mark meeting status as "done" (or "failed" on error)
"""

import json
import logging
import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.database import get_db, init_db
from backend.models import Meeting, Summary, Transcript
from backend.schemas import MeetingDetail, MeetingListItem, SummaryOut, TranscriptOut, UploadResponse
from backend.transcriber import transcribe_audio, validate_audio_file
from backend.summarizer import summarize_transcript

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── Upload directory ──────────────────────────────────────────────────────────
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Meeting Summarizer API",
    description=(
        "Upload meeting audio → Whisper transcription → Gemini summarization → "
        "structured decisions & action items."
    ),
    version="1.0.0",
)

# Allow Streamlit (localhost:8501) to call the API without CORS errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    """Initialise the database tables on first run."""
    logger.info("Initialising database …")
    init_db()
    logger.info("Database ready. Upload directory: %s", UPLOAD_DIR.resolve())


# ─────────────────────────────────────────────────────────────────────────────
# Background processing task
# ─────────────────────────────────────────────────────────────────────────────

def _process_meeting(meeting_id: int, audio_path: str) -> None:
    """
    Background task: transcribe audio then summarize the transcript.

    This function runs in a FastAPI thread-pool worker (via BackgroundTasks).
    It creates its own DB session to avoid sharing state with the request thread.

    Pipeline:
      audio file → Whisper → transcript text → Gemini → structured summary
                                     ↓                        ↓
                              Transcript (DB)          Summary (DB)

    Args:
        meeting_id: PK of the Meeting row to update.
        audio_path: Path to the saved audio file on disk.
    """
    from backend.database import SessionLocal  # avoid circular import at module level

    db = SessionLocal()
    try:
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if not meeting:
            logger.error("Meeting %d not found in DB during background processing.", meeting_id)
            return

        # ── Step 1: Whisper transcription ─────────────────────────────────────
        logger.info("[Meeting %d] Starting Whisper transcription …", meeting_id)
        try:
            asr_result = transcribe_audio(audio_path)
        except Exception as exc:
            logger.error("[Meeting %d] Transcription failed: %s", meeting_id, exc)
            meeting.status = "failed"
            meeting.error_message = f"Transcription failed: {exc}"
            db.commit()
            return

        # Persist transcript
        transcript_row = Transcript(
            meeting_id=meeting_id,
            text=asr_result["text"],
            segments_json=json.dumps(asr_result["segments"]),
        )
        db.add(transcript_row)
        db.commit()
        logger.info("[Meeting %d] Transcript saved (%d chars).", meeting_id, len(asr_result["text"]))

        # ── Step 2: Gemini summarization ──────────────────────────────────────
        # Hand off the transcript text to the LLM. The summarizer.py module
        # handles prompt construction, API call, and JSON parsing.
        logger.info("[Meeting %d] Starting Gemini summarization …", meeting_id)
        try:
            summary_data = summarize_transcript(asr_result["text"])
        except Exception as exc:
            logger.error("[Meeting %d] Summarization failed: %s", meeting_id, exc)
            meeting.status = "failed"
            meeting.error_message = f"Summarization failed: {exc}"
            db.commit()
            return

        # Persist summary
        summary_row = Summary(
            meeting_id=meeting_id,
            summary_text=summary_data["summary"],
            key_decisions_json=json.dumps(summary_data["key_decisions"]),
            action_items_json=json.dumps(summary_data["action_items"]),
        )
        db.add(summary_row)

        # Mark meeting as done
        meeting.status = "done"
        db.commit()
        logger.info("[Meeting %d] Processing complete — status: done.", meeting_id)

    except Exception as exc:
        logger.exception("[Meeting %d] Unexpected error: %s", meeting_id, exc)
        if db:
            try:
                meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
                if meeting:
                    meeting.status = "failed"
                    meeting.error_message = f"Unexpected error: {exc}"
                    db.commit()
            except Exception:
                pass
    finally:
        db.close()


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/meetings", response_model=UploadResponse, status_code=201)
async def upload_meeting(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Audio file (mp3/wav/m4a/flac)"),
    title: str = Form(..., description="Human-readable meeting title"),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """
    Upload an audio file and start background transcription + summarization.

    Returns immediately with a meeting_id so the client can poll for status.
    The heavy lifting (Whisper + Gemini) happens asynchronously.
    """
    # Validate file type before saving anything
    try:
        validate_audio_file(file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # Save the uploaded file with a unique name to avoid collisions
    ext = Path(file.filename or "audio").suffix.lower()
    unique_name = f"{uuid.uuid4().hex}{ext}"
    save_path = UPLOAD_DIR / unique_name

    try:
        with open(save_path, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {exc}")

    logger.info("Saved upload: %s → %s", file.filename, save_path)

    # Create the Meeting row (status: "processing")
    meeting = Meeting(
        title=title.strip() or "Untitled Meeting",
        filename=file.filename or unique_name,
        file_path=str(save_path),
        status="processing",
    )
    db.add(meeting)
    db.commit()
    db.refresh(meeting)

    # Kick off background processing (non-blocking)
    background_tasks.add_task(_process_meeting, meeting.id, str(save_path))
    logger.info("Meeting %d created. Background processing queued.", meeting.id)

    return UploadResponse(
        meeting_id=meeting.id,
        status="processing",
        message="Audio uploaded successfully. Transcription and summarization in progress.",
    )


@app.get("/meetings", response_model=list[MeetingListItem])
def list_meetings(db: Session = Depends(get_db)) -> list[MeetingListItem]:
    """
    Return a lightweight list of all meetings sorted newest-first.
    Used by the Streamlit frontend to populate the meeting selector.
    """
    meetings = (
        db.query(Meeting)
        .order_by(Meeting.created_at.desc())
        .all()
    )
    return [
        MeetingListItem(
            id=m.id,
            title=m.title,
            status=m.status,
            created_at=m.created_at,
        )
        for m in meetings
    ]


@app.get("/meetings/{meeting_id}", response_model=MeetingDetail)
def get_meeting(meeting_id: int, db: Session = Depends(get_db)) -> MeetingDetail:
    """
    Return full meeting detail: status, transcript (with segments), and summary.

    The frontend polls this endpoint while status == "processing".
    Once status == "done", transcript and summary fields are populated.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail=f"Meeting {meeting_id} not found.")

    # Build transcript payload
    transcript_out: TranscriptOut | None = None
    if meeting.transcript:
        transcript_out = TranscriptOut(
            text=meeting.transcript.text,
            segments=meeting.transcript.segments,
        )

    # Build summary payload
    summary_out: SummaryOut | None = None
    if meeting.summary:
        summary_out = SummaryOut(
            summary=meeting.summary.summary_text,
            key_decisions=meeting.summary.key_decisions,
            action_items=meeting.summary.action_items,
        )

    return MeetingDetail(
        id=meeting.id,
        title=meeting.title,
        filename=meeting.filename,
        status=meeting.status,
        error_message=meeting.error_message,
        created_at=meeting.created_at,
        transcript=transcript_out,
        summary=summary_out,
    )


@app.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "meeting-summarizer-api"}
