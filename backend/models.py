"""
models.py — SQLAlchemy ORM models for the Meeting Summarizer.

Schema overview:
  Meeting      — core record created when audio is uploaded (holds status)
  Transcript   — full ASR output stored after Whisper finishes
  Summary      — structured LLM output stored after Gemini finishes

Status lifecycle:  processing → done | failed
"""

import json
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database import Base


class Meeting(Base):
    """
    One row per uploaded audio file.
    status: 'processing' | 'done' | 'failed'
    """

    __tablename__ = "meetings"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    filename = Column(String(512), nullable=False)          # original filename
    file_path = Column(String(1024), nullable=False)        # path on disk
    status = Column(String(32), default="processing", nullable=False)
    error_message = Column(Text, nullable=True)             # populated on failure
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # One-to-one relationships (nullable until background task completes)
    transcript = relationship(
        "Transcript", back_populates="meeting", uselist=False, cascade="all, delete-orphan"
    )
    summary = relationship(
        "Summary", back_populates="meeting", uselist=False, cascade="all, delete-orphan"
    )


class Transcript(Base):
    """
    Full Whisper output for a meeting.

    segments_json stores the raw list of segment dicts:
      [{"id": 0, "start": 0.0, "end": 5.2, "text": "..."}, ...]
    """

    __tablename__ = "transcripts"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), unique=True, nullable=False)
    text = Column(Text, nullable=False)       # full concatenated transcript
    segments_json = Column(Text, nullable=False)  # JSON-encoded list of segments

    meeting = relationship("Meeting", back_populates="transcript")

    @property
    def segments(self) -> list:
        """Deserialize segments from JSON."""
        return json.loads(self.segments_json) if self.segments_json else []


class Summary(Base):
    """
    Structured Gemini output for a meeting.

    key_decisions_json  — JSON-encoded list of decision strings
    action_items_json   — JSON-encoded list of {task, owner, due_date} dicts
    """

    __tablename__ = "summaries"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), unique=True, nullable=False)
    summary_text = Column(Text, nullable=False)         # 3-6 sentence summary
    key_decisions_json = Column(Text, nullable=False)   # JSON list of strings
    action_items_json = Column(Text, nullable=False)    # JSON list of objects

    meeting = relationship("Meeting", back_populates="summary")

    @property
    def key_decisions(self) -> list:
        return json.loads(self.key_decisions_json) if self.key_decisions_json else []

    @property
    def action_items(self) -> list:
        return json.loads(self.action_items_json) if self.action_items_json else []
