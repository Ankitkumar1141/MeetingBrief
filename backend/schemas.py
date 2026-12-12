"""
schemas.py — Pydantic response models for the Meeting Summarizer API.

These are the shapes that FastAPI serialises to JSON for each endpoint.
They deliberately mirror the DB models but are decoupled from SQLAlchemy
so that the API contract can evolve independently.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


# ── Action item (from Gemini output) ─────────────────────────────────────────

class ActionItem(BaseModel):
    task: str
    owner: Optional[str] = None
    due_date: Optional[str] = None


# ── Transcript segment (from Whisper output) ──────────────────────────────────

class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str


# ── Nested transcript payload ─────────────────────────────────────────────────

class TranscriptOut(BaseModel):
    text: str
    segments: List[TranscriptSegment]


# ── Nested summary payload ────────────────────────────────────────────────────

class SummaryOut(BaseModel):
    summary: str
    key_decisions: List[str]
    action_items: List[ActionItem]


# ── Meeting list item (lightweight) ──────────────────────────────────────────

class MeetingListItem(BaseModel):
    id: int
    title: str
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


# ── Meeting detail (full response from GET /meetings/{id}) ───────────────────

class MeetingDetail(BaseModel):
    id: int
    title: str
    filename: str
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    transcript: Optional[TranscriptOut] = None
    summary: Optional[SummaryOut] = None

    class Config:
        from_attributes = True


# ── Upload response (POST /meetings) ─────────────────────────────────────────

class UploadResponse(BaseModel):
    meeting_id: int
    status: str
    message: str
