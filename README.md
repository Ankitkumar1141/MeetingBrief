# 🎙️ MeetingBrief

> Upload meeting audio → **Whisper** transcription → **Gemini** AI summarization → structured decisions & action items

[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?logo=streamlit)](https://streamlit.io)
[![Whisper](https://img.shields.io/badge/OpenAI_Whisper-ASR-412991)](https://github.com/openai/whisper)
[![Gemini](https://img.shields.io/badge/Google_Gemini-LLM-4285F4)](https://ai.google.dev)

---

## 📋 Table of Contents

1. [Demo Audio](#demo-audio)
2. [Architecture Overview](#architecture-overview)
3. [Prerequisites](#prerequisites)
4. [Setup](#setup)
5. [Running the App](#running-the-app)
6. [API Reference](#api-reference)
7. [Configuration](#configuration)
8. [Known Limitations](#known-limitations)

---

## 🎙️ Demo Audio

A ready-to-use test audio file is included in the repo root for quick testing:

> **[`demo_meeting.mp3`](./demo_meeting.mp3)**

This is a ~30-second synthetic meeting recording generated via gTTS. It covers:
- A vendor selection decision (CloudBase for the database)
- A product launch postponement (Q4)
- 3 action items with owners and due dates (Alice, Bob, Sarah)

Use it to test the full pipeline without needing a real meeting recording.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     User Interface                              │
│              Streamlit (localhost:8501)                         │
│  ┌───────────────┐        ┌──────────────────────────────────┐  │
│  │ Sidebar       │        │ Main Area                        │  │
│  │ Upload form   │        │ Meeting list + detail view       │  │
│  │ (file+title)  │        │ (summary, decisions, actions,    │  │
│  └──────┬────────┘        │  transcript with timestamps)     │  │
│         │ HTTP POST       └──────────────────────────────────┘  │
└─────────┼───────────────────────────────────────────────────────┘
          │ requests library (HTTP only — no direct DB access)
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                            │
│               (localhost:8000)                                  │
│                                                                 │
│  POST /meetings ──► Save file ──► Create DB row ──► Background  │
│                                                          │      │
│  GET  /meetings ──► Query DB ──► Return list             │      │
│                                                          │      │
│  GET  /meetings/{id} ──► Query DB ──► Return detail      │      │
│                                                         ▼       │
│                                           ┌─────────────────┐   │
│                                           │ Background Task │   │
│                                           │ ┌─────────────┐ │   │
│                                           │ │   Whisper   │ │   │
│                                           │ │ (local ASR) │ │   │
│                                           │ └──────┬──────┘ │   │
│                                           │        │ text   │   │
│                                           │        ▼        │   │
│                                           │ ┌─────────────┐ │   │
│                                           │ │   Gemini    │ │   │
│                                           │ │  (Google)   │ │   │
│                                           │ └──────┬──────┘ │   │
│                                           │        │ JSON   │   │
│                                           │        ▼        │   │
│                                           │   SQLite DB     │   │
│                                           └─────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### ASR → LLM Pipeline

1. **Audio Upload** — User uploads `mp3`/`wav`/`m4a`/`flac` via Streamlit sidebar.
2. **File Validation** — Backend checks extension before saving.
3. **Whisper Transcription** (`backend/transcriber.py`):
   - Model loaded on the first upload and cached in memory. Whisper downloads the model if it is missing from the local cache.
   - `model.transcribe(path)` returns `{text, segments}` where each segment has `start`/`end` timestamps.
   - Full transcript text is handed off to the summarization step.
4. **Gemini Summarization** (`backend/summarizer.py`):
   - Constructs a prompt with: system instruction (no hallucination rule), 2 few-shot examples, the transcript, and the JSON schema.
   - Calls Gemini with `response_mime_type="application/json"` + `response_schema` for schema-validated output.
   - Returns `{summary, key_decisions[], action_items[{task, owner, due_date}]}`.
5. **Storage** — Both transcript and summary stored in SQLite.
6. **Display** — Streamlit polls `GET /meetings/{id}` and renders results when status = `done`.

---

## Prerequisites

### System Requirements

- **Python 3.12**
- **ffmpeg** — Required by Whisper for audio decoding

#### Install ffmpeg

**Windows** (using winget):
```powershell
winget install --id Gyan.FFmpeg
```
Or download from https://ffmpeg.org/download.html and add to PATH.

**macOS**:
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian)**:
```bash
sudo apt-get install ffmpeg
```

Verify: `ffmpeg -version`

### API Keys

- **Google Gemini API Key** — Get free at https://aistudio.google.com/app/apikey

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/Ankitkumar1141/MeetingBrief.git
cd MeetingBrief

# 2. Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

```

Create `.env` in the repository root with these settings:
```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
WHISPER_MODEL=tiny
DATABASE_URL=sqlite:///./meeting_summarizer.db
UPLOAD_DIR=uploads
BACKEND_URL=http://localhost:8000
```

The services can start with a blank key. Add your Gemini API key to `.env` and restart the backend before processing meetings. Keep `.env` local.

---

## Running the App

From the repository root, run each command in its own terminal with the virtual environment activated. On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`.

**Terminal 1 — FastAPI Backend:**
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend:**
```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Then open **http://localhost:8501** in your browser.

The FastAPI interactive docs are available at **http://localhost:8000/docs**.

---

## API Reference

### `POST /meetings`
Upload an audio file and start processing.

**Form fields:**
| Field | Type | Description |
|-------|------|-------------|
| `file` | File | Audio file (mp3/wav/m4a/flac) |
| `title` | string | Human-readable meeting title |

**Response (201):**
```json
{
  "meeting_id": 5,
  "status": "processing",
  "message": "Audio uploaded successfully. Transcription and summarization in progress."
}
```

---

### `GET /meetings`
List all meetings (newest first).

**Response:**
```json
[
  {
    "id": 5,
    "title": "Q3 Roadmap Review",
    "status": "done",
    "created_at": "2026-07-12T12:00:00Z"
  }
]
```

---

### `GET /meetings/{id}`
Get full meeting detail including transcript and summary.

**Response:**
```json
{
  "id": 5,
  "title": "Q3 Roadmap Review",
  "filename": "meeting.mp3",
  "status": "done",
  "error_message": null,
  "created_at": "2026-07-12T12:00:00Z",
  "transcript": {
    "text": "Full transcript text...",
    "segments": [
      {"id": 0, "start": 0.0, "end": 5.2, "text": "Alice said..."}
    ]
  },
  "summary": {
    "summary": "The team agreed to...",
    "key_decisions": ["Switch to vendor A for cloud DB"],
    "action_items": [
      {"task": "Send contract to legal", "owner": "Bob", "due_date": "Friday"}
    ]
  }
}
```

**Status values:** `processing` | `done` | `failed`

---

### `GET /health`
Health check.
```json
{"status": "ok", "service": "meeting-summarizer-api"}
```

---

## Configuration

All configuration is via environment variables (loaded from `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | *(required)* | Your Google Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model for summarization |
| `WHISPER_MODEL` | `tiny` | Whisper model size (tiny/base/small/medium/large/turbo) |
| `DATABASE_URL` | `sqlite:///./meeting_summarizer.db` | SQLAlchemy database URL |
| `UPLOAD_DIR` | `uploads` | Directory to store uploaded audio files |
| `BACKEND_URL` | `http://localhost:8000` | Backend URL used by Streamlit |

### Whisper Model Size Guide

| Model | Parameters | VRAM | Speed | Best For |
|-------|-----------|------|-------|----------|
| `tiny` | 39M | ~1 GB | Fastest | Quick demos, short meetings |
| `base` | 74M | ~1 GB | Fast | General use |
| `small` | 244M | ~2 GB | Medium | Better accuracy |
| `medium` | 769M | ~5 GB | Slow | High accuracy |
| `large` | 1550M | ~10 GB | Slowest | Best accuracy |
| `turbo` | 809M | ~6 GB | Fast | Best speed/accuracy tradeoff |

---

## Known Limitations

1. **Whisper compute**: The `tiny` model is fast but less accurate. For production use, `small` or `medium` is recommended. Large models require significant RAM/VRAM.

2. **Max audio length**: No hard limit is enforced, but Whisper processes the entire file in memory. Very long recordings (>60 min) may cause OOM errors on low-memory machines. Consider splitting long recordings.

3. **Gemini free-tier rate limits**: The free tier has per-minute and per-day limits. If you upload many meetings rapidly, you may hit `429 Resource Exhausted` errors. The error message will be surfaced in the UI. Upgrade to a paid plan for production use.

4. **No authentication**: This app has no auth layer — it's designed for local/trusted network use only.

5. **Single-worker processing**: FastAPI's BackgroundTasks runs in a thread pool on the same process. For concurrent heavy processing, consider Celery + Redis.

6. **SQLite concurrency**: SQLite supports limited concurrent writes. For multi-user production use, migrate to PostgreSQL.

7. **Audio format support**: Whisper supports any format that `ffmpeg` can decode. The app additionally validates extensions at upload time (mp3/wav/m4a/flac).
