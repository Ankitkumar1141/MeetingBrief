"""
streamlit_app.py — Streamlit frontend for the Meeting Summarizer.

Layout:
  ┌────────────────────────────────────────────────────────────────┐
  │  Sidebar: Upload Form (audio file + title + Submit button)     │
  ├────────────────────────────────────────────────────────────────┤
  │  Main area:                                                    │
  │    • Meeting selector dropdown (calls GET /meetings)           │
  │    • Detail view for selected meeting:                         │
  │        - Status badge (processing / done / failed)             │
  │        - Auto-refresh while processing                         │
  │        - Summary paragraph                                     │
  │        - Key Decisions (bulleted list)                         │
  │        - Action Items (table: task / owner / due date)         │
  │        - Transcript (collapsible expander with timestamps)     │
  └────────────────────────────────────────────────────────────────┘

The frontend communicates with the FastAPI backend exclusively over HTTP
(via the `requests` library). It has no direct DB or model access.
"""

import time
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
POLL_INTERVAL_SECONDS: int = 3   # how often to auto-refresh while processing
MAX_POLL_ATTEMPTS: int = 200     # ~10 minutes at 3s intervals

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Meeting Summarizer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        /* Clean card-like containers */
        .summary-card {
            background: linear-gradient(135deg, #1e2a3a 0%, #162032 100%);
            border: 1px solid #2d4a6e;
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
        }
        .metric-label {
            font-size: 0.78rem;
            color: #7fa0c4;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.3rem;
        }
        .status-processing {
            background: #2d3a1e;
            border: 1px solid #6a9a2a;
            color: #a8d45a;
            border-radius: 6px;
            padding: 0.3rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
        }
        .status-done {
            background: #1e3a2a;
            border: 1px solid #2a9a5a;
            color: #4ad48a;
            border-radius: 6px;
            padding: 0.3rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
        }
        .status-failed {
            background: #3a1e1e;
            border: 1px solid #9a2a2a;
            color: #d44a4a;
            border-radius: 6px;
            padding: 0.3rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
        }
        .decision-item {
            padding: 0.5rem 0.8rem;
            margin: 0.3rem 0;
            background: rgba(45, 74, 110, 0.3);
            border-left: 3px solid #4d9eff;
            border-radius: 0 6px 6px 0;
        }
        h1 { color: #e8f0fe; }
        h2, h3 { color: #c5d8f8; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────────────────────────────────────

def api_get(path: str) -> dict | list | None:
    """
    Perform a GET request to the backend API.

    Args:
        path: API path (e.g. "/meetings" or "/meetings/5").

    Returns:
        Parsed JSON on success, or None on error (error displayed via st.error).
    """
    try:
        response = requests.get(f"{BACKEND_URL}{path}", timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to the backend API. "
            "Make sure `uvicorn backend.main:app --reload` is running on "
            f"`{BACKEND_URL}`."
        )
        return None
    except requests.exceptions.HTTPError as exc:
        st.error(f"❌ API error {exc.response.status_code}: {exc.response.text}")
        return None
    except Exception as exc:
        st.error(f"❌ Unexpected error: {exc}")
        return None


def api_post_meeting(file_bytes: bytes, filename: str, title: str) -> dict | None:
    """
    Upload an audio file to the backend via POST /meetings.

    Args:
        file_bytes: Raw audio file content.
        filename:   Original filename (used for MIME type detection).
        title:      Human-readable meeting title.

    Returns:
        Parsed JSON response dict (with meeting_id + status), or None on error.
    """
    try:
        response = requests.post(
            f"{BACKEND_URL}/meetings",
            files={"file": (filename, file_bytes)},
            data={"title": title},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to the backend API. "
            "Make sure `uvicorn backend.main:app --reload` is running."
        )
        return None
    except requests.exceptions.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        st.error(f"❌ Upload failed ({exc.response.status_code}): {detail}")
        return None
    except Exception as exc:
        st.error(f"❌ Unexpected error during upload: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# UI components
# ─────────────────────────────────────────────────────────────────────────────

def render_status_badge(status: str) -> None:
    """Render a colour-coded status pill."""
    css_class = {
        "processing": "status-processing",
        "done": "status-done",
        "failed": "status-failed",
    }.get(status, "status-processing")

    icon = {"processing": "⏳", "done": "✅", "failed": "❌"}.get(status, "⏳")
    st.markdown(
        f'<span class="{css_class}">{icon} {status.upper()}</span>',
        unsafe_allow_html=True,
    )


def render_summary(meeting: dict[str, Any]) -> None:
    """Render the full detail view for a completed meeting."""

    st.markdown(f"## 🎙️ {meeting['title']}")
    col1, col2 = st.columns([3, 1])
    with col1:
        render_status_badge(meeting["status"])
    with col2:
        created = meeting.get("created_at", "")
        if created:
            # Format: "12 Jul 2026, 18:08"
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                st.caption(f"🗓️ {dt.strftime('%d %b %Y, %H:%M')}")
            except Exception:
                st.caption(created)

    if meeting["status"] == "failed":
        st.error(
            f"Processing failed: {meeting.get('error_message', 'Unknown error')}"
        )
        return

    if meeting["status"] == "processing":
        st.info("⏳ This meeting is still being processed. Auto-refreshing…")
        return

    summary_data = meeting.get("summary")
    if not summary_data:
        st.warning("Summary data is not available yet.")
        return

    # ── Summary ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📝 Meeting Summary")
    st.markdown(
        f'<div class="summary-card">{summary_data["summary"]}</div>',
        unsafe_allow_html=True,
    )

    # ── Key Decisions ─────────────────────────────────────────────────────────
    decisions = summary_data.get("key_decisions", [])
    if decisions:
        st.markdown("### 🏛️ Key Decisions")
        for decision in decisions:
            st.markdown(
                f'<div class="decision-item">• {decision}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("")  # spacing

    # ── Action Items ──────────────────────────────────────────────────────────
    action_items = summary_data.get("action_items", [])
    st.markdown("### ✅ Action Items")
    if action_items:
        table_data = [
            {
                "Task": item.get("task", "—"),
                "Owner": item.get("owner") or "—",
                "Due Date": item.get("due_date") or "—",
            }
            for item in action_items
        ]
        st.table(table_data)
    else:
        st.info("No action items were identified in this meeting.")

    # ── Transcript ────────────────────────────────────────────────────────────
    transcript_data = meeting.get("transcript")
    if transcript_data:
        with st.expander("📜 Full Transcript (with timestamps)", expanded=False):
            segments = transcript_data.get("segments", [])
            if segments:
                for seg in segments:
                    start = seg.get("start", 0)
                    end = seg.get("end", 0)
                    text = seg.get("text", "")
                    # Format: [00:01 → 00:05] text
                    start_fmt = f"{int(start // 60):02d}:{int(start % 60):02d}"
                    end_fmt = f"{int(end // 60):02d}:{int(end % 60):02d}"
                    st.markdown(
                        f"`[{start_fmt} → {end_fmt}]` {text}"
                    )
            else:
                st.text(transcript_data.get("text", "No transcript available."))


def render_processing_view(meeting_id: int) -> None:
    """
    Poll the backend while a meeting is being processed and auto-refresh.
    Renders a spinner with a "Refresh Now" button fallback.
    """
    st.info(
        "⏳ This meeting is being transcribed and summarized. "
        "The page will auto-refresh every few seconds."
    )

    progress_placeholder = st.empty()
    refresh_btn = st.button("🔄 Refresh Now", key=f"refresh_{meeting_id}")

    if refresh_btn:
        st.rerun()

    # Auto-poll loop: re-render the page once status changes
    for attempt in range(MAX_POLL_ATTEMPTS):
        with progress_placeholder.container():
            st.markdown(
                f"**Status check #{attempt + 1}** — checking every {POLL_INTERVAL_SECONDS}s…"
            )

        data = api_get(f"/meetings/{meeting_id}")
        if data and data.get("status") != "processing":
            st.rerun()  # re-render with final status

        time.sleep(POLL_INTERVAL_SECONDS)

    st.warning("Processing is taking longer than expected. Click 'Refresh Now' to check.")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Upload Form
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎙️ Meeting Summarizer")
    st.caption(
        "Upload meeting audio → automatic transcription (Whisper) "
        "→ AI summarization (Gemini)"
    )
    st.markdown("---")
    st.subheader("📤 Upload New Meeting")

    meeting_title = st.text_input(
        "Meeting Title",
        placeholder="e.g. Q3 Product Roadmap Review",
        help="Give your meeting a descriptive title.",
    )
    uploaded_file = st.file_uploader(
        "Audio File",
        type=["mp3", "wav", "m4a", "flac"],
        help="Supported formats: MP3, WAV, M4A, FLAC",
    )

    submit_btn = st.button(
        "🚀 Upload & Summarize",
        disabled=(uploaded_file is None),
        use_container_width=True,
        type="primary",
    )

    if submit_btn:
        if not meeting_title.strip():
            st.error("Please enter a meeting title before uploading.")
        elif uploaded_file is None:
            st.error("Please select an audio file.")
        else:
            with st.spinner("Uploading audio file…"):
                result = api_post_meeting(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    title=meeting_title.strip(),
                )
            if result:
                st.success(
                    f"✅ Uploaded! Meeting ID: **{result['meeting_id']}**\n\n"
                    "Processing has started. Select the meeting from the list below."
                )
                # Store newly created meeting ID to auto-select it
                st.session_state["selected_meeting_id"] = result["meeting_id"]
                st.rerun()

    st.markdown("---")
    st.markdown(
        "**Backend:** `uvicorn backend.main:app --reload`\n\n"
        "**Docs:** [localhost:8000/docs](http://localhost:8000/docs)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Area — Meeting List + Detail View
# ─────────────────────────────────────────────────────────────────────────────

st.title("📋 Meeting Dashboard")

# Fetch all meetings for the dropdown
meetings_list = api_get("/meetings")

if meetings_list is None:
    st.stop()  # error already shown by api_get

if not meetings_list:
    st.info(
        "No meetings yet. Upload your first audio file using the sidebar! 👈"
    )
    st.stop()

# Build dropdown options: "✅ Q3 Review (ID: 5)" format
def _meeting_label(m: dict) -> str:
    icon = {"done": "✅", "processing": "⏳", "failed": "❌"}.get(m["status"], "•")
    return f"{icon} {m['title']}  (ID: {m['id']})"


meeting_options = {_meeting_label(m): m["id"] for m in meetings_list}
labels = list(meeting_options.keys())

# Auto-select the most recently uploaded meeting if available
default_index = 0
if "selected_meeting_id" in st.session_state:
    target_id = st.session_state["selected_meeting_id"]
    for i, m in enumerate(meetings_list):
        if m["id"] == target_id:
            default_index = i
            break

selected_label = st.selectbox(
    "Select a meeting to view:",
    options=labels,
    index=default_index,
    help="Meetings are listed newest first.",
)

selected_id = meeting_options[selected_label]
st.session_state["selected_meeting_id"] = selected_id

# Fetch full detail for the selected meeting
with st.spinner("Loading meeting details…"):
    meeting_detail = api_get(f"/meetings/{selected_id}")

if not meeting_detail:
    st.stop()

# Render the appropriate view based on status
if meeting_detail["status"] == "processing":
    render_processing_view(selected_id)
else:
    render_summary(meeting_detail)
