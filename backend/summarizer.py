"""
summarizer.py — Google Gemini API integration for the Meeting Summarizer.

Pipeline overview (ASR → LLM handoff):
  1. transcriber.py produces a raw transcript (text + segments).
  2. This module receives that text and builds a structured prompt.
  3. Gemini is called with response_mime_type="application/json" AND a
     response_schema so that output is schema-validated, not just prompted.
  4. The parsed JSON dict is returned to main.py for storage in the DB.

Prompt strategy:
  - System instruction: role, no-hallucination rule, JSON-only output
  - Two few-shot examples (transcript snippet → correct JSON) for consistency
  - User turn: the actual meeting transcript
  - response_schema enforces the exact JSON shape at the API level

Env vars:
  GEMINI_API_KEY  — required; never hardcoded
  GEMINI_MODEL    — default "gemini-3.5-flash-lite"
"""

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GEMINI_API_KEY:
    logger.warning(
        "GEMINI_API_KEY is not set. Summarization will fail until it is provided."
    )

# ── Response schema (Gemini structured output) ────────────────────────────────
# This schema is sent to Gemini as `response_schema` so the API guarantees
# the output matches this shape — no regex parsing needed on our side.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "A concise 3-6 sentence summary of the meeting.",
        },
        "key_decisions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of decisions made during the meeting.",
        },
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Description of the action item.",
                    },
                    "owner": {
                        "type": "string",
                        "description": "Person responsible, or null if not mentioned.",
                        "nullable": True,
                    },
                    "due_date": {
                        "type": "string",
                        "description": "Due date or deadline, or null if not mentioned.",
                        "nullable": True,
                    },
                },
                "required": ["task", "owner", "due_date"],
            },
            "description": "List of action items with owner and due date.",
        },
    },
    "required": ["summary", "key_decisions", "action_items"],
}

# ── Prompt templates ──────────────────────────────────────────────────────────
SYSTEM_INSTRUCTION = """You are a professional meeting analyst. Your job is to analyze \
meeting transcripts and extract structured information.

RULES:
1. Only use information explicitly stated in the transcript — do NOT hallucinate or infer \
beyond what is said.
2. Output ONLY valid JSON matching the provided schema. No prose, no markdown fences.
3. Be concise and action-oriented. Avoid verbose recaps.
4. If an owner or due date for an action item is not mentioned, set it to null.
5. key_decisions should be complete sentences describing what was decided.
6. action_items.task should start with an action verb (e.g. "Send", "Review", "Schedule").
"""

FEW_SHOT_EXAMPLES = """
--- FEW-SHOT EXAMPLES ---

Example 1:
Transcript:
"Alice proposed switching to vendor A for the cloud database and everyone agreed. \
Bob will send the vendor contract to legal by next Friday. Sarah needs to run performance \
benchmarks on the new setup before the end of the sprint."

Expected JSON output:
{
  "summary": "The team agreed to switch to Vendor A for the cloud database. Bob will handle contract logistics with legal, and Sarah is responsible for performance validation before the sprint ends.",
  "key_decisions": [
    "Switch to Vendor A for the cloud database"
  ],
  "action_items": [
    {"task": "Send vendor contract to legal", "owner": "Bob", "due_date": "next Friday"},
    {"task": "Run performance benchmarks on the new setup", "owner": "Sarah", "due_date": "end of sprint"}
  ]
}

---

Example 2:
Transcript:
"We discussed the Q3 roadmap. The team decided to postpone the mobile app launch to Q4 \
due to resource constraints. No one was assigned to update the roadmap document."

Expected JSON output:
{
  "summary": "The team reviewed the Q3 roadmap and decided to postpone the mobile app launch to Q4 due to resource constraints. No specific owner was identified for updating the roadmap document.",
  "key_decisions": [
    "Postpone mobile app launch from Q3 to Q4 due to resource constraints"
  ],
  "action_items": [
    {"task": "Update roadmap document to reflect Q4 launch date", "owner": null, "due_date": null}
  ]
}

--- END OF EXAMPLES ---
"""

USER_PROMPT_TEMPLATE = """{few_shot}

Now summarize the following meeting transcript. Only include information explicitly stated \
in the transcript. Return valid JSON matching this schema:
{schema}

TRANSCRIPT:
{transcript}
"""


def _build_prompt(transcript_text: str) -> str:
    """
    Construct the full user-turn prompt by injecting the transcript and schema.

    Args:
        transcript_text: Full meeting transcript as a single string.

    Returns:
        The formatted prompt string ready to be sent to Gemini.
    """
    return USER_PROMPT_TEMPLATE.format(
        few_shot=FEW_SHOT_EXAMPLES,
        schema=json.dumps(RESPONSE_SCHEMA, indent=2),
        transcript=transcript_text,
    )


def summarize_transcript(transcript_text: str) -> dict[str, Any]:
    """
    Send the meeting transcript to Gemini and return a structured summary.

    This is the LLM half of the ASR → LLM pipeline:
      - transcriber.py produces `transcript_text`
      - This function sends it to Gemini with a schema-enforced JSON prompt
      - Returns a dict ready for storage in the Summary DB model

    Args:
        transcript_text: Full meeting transcript (plain text).

    Returns:
        A dict with keys:
          - "summary"        (str)  : 3-6 sentence meeting summary
          - "key_decisions"  (list) : List of decision strings
          - "action_items"   (list) : List of {task, owner, due_date} dicts

    Raises:
        ValueError: If GEMINI_API_KEY is not configured.
        RuntimeError: If the Gemini API call fails or returns invalid JSON.
    """
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please add it to your .env file."
        )

    if not transcript_text or not transcript_text.strip():
        raise ValueError("Transcript text is empty — cannot summarize.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = _build_prompt(transcript_text)

    logger.info("Calling Gemini model '%s' for summarization …", GEMINI_MODEL)

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=RESPONSE_SCHEMA,
                temperature=0.1,   # low temperature → more deterministic / factual
            ),
        )
    except Exception as exc:
        # Catch Gemini API errors (rate limits, quota, network, etc.) and wrap
        # them with a user-friendly message.
        error_msg = str(exc)
        if "quota" in error_msg.lower() or "rate" in error_msg.lower():
            raise RuntimeError(
                "Gemini API rate limit or quota exceeded. "
                "Please wait a moment and try again, or check your API plan."
            ) from exc
        raise RuntimeError(f"Gemini API call failed: {exc}") from exc

    # Parse and validate the response
    raw_text = response.text
    logger.info("Gemini response received (%d chars).", len(raw_text or ""))

    try:
        result = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise RuntimeError(
            f"Gemini returned invalid JSON. Raw response: {raw_text!r}"
        ) from exc

    # Basic structural validation (schema enforcement should catch most issues,
    # but we double-check the required top-level keys).
    for key in ("summary", "key_decisions", "action_items"):
        if key not in result:
            raise RuntimeError(
                f"Gemini response missing required key '{key}'. "
                f"Raw response: {raw_text!r}"
            )

    logger.info(
        "Summarization complete. %d decisions, %d action items.",
        len(result.get("key_decisions", [])),
        len(result.get("action_items", [])),
    )
    return result
