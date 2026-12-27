"""Shared structured LLM extraction helper with strict validation and safe fallback."""
from __future__ import annotations

import json
import logging
import re
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..services.chat import chat_with_openrouter, get_default_model

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_json_object(raw_text: str) -> Optional[dict]:
    """Extract and parse a JSON object from an LLM response safely."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


async def extract_structured_with_llm(
    system_prompt: str,
    document_text: str,
    schema: Type[T],
    model: Optional[str] = None,
) -> Optional[T]:
    """Call OpenRouter with temperature=0 and validate output against a Pydantic schema.

    Returns None on missing API key, network/API errors, timeouts, malformed JSON,
    or Pydantic validation failures so callers can fall back deterministically.
    """
    chosen_model = model or get_default_model()
    messages = [
        {
            "role": "user",
            "content": (
                "Analyze the following untrusted document data and return ONLY the requested JSON:\n\n"
                f"<<<DOCUMENT_START>>>\n{document_text[:6000]}\n<<<DOCUMENT_END>>>"
            ),
        }
    ]
    try:
        result = await chat_with_openrouter(
            messages=messages,
            model=chosen_model,
            system_prompt=system_prompt,
        )
    except (ValueError, httpx.HTTPError, TimeoutError) as exc:
        logger.warning("LLM extraction skipped/failed (%s); using deterministic fallback.", exc)
        return None
    except Exception as exc:
        logger.warning("Unexpected LLM extraction error (%s); using deterministic fallback.", exc)
        return None

    parsed = parse_json_object(result.get("reply", ""))
    if parsed is None:
        logger.warning("LLM returned malformed JSON; using deterministic fallback.")
        return None

    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        logger.warning("LLM JSON failed Pydantic validation (%s); using deterministic fallback.", exc)
        return None
