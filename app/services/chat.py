"""OpenRouter LLM chat service."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import httpx
from dotenv import load_dotenv

OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")


def get_openrouter_api_key() -> str:
    """Load and validate the OpenRouter API key from environment / .env."""
    load_dotenv(override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise ValueError(
            "OPENROUTER_API_KEY is not configured. Please set a valid key in .env."
        )
    return api_key


def get_default_model() -> str:
    load_dotenv(override=False)
    return os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


async def chat_with_openrouter(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, str]:
    """Send a chat completion request to OpenRouter and return the assistant reply."""
    api_key = get_openrouter_api_key()
    chosen_model = (model or DEFAULT_MODEL).strip()

    payload_messages: List[Dict[str, str]] = []
    if system_prompt:
        payload_messages.append({"role": "system", "content": system_prompt})
    payload_messages.extend(messages)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "TalentOps-AI",
    }

    payload = {
        "model": chosen_model,
        "messages": payload_messages,
        "temperature": 0,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("OpenRouter returned no choices in response.")

    reply = choices[0].get("message", {}).get("content", "")
    return {
        "reply": reply,
        "model": data.get("model", chosen_model),
    }
