"""OpenRouter LLM chat service."""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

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


async def chat_with_openrouter_tools(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_executor: Callable[[str, Dict[str, Any]], Any],
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    max_rounds: int = 3,
) -> Dict[str, Any]:
    """Send a chat completion request with OpenAI-compatible tool calling and trace every tool call.

    If the selected OpenRouter model does not support tool calling, gracefully falls back
    to standard chat_with_openrouter without failing the request.
    """
    api_key = get_openrouter_api_key()
    chosen_model = (model or get_default_model()).strip()

    payload_messages: List[Dict[str, Any]] = []
    if system_prompt:
        payload_messages.append({"role": "system", "content": system_prompt})
    payload_messages.extend(messages)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "TalentOps-AI",
    }

    tool_calls_trace: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for _ in range(max_rounds):
            payload = {
                "model": chosen_model,
                "messages": payload_messages,
                "temperature": 0,
                "tools": tools,
                "tool_choice": "auto",
            }
            resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)

            # Graceful fallback if the free/selected model doesn't support native tool calling
            if resp.status_code in (400, 404, 422) and not tool_calls_trace:
                fallback = await chat_with_openrouter(
                    messages=messages,
                    model=chosen_model,
                    system_prompt=system_prompt,
                )
                return {
                    "reply": fallback["reply"],
                    "model": fallback["model"],
                    "tool_calls": tool_calls_trace,
                }

            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("OpenRouter returned no choices in response.")

            msg = choices[0].get("message", {})
            raw_tool_calls = msg.get("tool_calls") or []

            if not raw_tool_calls:
                return {
                    "reply": msg.get("content", "") or "",
                    "model": data.get("model", chosen_model),
                    "tool_calls": tool_calls_trace,
                }

            payload_messages.append(msg)
            for tc in raw_tool_calls:
                tc_id = tc.get("id", "")
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}

                try:
                    tool_output = tool_executor(fn_name, args)
                    output_str = (
                        json.dumps(tool_output, default=str)
                        if not isinstance(tool_output, str)
                        else tool_output
                    )
                except Exception as exc:
                    output_str = json.dumps({"error": str(exc)})

                tool_calls_trace.append(
                    {
                        "tool": fn_name,
                        "arguments": args,
                        "output_preview": output_str[:300],
                    }
                )
                payload_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": output_str,
                    }
                )

    # Final turn without tools if max_rounds reached
    final_resp = await chat_with_openrouter(
        messages=payload_messages,
        model=chosen_model,
        system_prompt=None,
    )
    return {
        "reply": final_resp["reply"],
        "model": final_resp["model"],
        "tool_calls": tool_calls_trace,
    }
