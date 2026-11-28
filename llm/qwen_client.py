from __future__ import annotations

import json
import re
from typing import Any


class QwenOpenAIClient:
    def __init__(self, config: dict[str, Any]):
        self.provider = str(config.get("provider", "openai_sdk")).lower()
        self.model = config.get("model", "qwen")
        self.temperature = float(config.get("temperature", 0.1))
        self.max_tokens = int(config.get("max_tokens", 2000))
        self.timeout = float(config.get("timeout", config.get("timeout_seconds", 120)))
        self.disable_thinking = bool(config.get("disable_thinking", False))
        self.api_key = config.get("api_key", "EMPTY")
        self.endpoint = config.get("endpoint") or build_chat_endpoint(config.get("base_url", "http://localhost:8000/v1"))
        if self.provider in {"requests", "http", "request"}:
            self.client = None
            return
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install openai") from exc
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=config.get("base_url", "http://localhost:8000/v1"),
            timeout=self.timeout,
        )

    def chat_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return parse_json(self.chat_text(messages))

    def chat_text(self, messages: list[dict[str, str]]) -> str:
        """Return model text without treating a plain-text verdict as JSON."""
        if self.provider in {"requests", "http", "request"}:
            return self._chat_text_with_requests(messages)
        extra_body = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if self.disable_thinking
            else None
        )
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **({"extra_body": extra_body} if extra_body else {}),
        )
        content = completion.choices[0].message.content or ""
        return content

    def _chat_json_with_requests(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return parse_json(self._chat_text_with_requests(messages))

    def _chat_text_with_requests(self, messages: list[dict[str, str]]) -> str:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install requests") from exc
        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.disable_thinking:
            request_body["chat_template_kwargs"] = {"enable_thinking": False}
        response = requests.post(
            self.endpoint,
            headers=build_auth_headers(self.api_key),
            json=request_body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return extract_chat_content(payload)


def build_chat_endpoint(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def build_auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = api_key if " " in api_key else f"Bearer {api_key}"
    return headers


def extract_chat_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict)
            )
    if isinstance(payload.get("content"), str):
        return payload["content"]
    if isinstance(payload.get("text"), str):
        return payload["text"]
    return json.dumps(payload, ensure_ascii=False)


def parse_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return normalize_json_response(json.loads(cleaned))
    except json.JSONDecodeError:
        # Reasoning models may prepend prose or intermediate JSON examples.
        # The final answer is conventionally the last complete JSON value.
        for json_candidate in reversed(extract_json_values(cleaned)):
            try:
                return normalize_json_response(json.loads(json_candidate))
            except json.JSONDecodeError:
                continue
    return {"raw_response": text}


def normalize_json_response(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"scores": value}
    return {"raw_response": value}


def extract_json_values(text: str) -> list[str]:
    """Return every complete top-level JSON object/array embedded in text."""

    values: list[str] = []
    start: int | None = None
    stack: list[str] = []
    in_string = False
    escape = False
    pairs = {"}": "{", "]": "["}
    for index, char in enumerate(text):
        if start is None:
            if char in "[{":
                start = index
                stack = [char]
            continue
        if escape:
            escape = False
            continue
        if char == "\\" and in_string:
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in "[{":
            stack.append(char)
        elif char in "}]":
            if not stack or stack[-1] != pairs[char]:
                start = None
                stack = []
                continue
            stack.pop()
            if not stack and start is not None:
                values.append(text[start : index + 1])
                start = None
    return values


def extract_first_json_object(text: str) -> str | None:
    return next((value for value in extract_json_values(text) if value.startswith("{")), None)
