"""OpenAI-compatible request construction and Ferry/Ark transport."""

import base64
import os
from dataclasses import dataclass

import requests

from llm_ttsbench.chat import SYSTEM, StreamToolCall, alias, model_text, stream_response
from prompts import GENERATION, task_prompt


def build_request(case, model, *, base=".", mode="text", effort=None):
    task, fields = case["task"], case["input"]
    instruction = task_prompt(task, fields)
    if task in GENERATION:
        content = instruction
    else:
        from utils.spectrogram import representation

        description, tiles = representation(fields, base, mode)
        content = description + "\n\n" + instruction
        if tiles:
            content = [{"type": "text", "text": description}]
            for start, image in tiles:
                encoded = base64.b64encode(image).decode("ascii")
                content.extend(
                    [
                        {"type": "text", "text": f"Tile starts at {start:.3f} seconds."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64," + encoded,
                                "detail": "high",
                            },
                        },
                    ]
                )
            content.append({"type": "text", "text": instruction})
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        "max_tokens": 16384 if task in GENERATION else 8192,
    }
    if effort is not None:
        body["reasoning_effort"] = effort
    return body


class InvalidAnswer(ValueError):
    """The provider delivered a truncated, tool-using or empty assistant response."""

    def __init__(self, reason, response):
        super().__init__(reason)
        self.response = response


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    request_id: str | None
    usage: dict | None
    finish_reason: str


class ChatClient:
    def __init__(
        self, base_url=None, *, api_key=None, timeout=480, stream=True, expected_model=None
    ):
        self.base_url = (
            base_url or os.getenv("FERRY_BASE_URL") or "http://127.0.0.1:8790/v1"
        ).rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.stream = stream
        self.expected_model = expected_model

    def complete(self, body):
        outgoing = dict(body, stream=True) if self.stream else body
        with requests.post(
            self.base_url + "/chat/completions",
            json=outgoing,
            headers=self.headers,
            timeout=(10, self.timeout),
            stream=self.stream,
        ) as res:
            res.raise_for_status()
            if self.stream:
                try:
                    raw = stream_response(res)
                except StreamToolCall as exc:
                    raise InvalidAnswer(str(exc), exc.chunk) from exc
            else:
                raw = res.json()
        if not raw.get("choices"):
            raise RuntimeError("Provider returned no choices")
        model = raw.get("model")
        expected = self.expected_model or body["model"]
        if not model or alias(model) != alias(expected):
            raise RuntimeError(f"Model mismatch: expected {expected}, received {model}")
        choice = raw["choices"][0]
        msg = choice.get("message", {})
        finish = choice.get("finish_reason")
        if finish is None:
            raise RuntimeError("Incomplete provider response: missing finish reason")
        if (
            finish != "stop"
            or msg.get("role") != "assistant"
            or msg.get("refusal")
            or msg.get("tool_calls")
            or msg.get("function_call")
        ):
            raise InvalidAnswer(f"Unexpected assistant response or finish reason {finish}", raw)
        if not isinstance(msg.get("content"), str) or not model_text(msg["content"]):
            raise InvalidAnswer("Empty assistant answer", raw)
        return ModelResponse(msg["content"], model, raw.get("id"), raw.get("usage"), finish)
