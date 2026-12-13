"""Protocol adapters for Anthropic Messages and OpenAI-style APIs.

Only normalized text is returned. The gateway forwards the original bytes, so
this module can be strict about extraction without changing what the client sees.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestView:
    instruction: str
    system: str = ""
    model: str = ""
    stream: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnswerView:
    text: str = ""
    model: str = ""
    stop: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    tools: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def text_of(content: Any, *, human_only: bool = False) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type", ""))
            if human_only and kind not in {"text", "input_text", "output_text"}:
                continue
            if kind in {"tool_result", "tool_use", "function_call", "function_call_output"}:
                continue
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif isinstance(item.get("content"), (str, list)):
                parts.append(text_of(item["content"], human_only=human_only))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return text_of(content["content"], human_only=human_only)
    return ""


def _messages_from_input(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _pick_instruction(messages: list[dict[str, Any]]) -> tuple[str, int]:
    humans = [m for m in messages if str(m.get("role", "")) == "user"]
    for message in reversed(humans):
        text = text_of(message.get("content"), human_only=True).strip()
        if text:
            return text, len(messages)
    for message in humans:
        text = text_of(message.get("content"), human_only=True).strip()
        if text:
            return text, len(messages)
    return "", len(messages)


def _system_from_messages(messages: list[dict[str, Any]]) -> str:
    chunks = []
    for message in messages:
        if str(message.get("role", "")) in {"system", "developer"}:
            text = text_of(message.get("content")).strip()
            if text:
                chunks.append(text)
    return "\n\n".join(chunks)


def extract_request(source: str, body: dict[str, Any]) -> RequestView:
    source = source.lower()
    if source == "anthropic":
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            messages = []
        instruction, turns = _pick_instruction(messages)
        system = text_of(body.get("system"))
        return RequestView(
            instruction=instruction,
            system=system,
            model=str(body.get("model") or ""),
            stream=bool(body.get("stream")),
            meta={
                "turns": turns,
                "max_tokens": body.get("max_tokens"),
                "temperature": body.get("temperature"),
            },
        )

    if "messages" in body:
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            messages = []
        instruction, turns = _pick_instruction(messages)
        return RequestView(
            instruction=instruction,
            system=_system_from_messages(messages),
            model=str(body.get("model") or ""),
            stream=bool(body.get("stream")),
            meta={
                "turns": turns,
                "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"),
                "temperature": body.get("temperature"),
            },
        )

    messages = _messages_from_input(body.get("input"))
    instruction, turns = _pick_instruction(messages)
    system_parts = [text_of(body.get("instructions")).strip()]
    system_parts.append(_system_from_messages(messages))
    system = "\n\n".join(part for part in system_parts if part)
    return RequestView(
        instruction=instruction,
        system=system,
        model=str(body.get("model") or ""),
        stream=bool(body.get("stream")),
        meta={"turns": turns, "max_output_tokens": body.get("max_output_tokens")},
    )


def _usage(body: dict[str, Any]) -> tuple[int, int]:
    usage = body.get("usage") or {}
    return (
        int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
        int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
    )


def extract_answer(source: str, body: dict[str, Any]) -> AnswerView:
    source = source.lower()
    if body.get("error"):
        return AnswerView(meta={"error": True})
    if source == "anthropic":
        parts = []
        tools = []
        for block in body.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block.get("type") == "tool_use":
                tools.append(str(block.get("name") or "tool"))
        tokens_in, tokens_out = _usage(body)
        return AnswerView(
            text="\n".join(parts),
            model=str(body.get("model") or ""),
            stop=str(body.get("stop_reason") or ""),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tools=tools,
        )

    if "choices" in body:
        parts = []
        tools = []
        stop = ""
        for choice in body.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.append(text_of(content))
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                tools.append(str(function.get("name") or "tool"))
            stop = str(choice.get("finish_reason") or stop)
        tokens_in, tokens_out = _usage(body)
        return AnswerView(
            text="\n".join(part for part in parts if part),
            model=str(body.get("model") or ""),
            stop=stop,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tools=tools,
        )

    parts = []
    tools = []
    for item in body.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            value = text_of(item.get("content"))
            if value:
                parts.append(value)
        elif item.get("type") in {"function_call", "tool_call"}:
            tools.append(str(item.get("name") or "tool"))
    if not parts and isinstance(body.get("output_text"), str):
        parts.append(body["output_text"])
    tokens_in, tokens_out = _usage(body)
    return AnswerView(
        text="\n".join(parts),
        model=str(body.get("model") or ""),
        stop=str(body.get("status") or ""),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tools=tools,
    )


def parse_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    data: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line:
            if not data:
                continue
            payload = "\n".join(data)
            data = []
            if payload.strip() == "[DONE]":
                continue
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                events.append({"__raw__": payload})
                continue
            if isinstance(value, dict):
                events.append(value)
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            data.append(value)
    if data:
        payload = "\n".join(data)
        if payload.strip() != "[DONE]":
            try:
                value = json.loads(payload)
                if isinstance(value, dict):
                    events.append(value)
            except json.JSONDecodeError:
                events.append({"__raw__": payload})
    return events


def merge_sse(source: str, events: list[dict[str, Any]]) -> AnswerView:
    source = source.lower()
    if source == "anthropic":
        return _merge_anthropic(events)
    if source == "openai":
        if any(str(event.get("type", "")).startswith("response.") for event in events):
            return _merge_responses(events)
        return _merge_chat(events)
    return AnswerView()


def _merge_anthropic(events: list[dict[str, Any]]) -> AnswerView:
    text: list[str] = []
    tools: list[str] = []
    model = ""
    stop = ""
    tokens_in = tokens_out = 0
    for event in events:
        kind = event.get("type")
        if kind == "message":
            view = extract_answer("anthropic", event)
            return view
        if kind == "message_start":
            message = event.get("message") or {}
            model = str(message.get("model") or model)
            tokens_in = int((message.get("usage") or {}).get("input_tokens") or tokens_in)
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text.append(block["text"])
            elif block.get("type") == "tool_use":
                tools.append(str(block.get("name") or "tool"))
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                text.append(delta["text"])
        elif kind == "message_delta":
            delta = event.get("delta") or {}
            stop = str(delta.get("stop_reason") or stop)
            usage = event.get("usage") or {}
            tokens_out = int(usage.get("output_tokens") or tokens_out)
    return AnswerView(
        text="".join(text),
        model=model,
        stop=stop,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tools=tools,
    )


def _merge_chat(events: list[dict[str, Any]]) -> AnswerView:
    text: list[str] = []
    tools: list[str] = []
    model = ""
    stop = ""
    tokens_in = tokens_out = 0
    for event in events:
        model = str(event.get("model") or model)
        usage = event.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or tokens_in)
        tokens_out = int(usage.get("completion_tokens") or tokens_out)
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                text.append(content)
            for call in delta.get("tool_calls") or []:
                function = call.get("function") or {}
                name = function.get("name")
                if name:
                    tools.append(str(name))
            stop = str(choice.get("finish_reason") or stop)
            if not delta and choice.get("message"):
                message = choice["message"]
                value = message.get("content")
                if isinstance(value, str):
                    text.append(value)
    return AnswerView(
        text="".join(text),
        model=model,
        stop=stop,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tools=tools,
    )


def _merge_responses(events: list[dict[str, Any]]) -> AnswerView:
    text: list[str] = []
    tools: list[str] = []
    model = ""
    stop = ""
    tokens_in = tokens_out = 0
    complete: AnswerView | None = None
    for event in events:
        kind = str(event.get("type") or "")
        if kind == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                text.append(delta)
        elif kind == "response.output_item.done":
            item = event.get("item") or {}
            if item.get("type") in {"function_call", "tool_call"}:
                tools.append(str(item.get("name") or "tool"))
        elif kind in {"response.completed", "response.incomplete"}:
            response = event.get("response") or {}
            complete = extract_answer("openai", response)
        elif kind in {"response.failed", "error"}:
            stop = "error"
            message = event.get("message")
            if isinstance(message, str):
                text.append(message)
    if complete is not None and complete.text:
        return complete
    for event in events:
        response = event.get("response") or {}
        model = str(response.get("model") or model)
        usage = response.get("usage") or {}
        tokens_in = int(usage.get("input_tokens") or tokens_in)
        tokens_out = int(usage.get("output_tokens") or tokens_out)
    if not text:
        for event in events:
            if str(event.get("type", "")).startswith("response."):
                response = event.get("response") or {}
                value = response.get("output_text")
                if isinstance(value, str):
                    text.append(value)
        if not text:
            for event in events:
                response = event.get("response") or {}
                if response:
                    extracted = extract_answer("openai", response)
                    if extracted.text:
                        return extracted
    return AnswerView(
        text="".join(text),
        model=model,
        stop=stop,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tools=tools,
    )


def answer_from_sse(source: str, text: str) -> AnswerView:
    return merge_sse(source, parse_sse(text))


def answer_from_json(source: str, body: dict[str, Any]) -> AnswerView:
    return extract_answer(source, body)


NORMALIZE = re.compile(r"[^a-z0-9+#/._-]+")


def normalize(text: str) -> str:
    return NORMALIZE.sub(" ", text.lower()).strip()
