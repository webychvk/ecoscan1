"""LLM backends. Two real ones cover almost every provider; a scripted one is for tests and demos.

    AnthropicBackend       Claude (forced tool call, so the JSON always matches the schema)
    OpenAICompatBackend    OpenAI, Google Gemini (OpenAI-compatible endpoint), Ollama, Groq, ...

All of them take images plus a prompt and return a Python dict.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, ValidationError

from .imaging import ImagePayload


class BackendError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers
def inline_refs(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Replace '$ref' pointers with the definitions they point to (some APIs dislike $defs)."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = dict(defs[name])
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def parse_json_loose(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of a model reply (handles ```json fences and chatter)."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise BackendError("model reply contained no JSON object")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError as e:
                    raise BackendError(f"model reply was not valid JSON: {e}")
    raise BackendError("model reply had an unterminated JSON object")


def ask(backend: "Backend", *, system: str, prompt: str, images: List[ImagePayload],
        model_cls: Type[BaseModel], schema_name: str, retries: int = 1) -> BaseModel:
    """Call the backend and validate the answer; on a bad answer, tell the model why and retry once."""
    schema = inline_refs(model_cls.model_json_schema())
    p, last = prompt, None
    for _ in range(retries + 1):
        try:
            raw = backend.complete_json(system=system, prompt=p, images=images,
                                        schema=schema, schema_name=schema_name)
            return model_cls.model_validate(raw)
        except (ValidationError, BackendError) as e:
            last = e
            if isinstance(e, ValidationError):
                why = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:6])
            else:
                why = str(e)
            p = prompt + f"\n\nYour previous answer was rejected ({why}). Return one corrected JSON object."
    raise BackendError(f"no valid answer after {retries + 1} tries: {last}")


class Backend:
    name = "base"
    model = ""

    def complete_json(self, *, system: str, prompt: str, images: List[ImagePayload],
                      schema: Dict[str, Any], schema_name: str) -> Dict[str, Any]:
        raise NotImplementedError


# ------------------------------------------------------------------ Anthropic
class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5", api_key: Optional[str] = None,
                 client: Any = None, max_tokens: int = 4096):
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise BackendError("pip install anthropic") from e
            client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.client = client

    def complete_json(self, *, system, prompt, images, schema, schema_name):
        content: List[Dict[str, Any]] = []
        for im in images:
            if im.label:
                content.append({"type": "text", "text": f"[{im.label}]"})
            content.append({"type": "image",
                            "source": {"type": "base64", "media_type": im.media_type, "data": im.b64()}})
        content.append({"type": "text", "text": prompt})
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            tools=[{"name": schema_name, "description": "Return the result.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": schema_name},
            messages=[{"role": "user", "content": content}],
        )
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        raise BackendError("Claude returned no tool call")


# ------------------------------------------------------------------ OpenAI-compatible
class OpenAICompatBackend(Backend):
    name = "openai-compatible"

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 client: Any = None, json_mode: bool = True, max_tokens: int = 4096):
        self.model, self.json_mode, self.max_tokens = model, json_mode, max_tokens
        if client is None:
            try:
                import openai
            except ImportError as e:
                raise BackendError("pip install openai") from e
            client = openai.OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY") or "none")
        self.client = client

    def complete_json(self, *, system, prompt, images, schema, schema_name):
        user: List[Dict[str, Any]] = []
        for im in images:
            if im.label:
                user.append({"type": "text", "text": f"[{im.label}]"})
            user.append({"type": "image_url", "image_url": {"url": im.data_uri()}})
        user.append({"type": "text", "text": prompt + "\n\nReply with ONE JSON object and nothing else. "
                                                      "It must follow this JSON schema:\n" + json.dumps(schema)})
        kwargs: Dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens,
                                      messages=[{"role": "system", "content": system},
                                                {"role": "user", "content": user}])
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        return parse_json_loose(resp.choices[0].message.content or "")


# ------------------------------------------------------------------ scripted (tests, demos)
class ScriptedBackend(Backend):
    """Returns canned answers per schema name, in order. Records every call for assertions."""
    name = "scripted"
    model = "scripted"

    def __init__(self, responses: Dict[str, Any]):
        self.responses = {k: (list(v) if isinstance(v, list) else [v]) for k, v in responses.items()}
        self.calls: List[Dict[str, Any]] = []

    def complete_json(self, *, system, prompt, images, schema, schema_name):
        self.calls.append({"schema_name": schema_name, "prompt": prompt, "n_images": len(images), "schema": schema})
        queue = self.responses.get(schema_name)
        if not queue:
            raise BackendError(f"no scripted response left for {schema_name}")
        return queue.pop(0) if len(queue) > 1 else queue[0]


# ------------------------------------------------------------------ factory
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_OLLAMA_URL = "http://localhost:11434/v1"


def make_backend(provider: str, model: Optional[str] = None, **kw) -> Backend:
    """provider: anthropic | openai | gemini | ollama | openai-compatible (pass base_url=...)."""
    p = provider.lower()
    if p == "anthropic":
        return AnthropicBackend(model or "claude-sonnet-5-5", **kw)
    if not model:
        raise BackendError(f"--model is required for provider '{provider}' (model names change often; "
                           "check the provider's current vision-capable model list)")
    if p == "openai":
        return OpenAICompatBackend(model, **kw)
    if p == "gemini":
        return OpenAICompatBackend(model, base_url=_GEMINI_URL,
                                   api_key=kw.pop("api_key", None) or os.environ.get("GEMINI_API_KEY"), **kw)
    if p == "ollama":
        return OpenAICompatBackend(model, base_url=kw.pop("base_url", _OLLAMA_URL), api_key="ollama", **kw)
    if p in ("openai-compatible", "compatible"):
        return OpenAICompatBackend(model, **kw)
    raise BackendError(f"unknown provider '{provider}'")


def default_backend() -> Backend:
    """Choose a backend from environment variables (ECOSCAN_PROVIDER / ECOSCAN_MODEL, or whichever key is set)."""
    provider = os.environ.get("ECOSCAN_PROVIDER")
    model = os.environ.get("ECOSCAN_MODEL")
    if not provider:
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        else:
            raise BackendError(
                "No LLM configured. Set ANTHROPIC_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY, "
                "or pass backend=make_backend('ollama', model='...') for a local model.")
    return make_backend(provider, model)
