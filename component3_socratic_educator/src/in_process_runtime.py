"""
The in-process runtime (ticket pp2-validation/16, ADR 0011): llama-cpp-python runs the GGUFs inside Component
3's own process, so the PP2 demo needs no model server. It answers the same call as LM Studio
(model_client.call_local_model chooses by config.model_backend()), and holds decoding to the JSON schema the
caller sends: the INTERCEPT and INQUIRE schemas in grammar_decoder, built from the same strings the controller
checks every line against (grammar_decoder._GRAMMAR). llama-cpp-python turns the schema into a GBNF grammar,
so the in-process grammar and the controller grammar have one definition.

A missing GGUF, a missing llama-cpp-python or a failed load raises ModelUnavailable. Every caller already
treats any exception from the model call as an unreachable model, so a session falls back exactly as it does
when LM Studio is not running (spec story 62). The call cannot time out the way an HTTP request does; the
latency evidence (ticket 21) measures it instead.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from . import config


class ModelUnavailable(RuntimeError):
    """No GGUF for the model, no llama-cpp-python, or a failed load: the caller falls back as for an
    unreachable server."""


def gguf_path(model_id: str) -> Path:
    rel = config.GGUF_FILES.get(model_id)
    if rel is None:
        raise ModelUnavailable(f"no GGUF is configured for {model_id!r} (config.GGUF_FILES)")
    for folder in config.gguf_dirs():
        if (folder / rel).exists():
            return folder / rel
    raise ModelUnavailable(f"{rel} is in none of: {', '.join(str(d) for d in config.gguf_dirs())}")


def schema_of(response_format: Optional[dict]) -> Optional[dict]:
    """The JSON schema in a request's response_format, in LM Studio's spelling ({"type": "json_schema",
    "json_schema": {"schema": ...}}) or llama-cpp-python's ({"type": "json_object", "schema": ...})."""
    if response_format is None:
        return None
    if response_format.get("type") == "json_schema":
        return response_format["json_schema"]["schema"]
    if response_format.get("type") == "json_object" and "schema" in response_format:
        return response_format["schema"]
    raise ValueError(f"unsupported response_format: {response_format!r}")


def _load_llama(**settings):
    from llama_cpp import Llama   # optional dependency: only the in-process backend needs it
    return Llama(**settings)


def _grammar_from_schema(schema: dict):
    from llama_cpp import LlamaGrammar
    return LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)


class InProcessRuntime:
    """Loads each GGUF once, on its first call, and keeps it; `load_seconds` records how long each took."""

    def __init__(self, loader: Callable = None, grammar_from_schema: Callable = None):
        self._loader = loader or _load_llama
        self._grammar_from_schema = grammar_from_schema or _grammar_from_schema
        self._models: dict = {}
        self._grammars: dict = {}
        self.load_seconds: dict[str, float] = {}

    def _model(self, model_id: str):
        if model_id not in self._models:
            path = gguf_path(model_id)
            start = time.perf_counter()
            try:
                self._models[model_id] = self._loader(model_path=str(path), n_ctx=config.IN_PROCESS_CONTEXT,
                                                      n_gpu_layers=config.IN_PROCESS_GPU_LAYERS, verbose=False)
            except Exception as error:   # ImportError, or llama.cpp refusing the file
                raise ModelUnavailable(f"{model_id}: {error.__class__.__name__}: {error}") from error
            self.load_seconds[model_id] = round(time.perf_counter() - start, 3)
        return self._models[model_id]

    def _grammar(self, schema: dict):
        key = json.dumps(schema, sort_keys=True)
        if key not in self._grammars:
            self._grammars[key] = self._grammar_from_schema(schema)
        return self._grammars[key]

    def chat(self, prompt: str, model: str, max_tokens: int, temperature: Optional[float],
             response_format: Optional[dict]) -> tuple[str, float]:
        """(text, seconds), as model_client.call_local_model returns from LM Studio."""
        llm = self._model(model)
        request = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
        if temperature is not None:   # None leaves the runtime's default, as it leaves LM Studio's
            request["temperature"] = temperature
        schema = schema_of(response_format)
        if schema is not None:
            request["grammar"] = self._grammar(schema)
        start = time.perf_counter()
        out = llm.create_chat_completion(**request)
        return out["choices"][0]["message"]["content"], time.perf_counter() - start


# One per process, so each model loads once however many sessions run.
RUNTIME = InProcessRuntime()
