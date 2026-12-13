"""LLM access with structured output, one repair attempt, and a fallback model.

All structured calls go through LLMGateway.structured(). Order of attempts:
  1. primary model
  2. primary model again, told exactly what was wrong with its previous output
  3. fallback model (also told what was wrong)
If all three fail we raise LLMOutputError and the calling node degrades gracefully.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable, Optional, Type, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from .config import Settings

log = logging.getLogger("scout.llm")
T = TypeVar("T", bound=BaseModel)


class LLMOutputError(RuntimeError):
    """The model could not produce a valid structured output."""


class LLMRateLimitError(LLMOutputError):
    """The provider's rate limit or daily quota stopped the call. Retrying or splitting cannot help."""


_WAIT = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?", re.I)


def is_rate_limit(exc: BaseException) -> bool:
    return (getattr(exc, "status_code", None) == 429 or "RateLimit" in type(exc).__name__
            or "rate limit" in str(exc).lower())


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Parse 'Please try again in 1m0.04s' style hints; None if absent."""
    m = _WAIT.search(str(exc))
    if not m or not any(m.groups()):
        return None
    h, mi, sec = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(sec or 0)


def structured_methods(model_name: str) -> list[Optional[str]]:
    """Structured-output methods to try, in order, for a "provider:model" string.

    Groq's gpt-oss models are unreliable with tool-calling-based structured output
    (400 tool_use_failed), so use Groq's native json_schema mode first and fall back
    to function calling on the repair attempt. Override with SCOUT_STRUCTURED_METHOD.
    """
    forced = os.getenv("SCOUT_STRUCTURED_METHOD", "").strip()
    if forced:
        return [forced, forced]
    if model_name.startswith("groq:"):
        return ["json_schema", "function_calling"]
    return [None, None]  # provider default


def salvage_from_error(exc: BaseException, schema: Type[T]) -> Optional[T]:
    """Recover a valid object from an API error that carries the model's raw text.

    Groq reports `tool_use_failed` / `json_validate_failed` with the model's output in
    `failed_generation`; that text is frequently fine (a bare list, fenced in ```json, or a
    {"name":..., "arguments": {...}} tool-call wrapper). Returns None if nothing usable.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        text = inner.get("failed_generation")
    else:
        text = None
    if not isinstance(text, str) or not text.strip():
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[min(starts):])
        if isinstance(obj, dict) and isinstance(obj.get("arguments"), dict):
            obj = obj["arguments"]  # tool-call wrapper
        return schema.model_validate(obj)
    except Exception:
        return None


def default_factory(model: str):
    from langchain.chat_models import init_chat_model

    kw: dict = {}
    if model.startswith("groq:"):
        # gpt-oss is a reasoning model: reasoning tokens eat the output budget and can leave an
        # empty answer on bigger batches. Keep reasoning short and the budget generous.
        kw = {"reasoning_effort": os.getenv("SCOUT_REASONING_EFFORT", "low"), "max_tokens": 8000}
    return init_chat_model(model, max_retries=3, timeout=90, **kw)


class LLMGateway:
    def __init__(self, settings: Settings, factory: Optional[Callable[[str], object]] = None):
        self.settings = settings
        self._factory = factory or default_factory
        self._cache: dict[str, object] = {}
        self._blocked: dict[str, float] = {}   # model name -> time until which it is considered rate limited

    def _model(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._factory(name)
        return self._cache[name]

    @property
    def primary(self):
        return self._model(self.settings.model)

    @property
    def fallback(self):
        fb = self.settings.fallback_model
        return self._model(fb) if fb and fb != self.settings.model else None

    def tool_model(self, tools: list):
        return self.primary.bind_tools(tools)

    def exhausted(self, name: str) -> bool:
        return time.time() < self._blocked.get(name, 0.0)

    @property
    def quota_hit(self) -> bool:
        return any(time.time() < t for t in self._blocked.values())

    def structured(
        self,
        schema: Type[T],
        messages: list[BaseMessage],
        *,
        label: str,
        validate: Optional[Callable[[T], None]] = None,
        model_name: Optional[str] = None,
    ) -> T:
        """Call the model for `schema`. `validate` may raise ValueError to force a retry.

        `model_name` overrides the primary model for this call (e.g. a stronger model for the final brief);
        the main model and the fallback model then serve as backups.

        Rate limits are handled differently from bad output: a short wait is slept out once; a long one
        (e.g. the daily token quota) blocks that model for the rest of the run so we stop burning calls.
        """
        first = model_name or self.settings.model
        pm = structured_methods(first)
        attempts = [("primary", first, pm[0]), ("primary-repair", first, pm[1])]
        for tag, extra in (("main", self.settings.model), ("fallback", self.settings.fallback_model)):
            if extra and all(extra != a[1] for a in attempts):
                attempts.append((tag, extra, structured_methods(extra)[0]))
        msgs = list(messages)
        last_err: Optional[BaseException] = None
        for tag, name, method in attempts:
            if self.exhausted(name):
                continue
            model = self._model(name)
            for pass_no in (1, 2):
                try:
                    kw = {"method": method} if method else {}
                    try:
                        out = model.with_structured_output(schema, include_raw=True, **kw).invoke(msgs)
                    except Exception as api_err:
                        saved = salvage_from_error(api_err, schema)
                        if saved is None:
                            raise
                        log.info("%s: %s salvaged output from the API error body", label, tag)
                        out = {"parsed": saved, "parsing_error": None}
                    parsed, perr = out.get("parsed"), out.get("parsing_error")
                    if perr is not None or parsed is None:
                        raise ValueError(f"unparseable output: {perr or 'empty response'}")
                    if not isinstance(parsed, schema):
                        parsed = schema.model_validate(parsed)
                    if validate:
                        validate(parsed)
                    return parsed
                except Exception as e:  # malformed output, validation, or API error
                    last_err = e
                    if is_rate_limit(e):
                        wait = retry_after_seconds(e)
                        if pass_no == 1 and wait is not None and wait <= self.settings.max_rate_limit_wait:
                            log.warning("%s: rate limited; waiting %.0fs and retrying once", label, wait + 1)
                            time.sleep(wait + 1)
                            continue
                        self._blocked[name] = time.time() + min(wait if wait else 900.0, 3600.0)
                        log.warning("%s: %s is rate limited (quota); not calling it again for a while", label, name)
                        break
                    log.warning("%s: %s attempt failed: %s", label, tag, str(e)[:300])
                    msgs = list(messages) + [HumanMessage(
                        content=f"Your previous answer was rejected: {str(e)[:600]}\n"
                                "Return a corrected answer that satisfies the schema and the rules above."
                    )]
                    break
        if last_err is None or is_rate_limit(last_err):
            raise LLMRateLimitError(f"{label}: model rate limit / quota reached; skipped")
        raise LLMOutputError(f"{label}: all attempts failed; last error: {str(last_err)[:300]}")
