"""Model access. EvalKit supplies the provider calls, retries, rate limit and cache storage.

Gaskiya adds to it:
- a sample index in the cache key, so repeated samples of one prompt (Module 5) are separate calls;
- an output token limit;
- the latency, date and finish reason of each real call.
"""

import contextvars
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import evalkit.models
from evalkit.models import TRANSIENT_ERRORS, Cache, ModelClient
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "cache" / "responses.db"
# Reasoning models spend output tokens thinking before they answer. Only tokens used are billed.
DEFAULT_MAX_TOKENS = 8192

API_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

# Per task: when the current attempt started (so latency excludes throttling and backoff), and
# why the reply ended.
_started = contextvars.ContextVar("started")
_finish_reason = contextvars.ContextVar("finish_reason", default=None)


def open_cache(path: Path = CACHE_PATH) -> Cache:
    path.parent.mkdir(parents=True, exist_ok=True)
    return Cache(str(path))


def check_api_key(provider: str) -> None:
    if provider not in API_KEYS:
        raise ValueError(f"unknown provider '{provider}' (expected one of {', '.join(API_KEYS)})")
    if not os.environ.get(API_KEYS[provider]):
        raise ValueError(f"{API_KEYS[provider]} is not set; add it to .env")


class Client(ModelClient):
    def __init__(self, model: str, *, max_tokens: int = DEFAULT_MAX_TOKENS, **kwargs):
        super().__init__(model, **kwargs)
        self.max_tokens = max_tokens

    def cache_key(self, prompt: str, temperature: float, sample: int) -> str:
        raw = json.dumps([self.model, prompt, float(temperature), sample, self.max_tokens])
        return hashlib.sha256(raw.encode()).hexdigest()

    async def _throttle(self) -> None:
        await super()._throttle()
        _started.set(time.perf_counter())

    # EvalKit's own call discards the finish reason, so this repeats it with the limit added.
    @retry(
        retry=retry_if_exception_type(TRANSIENT_ERRORS),
        wait=wait_exponential(min=2, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    async def _call(self, messages: list[dict], temperature: float) -> str:
        await self._throttle()
        self.api_calls += 1
        r = await evalkit.models.acompletion(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )
        choice = r.choices[0]
        _finish_reason.set(getattr(choice, "finish_reason", None))
        return choice.message.content or ""

    async def ask(self, prompt: str, temperature: float = 0.0, sample: int = 0) -> dict:
        """Return {response, latency_ms, called_at, finish_reason}, from the cache when possible."""
        key = self.cache_key(prompt, temperature, sample)
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)
        async with self.sem:
            text = await self._call([{"role": "user", "content": prompt}], temperature)
            latency_ms = round((time.perf_counter() - _started.get()) * 1000)
        # A reasoning model can spend every token thinking and give no answer ("length").
        # That is recorded rather than retried: at temperature 0 it would happen again.
        finish_reason = _finish_reason.get()
        result = {
            "response": text,
            "latency_ms": latency_ms,
            "called_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "finish_reason": finish_reason,
        }
        self.cache.set(key, json.dumps(result, ensure_ascii=False))
        return result
