"""Model access. EvalKit supplies the provider calls, retries, rate limit and cache storage.

Gaskiya adds two things: a sample index in the cache key, so repeated samples of one prompt
(Module 5) are separate calls, and the latency and date of each real call.
"""

import contextvars
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from evalkit.models import Cache, ModelClient

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "cache" / "responses.db"

API_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

# Start of the current attempt, per task, so latency excludes throttling and backoff.
_started = contextvars.ContextVar("started")


def open_cache(path: Path = CACHE_PATH) -> Cache:
    path.parent.mkdir(parents=True, exist_ok=True)
    return Cache(str(path))


def check_api_key(provider: str) -> None:
    if provider not in API_KEYS:
        raise ValueError(f"unknown provider '{provider}' (expected one of {', '.join(API_KEYS)})")
    if not os.environ.get(API_KEYS[provider]):
        raise ValueError(f"{API_KEYS[provider]} is not set; add it to .env")


class Client(ModelClient):
    @staticmethod
    def cache_key(model: str, prompt: str, temperature: float, sample: int) -> str:
        raw = json.dumps([model, prompt, float(temperature), sample])
        return hashlib.sha256(raw.encode()).hexdigest()

    async def _throttle(self) -> None:
        await super()._throttle()
        _started.set(time.perf_counter())

    async def ask(self, prompt: str, temperature: float = 0.0, sample: int = 0) -> dict:
        """Return {response, latency_ms, called_at}, from the cache when possible."""
        key = self.cache_key(self.model, prompt, temperature, sample)
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)
        async with self.sem:
            text = await self._call([{"role": "user", "content": prompt}], temperature)
            latency_ms = round((time.perf_counter() - _started.get()) * 1000)
        result = {
            "response": text,
            "latency_ms": latency_ms,
            "called_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.cache.set(key, json.dumps(result, ensure_ascii=False))
        return result
