"""OpenAI-compatible chat client. Works with OpenRouter, Gemini's compatible
endpoint and Ollama by changing LLM_BASE_URL, LLM_API_KEY and LLM_MODEL."""
import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    pass


_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _is_transient_status(status_code: int) -> bool:
    return status_code in _TRANSIENT_STATUS_CODES


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        http: httpx.Client | None = None,
        max_attempts: int = 5,
        backoff_base_s: float = 15.0,
        min_interval_s: float = 4.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL")
        if not self.api_key:
            raise ValueError("LLM_API_KEY is not set")
        if not self.model:
            raise ValueError("LLM_MODEL is not set")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.temperature = temperature
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.min_interval_s = min_interval_s if http is None else 0.0
        self._last_call_t = 0.0
        self._http = http or httpx.Client(timeout=120)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        """Returns (assistant message, stats) with exponential backoff on transient failures."""
        payload = {"model": self.model, "temperature": self.temperature, "messages": messages}
        if tools:
            payload["tools"] = tools

        last_error: str | None = None
        throttle_s = 0.0

        for attempt in range(self.max_attempts):
            if self.min_interval_s > 0 and self._last_call_t > 0:
                wait = self.min_interval_s - (time.perf_counter() - self._last_call_t)
                if wait > 0:
                    time.sleep(wait)
                    throttle_s += wait
            start = time.perf_counter()
            self._last_call_t = start
            try:
                response = self._http.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
            except httpx.HTTPError as error:
                last_error = f"cannot reach the LLM endpoint: {error}"
                if attempt + 1 < self.max_attempts:
                    time.sleep(self.backoff_base_s * (2 ** attempt))
                    continue
                raise LLMError(last_error) from error

            if response.status_code == 200:
                try:
                    data = response.json()
                    message = data["choices"][0]["message"]
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    raise LLMError(f"unexpected LLM response format: {error}") from error

                latency = time.perf_counter() - start
                usage = data.get("usage") or {}
                details = usage.get("completion_tokens_details")
                reasoning_tokens = (
                    details.get("reasoning_tokens")
                    if isinstance(details, dict) and details.get("reasoning_tokens") is not None
                    else usage.get("reasoning_tokens")
                )
                stats = {
                    "model": data.get("model"),
                    "latency_s": round(latency, 2),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": reasoning_tokens,
                    "retries": attempt,
                    "throttle_s": round(throttle_s, 2),
                }
                return message, stats

            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            if _is_transient_status(response.status_code) and attempt + 1 < self.max_attempts:
                time.sleep(self.backoff_base_s * (2 ** attempt))
                continue
            raise LLMError(last_error)

        raise LLMError(last_error or "LLM request failed")
