"""OpenAI-compatible chat client. Works with OpenRouter, Gemini's compatible
endpoint and Ollama by changing LLM_BASE_URL, LLM_API_KEY and LLM_MODEL."""
import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, temperature: float = 0.0,
                 http: httpx.Client | None = None) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL")
        if not self.api_key:
            raise ValueError("LLM_API_KEY is not set")
        if not self.model:
            raise ValueError("LLM_MODEL is not set")
        self.temperature = temperature
        self._http = http or httpx.Client(timeout=120)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        """Returns (assistant message, stats)."""
        payload = {"model": self.model, "temperature": self.temperature, "messages": messages}
        if tools:
            payload["tools"] = tools
        start = time.perf_counter()
        try:
            response = self._http.post(f"{self.base_url}/chat/completions", json=payload,
                                       headers={"Authorization": f"Bearer {self.api_key}"})
        except httpx.HTTPError as error:
            raise LLMError(f"cannot reach the LLM endpoint: {error}") from error
        latency = time.perf_counter() - start
        if response.status_code != 200:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        usage = data.get("usage") or {}
        stats = {"model": data.get("model"), "latency_s": round(latency, 2),
                 "prompt_tokens": usage.get("prompt_tokens"),
                 "completion_tokens": usage.get("completion_tokens")}
        return data["choices"][0]["message"], stats