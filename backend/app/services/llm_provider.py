"""Configurable LLM provider abstraction with deterministic demo fallback.

Never fabricates external LLM calls: when `LLM_PROVIDER=deterministic_demo` or when
no external credentials are configured, it runs a transparent deterministic local
synthesizer and explicitly labels the response with provider/mode metadata.
"""

from __future__ import annotations

from random import choices
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    is_demo_mode: bool
    latency_ms: float
    error: Optional[str] = None


class LLMProviderService:
    """Provider abstraction supporting OpenAI-compatible APIs, local HF, and deterministic demo."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    @property
    def is_external_configured(self) -> bool:
        return (
            self.settings.LLM_PROVIDER == "openai_compatible"
            and bool(self.settings.LLM_API_KEY.strip())
            and bool(self.settings.LLM_API_BASE.strip())
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        evidence_snippets: Optional[List[str]] = None,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> LLMResult:
        start = time.perf_counter()
        mode = self.settings.LLM_PROVIDER

        if mode == "openai_compatible" and self.is_external_configured:
            try:
                text = self._call_openai_compatible(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return LLMResult(
                    text=text,
                    provider="openai_compatible",
                    model=self.settings.LLM_MODEL,
                    is_demo_mode=False,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            except Exception as exc:
                logger.warning("External LLM call failed, falling back to deterministic mode: %s", exc)
                fallback_text = self._deterministic_synthesis(user_prompt, evidence_snippets or [])
                return LLMResult(
                    text=fallback_text,
                    provider="deterministic_demo_fallback",
                    model="deterministic-evidence-synthesizer-v1",
                    is_demo_mode=True,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                    error=str(exc),
                )

        if mode == "local_hf":
            try:
                text = self._call_local_hf(system_prompt=system_prompt, user_prompt=user_prompt, max_tokens=max_tokens)
                return LLMResult(
                    text=text,
                    provider="local_hf",
                    model=self.settings.LLM_MODEL,
                    is_demo_mode=False,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            except Exception as exc:
                logger.warning("Local HF generation unavailable (%s), using deterministic synthesizer.", exc)

        text = self._deterministic_synthesis(user_prompt, evidence_snippets or [])
        return LLMResult(
            text=text,
            provider="deterministic_demo",
            model="deterministic-evidence-synthesizer-v1",
            is_demo_mode=True,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    def _call_openai_compatible(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        base = self.settings.LLM_API_BASE.rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.LLM_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.LLM_MODEL,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.settings.LLM_TIMEOUT_SECONDS) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices", [])

            if not choices:
                raise ValueError(f"Gemini returned no choices: {data}")
            message = choices[0].get("message", {})
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            raise ValueError(f"Gemini returned an empty response: {data}")

    def _call_local_hf(self, *, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        from transformers import pipeline  # type: ignore

        pipe = pipeline("text-generation", model=self.settings.LLM_MODEL)
        prompt = f"{system_prompt}\n\n{user_prompt}\n\nResponse:"
        out = pipe(prompt, max_new_tokens=min(max_tokens, 256), do_sample=False)
        generated = out[0]["generated_text"]
        return generated[len(prompt):].strip() or generated.strip()

    @staticmethod
    def _deterministic_synthesis(user_prompt: str, evidence_snippets: List[str]) -> str:
        if not evidence_snippets:
            return (
                "Insufficient evidence was retrieved from the indexed knowledge base to answer "
                "this request reliably."
            )
        joined = " ".join(s.strip() for s in evidence_snippets[:3] if s.strip())
        return joined[:1200]
