from __future__ import annotations

import os
from typing import List, Dict, Any

import requests
from openai import OpenAI

DEFAULT_PROXYAPI_OPENAI_BASE_URL = "https://api.proxyapi.ru/openai/v1"


class LLMClient:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
    ) -> None:
        self.provider = provider
        self.model = model

    def _openai_client(self) -> OpenAI:
        raise NotImplementedError

    def _openai_compatible_client(self) -> OpenAI:
        api_key = os.getenv("PROXYAPI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM provider openai_compatible requires PROXYAPI_API_KEY/OPENAI_API_KEY."
            )

        base_url = (
            os.getenv("PROXYAPI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_PROXYAPI_OPENAI_BASE_URL
        )
        return OpenAI(api_key=api_key, base_url=base_url)

    def _llama_cpp_client(self) -> OpenAI:
        base_url = os.getenv("LLAMA_CPP_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "LLM provider llama_cpp requires LLAMA_CPP_BASE_URL (OpenAI-compatible server)."
            )

        # Некоторые openai-compatible llama.cpp servers игнорируют api_key, но клиент требует строку.
        api_key = os.getenv("LLAMA_CPP_API_KEY") or "EMPTY"
        return OpenAI(api_key=api_key, base_url=base_url)

    def generate_answer(
        self,
        *,
        system_prompt: str,
        context: str,
        question: str,
        temperature: float,
        max_tokens: int = 500,
    ) -> str:
        prompt = self._build_prompt(system_prompt=system_prompt, context=context, question=question)

        if self.provider == "openai_compatible":
            client = self._openai_compatible_client()
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "llama_cpp":
            client = self._llama_cpp_client()
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            payload: Dict[str, Any] = {
                "model": self.model,
                "prompt": prompt,
                "temperature": temperature,
                "stream": False,
            }
            r = requests.post(f"{base_url}/api/generate", json=payload, timeout=600)
            r.raise_for_status()
            data = r.json()
            return (data.get("response") or "").strip()

        raise RuntimeError(f"Unsupported llm_provider: {self.provider}")

    def _build_prompt(self, *, system_prompt: str, context: str, question: str) -> str:
        # system_prompt должен влиять на ответ и для openai_compatible, и для Ollama/llama_cpp.
        sys = (system_prompt or "").strip()
        if not sys:
            sys = "Ты - полезный AI-ассистент. Отвечай на русском языке, опираясь на контекст."

        return f"""{sys}

=== КОНТЕКСТ ===
{context}

=== ВОПРОС ===
{question}

=== ОТВЕТ ===
"""

