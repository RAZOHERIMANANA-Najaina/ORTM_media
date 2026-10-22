"""Client REST Gemini isolé : timeouts, retries et parsing de transport."""

from __future__ import annotations

import time
from typing import Any

import requests

from core.config import Settings, gemini_api_url_for_model
from services.ia.exceptions import (
    GeminiConfigurationError,
    GeminiHTTPError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiRetryableError,
    GeminiServerError,
    GeminiTimeoutError,
)
from services.ia.prompt_builder import SYSTEM_INSTRUCTION


RETRYABLE_HTTP_STATUS = {429, 500, 502, 503}


class GeminiClient:
    """Aucun autre module métier ne doit appeler directement ``requests.post``."""

    def __init__(self, settings: Settings, sleeper=time.sleep):
        self.settings = settings
        self._sleeper = sleeper

    @property
    def api_url(self) -> str:
        return self.settings.gemini_api_url or gemini_api_url_for_model(self.settings.llm_model_name)

    def generate(self, prompt: str) -> str:
        """Appel Gemini legacy : réponse chat standard {reply, media_ids}."""
        return self.generate_structured(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.llm_max_output_tokens,
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "reply": {"type": "STRING"},
                    "media_ids": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                },
                "required": ["reply", "media_ids"],
            },
        )

    def generate_structured(
        self,
        *,
        prompt: str,
        system_instruction: str,
        temperature: float,
        max_output_tokens: int,
        response_schema: dict[str, Any],
    ) -> str:
        """Appel Gemini générique : schema JSON + température variables."""
        if not self.settings.gemini_api_key:
            raise GeminiConfigurationError("GEMINI_API_KEY est absente.")
        if not prompt or not prompt.strip():
            raise GeminiResponseError("Le prompt Gemini est vide.")

        payload = self._payload(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_schema=response_schema,
        )
        last_error: Exception | None = None
        attempts = self.settings.gemini_max_retries + 1

        for attempt in range(attempts):
            try:
                response = requests.post(
                    self.api_url,
                    params={"key": self.settings.gemini_api_key or ""},
                    json=payload,
                    timeout=(
                        self.settings.gemini_connect_timeout_seconds,
                        self.settings.gemini_read_timeout_seconds,
                    ),
                )
                status_code = getattr(response, "status_code", None)
                if status_code == 429:
                    raise GeminiRateLimitError("Gemini a retourné HTTP 429.")
                if status_code in RETRYABLE_HTTP_STATUS:
                    raise GeminiServerError(f"Gemini a retourné HTTP {status_code}.")
                if status_code is not None and status_code >= 400:
                    raise GeminiHTTPError(int(status_code))
                response.raise_for_status()
                try:
                    response_data = response.json()
                except ValueError as exc:
                    raise GeminiResponseError("Gemini a retourné un JSON HTTP invalide.") from exc
                return self._extract_text(response_data)
            except GeminiRetryableError as exc:
                last_error = exc
            except requests.Timeout as exc:
                last_error = GeminiTimeoutError("Le délai Gemini est dépassé.")
            except requests.ConnectionError as exc:
                last_error = GeminiRetryableError("Erreur réseau temporaire Gemini.")
            except requests.HTTPError as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code == 429:
                    last_error = GeminiRateLimitError("Gemini a retourné HTTP 429.")
                elif status_code in RETRYABLE_HTTP_STATUS:
                    last_error = GeminiServerError(f"Gemini a retourné HTTP {status_code}.")
                else:
                    raise GeminiHTTPError(int(status_code or 0)) from exc
            except requests.RequestException as exc:
                raise GeminiResponseError("Échec de transport Gemini.") from exc

            if attempt >= attempts - 1:
                break
            self._sleeper(self.settings.gemini_retry_backoff_seconds * (2**attempt))

        raise last_error or GeminiResponseError("Gemini est indisponible.")

    def _payload(
        self,
        *,
        prompt: str,
        system_instruction: str,
        temperature: float,
        max_output_tokens: int,
        response_schema: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        if not isinstance(data, dict):
            raise GeminiResponseError("Gemini a retourné une structure JSON invalide.")
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiResponseError("Gemini n'a retourné aucun candidat.")
        candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = candidate.get("content", {}).get("parts", [])
        if not isinstance(parts, list):
            raise GeminiResponseError("Gemini a retourné des parties de réponse invalides.")
        text = "".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        ).strip()
        if not text:
            raise GeminiResponseError("Gemini a retourné une réponse vide.")
        return text

