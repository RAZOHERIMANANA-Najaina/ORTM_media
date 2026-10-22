"""Erreurs Gemini publiques : elles n'embarquent jamais de secret."""

from __future__ import annotations


class GeminiError(RuntimeError):
    pass


class GeminiRetryableError(GeminiError):
    pass


class GeminiConfigurationError(GeminiError):
    pass


class GeminiTimeoutError(GeminiRetryableError):
    pass


class GeminiRateLimitError(GeminiRetryableError):
    pass


class GeminiServerError(GeminiRetryableError):
    pass


class GeminiHTTPError(GeminiError):
    def __init__(self, status_code: int):
        super().__init__(f"Gemini a retourné HTTP {status_code}.")
        self.status_code = status_code


class GeminiResponseError(GeminiError):
    pass
