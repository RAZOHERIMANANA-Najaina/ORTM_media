import os
import secrets
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

# Charge toujours Backend/.env, même si Uvicorn est lancé depuis la racine du projet.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_API_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent"
)


def gemini_api_url_for_model(model: str) -> str:
    """Construit l'URL REST Gemini sans dupliquer le nom de modèle."""
    return GEMINI_API_URL_TEMPLATE.format(model=model.strip())


@dataclass(frozen=True)
class Settings:
    jwt_secret_key: str
    jwt_algorithm: str
    jwt_access_token_expire_minutes: int
    environment: str
    cookie_name: str
    cors_origins: tuple[str, ...]
    gemini_api_key: str | None
    llm_model_name: str
    llm_fallback_only: bool
    llm_temperature: float
    llm_max_output_tokens: int
    # ``None`` signifie : construire l'URL à partir de ``llm_model_name``.
    # Une URL complète reste possible pour les environnements de test/proxy.
    gemini_api_url: str | None = None
    gemini_connect_timeout_seconds: float = 5.0
    gemini_read_timeout_seconds: float = 25.0
    gemini_max_retries: int = 2
    gemini_retry_backoff_seconds: float = 0.5
    ai_max_history_messages: int = 8
    ai_max_media_context: int = 10
    ai_max_snippet_length: int = 400
    ai_max_portal_context_length: int = 4000
    ai_rate_limit_per_minute: int = 20
    ai_metrics_max_samples: int = 1000

    @property
    def secure_cookies(self) -> bool:
        return self.environment.lower() not in {"development", "dev", "local", "test"}

    @property
    def llm_disponible(self) -> bool:
        if self.llm_fallback_only:
            return False
        return bool(self.gemini_api_key) and len(self.gemini_api_key) > 8


@lru_cache
def get_settings() -> Settings:
    environment = os.getenv("APP_ENV", "development")
    secret = os.getenv("JWT_SECRET_KEY")

    if not secret:
        if environment.lower() in {"production", "prod"}:
            raise RuntimeError("JWT_SECRET_KEY doit être défini en production.")
        secret = secrets.token_urlsafe(48)
        warnings.warn(
            "JWT_SECRET_KEY absent : une clé temporaire est utilisée. Les sessions seront invalidées au redémarrage.",
            RuntimeWarning,
            stacklevel=2,
        )

    try:
        expiration = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    except ValueError as exc:
        raise RuntimeError("JWT_ACCESS_TOKEN_EXPIRE_MINUTES doit être un entier.") from exc
    if expiration < 1:
        raise RuntimeError("JWT_ACCESS_TOKEN_EXPIRE_MINUTES doit être supérieur à zéro.")

    try:
        llm_temp = float(os.getenv("GEMINI_TEMPERATURE", os.getenv("LLM_TEMPERATURE", "0.25")))
    except ValueError:
        llm_temp = 0.25

    try:
        llm_max_tokens = int(
            os.getenv("GEMINI_MAX_OUTPUT_TOKENS", os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))
        )
    except ValueError:
        llm_max_tokens = 1024

    def _int_setting(name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except ValueError:
            value = default
        return max(minimum, min(maximum, value))

    def _float_setting(name: str, default: float, minimum: float, maximum: float) -> float:
        try:
            value = float(os.getenv(name, str(default)))
        except ValueError:
            value = default
        return max(minimum, min(maximum, value))

    origins = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:8080,http://localhost:5173,http://localhost:3000,http://127.0.0.1:8080,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )

    return Settings(
        jwt_secret_key=secret,
        jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256"),
        jwt_access_token_expire_minutes=expiration,
        environment=environment,
        cookie_name=os.getenv("JWT_COOKIE_NAME", "mada_dam_access_token"),
        cors_origins=origins,
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
        llm_model_name=(
            os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL_NAME", DEFAULT_GEMINI_MODEL)
        ).strip() or DEFAULT_GEMINI_MODEL,
        llm_fallback_only=(os.getenv("LLM_FALLBACK_ONLY", "0")).lower() in {"1", "true", "yes", "on"},
        llm_temperature=max(0.0, min(1.5, llm_temp)),
        llm_max_output_tokens=max(64, min(8192, llm_max_tokens)),
        gemini_api_url=os.getenv("GEMINI_API_URL", "").strip() or None,
        gemini_connect_timeout_seconds=_float_setting("GEMINI_CONNECT_TIMEOUT_SECONDS", 5.0, 0.1, 30.0),
        gemini_read_timeout_seconds=_float_setting(
            "GEMINI_READ_TIMEOUT_SECONDS",
            _float_setting("GEMINI_TIMEOUT_SECONDS", 25.0, 1.0, 120.0),
            1.0,
            120.0,
        ),
        gemini_max_retries=_int_setting("GEMINI_MAX_RETRIES", 2, 0, 5),
        gemini_retry_backoff_seconds=_float_setting("GEMINI_RETRY_BACKOFF_SECONDS", 0.5, 0.0, 10.0),
        ai_max_history_messages=_int_setting("AI_MAX_HISTORY_MESSAGES", 8, 1, 20),
        ai_max_media_context=_int_setting("AI_MAX_MEDIA_CONTEXT", 10, 1, 20),
        ai_max_snippet_length=_int_setting("AI_MAX_SNIPPET_LENGTH", 400, 50, 1000),
        ai_max_portal_context_length=_int_setting("AI_MAX_PORTAL_CONTEXT_LENGTH", 4000, 200, 10000),
        ai_rate_limit_per_minute=_int_setting("AI_RATE_LIMIT_PER_MINUTE", 20, 0, 10000),
        ai_metrics_max_samples=_int_setting("AI_METRICS_MAX_SAMPLES", 1000, 100, 10000),
    )
