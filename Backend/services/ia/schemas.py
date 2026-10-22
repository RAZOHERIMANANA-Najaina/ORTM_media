"""Contrats internes, stricts et indépendants du transport FastAPI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssistantIntent(str, Enum):
    GREETING = "GREETING"
    LANGUAGE_SWITCH = "LANGUAGE_SWITCH"
    SMALL_TALK = "SMALL_TALK"
    GOODBYE = "GOODBYE"
    HELP = "HELP"
    PRESENTATION = "PRESENTATION"
    THANKS = "THANKS"
    PACK_PRICE = "PACK_PRICE"
    WALLET_BALANCE = "WALLET_BALANCE"
    ORTM_INFORMATION = "ORTM_INFORMATION"
    CREDIT_INFORMATION = "CREDIT_INFORMATION"
    PROMOTION = "PROMOTION"
    FREE_VS_PAID = "FREE_VS_PAID"
    SEARCH_MEDIA = "SEARCH_MEDIA"
    SEARCH_VIDEO = "SEARCH_VIDEO"
    SEARCH_AUDIO = "SEARCH_AUDIO"
    SEARCH_IMAGE = "SEARCH_IMAGE"
    SEARCH_DOCUMENT = "SEARCH_DOCUMENT"
    SEARCH_REPORT = "SEARCH_REPORT"
    SEARCH_PROGRAM = "SEARCH_PROGRAM"
    SEARCH_MUSIC = "SEARCH_MUSIC"
    SEARCH_ARTIST = "SEARCH_ARTIST"
    MEDIA_INFORMATION = "MEDIA_INFORMATION"
    MEDIA_METADATA = "MEDIA_METADATA"
    MEDIA_RIGHTS = "MEDIA_RIGHTS"
    MEDIA_PRICE = "MEDIA_PRICE"
    COUNT_MEDIA = "COUNT_MEDIA"
    STATISTICS = "STATISTICS"
    MEDIA_SUMMARY = "MEDIA_SUMMARY"
    UNKNOWN = "UNKNOWN"


class ToolName(str, Enum):
    """Catalogue d'outils que l'Agent peut appeler sur PostgreSQL."""

    SEARCH_MEDIA = "search_media"
    GET_MEDIA_DETAILS = "get_media_details"
    GET_CREDIT_PACKS = "get_credit_packs"
    GET_PAYMENT_METHODS = "get_payment_methods"
    GET_WALLET_BALANCE = "get_wallet_balance"
    GET_STATISTICS = "get_statistics"
    GET_ORTM_KNOWLEDGE = "get_ortm_knowledge"
    GET_HELP_TOPICS = "get_help_topics"


@dataclass
class ToolCall:
    """Appel d'outil décidé par le ToolRouter (LLM structuré)."""

    name: ToolName
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """Résultat d'un outil, prêt à être injecté dans VERIFIED_TOOL_RESULTS."""

    tool_name: ToolName
    success: bool
    data: Any = None
    anchors: list[str] = field(default_factory=list)
    error: Optional[str] = None


class AssistantOutput(BaseModel):
    """Sortie Gemini : validée avant toute règle métier."""

    model_config = ConfigDict(extra="forbid", strict=True)

    reply: str = Field(min_length=1, max_length=2500)
    media_ids: list[int] = Field(default_factory=list, max_length=5)

    @field_validator("reply")
    @classmethod
    def reply_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La réponse ne peut pas être vide.")
        return cleaned


class ToolRouterOutput(BaseModel):
    """Sortie structurée du ToolRouter : plan d'actions à exécuter."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tool_calls: list[ToolCall] = Field(default_factory=list)
    respond_directly: bool = False
    direct_reply: Optional[str] = Field(default=None, max_length=2500)


@dataclass(frozen=True)
class ContexteMedia:
    id: int
    titre: str
    categorie: Optional[str]
    type_media: str
    duree_secondes: int
    snippet: str
    relevance_percent: int = 0


@dataclass
class ReponseAssistant:
    reply: str
    media_ids: list[int]
    source: str = "llm"
    language: str = "fr"
    intent: str = AssistantIntent.UNKNOWN.value
    confidence: float = 0.0
    request_id: Optional[str] = None
    latency_ms: Optional[int] = None
    erreur: Optional[str] = None
    error_code: Optional[str] = None

