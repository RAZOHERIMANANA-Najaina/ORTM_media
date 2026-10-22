"""Fenêtre de contexte bornée pour les appels Gemini."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core.config import Settings
from services.ia.schemas import ContexteMedia
from services.ia.security import nettoyer_texte_non_fiable


@dataclass(frozen=True)
class PromptContext:
    user_request: str
    history: list[dict[str, str]]
    portal_context: str
    media: list[ContexteMedia]


class ContextManager:
    """Applique les limites configurables avant la construction du prompt."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def build(
        self,
        user_message: str,
        media: Iterable[ContexteMedia],
        history: list[dict[str, str]] | None,
        portal_context: str,
    ) -> PromptContext:
        tours: list[dict[str, str]] = []
        for turn in (history or [])[-self.settings.ai_max_history_messages :]:
            role = "user" if turn.get("role") == "user" else "assistant"
            content = nettoyer_texte_non_fiable(turn.get("content"), 1000)
            if content:
                tours.append({"role": role, "content": content})

        medias: list[ContexteMedia] = []
        for item in list(media)[: self.settings.ai_max_media_context]:
            medias.append(
                ContexteMedia(
                    id=int(item.id),
                    titre=nettoyer_texte_non_fiable(item.titre, 300) or "(Sans titre)",
                    categorie=nettoyer_texte_non_fiable(item.categorie, 120) or None,
                    type_media=nettoyer_texte_non_fiable(item.type_media, 50) or "AUTRE",
                    duree_secondes=max(0, int(item.duree_secondes or 0)),
                    snippet=nettoyer_texte_non_fiable(item.snippet, self.settings.ai_max_snippet_length),
                    relevance_percent=max(0, min(100, int(item.relevance_percent or 0))),
                )
            )

        return PromptContext(
            user_request=nettoyer_texte_non_fiable(user_message, 4000),
            history=tours,
            portal_context=nettoyer_texte_non_fiable(
                portal_context, self.settings.ai_max_portal_context_length
            ),
            media=medias,
        )
