"""Orchestrateur conversationnel : contexte, Gemini, validation et fallback."""

from __future__ import annotations

import time
from typing import Optional

from core.config import Settings, get_settings
from services.ia.context_manager import ContextManager
from services.ia.exceptions import GeminiError
from services.ia.fallback import fallback_local
from services.ia.gemini_client import GeminiClient
from services.ia.intent_detector import detecter_intent
from services.ia.language_detector import detecter_langue, detecter_langue_cible
from services.ia.prompt_builder import construire_prompt
from services.ia.response_validator import valider_sortie_llm
from services.ia.schemas import AssistantIntent, ContexteMedia, ReponseAssistant
from services.ia.security import contient_marqueur_injection, reponse_injection_securisee


def calculer_confiance(medias: list[ContexteMedia], selected_ids: list[int]) -> float:
    """Score backend explicable : pertinence des résultats et sélection validée."""
    if not medias:
        return 0.0
    pertinence = max(media.relevance_percent for media in medias) / 100.0
    couverture = len(selected_ids) / min(5, len(medias))
    return round(min(1.0, 0.75 * pertinence + 0.25 * couverture), 2)


def generer_reponse_assistant(
    user_message: str,
    medias: list[ContexteMedia],
    settings: Optional[Settings] = None,
    *,
    historique: Optional[list[dict[str, str]]] = None,
    contexte_portail: str = "",
    fallback_on_error: bool = True,
    request_id: str | None = None,
    language: str | None = None,
    intent: AssistantIntent | str | None = None,
    gemini_client: GeminiClient | None = None,
) -> ReponseAssistant:
    """Génère une réponse vérifiée ; la disponibilité du chat ne dépend pas du LLM."""
    started = time.perf_counter()
    settings = settings or get_settings()
    message = (user_message or "").strip()
    resolved_intent = intent.value if isinstance(intent, AssistantIntent) else (intent or detecter_intent(message).value)
    resolved_language = language if language in {"fr", "mg", "en"} else detecter_langue(message)
    if resolved_intent == AssistantIntent.LANGUAGE_SWITCH.value:
        resolved_language = detecter_langue_cible(message, resolved_language)

    if not message:
        return ReponseAssistant(
            "Votre message est vide. Posez-moi une question sur les archives ORTM !",
            [], "fallback", resolved_language, resolved_intent, 0.0, request_id, 0,
        )

    if contient_marqueur_injection(message):
        return ReponseAssistant(
            reponse_injection_securisee(resolved_language), [], "fallback", resolved_language,
            AssistantIntent.UNKNOWN.value, 0.0, request_id,
            int((time.perf_counter() - started) * 1000), "Demande non autorisée.", "POLICY_BLOCKED",
        )

    context = ContextManager(settings).build(message, medias, historique, contexte_portail)
    if not settings.llm_disponible:
        response = fallback_local(
            message, context.media, context.portal_context, intent=resolved_intent,
            request_id=request_id, language=resolved_language,
        )
        response.latency_ms = int((time.perf_counter() - started) * 1000)
        return response

    try:
        raw_response = (gemini_client or GeminiClient(settings)).generate(construire_prompt(context))
        reply, media_ids = valider_sortie_llm(raw_response, context.media)
        return ReponseAssistant(
            reply=reply,
            media_ids=media_ids,
            source="llm",
            language=resolved_language,
            intent=resolved_intent,
            confidence=calculer_confiance(context.media, media_ids),
            request_id=request_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    except (GeminiError, ValueError, TypeError, KeyError) as error:
        error_type = type(error).__name__
        if not fallback_on_error:
            return ReponseAssistant(
                "Je suis temporairement indisponible. Merci de réessayer dans quelques instants.",
                [], "fallback", resolved_language, resolved_intent, 0.0, request_id,
                int((time.perf_counter() - started) * 1000), f"Échec Gemini: {error_type}", error_type,
            )
        response = fallback_local(
            message, context.media, context.portal_context, intent=resolved_intent,
            request_id=request_id, language=resolved_language,
        )
        response.erreur = f"Échec Gemini: {error_type}"
        response.error_code = error_type
        response.latency_ms = int((time.perf_counter() - started) * 1000)
        return response
