"""Tool Router : Gemini décide quelles données aller chercher en BDD.

Deuxième passe LLM (température 0.0 = 0 créativité) :
- Input : question + historique
- Output : liste structurée de `ToolCall` à exécuter, ou bien ordre de répondre
  directement (small talk, au revoir).
Garantit :
- 0 hallucination sur le choix des outils (schema JSON forcé)
- Parser robuste : fallback "aucun outil" en cas d'erreur
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Any

from core.config import Settings
from services.ia.exceptions import (
    GeminiConfigurationError,
    GeminiError,
)
from services.ia.gemini_client import GeminiClient
from services.ia.schemas import (
    ToolCall,
    ToolName,
    ToolRouterOutput,
)

log = logging.getLogger(__name__)


_TOOL_ROUTER_SYSTEM = """Tu es le ROUTER d'outils de l'assistant Mada-DAM (ORTM Madagascar).
TON RÔLE UNIQUE : décider quels outils de base de données appeler pour répondre à
la question du visiteur. Tu NE PRODUIS PAS DE RÉPONSE FINALE (sauf cas petit
small talk). Tu PRODUIS UN PLAN d'appels d'outils.

═══════════════════════════════════════════════════════════════
RÈGLES IMPÉRATIVES — AUCUNE EXCEPTION
═══════════════════════════════════════════════════════════════
1. Lis attentivement la QUESTION et l'HISTORIQUE DE CONVERSATION (surtout les
   dernières questions) pour détecter les reformulations, les plaintes, les
   questions de suivi. Exemple : « et aussi les tarifs » → c'est une SUITE
   d'une question crédits précédente : APPELLE get_credit_packs + get_payment_methods.

2. RÈGLE LA PLUS IMPORTANTE : POUR TOUTE QUESTION MÊME LÉGÈREMENT MÉTIER,
   TU APPELLES LES OUTILS. Tu ne fais JAMAIS respond_directly=true si la
   question touche de près ou de loin à :
   - prix, tarif, coût, combien ça coûte, crédits, packs, forfaits
   - portefeuille, solde, recharger, payer, paiement, MVola, Orange Money
   - nombre de, statistiques, combien de, combien y a-t-il
   - un média, une vidéo, un reportage, une musique, un document, une photo
   - l'ORTM, sa mission, son histoire, ses antennes, ses programmes
   - comment faire, aide, mode d'emploi, comment s'inscrire, comment acheter
   - les droits, la disponibilité, les conditions d'accès
   → DANS TOUS CES CAS : tu mets tool_calls=[...au moins 1 outil pertinent]
      ET respond_directly=false.

3. Choisis UNIQUEMENT parmi les OUTILS LISTÉS CI-DESSOUS. Ne jamais inventer
   d'outil. Ne jamais produire de paramètre hors JSON.

4. respond_directly=true et direct_reply COURT sont AUTORISÉS SEULEMENT si le
   message est du PUR small talk SANS AUCUNE donnée métier :
   ✅ « Merci », « Au revoir », « Bonjour », « Salut »
   ✅ « Ça va », « Très bien, merci »
   ❌ « Les prix svp » → NON (métiers)
   ❌ « Combien de vidéos ? » → NON (statistiques)
   ❌ « Bonjour, puis-je avoir les tarifs ? » → NON (métier présent)
   ❌ « Merci pour les prix » → NON (contenu métier dans l'historique)

5. Si tu as besoin de données, appelle TOUS les outils pertinents d'un coup
   (planification batch). MAX 4 outils par appel.

6. Pour get_wallet_balance : tu n'as pas besoin d'un user_id dans params,
   laisse params={}, l'exécuteur prendra current_user.id.
   ⚠️ APPELLE get_wallet_balance SI LA QUESTION MENTIONNE "mon solde",
   "mes crédits", "mon portefeuille", "combien me reste".

7. Pour search_media : remplis UNIQUEMENT les champs dont tu as besoin. Le
   reste par défaut. Met query=la question entière s'il n'y a pas de meilleur
   mot-clé. Tu ne LAISSES JAMAIS tombé une question de média sans outil.

═══════════════════════════════════════════════════════════════
LISTE DES OUTILS DISPONIBLES (name + params autorisés)

A) Crédits / Paiements / Portefeuille :
- get_credit_packs : params = { "nom_pack"?: string }
    → Retourne la liste des packs de crédits actifs (nom, crédits, prix Ariary,
    description). Si nom_pack est fourni, filtre sur le pack demandé.
    👉 APPELLE-LE DÈS QU'ON PARLE DE : prix, tarifs, packs, crédits, forfait,
       combien coûte, coût, abonnement.
- get_payment_methods : params = {}
    → Retourne les moyens de paiement acceptés (MVola, Orange Money, Airtel
    Money, BNI, BFV, instructions).
    👉 APPELLE-LE DÈS QU'ON PARLE DE : payer, paiement, MVola, Orange Money,
       virement, comment acheter, mode de paiement.
- get_wallet_balance : params = {}
    → Retourne le solde de crédits du portefeuille de l'utilisateur CONNECTÉ
    (et ses transactions récentes). Vide si non connecté.
    👉 APPELLE-LE DÈS QU'ON PARLE DE : solde, portefeuille, mes crédits,
       combien me reste, mon argent.

B) Médias :
- search_media : params = {
    "query"?: string,            # Mots-clés de recherche
    "category"?: string,         # sport | culture | politique | economie | societe | actualite
    "media_type"?: string,       # VIDEO | AUDIO | PHOTO | DOCUMENT
    "sort"?: string,             # recent | popular | views
    "limit"?: number             # 1..15 (défaut 8)
  }
    → Recherche dans les médias VALIDES + PUBLICS.
- get_media_details : params = { "media_ids": number[] }
    → Détails complets d'un média (prix crédits, droits, statut, durée,
    description, catégorie). Limite 5 IDs.

C) Institutionnel + Stats + Aide :
- get_statistics : params = { "group_by"?: string }
    → group_by = "total" (défaut) | "category" | "mediatype"
    → Retourne nombre de médias / vues / téléchargements.
    👉 APPELLE-LE DÈS QU'ON PARLE DE : nombre, statistiques, combien de.
- get_ortm_knowledge : params = {}
    → Base de connaissances officielle ORTM : mission, histoire, direction,
    antennes, programmes phares, contacts.
- get_help_topics : params = { "topic"?: string }
    → Aide contextuelle : "inscription", "achat_credits", "telechargement",
    "favoris", "assistance", etc. Sans topic : liste les rubriques.

═══════════════════════════════════════════════════════════════
FORMAT DE RÉPONSE OBLIGATOIRE (JSON STRICT, sans Markdown) :
{
  "tool_calls": [
    { "name": "get_credit_packs", "params": {} }
  ],
  "respond_directly": false,
  "direct_reply": null
}
- tool_calls : tableau (max 4 éléments). Chaque élément: name (ToolName) + params (objet).
- respond_directly : boolean true SEULEMENT si 100% small talk sans métier (voir règle 4).
- direct_reply : chaîne COURTE si respond_directly=true. Sinon null.
- CHOISIS QU'UNE SEULE OPTION : soit tool_calls non vide ET respond_directly=false,
  soit tool_calls=[] ET respond_directly=true. Jamais les deux.
- EN CAS DE DOUTE SUR LA NÉCESSITÉ D'UN OUTIL : appelle l'outil.
  Mieux vaut 1 outil en trop qu'une réponse sans données."""


_TOOL_ROUTER_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "tool_calls": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {
                        "type": "STRING",
                        "enum": [t.value for t in ToolName],
                    },
                    "params": {
                        "type": "OBJECT",
                        "properties": {
                            "query": {"type": "STRING"},
                            "category": {"type": "STRING"},
                            "media_type": {"type": "STRING"},
                            "sort": {"type": "STRING"},
                            "limit": {"type": "INTEGER"},
                            "media_ids": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                            "nom_pack": {"type": "STRING"},
                            "group_by": {"type": "STRING"},
                            "topic": {"type": "STRING"},
                        },
                    },
                },
                "required": ["name", "params"],
            },
        },
        "respond_directly": {"type": "BOOLEAN"},
        "direct_reply": {"type": "STRING", "nullable": True},
    },
    "required": ["tool_calls", "respond_directly"],
}


def _build_user_prompt(
    user_message: str,
    history: list[dict[str, str]],
    language: str,
) -> str:
    hist_lines = []
    for turn in (history or [])[-6:]:
        role = turn.get("role") or "user"
        content = (turn.get("content") or "").strip().replace("\n", " ")[:600]
        if content:
            hist_lines.append(f"[{role.upper()}] {content}")
    hist_block = "\n".join(hist_lines) if hist_lines else "(Aucun historique)"
    return f"""Langue détectée : {language.upper()}

HISTORIQUE RÉCENT :
{hist_block}

QUESTION ACTUELLE DU VISITEUR :
{user_message}

Produis un JSON ToolRouterOutput valide."""


def plan_tool_calls(
    user_message: str,
    *,
    settings: Settings,
    history: list[dict[str, str]] | None = None,
    language: str = "fr",
    client: GeminiClient | None = None,
) -> ToolRouterOutput:
    """Demande à Gemini de planifier les outils à appeler.

    Garantit un ToolRouterOutput valide même en cas d'erreur LLM (fallback
    "aucun outil, laisser le pipeline avancer").
    """
    if not settings.llm_disponible:
        return ToolRouterOutput(tool_calls=[], respond_directly=False, direct_reply=None)

    fallback = ToolRouterOutput(tool_calls=[], respond_directly=False, direct_reply=None)
    gemini = client or GeminiClient(settings)
    prompt = _build_user_prompt(user_message, history or [], language)

    try:
        raw = gemini.generate_structured(
            prompt=prompt,
            system_instruction=_TOOL_ROUTER_SYSTEM,
            temperature=0.0,
            max_output_tokens=800,
            response_schema=_TOOL_ROUTER_SCHEMA,
        )
    except (GeminiConfigurationError, GeminiError, Exception) as exc:
        log.warning("ToolRouter LLM indisponible, fallback aucun outil. Erreur: %s", exc)
        return fallback

    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        log.warning("ToolRouter JSON invalide de Gemini, fallback. Raw: %s", raw[:200])
        return fallback

    try:
        calls_raw = parsed.get("tool_calls") or []
        calls: list[ToolCall] = []
        for item in calls_raw[:4]:
            if not isinstance(item, dict):
                continue
            try:
                nm = ToolName(item.get("name"))
            except (ValueError, TypeError):
                continue
            params = item.get("params") if isinstance(item.get("params"), dict) else {}
            calls.append(ToolCall(name=nm, params=params))

        direct = bool(parsed.get("respond_directly"))
        reply_val = parsed.get("direct_reply")
        direct_reply = reply_val if isinstance(reply_val, str) and reply_val.strip() else None
        if direct and len(calls) == 0 and direct_reply:
            return ToolRouterOutput(
                tool_calls=[],
                respond_directly=True,
                direct_reply=direct_reply,
            )
        if len(calls) > 0:
            return ToolRouterOutput(tool_calls=calls, respond_directly=False, direct_reply=None)
        return fallback
    except Exception as exc:  # noqa: BLE001
        log.warning("ToolRouter parsing post-Gemini échoué: %s", exc)
        return fallback
