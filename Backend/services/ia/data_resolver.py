"""Résolution déterministe des données métier avant toute génération LLM."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

import models
from services.ia.intent_detector import detecter_intent
from services.ia.language_detector import normaliser_texte
from services.ia.schemas import AssistantIntent, ToolCall, ToolName, ToolResult
from services.ia.tool_executor import (
    execute_tool_calls,
    format_tool_results_for_anchoring,
)


_KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parents[2] / "docs" / "ortm_knowledge.json"


@dataclass(frozen=True)
class ResolvedBusinessData:
    """Faits lus depuis une source autorisée et réponse sûre de repli."""

    intent: str
    facts: dict[str, Any]
    fallback_reply: str
    anchors: tuple[str, ...] = ()
    clarification: bool = False

    @property
    def prompt_context(self) -> str:
        return json.dumps(
            {
                "source": "backend_verified",
                "intent": self.intent,
                "facts": self.facts,
                "instruction": (
                    "Réponds uniquement à partir de ces faits vérifiés. "
                    "N'ajoute aucune valeur, date, droit, disponibilité, URL ou statistique."
                ),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def _format_ariary(value: int) -> str:
    return f"{int(value):,}".replace(",", " ") + " Ar"


def _messages(language: str) -> dict[str, str]:
    messages = {
        "mg": {
            "login": "Mila miditra ao amin'ny kaontinao ianao raha hijery ny sisa amin'ny crédit-nao.",
            "no_wallet": "Tsy mbola misy portefeuille mifandray amin'ny kaontinao.",
            "wallet": "Ny sisa amin'ny crédit ao amin'ny portefeuille-nao dia {balance} crédit.",
            "choose_pack": "Lazao azafady ny anaran'ilay pack tianao ho fantatra, ohatra: Pack Standard.",
            "inactive_pack": "Tsy nahita pack mavitrika mifanaraka amin'izany aho.",
            "pack": "{name} dia manome {credits} crédit amin'ny {price}.",
            "packs": "Ireto ny packs mavitrika: {packs}.",
            "ortm_missing": "Tsy misy loharano ORTM voamarina azo ampiasaina amin'izao fotoana izao.",
        },
        "en": {
            "login": "Please sign in to view your remaining credit balance.",
            "no_wallet": "No wallet is currently associated with your account.",
            "wallet": "Your current wallet balance is {balance} credits.",
            "choose_pack": "Please specify the pack name, for example: Pack Standard.",
            "inactive_pack": "I could not find an active pack matching that request.",
            "pack": "{name} provides {credits} credits for {price}.",
            "packs": "These active packs are available: {packs}.",
            "ortm_missing": "No verified ORTM knowledge source is currently available.",
        },
        "fr": {
            "login": "Connectez-vous pour consulter le solde de vos crédits.",
            "no_wallet": "Aucun portefeuille n'est actuellement associé à votre compte.",
            "wallet": "Le solde actuel de votre portefeuille est de {balance} crédits.",
            "choose_pack": "Précisez le nom du pack, par exemple : Pack Standard.",
            "inactive_pack": "Je n'ai pas trouvé de pack actif correspondant à cette demande.",
            "pack": "{name} propose {credits} crédits pour {price}.",
            "packs": "Voici les packs actifs : {packs}.",
            "ortm_missing": "Aucune source de connaissance ORTM vérifiée n'est disponible actuellement.",
        },
    }
    return messages.get(language, messages["fr"])


@lru_cache(maxsize=1)
def _knowledge_entries() -> tuple[dict[str, Any], ...]:
    """Charge une base versionnée ; un fichier invalide ne doit pas casser le chat."""
    try:
        data = json.loads(_KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        return tuple(entry for entry in entries if isinstance(entry, dict))
    except (OSError, ValueError, TypeError):
        return ()


def _knowledge_for_ortm() -> dict[str, Any] | None:
    for entry in _knowledge_entries():
        if entry.get("key") == "ortm":
            return entry
    return None


def _matching_packs(db: Session, message: str) -> list[models.CreditPack]:
    packs = (
        db.query(models.CreditPack)
        .filter(models.CreditPack.est_actif.is_(True))
        .order_by(models.CreditPack.ordre_affichage, models.CreditPack.prix_ariary)
        .all()
    )
    normalized_message = normaliser_texte(message)
    matches: list[models.CreditPack] = []
    for pack in packs:
        name = normaliser_texte(pack.nom)
        name_words = [word for word in re.findall(r"[a-z0-9]+", name) if word != "pack"]
        if name in normalized_message or (name_words and all(word in normalized_message for word in name_words)):
            matches.append(pack)
    return matches


def _pack_facts(pack: models.CreditPack) -> dict[str, Any]:
    return {
        "id": pack.id,
        "name": pack.nom,
        "credits": int(pack.credits),
        "price_ariary": int(pack.prix_ariary),
        "active": bool(pack.est_actif),
    }


def _build_from_tool_results(
    tool_results: list[ToolResult],
    resolved_intent: AssistantIntent,
) -> ResolvedBusinessData | None:
    """Construit une ResolvedBusinessData à partir de ToolResults.

    Le bloc prompt_context contient un JSON des tool results vérifiés.
    Le fallback_reply est un texte structuré auto-généré à partir des résultats.
    """
    if not tool_results:
        return None
    blob, anchors_list, media_ids = format_tool_results_for_anchoring(tool_results)
    if not blob:
        return None

    # Construire un fallback_reply lisible à partir des ToolResults (cas échec LLM)
    parts: list[str] = []
    for r in tool_results:
        if not r.success or r.error:
            err = r.error or "Résultat indisponible."
            parts.append(f"- {r.tool_name.value} : {err}")
            continue
        if r.tool_name == ToolName.GET_CREDIT_PACKS and isinstance(r.data, dict):
            rows = r.data.get("items") or []
            if rows:
                parts.append("Voici les packs de crédits disponibles :")
                for row in rows:
                    parts.append(
                        f"  • {row.get('nom')} : {row.get('credits')} crédits pour "
                        f"{_format_ariary(int(row.get('prix_ariary') or 0))}."
                    )
                parts.append(
                    "Les paiements s'effectuent par MVola, Orange Money, Airtel Money ou virement bancaire (BNI/BFV)."
                )
        elif r.tool_name == ToolName.GET_PAYMENT_METHODS and isinstance(r.data, dict):
            rows = r.data.get("items") or []
            if rows:
                parts.append("Moyens de paiement acceptés :")
                for row in rows:
                    parts.append(
                        f"  • {row.get('nom')} ({row.get('type_methode')}) : Compte {row.get('numero_compte')}, "
                        f"titulaire {row.get('nom_titulaire')}."
                    )
        elif r.tool_name == ToolName.GET_WALLET_BALANCE and isinstance(r.data, dict):
            if r.data.get("connecte"):
                parts.append(
                    f"Solde du portefeuille : {r.data.get('solde')} crédits."
                )
                txs = r.data.get("transactions") or []
                if txs:
                    parts.append(f"{len(txs)} opération(s) récente(s).")
            else:
                parts.append(
                    "Connectez-vous pour consulter votre portefeuille et recharger vos crédits."
                )
        elif r.tool_name == ToolName.GET_STATISTICS and isinstance(r.data, dict):
            parts.append(
                f"Statistiques publiques : {r.data.get('total_medias')} médias, "
                f"{r.data.get('total_vues')} vues, {r.data.get('total_telechargements')} téléchargements."
            )
        elif r.tool_name == ToolName.GET_MEDIA_DETAILS and isinstance(r.data, dict):
            rows = r.data.get("items") or []
            if rows:
                parts.append(f"{len(rows)} média(s) demandé(s) :")
                for row in rows:
                    acc = "Gratuit" if str(row.get("type_acces") or "").upper() == "GRATUIT" else f"{row.get('prix_credits')} crédits"
                    parts.append(
                        f"  • #{row.get('id')} {row.get('titre')} ({row.get('type_media')}, "
                        f"{row.get('categorie') or '—'}) : {acc}."
                    )
        elif r.tool_name == ToolName.SEARCH_MEDIA and isinstance(r.data, dict):
            rows = r.data.get("items") or []
            if rows:
                parts.append(f"{len(rows)} résultat(s) de recherche :")
                for row in rows[:5]:
                    parts.append(
                        f"  • #{row.get('id')} {row.get('titre')} ({row.get('type_media')}, "
                        f"{row.get('vues')} vues)."
                    )
        elif r.tool_name == ToolName.GET_ORTM_KNOWLEDGE and isinstance(r.data, dict):
            # IMPORTANT : ne formatter les connaissances ORTM QUE si l'intention
            # est réellement institutionnelle. Sinon, GET_ORTM_KNOWLEDGE ajoute
            # un bloc parasite "Informations sur l'ORTM : Source ORTM." sur des
            # questions d'inscription, de crédits, etc. — ce qui pollue la réponse.
            institutionnelles = {
                AssistantIntent.ORTM_INFORMATION,
                AssistantIntent.PRESENTATION,
                AssistantIntent.HELP,
            }
            est_institutionnel = (
                resolved_intent in institutionnelles
                or (
                    resolved_intent == AssistantIntent.UNKNOWN
                    and not any(
                        other_r.success and other_r.tool_name
                        in {
                            ToolName.GET_CREDIT_PACKS,
                            ToolName.GET_PAYMENT_METHODS,
                            ToolName.GET_WALLET_BALANCE,
                            ToolName.SEARCH_MEDIA,
                            ToolName.GET_MEDIA_DETAILS,
                            ToolName.GET_STATISTICS,
                        }
                        for other_r in tool_results
                    )
                )
            )
            items = r.data.get("items") or []
            if items and est_institutionnel:
                parts.append("Informations sur l'ORTM :")
                for it in items[:3]:
                    if isinstance(it, dict):
                        title = it.get("title") or it.get("key") or "Source ORTM"
                        faits = it.get("facts") or []
                        if faits:
                            premier_fait = faits[0] if isinstance(faits[0], str) else str(faits[0])
                            parts.append(f"  • {title} : {premier_fait[:240]}")
                        else:
                            parts.append(f"  • {title}.")
        elif r.tool_name == ToolName.GET_HELP_TOPICS and isinstance(r.data, dict):
            texte = r.data.get("texte")
            rubriques = r.data.get("rubriques")
            if texte:
                parts.append(str(texte))
            elif rubriques:
                parts.append("Rubriques d'aide disponibles : " + ", ".join(rubriques))
            else:
                parts.append("Rubriques introuvables.")

    fallback_reply = "\n".join(parts).strip()
    if not fallback_reply:
        # Cas : outils exécutés mais rien d'intéressant à formater
        # (ex: search_media a trouvé 0 items, packs vides...).
        # On NE RETOURNE PAS le JSON brut blob → on utilise un message
        # contextuel selon l'intention, ou vide pour remonter au routeur.
        if resolved_intent in {
            AssistantIntent.SEARCH_MEDIA,
            AssistantIntent.SEARCH_VIDEO,
            AssistantIntent.SEARCH_AUDIO,
            AssistantIntent.SEARCH_IMAGE,
            AssistantIntent.SEARCH_DOCUMENT,
            AssistantIntent.SEARCH_REPORT,
            AssistantIntent.SEARCH_PROGRAM,
            AssistantIntent.SEARCH_MUSIC,
            AssistantIntent.SEARCH_ARTIST,
            AssistantIntent.MEDIA_INFORMATION,
            AssistantIntent.MEDIA_METADATA,
            AssistantIntent.MEDIA_PRICE,
            AssistantIntent.MEDIA_RIGHTS,
            AssistantIntent.MEDIA_SUMMARY,
        }:
            # Recherche vide → réponse empty pour laisser le routeur
            # utiliser son propre moteur (TF-IDF + SQL LIKE) qui est
            # plus robuste pour les cas limites.
            fallback_reply = ""
        elif resolved_intent == AssistantIntent.ORTM_INFORMATION:
            fallback_reply = (
                "Les informations institutionnelles à jour sur l'ORTM sont "
                "disponibles dans la rubrique \"À propos\" de l'application."
            )
        elif resolved_intent == AssistantIntent.PRESENTATION:
            fallback_reply = (
                "Mada-DAM est la plateforme de diffusion des archives "
                "numériques de l'ORTM (Office de Radio et Télévision de "
                "Madagascar). Je peux vous aider à chercher un reportage, "
                "une émission, un concert, à connaître les tarifs des "
                "crédits ou bien à recharger votre portefeuille."
            )
        elif resolved_intent == AssistantIntent.HELP:
            fallback_reply = (
                "Je peux vous aider à :\n"
                "  • Chercher des médias (vidéos, audios, photos, documents, reportages, émissions, concerts)\n"
                "  • Connaître les tarifs des crédits et les moyens de paiement\n"
                "  • Consulter votre portefeuille et votre solde\n"
                "  • Répondre à vos questions sur l'ORTM et les droits d'accès\n"
                "\nComment puis-je vous aider aujourd'hui ?"
            )
        elif resolved_intent == AssistantIntent.COUNT_MEDIA or resolved_intent == AssistantIntent.STATISTICS:
            fallback_reply = "Les statistiques publiques seront disponibles très bientôt."
        elif resolved_intent == AssistantIntent.PROMOTION:
            fallback_reply = (
                "Aucune promotion spéciale, aucun rabais ni code de réduction "
                "ne sont actuellement en cours sur le portail Mada-DAM.\n"
                "Les tarifs officiels en vigueur sont ceux des packs affichés "
                "dans la rubrique « Crédits » (Packs Découverte, Standard, "
                "Premium, Pro Archive). Pour toute offre exceptionnelle "
                "éventuelle, consultez la page d'accueil du portail."
            )
        elif resolved_intent == AssistantIntent.FREE_VS_PAID:
            fallback_reply = (
                "Le portail Mada-DAM fonctionne selon un modèle mixte :\n"
                "  • Une partie des médias est **entièrement gratuite** et "
                "accessible à tous, sans crédit ni même inscription.\n"
                "  • Certains contenus premium (archives exclusives, grands "
                "reportages, documentaires rares ou récents) sont **étiquetés "
                "payants** et nécessitent un petit nombre de crédits.\n\n"
                "L'étiquette exacte — « Gratuit » ou « N crédits » — est "
                "toujours clairement indiquée sur la fiche de chaque média, "
                "avant toute action.\n"
                "Il n'y a pas d'abonnement mensuel : les crédits se "
                "consomment **uniquement au clic** sur un média payant, et "
                "vous conservez l'accès à ce contenu **à vie** sur votre compte."
            )
        else:
            # Cas générique (UNKNOWN notamment) : rien de pertinent →
            # on retourne vide pour que le routeur essaye d'autres chemins.
            fallback_reply = ""
    facts_dict: dict[str, Any] = {
        "tool_results": [
            {"tool": r.tool_name.value, "success": r.success, "data": r.data, "error": r.error}
            for r in tool_results
        ],
    }
    return ResolvedBusinessData(
        intent=resolved_intent.value,
        facts=facts_dict,
        fallback_reply=fallback_reply,
        anchors=tuple(anchors_list),
    )


def resolve_business_data(
    db: Session,
    message: str,
    *,
    current_user: models.Utilisateur | None,
    language: str,
    intent: AssistantIntent | None = None,
) -> ResolvedBusinessData | None:
    """Choisit une source autorisée sans jamais lire les données d'un tiers."""
    resolved_intent = intent or detecter_intent(message)
    text = _messages(language)

    # ── Délégation UNIFIÉE au ToolExecutor (DRY : 0 SQL dupliqué) ─────
    # Tous ces cas utilisent les mêmes outils que l'orchestrateur.
    # On récupère le nom_pack précis si l'utilisateur a mentionné un pack.
    pack_params: dict[str, Any] = {}
    pack_matches = _matching_packs(db, message)
    if len(pack_matches) == 1 and resolved_intent in {AssistantIntent.PACK_PRICE}:
        pack_params = {"nom_pack": pack_matches[0].nom}

    delegation_map: dict[AssistantIntent, list[ToolCall]] = {
        AssistantIntent.WALLET_BALANCE: [
            ToolCall(name=ToolName.GET_WALLET_BALANCE, params={}),
            ToolCall(name=ToolName.GET_CREDIT_PACKS, params={}),
        ],
        AssistantIntent.PACK_PRICE: [
            ToolCall(name=ToolName.GET_CREDIT_PACKS, params=pack_params),
            ToolCall(name=ToolName.GET_PAYMENT_METHODS, params={}),
        ],
        AssistantIntent.CREDIT_INFORMATION: [
            ToolCall(name=ToolName.GET_CREDIT_PACKS, params={}),
            ToolCall(name=ToolName.GET_PAYMENT_METHODS, params={}),
            ToolCall(name=ToolName.GET_WALLET_BALANCE, params={}),
        ],
        AssistantIntent.FREE_VS_PAID: [
            ToolCall(name=ToolName.GET_CREDIT_PACKS, params={}),
            ToolCall(name=ToolName.GET_ORTM_KNOWLEDGE, params={}),
        ],
        AssistantIntent.PROMOTION: [
            ToolCall(name=ToolName.GET_CREDIT_PACKS, params={}),
            ToolCall(name=ToolName.GET_ORTM_KNOWLEDGE, params={}),
        ],
    }
    if resolved_intent in delegation_map:
        calls = delegation_map[resolved_intent]
        results = execute_tool_calls(db, calls, current_user=current_user)
        built = _build_from_tool_results(results, resolved_intent)
        if built is not None:
            # Cas particulier : clarification demandée (PACK_PRICE avec pack ambigu, WALLET non connecté)
            if resolved_intent == AssistantIntent.PACK_PRICE and (
                len(pack_matches) > 1
            ):
                return replace(
                    built,
                    clarification=True,
                    fallback_reply=text["choose_pack"],
                )
            if resolved_intent == AssistantIntent.WALLET_BALANCE and current_user is None:
                return replace(
                    built,
                    clarification=True,
                    fallback_reply=text["login"],
                )
            return built

    if resolved_intent == AssistantIntent.ORTM_INFORMATION:
        entry = _knowledge_for_ortm()
        if entry is None:
            return ResolvedBusinessData(resolved_intent.value, {}, text["ortm_missing"])
        facts = {
            "title": entry.get("title"),
            "facts": entry.get("facts", []),
            "source": entry.get("source"),
            "source_type": entry.get("source_type"),
        }
        fact_lines = [str(fact) for fact in facts["facts"] if isinstance(fact, str) and fact.strip()]
        if not fact_lines:
            return ResolvedBusinessData(resolved_intent.value, facts, text["ortm_missing"])
        return ResolvedBusinessData(
            resolved_intent.value,
            facts,
            " ".join(fact_lines),
            anchors=tuple(fact_lines),
        )

    # ── Nouveaux cas multi-domaines : délégation au ToolExecutor ─────
    tool_calls_map: dict[AssistantIntent, list[ToolCall]] = {
        AssistantIntent.COUNT_MEDIA: [ToolCall(name=ToolName.GET_STATISTICS, params={"group_by": "total"})],
        AssistantIntent.STATISTICS: [
            ToolCall(name=ToolName.GET_STATISTICS, params={"group_by": "category"}),
            ToolCall(name=ToolName.GET_STATISTICS, params={"group_by": "mediatype"}),
        ],
        AssistantIntent.HELP: [ToolCall(name=ToolName.GET_HELP_TOPICS, params={})],
        AssistantIntent.PRESENTATION: [ToolCall(name=ToolName.GET_ORTM_KNOWLEDGE, params={})],
        AssistantIntent.MEDIA_INFORMATION: [],  # média inconnu sans IDs → search_media ci-dessous
        AssistantIntent.MEDIA_METADATA: [],
        AssistantIntent.MEDIA_PRICE: [],
        AssistantIntent.MEDIA_RIGHTS: [],
        AssistantIntent.MEDIA_SUMMARY: [],
    }

    # Pour MEDIA_* sans IDs ciblés → lancer une recherche large
    if resolved_intent in {
        AssistantIntent.MEDIA_INFORMATION,
        AssistantIntent.MEDIA_METADATA,
        AssistantIntent.MEDIA_PRICE,
        AssistantIntent.MEDIA_RIGHTS,
        AssistantIntent.MEDIA_SUMMARY,
    }:
        calls = [ToolCall(name=ToolName.SEARCH_MEDIA, params={"query": message, "limit": 5})]
    else:
        calls = tool_calls_map.get(resolved_intent) or None

    if calls:
        results = execute_tool_calls(db, calls, current_user=current_user)
        built = _build_from_tool_results(results, resolved_intent)
        if built is not None:
            return built

    return None


def llm_reply_is_anchored(reply: str, resolution: ResolvedBusinessData) -> bool:
    """Refuse une formulation LLM qui invente des faits métier.

    Stratégie :
    - Exige qu'au moins 1 ancre (texte ou chiffre clé) soit présente.
    - Tous les chiffres significatifs (> 5) dans la réponse doivent exister
      dans les ancres vérifiées.
    - Les nombres formatés avec espaces (ex: « 5 000 ») sont compactés avant
      comparaison pour éviter les faux négatifs.
    """
    if not reply or not reply.strip():
        return False

    def _compact_numbers(text: str) -> str:
        """Compacte les groupes de chiffres séparés par des espaces : '5 000' → '5000'."""
        return re.sub(r"(\d)\s+(\d)", r"\1\2", text)

    compact_reply = re.sub(r"[^a-z0-9]+", "", normaliser_texte(_compact_numbers(reply)))
    normalized_anchors = [
        re.sub(r"[^a-z0-9]+", "", normaliser_texte(_compact_numbers(str(anchor))))
        for anchor in resolution.anchors
        if anchor and str(anchor).strip() and len(re.sub(r"[^a-z0-9]+", "", normaliser_texte(str(anchor)))) > 1
    ]

    if not normalized_anchors:
        # Pas d'ancres = réponse générale, pas de risque d'hallucination vérifiable
        return True

    present_count = sum(1 for a in normalized_anchors if a and a in compact_reply)
    # Au moins 1 ancre clé doit apparaître dans la réponse
    if present_count < 1:
        return False

    # Tous les chiffres significatifs doivent venir des ancres vérifiées
    allowed_numbers = {
        number
        for anchor in resolution.anchors
        for number in re.findall(r"\d+", _compact_numbers(normaliser_texte(str(anchor))))
    }
    reply_numbers = re.findall(r"\d+", _compact_numbers(normaliser_texte(reply)))
    # Ignorer les petits ordinaux/compteurs (1, 2, 3, 4, 5) sauf s'ils sont
    # explicitement dans les ancres (ex: 5 crédits serait dans allowed_numbers)
    chiffres_a_verifier = [n for n in reply_numbers if int(n) > 5 or n in allowed_numbers]
    return all(n in allowed_numbers for n in chiffres_a_verifier)
