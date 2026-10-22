"""
Routeur public de l'Assistant conversationnel Mada-DAM (ORTM).

Architecture RAG (Retrieval Augmented Generation) :
  1. Le visiteur envoie `message` en langage naturel.
  2. On catégorise la demande (mots-clés → catégorie, type média).
  3. On récupère UN MAXIMUM de candidats pertinents :
        - TF-IDF avec restriction aux IDs autorisés (public, valide, non supprimé)
        - Fallback SQL LIKE multi-colonnes si TF-IDF non initialisé / zéro résultat
  4. On assemble une liste de ContexteMedia (id, titre, catégorie, type, durée,
     extrait/snippet, score) ordonnée par pertinence.
  5. On appelle `generer_reponse_assistant(...)` du module LLM orchestrator :
        - soit par le vrai LLM (Gemini) avec system prompt institutionnel
        - soit par un fallback local intelligent 100% hors-ligne
  6. La réponse (reply + liste d'IDs recommandés) est validée puis on fabrique
     les cartes de médias finales (`AssistantMediaCard`) en récupérant depuis
     la base pour avoir les URLs miniatures fraîches.

Endpoint : POST /api/v1/client/assistant/chat
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status, UploadFile, File, Form
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import or_, func
from typing import List, Optional

from database import get_db
from core.config import get_settings
import models
import schemas
from services.ia.search_tfidf import search_engine
from dependencies.auth import get_optional_current_user
from services.ia.assistant import generer_reponse_assistant
from services.ia.data_resolver import llm_reply_is_anchored, resolve_business_data
from services.ia.fallback import fallback_local
from services.ia.intent_detector import detecter_intent, extraire_recherche_media
from services.ia.language_detector import detecter_langue, detecter_langue_cible, normaliser_texte
from services.ia.observability import assistant_metrics, log_assistant_event
from services.ia.orchestrator_agent import generer_reponse_agent
from services.ia.rate_limiter import assistant_rate_limiter
from services.ia.schemas import AssistantIntent, ContexteMedia, ReponseAssistant as IaReponseAssistant
from services.ia.security import (
    contient_marqueur_injection,
    reponse_injection_securisee,
    request_id_sain,
)

router = APIRouter(prefix="/api/v1/client/assistant", tags=["Assistant Public"])

MINIMUM_RELEVANCE_PERCENT = 40


# ── Vocabulaires pour filtres et catégorisation ───────────────────────────────

MOTS_CLES_CATEGORIES = {
    "politique": [
        "politique", "gouvernement", "ministre", "président", "president",
        "élection", "election", "loi", "assemblée", "assemblee", "sénat",
        "senat", "décret", "decret", "état", "etat", "parlement",
        "andry rajoelina", "hery rajaonarimampianina", "naina andriantompohavana",
        "ministère", "ministere", "opposition", "campagne électorale",
    ],
    "sport": [
        "sport", "football", "foot", "match", "barea", "équipe", "equipe",
        "club", "championnat", "coupe", "stade", "athlète", "athlete",
        "compétition", "competition", "ligue", "tournoi", "but", "victoire",
        "défaite", "defaite", "score", "champion", "malagasy", "basket",
        "handball", "volley", "tennis", "athletisme", "olympique",
    ],
    "culture": [
        "culture", "musique", "chanson", "hira gasy", "danse", "salegy",
        "tradition", "festival", "spectacle", "art", "artiste", "concert",
        "cinéma", "cinema", "film", "théâtre", "theatre", "pantomime",
        "hiragasy", "mpilalao", "kabar", "fokonolona", "fady", "loharano",
        "biodiversity", "nature", "tourisme", "monument", "patrimoine",
    ],
    "économie": [
        "économie", "economie", "finance", "budget", "commerce", "industrie",
        "entreprise", "société", "societe", "emploi", "chômage", "chomage",
        "prix", "inflation", "développement", "developpement", "projet",
        "infrastructure", "route", "port", "aéroport", "aeroport", "mine",
        "agriculture", "riz", "élevage", "elevage", "pêche", "peche",
        "exportation", "importation", "ariary", "banque", "crédit", "credit",
    ],
    "société": [
        "société", "societe", "santé", "sante", "hôpital", "hopital",
        "médecin", "medecin", "éducation", "education", "école", "ecole",
        "université", "universite", "étudiant", "etudiant", "enseignant",
        "environnement", "climat", "sécurité", "securite", "police",
        "gendarmerie", "justice", "tribunal", "procès", "proces",
        "population", "démographie", "demographie", "migration",
        "famille", "enfant", "femme", "handicap", "solidarité", "solidarite",
    ],
    "actualités": [
        "actualité", "actualite", "actualités", "actualites", "info",
        "news", "journal", "reportage", "direct", "en direct", "direct tv",
        "flash info", "journal télévisé", "journal televise", "jt",
        "dernière minute", "derniere minute", "événement", "evenement",
        "breaking", "exclusif", "enquête", "enquete", "découverte",
        "decouverte", "interview", "témoignage", "temoignage",
    ],
}

MOTS_CLES_TYPES = {
    "VIDEO": ["vidéo", "video", "émission", "emission", "reportage", "journal", "jt", "clip", "film", "documentaire", "interview", "direct", "replay"],
    "AUDIO": ["audio", "podcast", "radio", "émission radio", "musique", "chanson", "interview audio", "mp3"],
    "PHOTO": ["photo", "photographie", "image", "galerie", "album", "illustration"],
    "DOCUMENT": ["document", "pdf", "rapport", "article", "communiqué", "communique", "décret", "decret", "loi", "note", "fiche", "guide"],
}


# ── Fonctions utilitaires internes ────────────────────────────────────────────

def _categoriser_requete(message: str) -> tuple[Optional[str], Optional[str], List[str]]:
    msg_lower = message.lower()
    tokens = [t.strip(".,!?;:()[]\"'") for t in msg_lower.split() if len(t.strip()) > 1]

    categorie_scores: dict[str, int] = {}
    for cat, mots in MOTS_CLES_CATEGORIES.items():
        score = 0
        for m in mots:
            if m in msg_lower:
                score += 2 + len(m) // 6
        if score > 0:
            categorie_scores[cat] = score
    categorie = max(categorie_scores, key=categorie_scores.get) if categorie_scores else None

    type_scores: dict[str, int] = {}
    for tmedia, mots in MOTS_CLES_TYPES.items():
        score = 0
        for m in mots:
            if m in msg_lower:
                score += 2
        if score > 0:
            type_scores[tmedia] = score
    type_media = max(type_scores, key=type_scores.get) if type_scores else None

    return categorie, type_media, tokens


def _media_to_card(m: models.Media) -> schemas.AssistantMediaCard:
    categorie_display = m.categorie
    if not categorie_display and getattr(m, "analyses_ia", None):
        derniere = sorted(m.analyses_ia, key=lambda a: a.id, reverse=True)[0] if m.analyses_ia else None
        if derniere and getattr(derniere, "categorie_editoriale", None):
            categorie_display = derniere.categorie_editoriale

    thumbnail = None
    if m.miniature:
        thumbnail = m.miniature

    return schemas.AssistantMediaCard(
        id=m.id,
        title=m.titre,
        type_media=m.type_media,
        thumbnail_url=thumbnail,
        category=categorie_display,
        duration=m.duree_secondes or 0,
        view_url=f"/{m.id}",
    )


def _extraire_snippet(m: models.Media, snippet_tfidf: Optional[str]) -> str:
    if snippet_tfidf and len(snippet_tfidf.strip()) > 20:
        return snippet_tfidf.strip()
    pieces: list[str] = []
    if m.titre:
        pieces.append(m.titre)
    if m.description:
        pieces.append(m.description)
    if getattr(m, "tags", None):
        pieces.append(m.tags)
    if getattr(m, "analyses_ia", None):
        for a in m.analyses_ia:
            if getattr(a, "transcription_stt", None):
                pieces.append(a.transcription_stt[:300])
                break
    return " — ".join(p for p in pieces if p)[:500]


def _pertinence_lexicale(media: models.Media, query: str) -> int:
    """Score de repli explicable lorsque TF-IDF n'est pas disponible."""
    termes = [term for term in re.findall(r"[a-z0-9]+", normaliser_texte(query)) if len(term) > 1]
    if not termes:
        return 0
    analyses = getattr(media, "analyses_ia", None) or []
    texte = " ".join(
        str(value or "")
        for value in (
            media.titre,
            media.description,
            media.tags,
            media.categorie,
            *(
                field
                for analyse in analyses
                for field in (
                    getattr(analyse, "transcription_stt", ""),
                    getattr(analyse, "tags_auto", ""),
                    getattr(analyse, "categorie_editoriale", ""),
                )
            ),
        )
    )
    texte_normalise = normaliser_texte(texte)
    correspondances = sum(term in texte_normalise for term in set(termes))
    return int(round(100 * correspondances / len(set(termes))))


def _cartes_media_publics(db: Session, media_ids: list[int]) -> list[schemas.AssistantMediaCard]:
    """Relit et revalide les médias juste avant la réponse HTTP.

    Le LLM ne décide jamais de l'accès : même un ID présent dans le contexte est
    supprimé si le média a changé d'état pendant le traitement de la requête.
    """
    ids = list(dict.fromkeys(media_id for media_id in media_ids if isinstance(media_id, int) and media_id > 0))
    if not ids:
        return []
    medias = (
        db.query(models.Media)
        .options(joinedload(models.Media.proprietaire), joinedload(models.Media.analyses_ia))
        .filter(
            models.Media.id.in_(ids),
            models.Media.statut == "VALIDE",
            models.Media.est_public.is_(True),
            models.Media.est_supprime.is_(False),
        )
        .all()
    )
    cards_by_id = {media.id: _media_to_card(media) for media in medias}
    return [cards_by_id[media_id] for media_id in ids if media_id in cards_by_id]


def _repondre_fait_media(
    db: Session,
    contextes: list[ContexteMedia],
    intent: AssistantIntent,
    language: str,
) -> schemas.AssistantChatResponse:
    """Répond aux faits sensibles depuis PostgreSQL, jamais depuis Gemini."""
    cards = _cartes_media_publics(db, [context.id for context in contextes[:3]])
    if not cards:
        messages = {
            "fr": "Je ne dispose pas d'un média public correspondant pour vérifier cette information.",
            "mg": "Tsy manana media ampahibemaso mifanaraka amin'izany aho hanamarinana ity vaovao ity.",
            "en": "I do not have a matching public media item to verify that information.",
        }
        return schemas.AssistantChatResponse(reply_text=messages[language], media_cards=[])

    media_ids = [card.id for card in cards]
    medias = (
        db.query(models.Media)
        .filter(
            models.Media.id.in_(media_ids),
            models.Media.statut == "VALIDE",
            models.Media.est_public.is_(True),
            models.Media.est_supprime.is_(False),
        )
        .all()
    )
    medias_by_id = {media.id: media for media in medias}
    medias_ordonnes = [medias_by_id[media_id] for media_id in media_ids if media_id in medias_by_id]

    lines: list[str] = []
    for media in medias_ordonnes:
        if intent == AssistantIntent.MEDIA_PRICE:
            price = int(media.prix_credits or 0) if media.type_acces == "PAYANT" else 0
            if language == "en":
                access = "paid" if price else "free"
                lines.append(f"{media.titre}: {access} — {price} credit(s).")
            elif language == "mg":
                access = "mila crédit" if price else "maimaim-poana"
                lines.append(f"{media.titre}: {access} — {price} crédit.")
            else:
                access = "payant" if price else "gratuit"
                lines.append(f"{media.titre} : accès {access} — {price} crédit(s).")
        elif intent == AssistantIntent.MEDIA_RIGHTS:
            downloadable = "oui" if media.est_telechargeable else "non"
            if language == "en":
                lines.append(
                    f"{media.titre}: download right {media.droits_telchargement or 'not specified'}; downloadable: {downloadable}."
                )
            elif language == "mg":
                lines.append(
                    f"{media.titre}: zon'ny fampidinana {media.droits_telchargement or 'tsy voalaza'}; azo alaina: {downloadable}."
                )
            else:
                lines.append(
                    f"{media.titre} : droit de téléchargement {media.droits_telchargement or 'non précisé'} ; téléchargeable : {downloadable}."
                )
        else:
            category = media.categorie or "non précisée"
            duration = int(media.duree_secondes or 0)
            lines.append(
                f"{media.titre} — type : {media.type_media}; catégorie : {category}; durée : {duration} s."
            )

    return schemas.AssistantChatResponse(reply_text="\n".join(lines), media_cards=cards)


def _request_id_for(request: Request) -> str:
    return request_id_sain(request.headers.get("x-request-id")) or f"req_{uuid.uuid4().hex}"


def _langue_precedente(history: List[schemas.AssistantConversationTurn]) -> str | None:
    """Retrouve la langue effective d'un échange sans persistance serveur."""
    for turn in reversed(history):
        langue = detecter_langue(turn.content)
        # Une réponse malgache/anglaise possède des marqueurs fiables. Pour le
        # français, le repli sûr suffit si aucun marqueur plus spécifique n'est trouvé.
        if langue in {"mg", "en"}:
            return langue
    return "fr" if history else None


def _rate_limit_identity(request: Request, current_user: Optional[models.Utilisateur]) -> str:
    if current_user:
        return f"user:{current_user.id}"
    # X-Forwarded-For n'est pas utilisé ici sans configuration proxy explicite :
    # un client ne peut donc pas choisir son identité de quota avec un header.
    return f"ip:{request.client.host if request.client else 'unknown'}"


def _finaliser_reponse(
    response: schemas.AssistantChatResponse,
    *,
    request_id: str,
    language: str,
    intent: str,
    source: str,
    confidence: float,
    latency_ms: int,
) -> schemas.AssistantChatResponse:
    response.request_id = request_id
    response.language = language if language in {"fr", "mg", "en"} else "fr"
    response.intent = intent
    response.source = source
    response.confidence = max(0.0, min(1.0, confidence))
    response.latency_ms = max(0, latency_ms)
    return response


def _repondre_avec_donnees_verifiees(
    db: Session,
    user_message: str,
    *,
    current_user: Optional[models.Utilisateur],
    language: str,
    intent: AssistantIntent,
    settings,
    historique: list[dict[str, str]],
    request_id: str,
) -> tuple[schemas.AssistantChatResponse, str] | None:
    """Lit d'abord la source métier puis laisse Gemini uniquement formuler.

    Le rendu SQL sert aussi de repli si Gemini est absent ou s'écarte des
    valeurs obligatoires. Pour CREDIT_INFORMATION, le repli riche de
    ``_repondre_question_credits`` est utilisé (liste complète des packs
    et moyens de paiement), plutôt que la synthèse courte du resolver.
    """
    resolution = resolve_business_data(
        db,
        user_message,
        current_user=current_user,
        language=language,
        intent=intent,
    )
    if resolution is None:
        if intent in {AssistantIntent.CREDIT_INFORMATION, AssistantIntent.PACK_PRICE, AssistantIntent.WALLET_BALANCE}:
            resolution = resolve_business_data(
                db,
                user_message,
                current_user=current_user,
                language=language,
                intent=AssistantIntent.CREDIT_INFORMATION,
            )
            if resolution is None:
                return None
        else:
            return None
    if resolution.clarification:
        return schemas.AssistantChatResponse(reply_text=resolution.fallback_reply, media_cards=[]), "business"

    generated = generer_reponse_assistant(
        user_message=user_message,
        medias=[],
        settings=settings,
        historique=historique,
        contexte_portail=resolution.prompt_context,
        fallback_on_error=True,
        request_id=request_id,
        language=language,
        intent=intent,
    )
    if generated.source == "llm" and llm_reply_is_anchored(generated.reply, resolution):
        reply = generated.reply
        source = "llm"
    else:
        if intent in {AssistantIntent.CREDIT_INFORMATION, AssistantIntent.PACK_PRICE}:
            reply = _repondre_question_credits(db, user_message).reply_text
        else:
            reply = resolution.fallback_reply
        source = "business"
    return schemas.AssistantChatResponse(reply_text=reply, media_cards=[]), source


def _chercher_medias_contextuels(
    db: Session,
    user_message: str,
    *,
    sort: str = "relevance",
    intent: AssistantIntent | None = None,
    minimum_relevance_percent: int = MINIMUM_RELEVANCE_PERCENT,
) -> list[ContexteMedia]:
    """
    Étape 2 du pipeline RAG : récupère les candidats les plus pertinents depuis
    PostgreSQL, en combinant TF-IDF + fallback SQL LIKE + filtres
    catégorie/type si détectés.
    Retourne max 15 ContexteMedia, ordonnés par pertinence.
    """
    categorie, type_media, tokens = _categoriser_requete(user_message)
    type_by_intent = {
        AssistantIntent.SEARCH_REPORT: "VIDEO",
        AssistantIntent.SEARCH_VIDEO: "VIDEO",
        AssistantIntent.SEARCH_AUDIO: "AUDIO",
        AssistantIntent.SEARCH_IMAGE: "PHOTO",
        AssistantIntent.SEARCH_DOCUMENT: "DOCUMENT",
    }
    type_media = type_by_intent.get(intent, type_media)
    tfidf_query = user_message.strip()

    base_query = (
        db.query(models.Media)
        .options(
            joinedload(models.Media.proprietaire),
            joinedload(models.Media.analyses_ia),
        )
        .outerjoin(models.AnalyseIA, models.AnalyseIA.media_id == models.Media.id)
        .filter(
            models.Media.statut == "VALIDE",
            models.Media.est_public.is_(True),
            models.Media.est_supprime.is_(False),
        )
    )

    if type_media:
        base_query = base_query.filter(models.Media.type_media == type_media)

    if categorie:
        cat_lower = categorie
        synonymes = MOTS_CLES_CATEGORIES.get(cat_lower, [cat_lower])
        conditions_cat = [
            func.lower(models.Media.categorie) == cat_lower,
            func.lower(models.AnalyseIA.categorie_editoriale) == cat_lower,
        ]
        for t in synonymes:
            needle = f"%{t}%"
            conditions_cat.append(func.lower(models.Media.titre).like(needle))
            conditions_cat.append(func.lower(models.Media.description).like(needle))
            conditions_cat.append(func.lower(models.Media.tags).like(needle))
            conditions_cat.append(func.lower(models.AnalyseIA.tags_auto).like(needle))
            conditions_cat.append(func.lower(models.AnalyseIA.categorie_editoriale).like(needle))
        base_query = base_query.filter(or_(*conditions_cat)).distinct()

    score_map: dict[int, dict] = {}
    medias_ordonnes: List[models.Media] = []

    if tfidf_query and len(tfidf_query) > 1:
        candidat_ids = {m.id for m in base_query.with_entities(models.Media.id).all()}

        tfidf_results = None
        try:
            if search_engine.est_pret:
                tfidf_results = search_engine.chercher(
                    requete=tfidf_query,
                    limit=30,
                    seuil_min=minimum_relevance_percent / 100,
                    candidats_ids=candidat_ids if candidat_ids else None,
                )
        except Exception as err_tfidf:
            print(f"[Assistant] Erreur TF-IDF (fallback SQL) : {err_tfidf}")
            tfidf_results = None

        if tfidf_results:
            ranked_ids = [r["media_id"] for r in tfidf_results]
            score_map = {r["media_id"]: r for r in tfidf_results}

            db_medias = (
                db.query(models.Media)
                .options(
                    joinedload(models.Media.proprietaire),
                    joinedload(models.Media.analyses_ia),
                )
                .filter(models.Media.id.in_(ranked_ids))
                .all()
            )
            media_by_id = {m.id: m for m in db_medias}
            medias_ordonnes = [media_by_id[mid] for mid in ranked_ids if mid in media_by_id]
        else:
            mots = [t for t in tokens if len(t) > 2] or [tfidf_query.lower()]
            conditions_q = []
            for mot in mots:
                n_mot = f"%{mot}%"
                conditions_q.append(or_(
                    func.lower(models.Media.titre).like(n_mot),
                    func.lower(models.Media.description).like(n_mot),
                    func.lower(models.Media.tags).like(n_mot),
                    func.lower(models.AnalyseIA.transcription_stt).like(n_mot),
                    func.lower(models.AnalyseIA.tags_auto).like(n_mot),
                ))
            fallback = base_query.filter(or_(*conditions_q)).distinct()
            medias_ordonnes = fallback.order_by(models.Media.date_televersement.desc()).limit(15).all()
    else:
        medias_ordonnes = base_query.order_by(models.Media.date_televersement.desc()).limit(8).all()

    if sort == "date_desc":
        medias_ordonnes.sort(
            key=lambda media: (
                media.date_televersement is not None,
                media.date_televersement,
            ),
            reverse=True,
        )

    ctx: list[ContexteMedia] = []
    for m in medias_ordonnes[:15]:
        info_score = score_map.get(m.id, {}) or {}
        relevance = max(
            int(info_score.get("relevance_percent") or 0),
            _pertinence_lexicale(m, tfidf_query),
        )
        snippet = info_score.get("search_excerpt") or None
        categorie_ctx = m.categorie
        if not categorie_ctx and getattr(m, "analyses_ia", None):
            derniere = sorted(m.analyses_ia, key=lambda a: a.id, reverse=True)[0] if m.analyses_ia else None
            if derniere and getattr(derniere, "categorie_editoriale", None):
                categorie_ctx = derniere.categorie_editoriale
        ctx.append(ContexteMedia(
            id=m.id,
            titre=m.titre or "(Sans titre)",
            categorie=categorie_ctx,
            type_media=m.type_media or "AUTRE",
            duree_secondes=m.duree_secondes or 0,
            snippet=_extraire_snippet(m, snippet),
            relevance_percent=relevance,
        ))
    return [
        media for media in ctx
        if media.relevance_percent >= minimum_relevance_percent
    ]


def _construire_contexte_portail(db: Session) -> str:
    """Construit des faits publics, actuels et non sensibles pour le LLM.

    Les prix, packs et moyens de paiement changent dans l'administration. Les
    charger depuis PostgreSQL évite à Gemini de répondre avec des informations
    figées ou inventées lorsqu'un visiteur demande des précisions sur les
    crédits ou les conditions d'accès.
    """
    lignes = [
        "Le portail donne accès à des contenus publics. Certains contenus peuvent "
        "nécessiter des crédits ; le prix exact est affiché sur la fiche du média.",
    ]
    try:
        packs = (
            db.query(models.CreditPack)
            .filter(models.CreditPack.est_actif.is_(True))
            .order_by(models.CreditPack.ordre_affichage, models.CreditPack.prix_ariary)
            .limit(8)
            .all()
        )
        if packs:
            lignes.append("Packs de crédits actifs :")
            lignes.extend(
                f"- {pack.nom} : {pack.credits} crédits pour {pack.prix_ariary:,} Ar"
                + (f" — {pack.description}" if pack.description else "")
                for pack in packs
            )

        moyens = (
            db.query(models.PaymentMethod)
            .filter(models.PaymentMethod.est_actif.is_(True))
            .order_by(models.PaymentMethod.ordre_affichage, models.PaymentMethod.nom)
            .limit(8)
            .all()
        )
        if moyens:
            lignes.append(
                "Moyens de paiement actifs : " + ", ".join(m.nom for m in moyens) + "."
            )
    except Exception as err:
        # Le chat reste disponible même si une table de monétisation est en
        # cours de migration ou temporairement indisponible.
        print(f"[Assistant] Contexte portail indisponible : {err}")

    lignes.append(
        "Ne promets jamais une disponibilité, un tarif ou une condition qui ne "
        "figure pas dans ce contexte ou sur la fiche du média."
    )
    return "\n".join(lignes)


# ── Statistiques & comptage SQL (question_comptage) ───────────────────────────

def _repondre_question_comptage(db: Session, user_message: str) -> schemas.AssistantChatResponse:
    """
    Réponse dédiée aux questions de type « nombre de documents »,
    « combien de vidéos », « statistiques », etc.
    → EXCLUSIVEMENT du texte, ZÉRO carte média.
    """
    from sqlalchemy import func

    msg = user_message.lower()
    norm = msg.replace("ç", "c").replace("é", "e").replace("è", "e") \
              .replace("ê", "e").replace("à", "a").replace("ô", "o") \
              .replace("î", "i").replace("û", "u").replace("â", "a")

    base = db.query(models.Media).filter(
        models.Media.statut == "VALIDE",
        models.Media.est_public.is_(True),
        models.Media.est_supprime.is_(False),
    )

    def _count_par_type(type_media: str) -> int:
        return int(base.filter(models.Media.type_media == type_media).count())

    def _count_tous() -> int:
        return int(base.count())

    total = _count_tous()
    n_video = _count_par_type("VIDEO")
    n_audio = _count_par_type("AUDIO")
    n_photo = _count_par_type("PHOTO")
    n_doc = _count_par_type("DOCUMENT")

    # Top 5 catégories (pour enrichir la réponse si demandé explicitement)
    top_categories: list[tuple[str, int]] = []
    if any(k in norm for k in ["categorie", "category", "thematique", "thematique", "theme", "theme",
                               "type detail", "par categorie", "detaille"]):
        rows = (
            base
            .with_entities(
                func.coalesce(models.Media.categorie, "Sans catégorie"),
                func.count(models.Media.id),
            )
            .group_by(func.coalesce(models.Media.categorie, "Sans catégorie"))
            .order_by(func.count(models.Media.id).desc())
            .limit(5)
            .all()
        )
        top_categories = [(r[0] or "Sans catégorie", int(r[1])) for r in rows]

    # Détection de type demandé pour personnaliser la réponse
    ask_doc = any(k in norm for k in ["document", " pdf ", "rapport", "communique", "communiqué", "loi", "article"])
    ask_video = any(k in norm for k in ["video", "vidéo", "émission", "emission", "reportage", "jt", "journal",
                                         "clip", "film", "interview"])
    ask_audio = any(k in norm for k in ["audio", "radio", "podcast", "musique", "chanson", "mp3", "sonore"])
    ask_photo = any(k in norm for k in ["photo", "photographie", "galerie", "album", "image"])

    if ask_doc and not (ask_video or ask_audio or ask_photo):
        return schemas.AssistantChatResponse(
            reply_text=(
                f"📊 En ce qui concerne **les documents** sur le portail public Mada-DAM :\n\n"
                f"- Nombre total de documents publics valides : **{n_doc}**\n"
                f"- Tous médias confondus (vidéos, audios, photos, documents) : **{total}** contenus publics.\n\n"
                "Ces chiffres ne comptent que les contenus validés, publics et non archivés. "
                "N'hésitez pas à affiner votre recherche avec des mots-clés (par ex. « rapports officiels »)."
            ),
            media_cards=[],
        )
    if ask_video and not (ask_audio or ask_photo or ask_doc):
        return schemas.AssistantChatResponse(
            reply_text=(
                f"📊 **Vidéos** disponibles sur le portail public Mada-DAM :\n\n"
                f"- Nombre de vidéos (émissions, JT, reportages, clips) : **{n_video}**\n"
                f"- Tous médias confondus : **{total}** contenus publics.\n\n"
                "Utilisez le champ de recherche ou demandez-moi « montre les dernières vidéos d'actualité » pour les consulter."
            ),
            media_cards=[],
        )
    if ask_audio and not (ask_photo or ask_doc):
        return schemas.AssistantChatResponse(
            reply_text=(
                f"📊 **Audios & radios** disponibles sur le portail public Mada-DAM :\n\n"
                f"- Nombre d'audios (émissions radio, podcasts, musiques) : **{n_audio}**\n"
                f"- Tous médias confondus : **{total}** contenus publics.\n\n"
                "Essayez : « Je cherche des musiques salegy »."
            ),
            media_cards=[],
        )
    if ask_photo and not ask_doc:
        return schemas.AssistantChatResponse(
            reply_text=(
                f"📊 **Photographies** disponibles sur le portail public Mada-DAM :\n\n"
                f"- Nombre de photos publiques : **{n_photo}**\n"
                f"- Tous médias confondus : **{total}** contenus publics.\n\n"
                "Essayez : « Montre-moi les photos de la fête nationale »."
            ),
            media_cards=[],
        )

    # Cas général : bilan global
    lignes = [
        "📊 **Bilan global du portail public Mada-DAM (ORTM)**\n",
        "- Tous médias publics valides confondus : **{total}** contenus disponibles\n".format(total=total),
        "- 🎞️ Vidéos (émissions, reportages, JT) : **{n}**".format(n=n_video),
        "- 🎧 Audios & radios : **{n}**".format(n=n_audio),
        "- 🖼️ Photographies : **{n}**".format(n=n_photo),
        "- 📄 Documents (PDF, rapports, articles) : **{n}**\n".format(n=n_doc),
    ]
    if top_categories:
        lignes.append("Top 5 catégories publiques (en nombre de contenus) :")
        for cat, nb in top_categories:
            lignes.append(f"  • {cat} : {nb}")
    else:
        lignes.append(
            "Reformulez par exemple « Donne-moi le nombre de documents par catégorie » "
            "pour voir la répartition thématique."
        )
    return schemas.AssistantChatResponse(
        reply_text="\n".join(lignes),
        media_cards=[],
    )


def _detecter_question_credits(message: str) -> bool:
    """Détecte explicitement les questions liées aux crédits / prix / paiements.

    MULTILINGUE (FR / MG / EN) — couvre les mots-clés des 3 langues.
    Ces questions NE DOIVENT JAMAIS déclencher de recherche de médias.
    """
    msg = message.lower().strip()
    norm = msg.replace("ç", "c").replace("é", "e").replace("è", "e") \
              .replace("ê", "e").replace("à", "a").replace("ô", "o") \
              .replace("î", "i").replace("û", "u").replace("â", "a")

    mots_declencheurs = [
        # FR
        "credit", "crédit", "credits", "crédits",
        "pack", "prix", "tarif", "cout", "coût",
        "payer", "payement", "paiement", "paiements", "paye",
        "abonnement", "abonner",
        "debloquer", "débloquer", "débloque", "debite", "débite",
        "telecharg", "télécharg",
        "portefeuille", "wallet", "solde",
        "recharge", "recharger",
        "mvola", "orange money", "airtel money", "virement",
        "monetisation", "monétisation",
        "combien coute", "combien coûte", "combien coutent", "combien coûtent",
        "quel est le prix", "quels sont les prix",
        "forfait",
        # MG
        "vola", "isam-vola", "vidim-pividian", "sandry vola",
        "fandoavana vola", "famindrana vola", "mpandray vola",
        "mvola", "orange money", "airtel money", "banky",
        "alalan-kiosky", "kiosky", "kasitomerina", "sisa vola",
        "dihy", "tambin-karama", "havanin-tsotra", "feef",
        "crédit", "pack", "recharge", "solde", "portefeuille",
        # EN
        "price", "credit", "credits", "cost", "how much",
        "payment", "payments", "pay", "paying", "paid",
        "pack", "plan", "subscription", "subscribe",
        "unlock", "unblock", "download", "downloading",
        "wallet", "balance", "top up", "topup", "recharge",
        "mvola", "orange money", "airtel money", "transfer", "wire",
        "how does it cost", "what is the price", "pricing", "fee", "tariff",
    ]
    for mot in mots_declencheurs:
        if mot in msg or mot in norm:
            contextes_thematique = [
                "agricole", "agriculture", "banque", "microcredit", "microcrédit",
                "pret", "prêt", "financement", "projet",
                "agriculture", "fiangonana", "harena",
                "loan", "banking", "grant", "project finance",
            ]
            if any(k in msg or k in norm for k in contextes_thematique):
                continue
            return True
    return False


def _repondre_question_credits(
    db: Session,
    user_message: str,
) -> schemas.AssistantChatResponse:
    """Réponse dédiée aux questions sur les crédits / tarifs / paiements.

    MULTILINGUE (FR / MG / EN) — répond dans la langue détectée.
    Charge les packs et moyens de paiement depuis PostgreSQL → 0 carte média.
    """
    langue = detecter_langue(user_message)
    msg_lower = user_message.lower()

    try:
        packs = (
            db.query(models.CreditPack)
            .filter(models.CreditPack.est_actif.is_(True))
            .order_by(models.CreditPack.ordre_affichage, models.CreditPack.prix_ariary)
            .all()
        )
    except Exception:
        packs = []

    try:
        moyens = (
            db.query(models.PaymentMethod)
            .filter(models.PaymentMethod.est_actif.is_(True))
            .order_by(models.PaymentMethod.ordre_affichage, models.PaymentMethod.nom)
            .all()
        )
    except Exception:
        moyens = []

    # ── Textes multilingues (style chaleureux, humain, non-robotique) ─────────
    T = {
        "fr": {
            "intro": (
                "Parlons-en volontiers ! Voici en détail comment fonctionnent "
                "les crédits Mada-DAM — c'est simple, rapide et totalement "
                "transparent.\n"
            ),
            "principe_titre": "Le principe en deux mots",
            "principe_texte": (
                "Une partie des contenus est **gratuite et accessible à tous**. "
                "Les archives exclusives, les grands reportages et les "
                "documentaires premium nécessitent un petit nombre de crédits. "
                "Vous les achetez une fois, ils restent sur votre portefeuille et "
                "se consomment **uniquement au clic**, un média par un média — "
                "jamais automatiquement, jamais d'effet surprise."
            ),
            "packs_titre": "Les packs actuellement proposés",
            "packs_indispo": (
                "La liste des packs est en cours de rafraîchissement. "
                "Retrouvez-la en détail sur la page « Crédits » du portail."
            ),
            "paiements_titre": "Moyens de paiement acceptés",
            "paiements_intro": "Pour recharger votre portefeuille, plusieurs possibilités s'offrent à vous :",
            "paiements_indispo": (
                "Les moyens de paiement sont mis à jour régulièrement. "
                "La liste active est publiée dans l'espace « Crédits »."
            ),
            "howto_titre": "Comment ça marche concrètement ?",
            "howto": [
                "Connectez-vous ou créez votre compte gratuit.",
                "Rendez-vous dans la section **Crédits** et choisissez un pack adapté à votre usage.",
                "Effectuez le versement (MVola, Orange Money, Airtel Money ou virement bancaire).",
                "Une fois validé, vos crédits sont disponibles immédiatement sur votre portefeuille.",
                "Sur chaque fiche média, la mention « Gratuit » ou « N crédits » vous indique l'accès.",
            ],
            "remboursement": (
                "\nLes crédits achetés sont valables douze mois. Pour toute "
                "question administrative — remboursement exceptionnel, litige, "
                "correction — contactez directement l'équipe ORTM via le "
                "formulaire « Contact » du portail."
            ),
            "outro": "\nPour la suite, n'hésitez surtout pas : je suis là pour vous guider !",
        },
        "mg": {
            "intro": (
                "Dia lazao atsika isika! Ity ny fomba fiasan'ny crédit Mada-DAM "
                "— tsotra, haingana ary mangalaza tanteraka.\n"
            ),
            "principe_titre": "Ny fotony",
            "principe_texte": (
                "Ny ampahany amin'ny bokatra dia **maimaim-poana ho an'ny rehetra**. "
                "Ny angon-drakitra manokana, ny tatatra lava ary ny documentary "
                "premium dia mila crédit kely. Ividianao indray mandeha izy ireo, "
                "mijanona ao amin'ny sandry-volanao ary tsy lasa **raha tsy tsindrianao** "
                "— isa bokatra, isa fandefasana crédit, tsy misy fihetsika mitsitsy."
            ),
            "packs_titre": "Ireo packs misy ankehitriny",
            "packs_indispo": (
                "Ny lisitr'ireo packs dia eo am-panavaozana. Jereo ao amin'ny "
                "pejy « Crédit » ao amin'ny tranokalay ny antsipiriany."
            ),
            "paiements_titre": "Fomba fandoavana malaza",
            "paiements_intro": "Misy fomba maro ahafahanao manome vola amin'ny sandry-volanao :",
            "paiements_indispo": (
                "Ireo fandoavana dia voavaoz matetika. Ny lisiny mandeha dia "
                "navoaka ao amin'ny sehatra « Crédit »."
            ),
            "howto_titre": "Ahoana no fomba fiasany tena izy ?",
            "howto": [
                "Hidira ao na mamoroha kaonty maimaim-poana ianao.",
                "Mankany amin'ny sehatra **Crédit** ary fantanao ny packs mety aminao.",
                "Alefaso ny vola (MVola, Orange Money, Airtel Money, na fandefasana banky).",
                "Raha ekena dia ho azo avy hatrany ny crédits ao amin'ny sandry-volanao.",
                "Ao amin'ny bokin'ny bokatra tsirairay, dia misy « Maimaim-poana » na « N crédit » milaza ny fidirana."
            ],
            "remboursement": (
                "\nNy crédits ividianao dia manandraina roa volana. Raha misy "
                "fanontaniana ara-pitantanana — famerenam-bola manokana, "
                "adiresy — mifandraisika mivantana amin'ny ekipin'i ORTM "
                "amin'ny alalan'ny endrika « Contact » ao amin'ny tranokalay."
            ),
            "outro": "\nRaha hanana fanontaniana ianao dia aza misalasala : eo aho hanampy anao!",
        },
        "en": {
            "intro": (
                "Happy to walk you through it! Here's how Mada-DAM credits "
                "work — straightforward, fast, and completely transparent.\n"
            ),
            "principe_titre": "How it works, in a nutshell",
            "principe_texte": (
                "Some content is **free and open to everyone**. Exclusive "
                "archives, major reports, and premium documentaries require a "
                "small number of credits. You buy them once, they sit on your "
                "wallet and are consumed **only when you click** — one media at "
                "a time, never automatically, never by surprise."
            ),
            "packs_titre": "Currently available packs",
            "packs_indispo": (
                "The pack list is being refreshed. Full details are published "
                "on the « Credits » page of the portal."
            ),
            "paiements_titre": "Accepted payment methods",
            "paiements_intro": "To top up your wallet, several options are available:",
            "paiements_indispo": (
                "Payment methods are updated regularly. The active list is "
                "available in the « Credits » section."
            ),
            "howto_titre": "Step by step, how does it work in practice ?",
            "howto": [
                "Sign in or create your free account.",
                "Head to the **Credits** section and choose a pack that fits your needs.",
                "Complete the payment (MVola, Orange Money, Airtel Money, or bank transfer).",
                "Once validated, your credits are immediately available on your wallet.",
                "On each media page, « Free » or « N credits » tells you exactly what to expect."
            ],
            "remboursement": (
                "\nCredits are valid for 12 months. For any administrative "
                "question — exceptional refund, dispute, correction — please "
                "contact the ORTM team directly via the « Contact » form on "
                "the portal."
            ),
            "outro": "\nIf you have any follow-up questions, just ask — I'm happy to guide you further!",
        },
    }

    t = T.get(langue, T["fr"])
    lignes: list[str] = []
    lignes.append(t["intro"])

    # Principe
    lignes.append(f"### {t['principe_titre']}\n{t['principe_texte']}")

    # Packs
    if packs:
        lignes.append(f"\n### {t['packs_titre']}")
        for pack in packs:
            prix = pack.prix_ariary
            try:
                prix_i = int(prix)
                prix_str = f"{prix_i:,} Ar".replace(",", " ")
            except Exception:
                prix_str = f"{prix} Ar"
            descript = (
                f" — {pack.description}" if getattr(pack, "description", None) else ""
            )
            lignes.append(
                f"- **{pack.nom}** : **{pack.credits} crédits** pour **{prix_str}**{descript}"
            )
    else:
        lignes.append(f"\n{t['packs_indispo']}")

    # Paiements
    if moyens:
        lignes.append(f"\n### {t['paiements_titre']}")
        lignes.append(t["paiements_intro"])
        for m in moyens:
            descript = (
                f" — {m.description}"
                if getattr(m, "description", None) and len(m.description) <= 120
                else ""
            )
            lignes.append(f"- **{m.nom}**{descript}")
    else:
        lignes.append(f"\n{t['paiements_indispo']}")

    # How-to
    lignes.append(f"\n### {t['howto_titre']}")
    for i, etape in enumerate(t["howto"], 1):
        lignes.append(f"{i}. {etape}")

    # Remboursement si demandé
    mots_remb = ["rembours", "annul", "suppr", "famerenana", "fafao", "refund", "cancel"]
    if any(k in msg_lower for k in mots_remb):
        lignes.append(t["remboursement"])

    # Outro chaleureux
    lignes.append(t["outro"])

    return schemas.AssistantChatResponse(
        reply_text="\n".join(lignes),
        media_cards=[],
    )


def _detecter_confirmation_chat(message: str) -> bool:
    """Détecte une réponse de confirmation / acquiescement COURTE (pas une question).

    MULTILINGUE (FR / MG / EN) — couvre les 3 langues.
    Règle anti-faux positif : une QUESTION (contient ? ou un mot interrogatif)
    n'est JAMAIS une confirmation.
    """
    msg = message.lower().strip()
    norm = msg.replace("ç", "c").replace("é", "e").replace("è", "e") \
              .replace("ê", "e").replace("à", "a").replace("ô", "o") \
              .replace("î", "i").replace("û", "u").replace("â", "a")

    if "?" in message:
        return False

    marqueurs_interrogatifs = [
        # FR
        "comment", "combien", "quand", "où", "pourquoi",
        "est ce", "est-ce", "c est quoi", "c'est quoi",
        "quel ", "quelle ", "quels ", "quelles ", "qui ", "quoi ",
        "peux tu", "peux-tu", "pouvez vous", "pouvez-vous",
        # MG
        "ahoana", "firy", "ariana", "iza", "inona", "ahoana no",
        "misy olana", "tsy azoko",
        # EN
        "how", "how many", "how much", "when", "where", "why",
        "what is", "what's", "who is", "who's", "which",
        "can you", "could you", "would you", "should i",
    ]
    for mi in marqueurs_interrogatifs:
        if mi in msg or mi in norm:
            return False

    tokens = [
        t.strip(".,!?;:()[]{}\"' ")
        for t in msg.replace("'", " ").replace("-", " ").split()
        if t.strip()
    ]

    if len(tokens) > 6:
        return False

    marqueurs_conf = [
        # FR
        "oui", "ok", "oki", "okay", "okey",
        "bien", "tres bien", "tresbien", "tres",
        "parfait", "parfaitement",
        "entendu", "daccord", "d accord", "d acc",
        "dac", "dok",
        "merci", "beaucoup",
        "recu", "reçu", "bien recu", "bien reçu",
        "cool", "super", "genial", "génial", "top",
        "ca va", "ça va", "sa va",
        "excellent", "impec", "nickel",
        # MG
        "eny", "tsara", "misaotra", "mazava", "fantatro",
        "soa", "mba ho", "dia eny", "tsy misy olana",
        "misy foana", "manao ahoana", "mbola tsara",
        "tsara tarehy", "be mpankafy", "voaray",
        # EN
        "yes", "yeah", "yep", "ok", "okay", "okey", "alright",
        "fine", "great", "perfect", "sure", "absolutely",
        "thanks", "thank you", "thx", "appreciate",
        "got it", "gotcha", "understood", "roger",
        "cool", "awesome", "nice", "sweet", "neat",
        "excellent", "wonderful", "fantastic", "superb",
        "noted", "fair enough", "sounds good", "all right",
    ]

    texte = " ".join(tokens)
    score = 0
    for m in marqueurs_conf:
        if m in norm or m in msg or m in texte:
            score += 1
    if score == 0:
        return False

    interdits = [
        # FR
        "actualite", "actualité", "reportage", "émission", "emission",
        "match", "sport", "football", "foot", "barea",
        "musique", "culture", "politique", "economie", "économie",
        "cherch", "trouv", "montr", "affich", "liste", "recherch",
        "document", "vidéo", "video", "audio", "photo", "image",
        "rapport", "journal", "jt", "clip",
        "qui est", "c est qui", "c'est qui",
        "quel", "quelle", "quels", "quelles",
        "montre", "affiche", "liste",
        # MG
        "mitady", "hira", "sary", "tatatra", "lalao",
        # EN
        "search", "find", "show", "display", "list", "report",
        "video", "audio", "photo", "music", "match", "game",
        "document", "interview", "news",
    ]
    for k in interdits:
        if k in msg or k in norm:
            return False
    return True


def _repondre_confirmation_chat(
    user_message: str,
) -> schemas.AssistantChatResponse:
    """Réponse naturelle pour une courte confirmation / acquiescement.

    MULTILINGUE (FR / MG / EN) — répond dans la langue détectée.
    0 carte média — on relance la conversation naturellement.
    """
    langue = detecter_langue(user_message)
    msg = user_message.lower().strip()
    norm = msg.replace("ç", "c").replace("é", "e").replace("è", "e") \
              .replace("ê", "e").replace("à", "a").replace("ô", "o") \
              .replace("î", "i").replace("û", "u").replace("â", "a")

    T = {
        "fr": {
            "cava_reponse": (
                "C'est une excellente nouvelle ! 😊\n\n"
                "Je suis prêt à vous accompagner sur tout ce qui touche au "
                "portail Mada-DAM :\n"
                "• 🔍 Dénicher un reportage, une émission, une musique ou un document\n"
                "• 📊 Répondre aux questions sur le volume de contenus publiés\n"
                "• 💳 Expliquer les crédits, les packs et les modalités d'accès\n"
                "• ❓ Éclaircir n'importe quelle question générale sur l'ORTM\n\n"
                "Lancez-moi une requête en langage naturel, je m'occupe du reste !"
            ),
            "merci_reponse": (
                "Je vous en prie, c'est un plaisir de pouvoir vous aider ! 💛\n\n"
                "Si une autre question vous vient — sur un contenu précis, les "
                "crédits, ou l'utilisation du portail — je reste immédiatement "
                "à votre disposition."
            ),
            "ok_reponse": (
                "Parfait, c'est noté ! 😊\n\n"
                "Pour continuer : décrivez-moi un peu le contenu qui vous plaît "
                "(thème, personne, mots-clés, plage de dates approximative, type "
                "vidéo/audio/photo/document), ou posez-moi une question directe — "
                "je vous oriente tranquillement."
            ),
            "defaut_reponse": (
                "Parfait, tout est bien enregistré ! 😊\n\n"
                "Je suis prêt à poursuivre notre échange :\n"
                "• Vous souhaitez **chercher un contenu** ? Décrivez-le moi en quelques mots.\n"
                "• Une **question pratique** ? (crédits, fonctionnement, contact)\n"
                "• Curieux de **l'actualité** ? Indiquez-moi simplement le thème."
            ),
        },
        "mg": {
            "cava_reponse": (
                "Tena tsara izany ! 😊\n\n"
                "Vonona aho hanampy anao amin'ny zava-dehibe rehetra "
                "mifandraisa amin'ny tranokalan'i Mada-DAM :\n"
                "• 🔍 Mitady tatatra, fandaharana, hira, na rakitra\n"
                "• 📊 Mamaly ny fanontaniana momba ny isan'ny bokatra navoaka\n"
                "• 💳 Hazavaiko ny crédit, ny packs, ary ny fomba fidirana\n"
                "• ❓ Manazava ny fanontaniana ankapobeny momba ny ORTM\n\n"
                "Alefaso ny fangatahanao amin'ny teninao, hojako ny sisa !"
            ),
            "merci_reponse": (
                "Tsy misy olana, fahafinaretro hanampy anao ! 💛\n\n"
                "Raha misy fanontaniana hafa tonga anao — momba ny bokatra "
                "manokana, ny crédit, na ny fampiasana ny tranokalay — dia "
                "mbola eo aho ho anao avy hatrany."
            ),
            "ok_reponse": (
                "Tara voaty, voarakitra ! 😊\n\n"
                "Raha hanohy izy : lazàmi kely ny bokatra tianao "
                "(lohateboka, olona, teny fototra, daty mivantana, karazana "
                "vidéo/audio/photo/document), na atoroho aho ny fanontaniana — "
                "torohevitr'ako ianao kely."
            ),
            "defaut_reponse": (
                "Soa izany, voarakitra daholo ! 😊\n\n"
                "Vonona aho hanohy ny fifanakalozantsika :\n"
                "• Te-h**mitady zavatra** ianao ? Lazàmi fohy izany.\n"
                "• **Fanontaniana azo antoka** ? (crédit, fiasan-kala, contact)\n"
                "• Te-halala ny **vaovao** ? Lazàmi fotsiny ny lohahevitra."
            ),
        },
        "en": {
            "cava_reponse": (
                "That's wonderful news! 😊\n\n"
                "I'm ready to help you with anything on the Mada-DAM portal :\n"
                "• 🔍 Dig up a report, a programme, some music, or a document\n"
                "• 📊 Answer questions about how much content is published\n"
                "• 💳 Explain credits, packs, and how access works\n"
                "• ❓ Clarify any general question about ORTM\n\n"
                "Just shoot me a request in natural language — I'll take it from there!"
            ),
            "merci_reponse": (
                "You're so welcome, happy I could help! 💛\n\n"
                "If another question comes up — about specific content, "
                "credits, or how the portal works — I'm right here, ready."
            ),
            "ok_reponse": (
                "Perfect, noted! 😊\n\n"
                "To keep going: tell me a little about the content you'd like "
                "(theme, person, keywords, rough date range, video/audio/photo/"
                "document type), or ask me a direct question — I'll be happy "
                "to point you in the right direction."
            ),
            "defaut_reponse": (
                "Great, all noted! 😊\n\n"
                "I'm ready to continue our conversation:\n"
                "• Want to **search for content**? Describe it to me briefly.\n"
                "• Got a **practical question**? (credits, how things work, contact)\n"
                "• Curious about **the news**? Just mention the topic you're after."
            ),
        },
    }

    t = T.get(langue, T["fr"])

    clefs_cava = [
        "oui je vais bien", "oui ca va", "oui ça va", "je vais bien",
        "tres bien", "ca va merci", "ça va merci",
        "mbola tsara", "tsara aho", "eny aho",
        "i'm good", "doing well", "i'm fine", "all good",
    ]
    if any(k in norm or k in msg for k in clefs_cava):
        return schemas.AssistantChatResponse(reply_text=t["cava_reponse"], media_cards=[])

    clefs_merci = ["merci", "misaotra", "thanks", "thank you", "thx"]
    if any(k in norm or k in msg for k in clefs_merci):
        return schemas.AssistantChatResponse(reply_text=t["merci_reponse"], media_cards=[])

    clefs_ok = [
        "ok", "oki", "okay", "entendu", "daccord", "parfait",
        "eny", "tsara", "mazava", "voaray",
        "sure", "alright", "got it", "perfect",
    ]
    if any(k in norm or k in msg for k in clefs_ok):
        return schemas.AssistantChatResponse(reply_text=t["ok_reponse"], media_cards=[])

    return schemas.AssistantChatResponse(reply_text=t["defaut_reponse"], media_cards=[])


def _repondre_intention_sans_recherche(
    db: Session,
    user_message: str,
    *,
    language: str | None = None,
) -> Optional[schemas.AssistantChatResponse]:
    """
    Étape 0 : si la question relève d'une intention conversationnelle pure
    (salutation, small talk, congé, présentation, remerciement, aide,
    crédits/tarifs, confirmation/acquiescement), on RENVOIE DIRECTEMENT la
    réponse SANS faire AUCUNE requête SQL de recherche média ni TF-IDF.

    → Performance + élimine complètement les faux positifs
      (salut → 5 cartes médias, crédits → résultats de DB, etc.)
    """
    if contient_marqueur_injection(user_message):
        return schemas.AssistantChatResponse(
            reply_text=reponse_injection_securisee(language or detecter_langue(user_message)),
            media_cards=[],
        )

    intent = detecter_intent(user_message)
    legacy_intents = {
        AssistantIntent.COUNT_MEDIA: "question_comptage",
        AssistantIntent.SMALL_TALK: "small_talk_cava",
        AssistantIntent.GOODBYE: "au_revoir",
        AssistantIntent.PRESENTATION: "presentation",
        AssistantIntent.HELP: "aide",
        AssistantIntent.THANKS: "remerciement",
        AssistantIntent.GREETING: "salutation",
    }
    intentions = {legacy_intents[intent]} if intent in legacy_intents else set()

    # Intentions conversationnelles PURES qui n'ont PAS besoin du LLM.
    # UNKNOWN est VOLONTAIREMENT EXCLU : les questions non catégorisées
    # doivent passer par Gemini pour une réponse naturelle et contextualisée.
    if intent in {
        AssistantIntent.GREETING,
        AssistantIntent.THANKS,
        AssistantIntent.GOODBYE,
        AssistantIntent.SMALL_TALK,
        AssistantIntent.HELP,
        AssistantIntent.PRESENTATION,
        AssistantIntent.LANGUAGE_SWITCH,
    }:
        target_language = (
            detecter_langue_cible(user_message, language)
            if intent == AssistantIntent.LANGUAGE_SWITCH
            else language
        )
        r = fallback_local(user_message, [], intent=intent.value, language=target_language)
        return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])

    # ═══ 1) Question crédits / tarifs / paiement — DÉLÉGUÉE au pipeline LLM
    #    Plus de réponse statique : les données métier (packs/paiements) sont
    #    chargées depuis PostgreSQL puis Gemini contextualise la réponse selon
    #    la nuance du visiteur (demande courte, plainte, reformulation, etc.).
    #    On laisse cette branche retourner None → le flux continue vers
    #    `_repondre_avec_donnees_verifiees` dans l'endpoint principal.

    # ═══ 2) Small-talk "ça va ?" / congé (questionnaire habituel)
    #    On exécute AVANT les confirmations, sinon "ça va ?" est mangé par
    #    les marqueurs de confirmation "bien" / "ça va".
    if "small_talk_cava" in intentions and "aide" not in intentions and "presentation" not in intentions:
        r = fallback_local(user_message, [], intent=intent.value)
        return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])
    if "au_revoir" in intentions and "aide" not in intentions and "presentation" not in intentions:
        r = fallback_local(user_message, [], intent=intent.value)
        return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])

    # ═══ 3) Confirmation / acquiescement COURTE (SEULEMENT APRES les
    #    questions crédits et small-talk).
    if _detecter_confirmation_chat(user_message):
        return _repondre_confirmation_chat(user_message)

    # Les intentions conversationnelles simples n'ont aucune raison d'appeler
    # Gemini : une réponse locale évite un coût, une latence et une hallucination.
    if intent in {AssistantIntent.HELP, AssistantIntent.PRESENTATION}:
        r = fallback_local(user_message, [], intent=intent.value)
        return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])

    # ═══ 4) Présentation & aide (sans comptage ni recherche superposée) ══════
    # Supprimé : l'IA (LLM) gère désormais dynamiquement ces intentions pour pouvoir
    # répondre aux questions sur l'application et l'ORTM.

    # ═══ 5) Remerciements purs ═══════════════════════════════════════════════
    if "remerciement" in intentions and "question_comptage" not in intentions and "aide" not in intentions and "presentation" not in intentions:
        r = fallback_local(user_message, [], intent=intent.value)
        return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])

    # ═══ 6) Salutation COURTE et SEULE (pas de salutation + recherche) ═══════
    if "salutation" in intentions and "question_comptage" not in intentions and "aide" not in intentions and "presentation" not in intentions:
        msg_lower = user_message.lower()
        tokens = [
            t for t in msg_lower.replace("'", " ").replace(",", " ").split()
            if len(t) > 2
        ]
        declencheurs_recherche = [
            "actualite", "actualité", "reportage", "émission", "emission",
            "match", "sport", "football", "foot", "barea",
            "musique", "culture", "politique", "economie", "économie",
            "cherch", "trouv", "montr", "affich", "liste", "recherch",
            "document", "vidéo", "video", "audio", "photo", "image",
            "rapport", "journal", "jt", "clip", "chanson", "song",
            "archives", "dernier", "derniere",
            "barea", "sayda", "rajoelina", "salegy", "hiragasy",
            "film", "documentaire",
            "histoire", "patrimoine",
        ]
        contient_recherche = any(k in msg_lower for k in declencheurs_recherche)

        marqueurs_question = [
            "?", "c'est quoi", "c est quoi", "qu'est ce", "qu est ce", "qu'est-ce",
            "qui est", "c'est qui", "c est qui", "comment", "pourquoi",
            "quand", "quel", "quelle", "quels", "quelles",
            "inona", "ahoana", "oviana", "aiza", "maninona", "iza",
            "what", "who", "how", "why", "when", "where", "which",
        ]
        est_une_question = any(q in msg_lower for q in marqueurs_question)

        if len(tokens) <= 6 and not contient_recherche and not est_une_question:
            r = fallback_local(user_message, [], intent=intent.value)
            return schemas.AssistantChatResponse(reply_text=r.reply, media_cards=[])

    return None


# ── Endpoint principal ────────────────────────────────────────────────────────

@router.post("/chat", response_model=schemas.AssistantChatResponse)
def assistant_chat(
    payload: schemas.AssistantChatRequest,
    request: Request,
    response: Response,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    """
    Endpoint public de chat conversationnel de l'Assistant Mada-DAM.

    **Request** : `{ "message": "Question en langage naturel" }`
    **Response** : `{ "reply_text": "…", "media_cards": [ {id,title,thumbnail_url,category,duration,view_url} ] }`
                  Alias fournis : { reply, medias }

    Pipeline :
        0) Intentions conversationnelles PURES → réponse directe (0 SQL)
        1) Question de comptage → COUNT SQL détaillé (0 carte média)
        2) Sinon : RAG (Recherche TF-IDF/SQL → Prompt system ORTM → LLM/Gemini → fallback local)
    """
    started = time.perf_counter()
    settings = get_settings()
    request_id = _request_id_for(request)
    response.headers["X-Request-ID"] = request_id
    identity = _rate_limit_identity(request, current_user)
    allowed, retry_after = assistant_rate_limiter.consume(
        identity, settings.ai_rate_limit_per_minute
    )
    if not allowed:
        assistant_metrics.record(
            latency_ms=0,
            candidate_count=0,
            selected_count=0,
            fallback=False,
            rate_limited=True,
        )
        log_assistant_event(
            request_id=request_id,
            user_id=current_user.id if current_user else None,
            event="rate_limited",
            endpoint="chat",
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Trop de requêtes à l'assistant. Merci de réessayer dans un instant.",
            headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
        )

    user_message = payload.message
    previous_language = payload.language or _langue_precedente(payload.history)
    language = detecter_langue(user_message, previous_language)
    intent = detecter_intent(user_message)
    if intent == AssistantIntent.LANGUAGE_SWITCH:
        language = detecter_langue_cible(user_message, previous_language)
    try:
        # ════════════════════════════════════════════════════════════════
        # AGENT DATA-DRIVEN Mada-DAM : ToolRouter → ToolExecutor → Gemini
        # ════════════════════════════════════════════════════════════════
        # Remplaçant les blocs _repondre_intention_sans_recherche,
        # _repondre_question_comptage, _repondre_avec_donnees_verifiees et
        # _repondre_fait_media.
        #
        # SEULEMENT les salutations/remerciements/au revoir TRÈS COURTS
        # (<= 3 tokens) restent en local pour éviter 2 appels Gemini sur
        # des échanges triviaux (latence). Pour tout le reste :
        #   1. Gemini décide QUELLES données aller chercher
        #   2. ToolExecutor exécute en BDD (sécurisé, autorisations)
        #   3. Gemini reformule naturellement la réponse
        #   4. Anchoring anti-hallucination vérifie les chiffres/noms
        # ════════════════════════════════════════════════════════════════

        # ── Cas court local (<= 6 tokens, petit échange conversationnel)
        #    Seuil étendu à 6 tokens (au lieu de 3) pour capturer les phrases
        #    courtes du style « bonjour puis-je vous poser une question ? »
        #    (~ 5 tokens) qui sinon déclenchent un fallback vide.
        #    GARDE-FOU : si la phrase contient des marqueurs de recherche FORTS
        #    (thème média, monétisation, statistiques), on passe quand même
        #    par l'agent complet pour ne pas manquer de données vérifiées.
        mots = [m for m in re.findall(r"[a-zàâäéèêëîïôöùûüÿç0-9]+", normaliser_texte(user_message)) if m]
        msg_norm = normaliser_texte(user_message)
        marqueurs_recherche_forts = (
            "cherche", "recherche", "montre", "trouve", "affiche", "liste",
            "reportage", "documentaire", "emission", "programme", "journal tv",
            "musique", "chanson", "salegy", "hira", "concert",
            "artiste", "chanteur", "video", "film", "clip",
            "audio", "podcast", "radio", "mp3",
            "photo", "image", "photographie", "galerie",
            "document", "pdf", "rapport", "communique", "article",
            "credit", "crédit", "prix", "tarif", "cout", "coût",
            "payer", "paiement", "pack", "wallet", "solde", "portefeuille",
            "mvola", "orange money", "airtel money", "recharge", "abo",
            "promo", "promotion", "rabais", "reduction", "gratuit", "payant",
            "combien", "statistique", "nombre de",
            "mitady", "hira", "sary", "tatatra", "vola",
            "search", "find", "show", "display", "video", "audio", "photo",
            "music", "price", "credit", "cost", "payment", "wallet", "pack",
            "promotion", "discount", "free", "statistics", "how many",
        )
        contient_recherche_forte = any(k in msg_norm for k in marqueurs_recherche_forts)
        petit_echange = (
            intent in {
                AssistantIntent.GREETING,
                AssistantIntent.THANKS,
                AssistantIntent.GOODBYE,
                AssistantIntent.SMALL_TALK,
            }
            and len(mots) <= 6
            and not contient_recherche_forte
        )
        if petit_echange:
            reponse_rapide = _repondre_intention_sans_recherche(
                db, user_message, language=language
            )
            if reponse_rapide is not None:
                final = _finaliser_reponse(
                    reponse_rapide,
                    request_id=request_id,
                    language=language,
                    intent=intent.value,
                    source="fallback",
                    confidence=1.0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                assistant_metrics.record(
                    latency_ms=final.latency_ms,
                    candidate_count=0,
                    selected_count=0,
                    fallback=True,
                )
                log_assistant_event(
                    request_id=request_id,
                    user_id=current_user.id if current_user else None,
                    language=language,
                    intent=intent.value,
                    model=None,
                    candidate_count=0,
                    selected_count=0,
                    latency_ms=final.latency_ms,
                    fallback=True,
                    injection_signal=contient_marqueur_injection(user_message),
                    error=None,
                )
                return final

        # ── Agent principal (ToolRouter + ToolExecutor + Gemini) ─────
        historique_list = [turn.model_dump() for turn in payload.history]
        try:
            reponse_agent: IaReponseAssistant = generer_reponse_agent(
                db=db,
                user_message=user_message,
                current_user=current_user,
                settings=settings,
                historique=historique_list,
                intent=intent,
                request_id=request_id,
                language=language,
            )
        except Exception as exc:  # noqa: BLE001
            log_assistant_event(
                request_id=request_id,
                user_id=current_user.id if current_user else None,
                language=language,
                intent=intent.value,
                model=settings.llm_model_name,
                event="agent_exception",
                endpoint="chat",
                details=f"{type(exc).__name__}: {exc}",
            )
            reponse_agent = None

        if reponse_agent is not None and reponse_agent.reply and reponse_agent.reply.strip():
            # Finalise la réponse : transforme media_ids en AssistantMediaCard
            # (avec miniatures fraîches depuis la DB)
            cartes_agent = _cartes_media_publics(db, reponse_agent.media_ids or [])
            final = _finaliser_reponse(
                schemas.AssistantChatResponse(
                    reply_text=reponse_agent.reply.strip()[:2500],
                    media_cards=cartes_agent,
                ),
                request_id=request_id,
                language=language,
                intent=reponse_agent.intent or intent.value,
                source=reponse_agent.source or (
                    "llm" if settings.llm_disponible and not settings.llm_fallback_only else "business"
                ),
                confidence=float(getattr(reponse_agent, "confidence", None) or 0.85),
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            assistant_metrics.record(
                latency_ms=final.latency_ms,
                candidate_count=len(reponse_agent.media_ids or []),
                selected_count=len(final.media_cards),
                fallback=final.source != "llm",
            )
            log_assistant_event(
                request_id=request_id,
                user_id=current_user.id if current_user else None,
                language=language,
                intent=intent.value,
                model=settings.llm_model_name if final.source == "llm" else None,
                candidate_count=len(reponse_agent.media_ids or []),
                selected_count=len(final.media_cards),
                latency_ms=final.latency_ms,
                fallback=final.source != "llm",
                injection_signal=contient_marqueur_injection(user_message),
                error=None,
            )
            return final

        # ── Fallback NIVEAU 1 : resolve_business_data (ToolExecutor) ─
        #    Ce resolver utilise DÉSORMAIS le ToolExecutor (même code
        #    que l'Agent). C'est une "deuxième chance" sans exception.
        #    Garantit : prix, tarifs, crédits, stats, ORTM passent PAR LA BDD.
        resolution_bis = resolve_business_data(
            db,
            user_message,
            current_user=current_user,
            language=language,
            intent=intent,
        )
        if resolution_bis is not None and resolution_bis.fallback_reply.strip():
            cartes_resolvues: list[schemas.AssistantMediaCard] = []
            # Pour MEDIA_* : extraire les IDs du contexte si possible
            if intent in {
                AssistantIntent.MEDIA_PRICE,
                AssistantIntent.MEDIA_RIGHTS,
                AssistantIntent.MEDIA_METADATA,
                AssistantIntent.MEDIA_INFORMATION,
            }:
                recherche = extraire_recherche_media(user_message, intent)
                ctx = _chercher_medias_contextuels(db, recherche.query, sort=recherche.sort, intent=intent)
                cartes_resolvues = _cartes_media_publics(db, [c.id for c in ctx[:3]])
            final = _finaliser_reponse(
                schemas.AssistantChatResponse(
                    reply_text=resolution_bis.fallback_reply.strip()[:2500],
                    media_cards=cartes_resolvues,
                ),
                request_id=request_id,
                language=language,
                intent=intent.value,
                source="business",
                confidence=0.9,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            assistant_metrics.record(
                latency_ms=final.latency_ms,
                candidate_count=len(cartes_resolvues),
                selected_count=len(cartes_resolvues),
                fallback=True,
            )
            log_assistant_event(
                request_id=request_id,
                user_id=current_user.id if current_user else None,
                language=language,
                intent=intent.value,
                model=None,
                candidate_count=len(cartes_resolvues),
                selected_count=len(cartes_resolvues),
                latency_ms=final.latency_ms,
                fallback=True,
                injection_signal=contient_marqueur_injection(user_message),
                error="fallback_resolve_business_data",
            )
            return final

        # ── Fallback NIVEAU 2 : ancien pipeline RAG (recherche + LLM) ─
        #    Seulement si resolve_business_data n'a rien trouvé (très rare).

        recherche = extraire_recherche_media(user_message, intent)
        contextes = _chercher_medias_contextuels(
            db, recherche.query, sort=recherche.sort, intent=intent
        )
        if intent in {
            AssistantIntent.MEDIA_PRICE,
            AssistantIntent.MEDIA_RIGHTS,
            AssistantIntent.MEDIA_METADATA,
            AssistantIntent.MEDIA_INFORMATION,
        }:
            business_response = _repondre_fait_media(db, contextes, intent, language)
            final = _finaliser_reponse(
                business_response,
                request_id=request_id,
                language=language,
                intent=intent.value,
                source="business",
                confidence=1.0 if business_response.media_cards else 0.0,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            assistant_metrics.record(
                latency_ms=final.latency_ms,
                candidate_count=len(contextes),
                selected_count=len(final.media_cards),
                fallback=False,
            )
            log_assistant_event(
                request_id=request_id,
                user_id=current_user.id if current_user else None,
                language=language,
                intent=intent.value,
                model=None,
                candidate_count=len(contextes),
                selected_count=len(final.media_cards),
                latency_ms=final.latency_ms,
                fallback=False,
                injection_signal=contient_marqueur_injection(user_message),
                error=None,
            )
            return final

        reponse = generer_reponse_assistant(
            user_message=user_message,
            medias=contextes,
            settings=settings,
            historique=[turn.model_dump() for turn in payload.history],
            contexte_portail=_construire_contexte_portail(db),
            fallback_on_error=True,
            request_id=request_id,
            language=language,
            intent=intent,
        )

        ids_conserves: list[int] = [mid for mid in reponse.media_ids if any(c.id == mid for c in contextes)]
        cartes = _cartes_media_publics(db, ids_conserves)
        final = _finaliser_reponse(
            schemas.AssistantChatResponse(reply_text=reponse.reply, media_cards=cartes),
            request_id=request_id,
            language=reponse.language,
            intent=reponse.intent,
            source=reponse.source,
            confidence=reponse.confidence,
            latency_ms=reponse.latency_ms or int((time.perf_counter() - started) * 1000),
        )
        assistant_metrics.record(
            latency_ms=final.latency_ms,
            candidate_count=len(contextes),
            selected_count=len(cartes),
            fallback=final.source == "fallback",
            error_code=reponse.error_code,
        )
        log_assistant_event(
            request_id=request_id,
            user_id=current_user.id if current_user else None,
            language=language,
            intent=intent.value,
            model=settings.llm_model_name if reponse.source == "llm" else None,
            candidate_count=len(contextes),
            selected_count=len(cartes),
            latency_ms=final.latency_ms,
            fallback=final.source == "fallback",
            injection_signal=contient_marqueur_injection(user_message),
            error=reponse.error_code,
        )
        return final

    except HTTPException:
        raise
    except Exception as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        assistant_metrics.record(
            latency_ms=latency_ms,
            candidate_count=0,
            selected_count=0,
            fallback=False,
            error_code=type(exc).__name__,
        )
        log_assistant_event(
            request_id=request_id,
            user_id=current_user.id if current_user else None,
            language=language,
            intent=intent.value,
            model=None,
            candidate_count=0,
            selected_count=0,
            latency_ms=latency_ms,
            fallback=False,
            error=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Une erreur est survenue dans le traitement de votre demande. Merci de réessayer.",
            headers={"X-Request-ID": request_id},
        )


# ── Endpoint vocal : Audio → STT → Chat ──────────────────────────────────────

_EXT_AUDIO_AUTORISEES: set[str] = {
    ".mp3", ".wav", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".wma",
    ".opus", ".amr", ".aiff", ".au", ".webm", ".mp4", ".mkv", ".mov",
}
_MAX_AUDIO_MO: int = 50


def _chemin_uploads_stt() -> Path:
    return Path(__file__).resolve().parent.parent / "uploads"


def _repondre_message_texte_simplement(
    db: Session,
    user_message: str,
    historique: List[schemas.AssistantConversationTurn],
    settings,
    request_id: str,
) -> schemas.AssistantChatResponse:
    started = time.perf_counter()
    language = detecter_langue(user_message, _langue_precedente(historique))
    intent = detecter_intent(user_message)
    if intent == AssistantIntent.LANGUAGE_SWITCH:
        language = detecter_langue_cible(user_message, language)
    reponse_rapide = _repondre_intention_sans_recherche(
        db, user_message, language=language
    )
    if reponse_rapide is not None:
        return _finaliser_reponse(
            reponse_rapide,
            request_id=request_id,
            language=language,
            intent=intent.value,
            source="business" if intent == AssistantIntent.CREDIT_INFORMATION else "fallback",
            confidence=1.0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    if intent in {AssistantIntent.COUNT_MEDIA, AssistantIntent.STATISTICS}:
        return _finaliser_reponse(
            _repondre_question_comptage(db, user_message),
            request_id=request_id,
            language=language,
            intent=intent.value,
            source="business",
            confidence=1.0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    recherche = extraire_recherche_media(user_message, intent)
    contextes = _chercher_medias_contextuels(
        db, recherche.query, sort=recherche.sort, intent=intent
    )
    if intent in {
        AssistantIntent.MEDIA_PRICE,
        AssistantIntent.MEDIA_RIGHTS,
        AssistantIntent.MEDIA_METADATA,
        AssistantIntent.MEDIA_INFORMATION,
    }:
        business_response = _repondre_fait_media(db, contextes, intent, language)
        return _finaliser_reponse(
            business_response,
            request_id=request_id,
            language=language,
            intent=intent.value,
            source="business",
            confidence=1.0 if business_response.media_cards else 0.0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    reponse = generer_reponse_assistant(
        user_message=user_message,
        medias=contextes,
        settings=settings,
        historique=[turn.model_dump() for turn in historique],
        contexte_portail=_construire_contexte_portail(db),
        fallback_on_error=True,
        request_id=request_id,
        language=language,
        intent=intent,
    )

    ids_conserves: list[int] = [
        mid for mid in reponse.media_ids if any(c.id == mid for c in contextes)
    ]
    cartes = _cartes_media_publics(db, ids_conserves)
    return _finaliser_reponse(
        schemas.AssistantChatResponse(reply_text=reponse.reply, media_cards=cartes),
        request_id=request_id,
        language=reponse.language,
        intent=reponse.intent,
        source=reponse.source,
        confidence=reponse.confidence,
        latency_ms=reponse.latency_ms or int((time.perf_counter() - started) * 1000),
    )


@router.post(
    "/audio-chat",
    response_model=schemas.AssistantChatResponse,
)
async def assistant_audio_chat(
    audio: UploadFile = File(
        ...,
        description="Fichier audio vocal de l'utilisateur (MP3, WAV, OGG, M4A, WebM, MP4…).",
    ),
    history: Optional[str] = Form(
        default=None,
        description="(Optionnel) Historique conversationnel JSON sérialisé, format AssistantChatRequest.history.",
    ),
    request: Request = None,
    response: Response = None,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    """
    Endpoint vocal de l'Assistant Mada-DAM :
      1. Reçoit un fichier audio (UploadFile).
      2. Le transcrit en texte avec Whisper (services.ia.stt).
      3. Transmet le texte transcrit à la logique `/chat` existante
         (multilingue FR/MG/EN, chaleureuse, RAG TF-IDF/PostgreSQL).
      4. Retourne `{reply_text, reply, media_cards, medias}`.

    **Requête** : `multipart/form-data` avec champ `audio`.
    **Réponse** : identique à `/api/v1/client/assistant/chat`.
    """
    started = time.perf_counter()
    settings = get_settings()
    request_id = _request_id_for(request)
    response.headers["X-Request-ID"] = request_id
    allowed, retry_after = assistant_rate_limiter.consume(
        _rate_limit_identity(request, current_user), settings.ai_rate_limit_per_minute
    )
    if not allowed:
        assistant_metrics.record(
            latency_ms=0,
            candidate_count=0,
            selected_count=0,
            fallback=False,
            rate_limited=True,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Trop de requêtes à l'assistant. Merci de réessayer dans un instant.",
            headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
        )

    # ── 1) Validation du fichier ────────────────────────────────────────────
    if not audio or not audio.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Aucun fichier audio fourni.",
        )

    nom_fichier = Path(audio.filename or "").name
    ext = Path(nom_fichier).suffix.lower()
    if ext not in _EXT_AUDIO_AUTORISEES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Format audio non supporté : '{ext}'. "
                "Formats acceptés : MP3, WAV, OGG, FLAC, M4A, AAC, WebM, MP4…"
            ),
        )

    uploads_dir = _chemin_uploads_stt()
    try:
        uploads_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    # ── 2) Écriture du fichier dans uploads (STT sécurise les chemins) ──────
    job_id = f"assistant-stt-{uuid.uuid4().hex[:12]}"
    nom_stocke = f"{job_id}{ext}"
    chemin_stocke = uploads_dir / nom_stocke

    try:
        taille_accumulee = 0
        with open(chemin_stocke, "wb") as f:
            while True:
                chunk = await audio.read(1024 * 64)
                if not chunk:
                    break
                taille_accumulee += len(chunk)
                if taille_accumulee > _MAX_AUDIO_MO * 1024 * 1024:
                    try:
                        f.close()
                        chemin_stocke.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            f"Fichier audio trop volumineux (> {_MAX_AUDIO_MO} Mo). "
                            "Merci d'enregistrer un message plus court."
                        ),
                    )
                f.write(chunk)
    finally:
        await audio.close()

    # ── 3) Transcription STT (Whisper) ──────────────────────────────────────
    try:
        from services.ia.stt import transcrire_fichier

        stt_resultat = transcrire_fichier(str(chemin_stocke), langue=None)
    except Exception as exc_stt:
        try:
            chemin_stocke.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la transcription audio. Merci de réessayer ultérieurement.",
            headers={"X-Request-ID": request_id},
        )

    # Nettoyage fichier temporaire (best-effort, non bloquant)
    try:
        chemin_stocke.unlink(missing_ok=True)
    except OSError:
        pass

    if not stt_resultat.get("succes"):
        erreur = stt_resultat.get("erreur") or "Transcription échouée."
        detail = f"Transcription impossible : {erreur}"
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=detail,
        )

    texte_transcrit = (stt_resultat.get("texte") or "").strip()
    if not texte_transcrit:
        langue_rep = (stt_resultat.get("langue") or "fr")[:2]
        messages_vides = {
            "mg": (
                "Tsy nahita feo holazaina aho. "
                "Avereno aloha ilay feo, mba handrenesako tsara izany."
            ),
            "en": (
                "I didn't catch any spoken words there. "
                "Could you please try again — speak a little closer or louder?"
            ),
            "fr": (
                "Je n'ai pas détecté de parole dans votre message audio. "
                "Merci de réessayer en parlant un peu plus fort ou en rapprochant le micro."
            ),
        }
        final = _finaliser_reponse(
            schemas.AssistantChatResponse(
                reply_text=messages_vides.get(langue_rep, messages_vides["fr"]),
                media_cards=[],
            ),
            request_id=request_id,
            language=langue_rep if langue_rep in {"fr", "mg", "en"} else "fr",
            intent=AssistantIntent.UNKNOWN.value,
            source="fallback",
            confidence=0.0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        assistant_metrics.record(
            latency_ms=final.latency_ms,
            candidate_count=0,
            selected_count=0,
            fallback=True,
        )
        return final

    # ── 4) Historique (optionnel, transmis par Form JSON) ───────────────────
    historique: list[schemas.AssistantConversationTurn] = []
    if history:
        try:
            import json as _json
            raw_hist = _json.loads(history)
            if isinstance(raw_hist, list):
                for item in raw_hist[:12]:
                    if isinstance(item, dict) and "role" in item and "content" in item:
                        try:
                            historique.append(schemas.AssistantConversationTurn(**item))
                        except Exception:
                            continue
        except Exception:
            historique = []

    # ── 5) Transmission au pipeline /chat existant ──────────────────────────
    try:
        final = _repondre_message_texte_simplement(
            db=db,
            user_message=texte_transcrit,
            historique=historique,
            settings=settings,
            request_id=request_id,
        )
        final.latency_ms = int((time.perf_counter() - started) * 1000)
        assistant_metrics.record(
            latency_ms=final.latency_ms,
            candidate_count=0,
            selected_count=len(final.media_cards),
            fallback=final.source == "fallback",
        )
        log_assistant_event(
            request_id=request_id,
            user_id=current_user.id if current_user else None,
            language=final.language,
            intent=final.intent,
            model=settings.llm_model_name if final.source == "llm" else None,
            candidate_count=0,
            selected_count=len(final.media_cards),
            latency_ms=final.latency_ms,
            fallback=final.source == "fallback",
            endpoint="audio-chat",
            error=None,
        )
        return final
    except HTTPException:
        raise
    except Exception as exc:
        log_assistant_event(
            request_id=request_id,
            user_id=current_user.id if current_user else None,
            endpoint="audio-chat",
            error=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Une erreur est survenue dans le traitement de votre message vocal. Merci de réessayer.",
            headers={"X-Request-ID": request_id},
        )
