"""Tool Executor : exécute les ToolCall en BDD avec contrôle de permissions.

Règles de sécurité FORTES :
- Aucun user_id fourni dans params n'est utilisé : on prend current_user.id
- Pas de SQL brut : 100 % SQLAlchemy ORM
- Limites strictes : max 15 médias, max 10 packs, max 5 transactions
- Filtres obligatoires : médias VALIDES + PUBLICS (sauf cas explicites)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

import models
from services.ia.schemas import (
    ToolCall,
    ToolName,
    ToolResult,
)

log = logging.getLogger(__name__)

_MAX_MEDIAS = 15
_MAX_PACKS = 10
_MAX_PAYMENT_METHODS = 10
_MAX_WALLET_TX = 5

_ORTM_KNOWLEDGE_PATH = Path(__file__).resolve().parents[2] / "docs" / "ortm_knowledge.json"


# ── Helpers ────────────────────────────────────────────────────────────────

def _to_anchors(obj: Any) -> list[str]:
    """Extrait des chaînes courtes utilisables pour l'anchoring anti-hallucination."""
    anchors: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            anchors.extend(_to_anchors(v))
    elif isinstance(obj, list):
        for item in obj:
            anchors.extend(_to_anchors(item))
    elif isinstance(obj, bool):
        pass
    elif obj is not None:
        s = str(obj).strip()
        if 0 < len(s) <= 200:
            anchors.append(s)
    # Déduplique sans changer l'ordre
    seen: set[str] = set()
    out: list[str] = []
    for a in anchors:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def _load_ortm_knowledge() -> list[dict[str, Any]]:
    if not _ORTM_KNOWLEDGE_PATH.exists():
        return []
    try:
        with _ORTM_KNOWLEDGE_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except (OSError, ValueError) as exc:
        log.warning("Impossible de lire ortm_knowledge.json: %s", exc)
    return []


_HELP_TOPICS: dict[str, str] = {
    "inscription": """Création de compte Mada-DAM :
1. Depuis l'accueil, cliquez sur « Créer un compte ».
2. Saisissez votre nom, votre e-mail valide et un mot de passe sécurisé.
3. Un e-mail de confirmation vous est envoyé (vérifiez vos spams).
4. Cliquez sur le lien de validation : votre compte est prêt.

Vos informations sont protégées conformément à la loi malgache sur la protection des données.""",
    "achat_credits": """Acheter des crédits Mada-DAM :
1. Connectez-vous, puis allez dans la rubrique « Crédits ».
2. Choisissez un pack (Découverte, Standard, Premium, Pro Archive).
3. Sélectionnez votre moyen de paiement (MVola, Orange Money, Airtel Money, BNI, BFV).
4. Validez le versement : pour MVola/Orange/Airtel, indiquez la référence ; pour un virement, téléversez l'avis d'opération.
5. Une fois la validation manuelle ou automatique effectuée, vos crédits sont disponibles immédiatement sur votre portefeuille.

Ils se consomment UNIQUEMENT au clic sur un média payant, jamais automatiquement.""",
    "telechargement": """Télécharger un média Mada-DAM :
1. Ouvrez la fiche d'un média. La mention « Gratuit » ou « N crédits » s'affiche.
2. Cliquez sur le bouton d'action (lecture ou téléchargement). S'il est payant, les crédits sont débités de votre portefeuille UNE SEULE FOIS : vous y avez ensuite accès à vie.
3. Pour les médias téléchargeables, un bouton « Télécharger » apparaît une fois le contenu débloqué.

Les droits de téléchargement respectent l'étiquette du média (PUBLIC, AUTH, PRIVÉ).""",
    "favoris": """Gérer ses favoris :
- Sur chaque fiche média, cliquez sur l'étoile ⭐ pour ajouter / retirer des favoris.
- Retrouvez-les tous dans l'espace « Mon compte → Favoris ».
- Aucun crédit n'est consommé pour ajouter un contenu en favori.""",
    "assistance": """Contacter l'assistance Mada-DAM :
- E-mail : support.mada-dam@ortm.mg
- Horaires : du lundi au vendredi, 8h00 – 17h00 (heure Antananarivo).
- Pour un paiement en attente de validation, merci de préciser la référence de transaction, le moyen de paiement et l'e-mail du compte.

Nous répondons sous 24 heures ouvrées.""",
}


# ── Implémentations individuelles de chaque outil ──────────────────────────


def _exec_search_media(db: Session, params: dict[str, Any]) -> ToolResult:
    query_text = (params.get("query") or "").strip()
    category = (params.get("category") or "").strip()
    media_type = (params.get("media_type") or "").strip()
    sort = (params.get("sort") or "recent").strip().lower()
    try:
        limit = max(1, min(_MAX_MEDIAS, int(params.get("limit") or 8)))
    except (TypeError, ValueError):
        limit = 8

    q = db.query(models.Media).filter(
        models.Media.est_supprime.is_(False),
        models.Media.statut == "VALIDE",
        models.Media.est_public.is_(True),
    )
    if category:
        q = q.filter(func.lower(models.Media.categorie).contains(category.lower()))
    if media_type:
        mt = media_type.upper()
        q = q.filter(models.Media.type_media == mt)
    if query_text:
        like = f"%{query_text.lower()}%"
        q = q.filter(
            or_(
                func.lower(models.Media.titre).contains(query_text.lower()),
                func.lower(func.coalesce(models.Media.description, "")).contains(query_text.lower()),
                func.lower(func.coalesce(models.Media.tags, "")).contains(query_text.lower()),
            )
        )
    if sort == "popular":
        q = q.order_by((models.Media.vues + models.Media.telechargements).desc())
    elif sort == "views":
        q = q.order_by(models.Media.vues.desc())
    else:
        q = q.order_by(models.Media.date_televersement.desc())

    items = q.limit(limit).all()
    rows: list[dict[str, Any]] = []
    for m in items:
        rows.append({
            "id": int(m.id),
            "titre": m.titre,
            "categorie": m.categorie,
            "type_media": m.type_media,
            "duree_secondes": int(m.duree_secondes or 0),
            "statut": m.statut,
            "type_acces": m.type_acces,
            "prix_credits": int(m.prix_credits or 0),
            "vues": int(m.vues or 0),
            "telechargements": int(m.telechargements or 0),
            "date_televersement": m.date_televersement.isoformat() if m.date_televersement else None,
        })
    return ToolResult(
        tool_name=ToolName.SEARCH_MEDIA,
        success=True,
        data={"count": len(rows), "items": rows},
        anchors=_to_anchors(rows),
    )


def _exec_get_media_details(db: Session, params: dict[str, Any]) -> ToolResult:
    raw_ids = params.get("media_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = []
    ids: list[int] = []
    for x in raw_ids[:5]:
        try:
            ids.append(int(x))
        except (TypeError, ValueError):
            continue
    if not ids:
        return ToolResult(
            tool_name=ToolName.GET_MEDIA_DETAILS,
            success=False,
            data={"items": []},
            error="Aucun identifiant média valide fourni.",
        )

    items = (
        db.query(models.Media)
        .filter(
            models.Media.id.in_(ids),
            models.Media.est_supprime.is_(False),
            models.Media.statut == "VALIDE",
        )
        .limit(5)
        .all()
    )
    rows: list[dict[str, Any]] = []
    for m in items:
        rows.append({
            "id": int(m.id),
            "titre": m.titre,
            "description": m.description,
            "categorie": m.categorie,
            "type_media": m.type_media,
            "duree_secondes": int(m.duree_secondes or 0),
            "vues": int(m.vues or 0),
            "telechargements": int(m.telechargements or 0),
            "reactions": int(m.reactions or 0),
            "type_acces": m.type_acces,
            "prix_credits": int(m.prix_credits or 0),
            "droits_telechargement": m.droits_telchargement,
            "est_telechargeable": bool(m.est_telechargeable),
            "date_televersement": m.date_televersement.isoformat() if m.date_televersement else None,
        })
    return ToolResult(
        tool_name=ToolName.GET_MEDIA_DETAILS,
        success=True,
        data={"count": len(rows), "items": rows},
        anchors=_to_anchors(rows),
    )


def _exec_get_credit_packs(db: Session, params: dict[str, Any]) -> ToolResult:
    nom_pack = (params.get("nom_pack") or "").strip().lower()
    q = db.query(models.CreditPack).filter(models.CreditPack.est_actif.is_(True))
    if nom_pack:
        q = q.filter(func.lower(models.CreditPack.nom).contains(nom_pack))
    q = q.order_by(models.CreditPack.ordre_affichage.asc(), models.CreditPack.prix_ariary.asc())
    packs = q.limit(_MAX_PACKS).all()
    rows = [
        {
            "id": int(p.id),
            "nom": p.nom,
            "prix_ariary": int(p.prix_ariary),
            "credits": int(p.credits),
            "description": p.description,
        }
        for p in packs
    ]
    # Lignes supplémentaires pour anchoring : "Pack Découverte : 50 crédits pour 5 000 Ar"
    anchors = _to_anchors(rows)
    for p in packs:
        anchors.append(f"{p.nom} : {int(p.credits)} crédits pour {int(p.prix_ariary)} Ar")
    return ToolResult(
        tool_name=ToolName.GET_CREDIT_PACKS,
        success=True,
        data={"count": len(rows), "items": rows},
        anchors=anchors,
    )


def _exec_get_payment_methods(db: Session) -> ToolResult:
    methods = (
        db.query(models.PaymentMethod)
        .filter(models.PaymentMethod.est_actif.is_(True))
        .order_by(models.PaymentMethod.ordre_affichage.asc(), models.PaymentMethod.nom.asc())
        .limit(_MAX_PAYMENT_METHODS)
        .all()
    )
    rows = [
        {
            "id": int(m.id),
            "nom": m.nom,
            "type_methode": m.type_methode,
            "numero_compte": m.numero_compte,
            "nom_titulaire": m.nom_titulaire,
            "description": m.description,
        }
        for m in methods
    ]
    return ToolResult(
        tool_name=ToolName.GET_PAYMENT_METHODS,
        success=True,
        data={"count": len(rows), "items": rows},
        anchors=_to_anchors(rows),
    )


def _exec_get_wallet_balance(db: Session, current_user: models.Utilisateur | None) -> ToolResult:
    not_connected = {
        "solde": 0,
        "connecte": False,
        "message": "Connectez-vous pour consulter votre portefeuille et recharger vos crédits.",
        "transactions": [],
    }
    if current_user is None or not getattr(current_user, "id", None):
        return ToolResult(
            tool_name=ToolName.GET_WALLET_BALANCE,
            success=True,
            data=not_connected,
            anchors=_to_anchors(not_connected),
        )

    wallet = (
        db.query(models.Wallet)
        .filter(models.Wallet.utilisateur_id == int(current_user.id))
        .one_or_none()
    )
    solde = int(wallet.solde) if wallet else 0
    txs: list[dict[str, Any]] = []
    if wallet:
        rows = (
            db.query(models.CreditTransaction)
            .filter(models.CreditTransaction.wallet_id == int(wallet.id))
            .order_by(models.CreditTransaction.date_creation.desc())
            .limit(_MAX_WALLET_TX)
            .all()
        )
        for t in rows:
            txs.append({
                "type_operation": t.type_operation,
                "montant": int(t.montant),
                "solde_avant": int(t.solde_avant),
                "solde_apres": int(t.solde_apres),
                "motif": t.motif,
                "date_creation": t.date_creation.isoformat() if t.date_creation else None,
            })
    data = {
        "solde": solde,
        "connecte": True,
        "transactions": txs,
    }
    anchors = _to_anchors(data)
    anchors.append(f"{solde} crédits")
    anchors.append(f"solde: {solde}")
    return ToolResult(
        tool_name=ToolName.GET_WALLET_BALANCE,
        success=True,
        data=data,
        anchors=anchors,
    )


def _exec_get_statistics(db: Session, params: dict[str, Any]) -> ToolResult:
    group_by = (params.get("group_by") or "total").strip().lower()
    total_medias = int(
        db.query(func.count(models.Media.id))
        .filter(
            models.Media.est_supprime.is_(False),
            models.Media.statut == "VALIDE",
            models.Media.est_public.is_(True),
        )
        .scalar()
        or 0
    )
    total_vues = int(
        db.query(func.coalesce(func.sum(models.Media.vues), 0))
        .filter(
            models.Media.est_supprime.is_(False),
            models.Media.statut == "VALIDE",
        )
        .scalar()
        or 0
    )
    total_telechargements = int(
        db.query(func.coalesce(func.sum(models.Media.telechargements), 0))
        .filter(
            models.Media.est_supprime.is_(False),
            models.Media.statut == "VALIDE",
        )
        .scalar()
        or 0
    )
    breakdown: dict[str, Any] = {"total_medias": total_medias, "total_vues": total_vues, "total_telechargements": total_telechargements}
    if group_by == "category":
        rows = (
            db.query(models.Media.categorie, func.count(models.Media.id))
            .filter(
                models.Media.est_supprime.is_(False),
                models.Media.statut == "VALIDE",
                models.Media.est_public.is_(True),
                models.Media.categorie.isnot(None),
            )
            .group_by(models.Media.categorie)
            .all()
        )
        breakdown["par_categorie"] = [{"categorie": c or "Autres", "count": int(n)} for c, n in rows]
    elif group_by == "mediatype":
        rows = (
            db.query(models.Media.type_media, func.count(models.Media.id))
            .filter(
                models.Media.est_supprime.is_(False),
                models.Media.statut == "VALIDE",
                models.Media.est_public.is_(True),
            )
            .group_by(models.Media.type_media)
            .all()
        )
        breakdown["par_type"] = [{"type_media": t, "count": int(n)} for t, n in rows]
    anchors = _to_anchors(breakdown)
    anchors.extend([
        f"{total_medias} medias",
        f"{total_vues} vues",
        f"{total_telechargements} telechargements",
    ])
    return ToolResult(
        tool_name=ToolName.GET_STATISTICS,
        success=True,
        data=breakdown,
        anchors=anchors,
    )


def _exec_get_ortm_knowledge() -> ToolResult:
    data = _load_ortm_knowledge()
    anchors = _to_anchors(data)
    return ToolResult(
        tool_name=ToolName.GET_ORTM_KNOWLEDGE,
        success=True,
        data={"items": data},
        anchors=anchors,
    )


def _exec_get_help_topics(params: dict[str, Any]) -> ToolResult:
    topic = (params.get("topic") or "").strip().lower()
    if not topic:
        data = {
            "rubriques": sorted(_HELP_TOPICS.keys()),
            "description": "Rubriques d'aide disponibles. Indiquez la rubrique qui vous intéresse.",
        }
        return ToolResult(
            tool_name=ToolName.GET_HELP_TOPICS,
            success=True,
            data=data,
            anchors=list(_HELP_TOPICS.keys()),
        )
    # Cherche la rubrique la plus proche
    for key, texte in _HELP_TOPICS.items():
        if key == topic or key in topic or topic in key:
            return ToolResult(
                tool_name=ToolName.GET_HELP_TOPICS,
                success=True,
                data={"topic": key, "texte": texte},
                anchors=[key] + _to_anchors(texte),
            )
    # Fallback : rubrique générique
    generic = "Rubrique introuvable. Rubriques disponibles : " + ", ".join(sorted(_HELP_TOPICS.keys()))
    return ToolResult(
        tool_name=ToolName.GET_HELP_TOPICS,
        success=False,
        data={"topics": sorted(_HELP_TOPICS.keys()), "demande": topic},
        anchors=sorted(_HELP_TOPICS.keys()),
        error=generic,
    )


# ── Orchestrateur public ───────────────────────────────────────────────────


def execute_tool_calls(
    db: Session,
    tool_calls: list[ToolCall],
    *,
    current_user: models.Utilisateur | None,
) -> list[ToolResult]:
    """Exécute une liste d'appels d'outils.

    - Ignore silencieusement les outils inconnus (retour ToolResult.success=False)
    - Ne lève JAMAIS d'exception au caller : erreurs → ToolResult.error
    - Sécurité : get_wallet_balance utilise current_user.id, JAMAIS params.user_id
    """
    results: list[ToolResult] = []
    if not tool_calls:
        return results
    for call in tool_calls:
        params = call.params if isinstance(call.params, dict) else {}
        try:
            if call.name == ToolName.SEARCH_MEDIA:
                results.append(_exec_search_media(db, params))
            elif call.name == ToolName.GET_MEDIA_DETAILS:
                results.append(_exec_get_media_details(db, params))
            elif call.name == ToolName.GET_CREDIT_PACKS:
                results.append(_exec_get_credit_packs(db, params))
            elif call.name == ToolName.GET_PAYMENT_METHODS:
                results.append(_exec_get_payment_methods(db))
            elif call.name == ToolName.GET_WALLET_BALANCE:
                # Règle de sécurité : ignorer tout user_id venant de params
                results.append(_exec_get_wallet_balance(db, current_user))
            elif call.name == ToolName.GET_STATISTICS:
                results.append(_exec_get_statistics(db, params))
            elif call.name == ToolName.GET_ORTM_KNOWLEDGE:
                results.append(_exec_get_ortm_knowledge())
            elif call.name == ToolName.GET_HELP_TOPICS:
                results.append(_exec_get_help_topics(params))
            else:
                results.append(ToolResult(
                    tool_name=call.name,
                    success=False,
                    data=None,
                    error=f"Outil inconnu : {call.name.value}",
                ))
        except Exception as exc:  # noqa: BLE001
            log.exception("Erreur d'exécution outil %s: %s", call.name.value, exc)
            results.append(ToolResult(
                tool_name=call.name,
                success=False,
                data=None,
                error=f"Erreur d'exécution: {type(exc).__name__}",
            ))
    return results


def format_tool_results_for_anchoring(results: list[ToolResult]) -> tuple[str, list[str], list[int]]:
    """Construit :
    - un bloc texte JSON prêt pour VERIFIED_TOOL_RESULTS du prompt
    - la liste plate des ancres d'ancrage
    - la liste des IDs médias trouvés (pour recommandations)
    """
    if not results:
        return "", [], []
    clean: list[dict[str, Any]] = []
    all_anchors: list[str] = []
    media_ids: list[int] = []
    for r in results:
        entry = {
            "tool": r.tool_name.value,
            "success": r.success,
            "data": r.data,
        }
        if r.error:
            entry["error"] = r.error
        clean.append(entry)
        for a in r.anchors:
            if a not in all_anchors:
                all_anchors.append(a)
        # Agrège les IDs médias trouvés par search_media / get_media_details
        try:
            items = (r.data or {}).get("items") if isinstance(r.data, dict) else None
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and "id" in it and "titre" in it:
                        try:
                            mid = int(it["id"])
                            if mid not in media_ids:
                                media_ids.append(mid)
                        except (TypeError, ValueError):
                            pass
        except Exception:  # noqa: BLE001
            pass
    try:
        blob = json.dumps(clean, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        blob = str(clean)
    return blob, all_anchors, media_ids
