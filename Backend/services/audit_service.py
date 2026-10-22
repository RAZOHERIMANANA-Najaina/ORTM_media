"""
Service de traçabilité et journalisation d'audit pour Mada-DAM ORTM.
Enregistre de manière fiable et sécurisée toutes les actions critiques sur la plateforme.
"""

from datetime import datetime, timezone
from typing import Optional
from fastapi import Request
from sqlalchemy.orm import Session
import models


# Constantes des actions standardisées
ACTION_CONNEXION_SUCCES = "CONNEXION_SUCCES"
ACTION_CONNEXION_ECHEC = "CONNEXION_ECHEC"
ACTION_DECONNEXION = "DECONNEXION"
ACTION_INSCRIPTION = "INSCRIPTION"
ACTION_CREATION_UTILISATEUR = "CREATION_UTILISATEUR"
ACTION_MODIFICATION_UTILISATEUR = "MODIFICATION_UTILISATEUR"
ACTION_MODIFICATION_PROFIL = "MODIFICATION_PROFIL"
ACTION_MODIFICATION_MDP = "MODIFICATION_MOT_DE_PASSE"
ACTION_SUPPRESSION_UTILISATEUR = "SUPPRESSION_UTILISATEUR"
ACTION_RESTAURATION_UTILISATEUR = "RESTAURATION_UTILISATEUR"

ACTION_TELEVERSEMENT_MEDIA = "TELEVERSEMENT_MEDIA"
ACTION_MODIFICATION_MEDIA = "MODIFICATION_MEDIA"
ACTION_VALIDATION_MEDIA = "VALIDATION_MEDIA"
ACTION_REJET_MEDIA = "REJET_MEDIA"
ACTION_ARCHIVAGE_MEDIA = "ARCHIVAGE_MEDIA"
ACTION_SUPPRESSION_MEDIA = "SUPPRESSION_MEDIA"
ACTION_RESTAURATION_MEDIA = "RESTAURATION_MEDIA"
ACTION_TELECHARGEMENT_MEDIA = "TELECHARGEMENT_MEDIA"

ACTION_NOUVELLE_VERSION = "NOUVELLE_VERSION"
ACTION_AJOUT_ANNOTATION = "AJOUT_ANNOTATION"
ACTION_ANALYSE_IA = "ANALYSE_IA"
ACTION_TRANSCRIPTION_STT = "TRANSCRIPTION_STT"

ACTION_CREATION_ROLE = "CREATION_ROLE"


def extraire_ip(request: Optional[Request]) -> str:
    """Extrait l'adresse IP cliente depuis la requête FastAPI."""
    if not request:
        return "127.0.0.1"

    # Vérifier l'en-tête X-Forwarded-For (si derrière un reverse proxy / load balancer)
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()

    # Vérifier l'en-tête X-Real-IP
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()

    # Client direct
    if request.client and request.client.host:
        return request.client.host

    return "127.0.0.1"


def enregistrer_audit(
    db: Session,
    action: str,
    details: Optional[str] = None,
    utilisateur_id: Optional[int] = None,
    adresse_ip: Optional[str] = None,
    request: Optional[Request] = None,
    element_type: Optional[str] = None,
    element_id: Optional[int] = None,
) -> Optional[models.JournalAudit]:
    """
    Enregistre un événement dans la table `journal_audits`.
    Gère les erreurs silencieusement pour ne pas bloquer les transactions métier.
    """
    try:
        ip = adresse_ip or extraire_ip(request)

        entree = models.JournalAudit(
            action=action,
            details=details,
            utilisateur_id=utilisateur_id,
            adresse_ip=ip,
            date_action=datetime.now(timezone.utc).replace(tzinfo=None),
            element_type=element_type,
            element_id=element_id,
            est_restaure=False,
        )
        db.add(entree)
        db.commit()
        db.refresh(entree)
        return entree
    except Exception as e:
        print(f"[AUDIT] Erreur lors de l'enregistrement de l'audit '{action}': {e}")
        try:
            db.rollback()
        except Exception:
            pass
        return None
