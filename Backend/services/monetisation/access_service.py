import unicodedata
from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from typing import Tuple, Optional
from datetime import datetime, timezone
import models
from services.monetisation.wallet_service import debiter_wallet


def _est_role_interne(db: Session, user: Optional[models.Utilisateur]) -> bool:
    """
    Détermine si l'utilisateur possède un rôle interne (ADMINISTRATEUR, VALIDEUR, JOURNALISTE, etc.)
    qui ne doit jamais être soumis à la facturation ou au débit de crédits.
    Seul le rôle CLIENT est soumis aux crédits.
    """
    if not user:
        return False
    role_nom = ""
    if user.role and user.role.nom:
        role_nom = user.role.nom
    elif getattr(user, "role_id", None):
        r = db.query(models.Role).filter(models.Role.id == user.role_id).first()
        if r and r.nom:
            role_nom = r.nom
    if not role_nom:
        return False
    norm = unicodedata.normalize("NFKD", role_nom).encode("ascii", "ignore").decode("ascii").strip().upper()
    return norm != "CLIENT"


def verifier_acces_media(
    db: Session,
    media_id: int,
    utilisateur_id: Optional[int] = None,
    current_user: Optional[models.Utilisateur] = None,
    is_admin: bool = False
) -> Tuple[bool, str, Optional[int]]:
    """
    Vérifie si l'utilisateur a le droit de visionner ou consommer le média.
    Renvoie (a_acces: bool, motif: str, prix_credits: int).

    RÈGLE MÉTIER :
    Seul le rôle 'CLIENT' est soumis au système de crédits.
    Tous les rôles internes (ADMINISTRATEUR, JOURNALISTE, VALIDEUR, etc.)
    bénéficient d'un accès direct et gratuit aux contenus payants (crédits consommés = 0).
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    prix = media.prix_credits if media.type_acces == "PAYANT" else 0

    # Cas 1 : Contenu gratuit
    if media.type_acces != "PAYANT" or (media.prix_credits or 0) == 0:
        return True, "GRATUIT", 0

    # Résolution de current_user si non fourni
    if not current_user and utilisateur_id:
        current_user = db.query(models.Utilisateur).filter(models.Utilisateur.id == utilisateur_id).first()

    # Cas 2 : Visiteur anonyme sur contenu payant
    if not current_user and not utilisateur_id:
        return False, "NON_CONNECTE", prix

    user_id = current_user.id if current_user else utilisateur_id

    # Cas 3 : Administrateur de la plateforme
    if is_admin:
        return True, "ADMIN", 0

    # Cas 4 : Rôles internes (Journaliste, Valideur, etc.)
    if _est_role_interne(db, current_user):
        return True, "ROLE_INTERNE", 0

    # Cas 5 : Propriétaire / Auteur du média
    if media.proprietaire_id == user_id:
        return True, "PROPRIETAIRE", 0

    # Cas 6 : Droit d'accès déjà acheté / débloqué pour un CLIENT
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    acces = (
        db.query(models.ContentAccess)
        .filter(
            models.ContentAccess.utilisateur_id == user_id,
            models.ContentAccess.media_id == media_id
        )
        .first()
    )

    if acces:
        if acces.date_expiration is None or acces.date_expiration > now:
            return True, "DEBLOQUE", prix

    return False, "NON_DEBLOQUE", prix


def debloquer_media(
    db: Session,
    media_id: int,
    utilisateur_id: int,
    current_user: Optional[models.Utilisateur] = None,
) -> Tuple[models.ContentAccess, Optional[models.Wallet], int]:
    """
    Débloque un média payant pour l'utilisateur.
    Si l'utilisateur a un rôle interne (non CLIENT), aucun crédit n'est débité.
    Si le média est gratuit ou déjà débloqué, ne débite rien.
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    if not current_user and utilisateur_id:
        current_user = db.query(models.Utilisateur).filter(models.Utilisateur.id == utilisateur_id).first()

    # Cas Rôle Interne (Admin, Journaliste, Valideur, etc.) : accès direct sans débit
    if _est_role_interne(db, current_user):
        acces = (
            db.query(models.ContentAccess)
            .filter(
                models.ContentAccess.utilisateur_id == utilisateur_id,
                models.ContentAccess.media_id == media_id
            )
            .first()
        )
        if not acces:
            acces = models.ContentAccess(
                utilisateur_id=utilisateur_id,
                media_id=media_id,
                credits_payes=0,
                type_acces="PERMANENT",
                date_expiration=None
            )
            db.add(acces)
            db.commit()
            db.refresh(acces)
        wallet = db.query(models.Wallet).filter(models.Wallet.utilisateur_id == utilisateur_id).first()
        return acces, wallet, 0

    # Si le média est gratuit, on ne débite aucun crédit
    if media.type_acces != "PAYANT" or (media.prix_credits or 0) == 0:
        acces = (
            db.query(models.ContentAccess)
            .filter(
                models.ContentAccess.utilisateur_id == utilisateur_id,
                models.ContentAccess.media_id == media_id
            )
            .first()
        )
        if not acces:
            acces = models.ContentAccess(
                utilisateur_id=utilisateur_id,
                media_id=media_id,
                credits_payes=0,
                type_acces="PERMANENT",
                date_expiration=None
            )
            db.add(acces)
            db.commit()
            db.refresh(acces)
        wallet = db.query(models.Wallet).filter(models.Wallet.utilisateur_id == utilisateur_id).first()
        return acces, wallet, 0

    # Vérification si déjà débloqué
    acces_existant = (
        db.query(models.ContentAccess)
        .filter(
            models.ContentAccess.utilisateur_id == utilisateur_id,
            models.ContentAccess.media_id == media_id
        )
        .first()
    )

    if acces_existant and (acces_existant.date_expiration is None or acces_existant.date_expiration > datetime.now(timezone.utc).replace(tzinfo=None)):
        wallet = db.query(models.Wallet).filter(models.Wallet.utilisateur_id == utilisateur_id).first()
        return acces_existant, wallet, 0

    prix = media.prix_credits or 0

    # Débit transactionnel du wallet client
    wallet, tx = debiter_wallet(
        db=db,
        utilisateur_id=utilisateur_id,
        montant=prix,
        motif=f"Déblocage du contenu payant #{media.id} : {media.titre[:80]}",
        reference_type="MEDIA",
        reference_id=media.id,
        type_operation="DEBLOCAGE_CONTENU"
    )

    # Création ou renouvellement de l'accès permanent
    if acces_existant:
        acces_existant.credits_payes += prix
        acces_existant.date_obtention = datetime.now(timezone.utc).replace(tzinfo=None)
        acces_existant.date_expiration = None
        acces = acces_existant
    else:
        acces = models.ContentAccess(
            utilisateur_id=utilisateur_id,
            media_id=media_id,
            credits_payes=prix,
            type_acces="PERMANENT",
            date_expiration=None
        )
        db.add(acces)

    db.commit()
    db.refresh(acces)
    db.refresh(wallet)
    return acces, wallet, prix

