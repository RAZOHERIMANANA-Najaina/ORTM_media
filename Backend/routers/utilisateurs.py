import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

import models
import schemas
from core.security import get_password_hash
from database import get_db
from dependencies.auth import get_current_user
from dependencies.permissions import has_permission, is_platform_admin, require_permissions
from services.audit_service import (
    ACTION_CREATION_UTILISATEUR,
    ACTION_INSCRIPTION,
    ACTION_MODIFICATION_PROFIL,
    ACTION_MODIFICATION_UTILISATEUR,
    ACTION_RESTAURATION_UTILISATEUR,
    ACTION_SUPPRESSION_UTILISATEUR,
    enregistrer_audit,
)

router = APIRouter(prefix="/utilisateurs", tags=["Utilisateurs"])
PROFILE_UPLOAD_DIR = Path("uploads/profils")
PROFILE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _find_user_or_404(db: Session, user_id: int) -> models.Utilisateur:
    user = db.query(models.Utilisateur).filter(models.Utilisateur.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Utilisateur introuvable.")
    return user


def _create_user(
    utilisateur: schemas.UtilisateurCreate,
    role_id: int,
    request: Request,
    db: Session,
    audit_action: str,
    actor_id: Optional[int],
) -> models.Utilisateur:
    norm_email = utilisateur.email.strip().lower()
    if db.query(models.Utilisateur).filter(func.lower(models.Utilisateur.email) == norm_email).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cet email est déjà utilisé.")
    role = db.query(models.Role).filter(models.Role.id == role_id).first()
    if not role:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Le rôle spécifié n'existe pas.")

    user = models.Utilisateur(
        nom=utilisateur.nom,
        email=norm_email,
        mot_de_passe=get_password_hash(utilisateur.mot_de_passe),
        role_id=role.id,
        est_verifie=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    enregistrer_audit(
        db=db,
        action=audit_action,
        details=f"Création du compte #{user.id} avec le rôle {role.nom}.",
        utilisateur_id=actor_id or user.id,
        request=request,
        element_type="UTILISATEUR",
        element_id=user.id,
    )
    return user


@router.post("/", response_model=schemas.UtilisateurResponse, status_code=status.HTTP_201_CREATED)
def creer_utilisateur(
    utilisateur: schemas.UtilisateurCreate,
    request: Request,
    db: Session = Depends(get_db),
):
    """Inscription publique : le rôle est obligatoirement le rôle Client."""
    if utilisateur.role_id is not None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Le rôle est attribué par un administrateur.")
    role = db.query(models.Role).filter(models.Role.nom == "Client").first()
    if not role:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Le rôle Client est indisponible.")
    return _create_user(utilisateur, role.id, request, db, ACTION_INSCRIPTION, None)


@router.post("/admin", response_model=schemas.UtilisateurResponse, status_code=status.HTTP_201_CREATED)
def creer_utilisateur_admin(
    utilisateur: schemas.UtilisateurCreate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("users.create")),
    db: Session = Depends(get_db),
):
    if utilisateur.role_id is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Un rôle doit être choisi.")
    return _create_user(utilisateur, utilisateur.role_id, request, db, ACTION_CREATION_UTILISATEUR, current_user.id)


@router.get("/", response_model=list[schemas.UtilisateurResponse])
def lister_utilisateurs(
    skip: int = 0,
    limit: int = 100,
    inclure_supprimes: bool = False,
    current_user: models.Utilisateur = Depends(require_permissions("users.read")),
    db: Session = Depends(get_db),
):
    if inclure_supprimes and not is_platform_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès réservé à l'administration.")
    query = db.query(models.Utilisateur)
    if not inclure_supprimes:
        query = query.filter(models.Utilisateur.est_supprime.is_(False))
    return query.offset(skip).limit(min(limit, 500)).all()


@router.put("/profil/{user_id}", response_model=schemas.UtilisateurResponse)
def modifier_son_profil(
    user_id: int,
    updates: schemas.UtilisateurSelfUpdate,
    request: Request,
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez modifier que votre profil.")
    user = _find_user_or_404(db, user_id)
    changes: list[str] = []
    if updates.email and updates.email.strip().lower() != user.email.lower():
        norm_email = updates.email.strip().lower()
        if db.query(models.Utilisateur).filter(func.lower(models.Utilisateur.email) == norm_email, models.Utilisateur.id != user_id).first():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cet e-mail est déjà utilisé.")
        user.email = norm_email
        changes.append("email")
    if updates.nom is not None and updates.nom != user.nom:
        user.nom = updates.nom
        changes.append("nom")
    if updates.mot_de_passe:
        user.mot_de_passe = get_password_hash(updates.mot_de_passe)
        changes.append("mot_de_passe")
    if updates.photo_profil is not None:
        user.photo_profil = updates.photo_profil
        changes.append("photo")
    db.commit()
    db.refresh(user)
    if changes:
        enregistrer_audit(
            db=db,
            action=ACTION_MODIFICATION_PROFIL,
            details=f"Profil mis à jour : {', '.join(changes)}.",
            utilisateur_id=current_user.id,
            request=request,
            element_type="UTILISATEUR",
            element_id=user.id,
        )
    return user


@router.post("/profil/{user_id}/photo", response_model=schemas.UtilisateurResponse)
def uploader_photo_profil(
    user_id: int,
    request: Request,
    file: Optional[UploadFile] = File(None),
    fichier: Optional[UploadFile] = File(None),
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.id != user_id and not is_platform_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez modifier que votre photo de profil.")
    upload_file = file or fichier
    if not upload_file:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Aucune image n'a été transmise.")
    extension = Path(upload_file.filename or "").suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Format d'image non autorisé.")

    # Validation taille maximale (5 Mo)
    MAX_PHOTO_SIZE = 5 * 1024 * 1024
    content = upload_file.file.read()
    if len(content) > MAX_PHOTO_SIZE:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="La photo de profil ne doit pas dépasser 5 Mo.")

    user = _find_user_or_404(db, user_id)
    filename = f"profil_{user_id}_{uuid4().hex}{extension}"
    destination = PROFILE_UPLOAD_DIR / filename
    with destination.open("wb") as buffer:
        buffer.write(content)
    previous_path = Path(user.photo_profil) if user.photo_profil else None
    user.photo_profil = destination.as_posix()
    db.commit()
    db.refresh(user)
    if previous_path and previous_path.is_file() and PROFILE_UPLOAD_DIR.resolve() in previous_path.resolve().parents:
        previous_path.unlink(missing_ok=True)
    enregistrer_audit(
        db=db,
        action=ACTION_MODIFICATION_PROFIL,
        details="Photo de profil téléversée.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="UTILISATEUR",
        element_id=user.id,
    )
    return user


@router.get("/{user_id}", response_model=schemas.UtilisateurResponse)
def obtenir_utilisateur(
    user_id: int,
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.id != user_id and not has_permission(current_user, db, "users.read"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès refusé.")
    return _find_user_or_404(db, user_id)


@router.put("/{user_id}", response_model=schemas.UtilisateurResponse)
def modifier_utilisateur(
    user_id: int,
    updates: schemas.UtilisateurUpdate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("users.update")),
    db: Session = Depends(get_db),
):
    user = _find_user_or_404(db, user_id)
    changes: list[str] = []
    if updates.email and updates.email.strip().lower() != user.email.lower():
        norm_email = updates.email.strip().lower()
        if db.query(models.Utilisateur).filter(func.lower(models.Utilisateur.email) == norm_email, models.Utilisateur.id != user_id).first():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cet e-mail est déjà utilisé.")
        user.email = norm_email
        changes.append("email")
    if updates.nom is not None and updates.nom != user.nom:
        user.nom = updates.nom
        changes.append("nom")
    if updates.role_id is not None and updates.role_id != user.role_id:
        role = db.query(models.Role).filter(models.Role.id == updates.role_id).first()
        if not role:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rôle introuvable.")
        user.role_id = role.id
        changes.append("rôle")
    if updates.est_verifie is not None and updates.est_verifie != user.est_verifie:
        user.est_verifie = updates.est_verifie
        changes.append("vérification")
    if updates.photo_profil is not None:
        user.photo_profil = updates.photo_profil
        changes.append("photo")
    db.commit()
    db.refresh(user)
    if changes:
        enregistrer_audit(
            db=db,
            action=ACTION_MODIFICATION_UTILISATEUR,
            details=f"Compte #{user.id} modifié : {', '.join(changes)}.",
            utilisateur_id=current_user.id,
            request=request,
            element_type="UTILISATEUR",
            element_id=user.id,
        )
    return user


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def supprimer_utilisateur(
    user_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("users.delete")),
    db: Session = Depends(get_db),
):
    if current_user.id == user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Vous ne pouvez pas supprimer votre propre compte.")
    user = _find_user_or_404(db, user_id)
    user.est_supprime = True
    user.date_suppression = datetime.now(timezone.utc).replace(tzinfo=None)
    db.commit()
    enregistrer_audit(
        db=db,
        action=ACTION_SUPPRESSION_UTILISATEUR,
        details=f"Compte #{user.id} placé dans la corbeille.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="UTILISATEUR",
        element_id=user.id,
    )


@router.post("/{user_id}/restaurer", response_model=schemas.UtilisateurResponse)
def restaurer_utilisateur(
    user_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("users.update")),
    db: Session = Depends(get_db),
):
    user = _find_user_or_404(db, user_id)
    user.est_supprime = False
    user.date_suppression = None
    db.commit()
    db.refresh(user)
    enregistrer_audit(
        db=db,
        action=ACTION_RESTAURATION_UTILISATEUR,
        details=f"Compte #{user.id} restauré.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="UTILISATEUR",
        element_id=user.id,
    )
    return user
