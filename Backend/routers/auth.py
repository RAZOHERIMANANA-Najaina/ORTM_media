from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

import models
import schemas
from core.config import get_settings
from core.security import create_access_token, verify_password
from database import get_db
from dependencies.auth import get_current_user, get_optional_current_user
from dependencies.permissions import permissions_for_user
from services.audit_service import (
    ACTION_CONNEXION_ECHEC,
    ACTION_CONNEXION_SUCCES,
    ACTION_DECONNEXION,
    enregistrer_audit,
)
from typing import Optional

router = APIRouter(prefix="/auth", tags=["Authentification"])
legacy_router = APIRouter(prefix="/utilisateurs", tags=["Authentification"])


def _user_payload(user: models.Utilisateur, db: Session) -> schemas.AuthenticatedUserResponse:
    role = schemas.RoleResponse.model_validate(user.role) if user.role else None
    return schemas.AuthenticatedUserResponse(
        id=user.id,
        nom=user.nom,
        email=user.email,
        role_id=user.role_id,
        est_verifie=user.est_verifie,
        date_creation=user.date_creation,
        photo_profil=user.photo_profil,
        role=role,
        permissions=sorted(permissions_for_user(user, db)),
    )


def _set_session_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        max_age=settings.jwt_access_token_expire_minutes * 60,
        httponly=True,
        secure=settings.secure_cookies,
        samesite="lax",
        path="/",
    )


def _authenticate(
    identification: schemas.UtilisateurLogin,
    request: Request,
    response: Response,
    db: Session,
) -> schemas.TokenResponse:
    normalized_email = identification.email.strip().lower()
    user = (
        db.query(models.Utilisateur)
        .options(joinedload(models.Utilisateur.role))
        .filter(func.lower(models.Utilisateur.email) == normalized_email)
        .first()
    )
    
    if not user:
        enregistrer_audit(
            db=db,
            action=ACTION_CONNEXION_ECHEC,
            details=f"Tentative de connexion avec un email inexistant : {identification.email}",
            utilisateur_id=None,
            request=request,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Utilisateur introuvable. Veuillez vérifier votre adresse email.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not verify_password(identification.mot_de_passe, user.mot_de_passe):
        enregistrer_audit(
            db=db,
            action=ACTION_CONNEXION_ECHEC,
            details="Tentative de connexion échouée : Mot de passe incorrect.",
            utilisateur_id=user.id,
            request=request,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Mot de passe incorrect. Veuillez réessayer.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if user.est_supprime:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Ce compte est désactivé.")

    token = create_access_token(data={"sub": str(user.id)})
    _set_session_cookie(response, token)
    enregistrer_audit(
        db=db,
        action=ACTION_CONNEXION_SUCCES,
        details="Connexion réussie.",
        utilisateur_id=user.id,
        request=request,
    )
    return schemas.TokenResponse(access_token=token, user=_user_payload(user, db))


@router.post("/login", response_model=schemas.TokenResponse)
def login(
    identification: schemas.UtilisateurLogin,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> schemas.TokenResponse:
    return _authenticate(identification, request, response, db)


@legacy_router.post("/login", response_model=schemas.TokenResponse)
def legacy_login(
    identification: schemas.UtilisateurLogin,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> schemas.TokenResponse:
    """Compatibilité temporaire pour les anciens clients pendant la migration JWT."""
    return _authenticate(identification, request, response, db)


@router.get("/me", response_model=schemas.AuthenticatedUserResponse)
def me(
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> schemas.AuthenticatedUserResponse:
    return _user_payload(current_user, db)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    if current_user:
        enregistrer_audit(
            db=db,
            action=ACTION_DECONNEXION,
            details="Déconnexion.",
            utilisateur_id=current_user.id,
            request=request,
        )
    response.delete_cookie(key=get_settings().cookie_name, path="/")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
