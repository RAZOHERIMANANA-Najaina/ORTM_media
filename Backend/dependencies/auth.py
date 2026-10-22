from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

import models
from core.config import get_settings
from core.security import decode_access_token
from database import get_db

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)

_CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Session invalide ou expirée.",
    headers={"WWW-Authenticate": "Bearer"},
)


def _resolve_token(request: Request, bearer_token: Optional[str]) -> Optional[str]:
    return (
        bearer_token 
        or request.cookies.get(get_settings().cookie_name)
        or request.query_params.get("token")
    )


def _user_from_token(token: str, db: Session) -> models.Utilisateur:
    from jose import jwt, JWTError
    try:
        payload = decode_access_token(token)
        subject = payload.get("sub")
        if not subject:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Jeton d'authentification malformé (identifiant manquant).",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user_id = int(subject)
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Votre session a expiré. Veuillez vous reconnecter.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except (JWTError, TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Jeton de session invalide.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = (
        db.query(models.Utilisateur)
        .filter(models.Utilisateur.id == user_id)
        .first()
    )
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Le compte associé à cette session n'existe plus.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if user.est_supprime:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Votre compte a été désactivé par un administrateur.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


async def get_current_user(
    request: Request,
    bearer_token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> models.Utilisateur:
    token = _resolve_token(request, bearer_token)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Aucun jeton d'authentification n'a été fourni.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _user_from_token(token, db)


async def get_optional_current_user(
    request: Request,
    bearer_token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> Optional[models.Utilisateur]:
    token = _resolve_token(request, bearer_token)
    if not token:
        return None
    try:
        return _user_from_token(token, db)
    except Exception:
        return None
