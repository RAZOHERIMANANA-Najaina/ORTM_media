import unicodedata
from collections.abc import Callable

from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

import models
from database import get_db
from dependencies.auth import get_current_user


DEFAULT_ROLE_PERMISSIONS: dict[str, set[str]] = {
    "ADMINISTRATEUR": {"*"},
    "VALIDEUR": {
        "media.read", "media.update", "media.download", "metadata.read", "metadata.update", "ai.use",
    },
    "JOURNALISTE": {
        "media.read", "media.create", "media.update", "media.delete", "media.download",
        "metadata.read", "metadata.update", "ai.use", "favorites.manage", "comments.create",
    },
    "CLIENT": {"media.read", "media.download", "favorites.manage", "comments.create"},
}


def normalized_role_name(user: models.Utilisateur) -> str:
    role_name = user.role.nom if user.role else ""
    normalized = unicodedata.normalize("NFKD", role_name).encode("ascii", "ignore").decode("ascii")
    return normalized.strip().upper()


def permissions_for_user(user: models.Utilisateur, db: Session) -> set[str]:
    database_permissions = {
        permission.code.strip()
        for permission in db.query(models.Permission).filter(models.Permission.role_id == user.role_id).all()
        if permission.code and permission.code.strip()
    }
    return database_permissions or DEFAULT_ROLE_PERMISSIONS.get(normalized_role_name(user), set())


def has_permission(user: models.Utilisateur, db: Session, permission: str) -> bool:
    permissions = permissions_for_user(user, db)
    return "*" in permissions or permission in permissions


def require_permissions(*required_permissions: str) -> Callable:
    def dependency(
        current_user: models.Utilisateur = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> models.Utilisateur:
        if all(has_permission(current_user, db, permission) for permission in required_permissions):
            return current_user
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Vous ne disposez pas des permissions nécessaires.",
        )

    return dependency


def is_platform_admin(user: models.Utilisateur) -> bool:
    return normalized_role_name(user) == "ADMINISTRATEUR"


def is_validator_or_admin(user: models.Utilisateur) -> bool:
    return normalized_role_name(user) in {"ADMINISTRATEUR", "VALIDEUR"}


def require_media_access(
    user: models.Utilisateur,
    media: models.Media,
    db: Session,
    permission: str,
) -> None:
    if not has_permission(user, db, permission):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Permission insuffisante pour ce média.")

    if is_platform_admin(user) or is_validator_or_admin(user) or media.proprietaire_id == user.id:
        return

    if permission in {"media.read", "media.download"} and media.est_public and media.statut == "VALIDE":
        return

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez pas accéder à cette ressource.")
