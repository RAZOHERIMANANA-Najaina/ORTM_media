from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

import models
import schemas
from database import get_db
from dependencies.permissions import require_permissions
from services.audit_service import ACTION_CREATION_ROLE, enregistrer_audit

router = APIRouter(prefix="/roles", tags=["Rôles"])


@router.post("/", response_model=schemas.RoleResponse, status_code=status.HTTP_201_CREATED)
def creer_role(
    role: schemas.RoleCreate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db),
):
    if db.query(models.Role).filter(models.Role.nom == role.nom).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Ce rôle existe déjà.")
    nouveau_role = models.Role(nom=role.nom, description=role.description)
    db.add(nouveau_role)
    db.commit()
    db.refresh(nouveau_role)
    enregistrer_audit(
        db=db,
        action=ACTION_CREATION_ROLE,
        details=f"Création du rôle {nouveau_role.nom}.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="ROLE",
        element_id=nouveau_role.id,
    )
    return nouveau_role


@router.get("/", response_model=list[schemas.RoleResponse])
def lister_roles(
    current_user: models.Utilisateur = Depends(require_permissions("roles.read")),
    db: Session = Depends(get_db),
):
    return db.query(models.Role).order_by(models.Role.nom).all()
