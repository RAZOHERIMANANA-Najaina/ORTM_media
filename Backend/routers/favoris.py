from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session
from database import get_db
import models
import schemas
from dependencies.auth import get_current_user
from dependencies.permissions import require_permissions, require_media_access

router = APIRouter(prefix="/favoris", tags=["Favoris"])


@router.post("/", response_model=schemas.FavoriResponse, status_code=status.HTTP_201_CREATED)
def ajouter_favori(
    favori: schemas.FavoriCreate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("favorites.manage")),
    db: Session = Depends(get_db),
):
    if favori.utilisateur_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez gérer que vos propres favoris.")

    favori_existant = db.query(models.Favori).filter(
        models.Favori.utilisateur_id == favori.utilisateur_id,
        models.Favori.media_id == favori.media_id
    ).first()

    if favori_existant:
        raise HTTPException(status_code=400, detail="Ce média est déjà dans vos favoris.")

    media = db.query(models.Media).filter(models.Media.id == favori.media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.read")

    nouveau_favori = models.Favori(utilisateur_id=favori.utilisateur_id, media_id=favori.media_id)
    db.add(nouveau_favori)
    db.commit()
    db.refresh(nouveau_favori)
    return nouveau_favori


@router.get("/utilisateur/{utilisateur_id}", response_model=list[schemas.FavoriResponse])
def lister_favoris_utilisateur(
    utilisateur_id: int,
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if utilisateur_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès refusé aux favoris d'un autre utilisateur.")
    return db.query(models.Favori).filter(models.Favori.utilisateur_id == utilisateur_id).all()
