from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session
from database import get_db
import models
import schemas
from dependencies.auth import get_current_user
from dependencies.permissions import require_permissions, require_media_access
from services.audit_service import enregistrer_audit, ACTION_AJOUT_ANNOTATION

router = APIRouter(prefix="/commentaires", tags=["Commentaires & Annotations"])


@router.post("/", response_model=schemas.CommentaireResponse, status_code=status.HTTP_201_CREATED)
def ajouter_commentaire(
    commentaire: schemas.CommentaireCreate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("comments.create")),
    db: Session = Depends(get_db),
):
    if commentaire.utilisateur_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez poster un commentaire qu'avec votre propre compte.")

    media = db.query(models.Media).filter(models.Media.id == commentaire.media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.read")

    user = db.query(models.Utilisateur).filter(models.Utilisateur.id == commentaire.utilisateur_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")

    nouveau_commentaire = models.CommentaireAnnotation(
        contenu=commentaire.contenu,
        horodatage_debut=commentaire.horodatage_debut,
        horodatage_fin=commentaire.horodatage_fin,
        utilisateur_id=commentaire.utilisateur_id,
        media_id=commentaire.media_id,
    )

    db.add(nouveau_commentaire)
    db.commit()
    db.refresh(nouveau_commentaire)

    horo = ""
    if commentaire.horodatage_debut is not None:
        horo = f" (à {commentaire.horodatage_debut}s)"

    enregistrer_audit(
        db=db,
        action=ACTION_AJOUT_ANNOTATION,
        details=f"Annotation ajoutée par {user.nom} sur le média #{media.id} « {media.titre} »{horo} : « {commentaire.contenu[:80]}... »",
        utilisateur_id=user.id,
        request=request,
    )

    return nouveau_commentaire


@router.get("/media/{media_id}", response_model=list[schemas.CommentaireResponse])
def lister_commentaires_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if media:
        require_media_access(current_user, media, db, "media.read")
    return db.query(models.CommentaireAnnotation).filter(models.CommentaireAnnotation.media_id == media_id).all()
