from fastapi import APIRouter, Depends, HTTPException, Request, status, UploadFile, File, Form
from sqlalchemy.orm import Session
from database import get_db
import models
import schemas
import shutil
import os
from typing import Optional
from dependencies.auth import get_current_user
from dependencies.permissions import require_permissions, require_media_access
from services.audit_service import enregistrer_audit, ACTION_NOUVELLE_VERSION

router = APIRouter(prefix="/versions", tags=["Versionnement Médias"])
UPLOAD_DIR = "uploads"


@router.post("/{media_id}", response_model=schemas.VersionMediaResponse, status_code=status.HTTP_201_CREATED)
def ajouter_version_media(
    media_id: int,
    request: Request,
    commentaires: str = Form(None),
    file: Optional[UploadFile] = File(None),
    fichier: Optional[UploadFile] = File(None),
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
    db: Session = Depends(get_db),
):
    upload_file = file or fichier
    if not upload_file:
        raise HTTPException(status_code=400, detail="Aucun fichier n'a été transmis.")

    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.update")

    dernieres_versions = db.query(models.VersionMedia).filter(models.VersionMedia.media_id == media_id).all()
    prochain_numero = len(dernieres_versions) + 1

    file_path = os.path.join(UPLOAD_DIR, f"v{prochain_numero}_{upload_file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    nouvelle_version = models.VersionMedia(
        numero_version=prochain_numero,
        chemin_fichier=file_path,
        commentaires=commentaires,
        media_id=media_id,
    )

    db.add(nouvelle_version)
    db.commit()
    db.refresh(nouvelle_version)

    enregistrer_audit(
        db=db,
        action=ACTION_NOUVELLE_VERSION,
        details=f"Ajout de la version v{prochain_numero} pour le média #{media.id} « {media.titre} » : {commentaires or 'Sans note'}",
        utilisateur_id=current_user.id,
        request=request,
        element_type="MEDIA",
        element_id=media.id,
    )

    return nouvelle_version


@router.get("/{media_id}", response_model=list[schemas.VersionMediaResponse])
def lister_versions_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("media.read")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if media:
        require_media_access(current_user, media, db, "media.read")
    return db.query(models.VersionMedia).filter(models.VersionMedia.media_id == media_id).all()
