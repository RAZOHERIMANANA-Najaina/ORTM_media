"""Administration du filigrane audiovisuel et de ses migrations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

import models
import schemas
from database import get_db
from dependencies.auth import get_current_user
from dependencies.permissions import is_platform_admin
from services.audit_service import enregistrer_audit
from services.watermark_service import (
    POSITIONS,
    WatermarkError,
    _as_storage_path,
    eligible_videos,
    get_or_create_settings,
    prepare_migration,
    queue_uploaded_video,
    retry_failed,
    run_pending_watermarks,
    save_logo,
    settings_has_usable_logo,
)


router = APIRouter(prefix="/watermark", tags=["Filigrane audiovisuel"])


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _admin(
    current_user: models.Utilisateur = Depends(get_current_user),
) -> models.Utilisateur:
    if not is_platform_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cette opération est réservée à l'administration.",
        )
    return current_user


def _settings_response(settings: models.WatermarkSettings) -> schemas.WatermarkSettingsResponse:
    return schemas.WatermarkSettingsResponse(
        has_logo=settings_has_usable_logo(settings),
        logo_filename=settings.logo_filename,
        position=settings.position,
        size_percent=settings.size_percent,
        margin_percent=settings.margin_percent,
        opacity=settings.opacity,
        is_enabled=settings.is_enabled,
        version=settings.version,
        updated_at=settings.updated_at,
    )


def _migration_response(migration: models.WatermarkMigration) -> schemas.WatermarkMigrationResponse:
    return schemas.WatermarkMigrationResponse.model_validate(migration)


def _validate_settings_values(data: dict) -> dict:
    clean: dict = {}
    if "position" in data and data["position"] is not None:
        position = str(data["position"]).upper()
        if position not in POSITIONS:
            raise HTTPException(status_code=422, detail="Position de logo invalide.")
        clean["position"] = position
    if "size_percent" in data and data["size_percent"] is not None:
        value = float(data["size_percent"])
        if not 3 <= value <= 35:
            raise HTTPException(status_code=422, detail="La taille du logo doit être comprise entre 3 % et 35 %.")
        clean["size_percent"] = value
    if "margin_percent" in data and data["margin_percent"] is not None:
        value = float(data["margin_percent"])
        if not 0 <= value <= 15:
            raise HTTPException(status_code=422, detail="La marge doit être comprise entre 0 % et 15 %.")
        clean["margin_percent"] = value
    if "opacity" in data and data["opacity"] is not None:
        value = float(data["opacity"])
        if not 0.1 <= value <= 1:
            raise HTTPException(status_code=422, detail="L'opacité doit être comprise entre 10 % et 100 %.")
        clean["opacity"] = value
    if "is_enabled" in data and data["is_enabled"] is not None:
        clean["is_enabled"] = bool(data["is_enabled"])
    return clean


@router.get("/dashboard", response_model=schemas.WatermarkDashboardResponse)
def dashboard(
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    settings = get_or_create_settings(db)
    rows = (
        db.query(models.Media.watermark_processing_status, func.count(models.Media.id))
        .filter(
            func.upper(models.Media.type_media) == "VIDEO",
            models.Media.est_supprime.is_(False),
        )
        .group_by(models.Media.watermark_processing_status)
        .all()
    )
    counts = {state or "NOT_CONFIGURED": count for state, count in rows}
    failures = (
        db.query(models.Media)
        .filter(
            func.upper(models.Media.type_media) == "VIDEO",
            models.Media.watermark_processing_status == "FAILED",
        )
        .order_by(models.Media.watermark_processed_at.desc().nullslast(), models.Media.id.desc())
        .limit(20)
        .all()
    )
    latest = db.query(models.WatermarkMigration).order_by(models.WatermarkMigration.id.desc()).first()
    try:
        import shutil

        available = shutil.disk_usage(Path("uploads").resolve()).free
    except OSError:
        available = 0
    return schemas.WatermarkDashboardResponse(
        settings=_settings_response(settings),
        migration=_migration_response(latest) if latest else None,
        total_videos=sum(counts.values()),
        pending=counts.get("PENDING", 0),
        processing=counts.get("PROCESSING", 0),
        completed=counts.get("COMPLETED", 0),
        failed=counts.get("FAILED", 0),
        not_configured=counts.get("NOT_CONFIGURED", 0),
        eligible_for_current_version=len(eligible_videos(db, settings)) if settings_has_usable_logo(settings) else 0,
        available_disk_bytes=available,
        failures=[
            schemas.WatermarkFailureResponse(
                media_id=media.id,
                titre=media.titre,
                error=media.watermark_error,
                updated_at=media.watermark_processed_at,
            )
            for media in failures
        ],
    )


@router.get("/settings", response_model=schemas.WatermarkSettingsResponse)
def get_settings(
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    return _settings_response(get_or_create_settings(db))


@router.patch("/settings", response_model=schemas.WatermarkSettingsResponse)
def update_settings(
    payload: schemas.WatermarkSettingsUpdate,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    settings = get_or_create_settings(db)
    updates = _validate_settings_values(payload.model_dump(exclude_unset=True))
    changed_render_setting = any(
        getattr(settings, key) != value
        for key, value in updates.items()
        if key in {"position", "size_percent", "margin_percent", "opacity"}
    )
    for key, value in updates.items():
        setattr(settings, key, value)
    if changed_render_setting:
        settings.version += 1
    settings.updated_by_id = current_user.id
    settings.updated_at = _utcnow()
    db.commit()
    db.refresh(settings)
    enregistrer_audit(
        db=db,
        action="CONFIGURATION_FILIGRANE",
        details=f"Configuration du filigrane mise à jour (version {settings.version}).",
        utilisateur_id=current_user.id,
        request=request,
    )
    return _settings_response(settings)


@router.post("/logo", response_model=schemas.WatermarkSettingsResponse)
def upload_logo(
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(...),
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    try:
        original, rendered, display_name = save_logo(file.file, file.filename or "logo")
    except WatermarkError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        file.file.close()
    settings = get_or_create_settings(db)
    settings.logo_original_path = original
    settings.logo_render_path = rendered
    settings.logo_filename = display_name
    settings.is_enabled = True
    settings.version += 1
    settings.updated_by_id = current_user.id
    settings.updated_at = _utcnow()
    db.commit()
    db.refresh(settings)
    enregistrer_audit(
        db=db,
        action="REMPLACEMENT_LOGO_FILIGRANE",
        details=f"Logo de filigrane remplacé (version {settings.version}).",
        utilisateur_id=current_user.id,
        request=request,
    )
    # Traite uniquement les nouveaux uploads déjà en attente; les archives
    # exigent une migration explicitement confirmée.
    background_tasks.add_task(run_pending_watermarks)
    return _settings_response(settings)


@router.get("/logo-preview")
def logo_preview(
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    settings = get_or_create_settings(db)
    if not settings_has_usable_logo(settings):
        raise HTTPException(status_code=404, detail="Aucun logo configuré.")
    try:
        path = _as_storage_path(settings.logo_render_path or "")
    except WatermarkError as exc:
        raise HTTPException(status_code=404, detail="Le logo configuré est introuvable.") from exc
    return FileResponse(str(path), media_type="image/png")


@router.post("/migration/simulate", response_model=schemas.WatermarkMigrationResponse)
def simulate_migration(
    payload: schemas.WatermarkMigrationStartRequest,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    try:
        migration = prepare_migration(
            db,
            requested_by_id=current_user.id,
            batch_size=payload.batch_size,
            dry_run=True,
        )
    except WatermarkError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    enregistrer_audit(
        db=db,
        action="SIMULATION_MIGRATION_FILIGRANE",
        details=f"Simulation de migration : {migration.detected_total} vidéo(s) éligible(s).",
        utilisateur_id=current_user.id,
        request=request,
    )
    return _migration_response(migration)


@router.post("/migration/start", response_model=schemas.WatermarkMigrationResponse)
def start_migration(
    payload: schemas.WatermarkMigrationStartRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    if not payload.confirmed:
        raise HTTPException(status_code=400, detail="La confirmation administrateur est requise pour lancer la migration.")
    running = db.query(models.WatermarkMigration).filter(models.WatermarkMigration.state == "RUNNING").first()
    if running:
        raise HTTPException(status_code=409, detail="Une migration de filigrane est déjà en cours.")
    try:
        migration = prepare_migration(
            db,
            requested_by_id=current_user.id,
            batch_size=payload.batch_size,
            dry_run=False,
        )
    except WatermarkError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    enregistrer_audit(
        db=db,
        action="LANCEMENT_MIGRATION_FILIGRANE",
        details=f"Migration filigrane lancée : {migration.queued_total} vidéo(s), lots de {migration.batch_size}.",
        utilisateur_id=current_user.id,
        request=request,
    )
    background_tasks.add_task(run_pending_watermarks, migration.id, migration.batch_size)
    return _migration_response(migration)


@router.post("/migration/{migration_id}/pause", response_model=schemas.WatermarkMigrationResponse)
def pause_migration(
    migration_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    migration = db.query(models.WatermarkMigration).filter(models.WatermarkMigration.id == migration_id).first()
    if not migration:
        raise HTTPException(status_code=404, detail="Migration introuvable.")
    if migration.state == "RUNNING":
        migration.state = "PAUSED"
        migration.paused_at = _utcnow()
        db.commit()
        db.refresh(migration)
        enregistrer_audit(
            db=db,
            action="PAUSE_MIGRATION_FILIGRANE",
            details=f"Migration de filigrane #{migration.id} suspendue.",
            utilisateur_id=current_user.id,
            request=request,
        )
    return _migration_response(migration)


@router.post("/migration/{migration_id}/resume", response_model=schemas.WatermarkMigrationResponse)
def resume_migration(
    migration_id: int,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    migration = db.query(models.WatermarkMigration).filter(models.WatermarkMigration.id == migration_id).first()
    if not migration:
        raise HTTPException(status_code=404, detail="Migration introuvable.")
    if migration.state != "PAUSED":
        raise HTTPException(status_code=409, detail="Seule une migration suspendue peut être reprise.")
    migration.state = "RUNNING"
    migration.paused_at = None
    db.commit()
    db.refresh(migration)
    enregistrer_audit(
        db=db,
        action="REPRISE_MIGRATION_FILIGRANE",
        details=f"Migration de filigrane #{migration.id} reprise.",
        utilisateur_id=current_user.id,
        request=request,
    )
    background_tasks.add_task(run_pending_watermarks, migration.id, migration.batch_size)
    return _migration_response(migration)


@router.post("/retry-failed")
def retry_failed_videos(
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    count = retry_failed(db)
    if count:
        background_tasks.add_task(run_pending_watermarks)
    enregistrer_audit(
        db=db,
        action="RELANCE_ECHECS_FILIGRANE",
        details=f"{count} traitement(s) filigrane en échec remis en file.",
        utilisateur_id=current_user.id,
        request=request,
    )
    return {"queued": count}


# ─────────────────────────────────────────────────────────────────────────────
# Gestion individuelle du filigrane par média
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/apply/{media_id}", response_model=schemas.MediaResponse)
def apply_watermark_to_media(
    media_id: int,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    """Applique (ou réapplique) le filigrane sur un média vidéo individuel.

    Le traitement est asynchrone : le statut passe immédiatement à PENDING,
    puis le worker FFmpeg encode en arrière-plan.
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    if (media.type_media or "").upper() != "VIDEO":
        raise HTTPException(
            status_code=422,
            detail="Le filigrane ne s'applique qu'aux vidéos.",
        )
    if media.est_supprime:
        raise HTTPException(status_code=410, detail="Ce média a été supprimé.")

    settings = get_or_create_settings(db)
    if not settings.is_enabled or not settings_has_usable_logo(settings):
        raise HTTPException(
            status_code=409,
            detail="Aucun logo de filigrane n'est configuré. Importez d'abord un logo dans l'espace filigrane.",
        )

    # Remet le média en file d'attente (idempotent)
    queue_uploaded_video(media)
    media.watermark_source = "ADMIN_MANUAL"
    db.commit()
    db.refresh(media)

    background_tasks.add_task(run_pending_watermarks)

    enregistrer_audit(
        db=db,
        action="APPLICATION_FILIGRANE_INDIVIDUEL",
        details=f"Filigrane demandé manuellement pour le média #{media_id} « {media.titre} ».",
        utilisateur_id=current_user.id,
        element_type="MEDIA",
        element_id=media_id,
        request=request,
    )
    return media


@router.post("/remove/{media_id}", response_model=schemas.MediaResponse)
def remove_watermark_from_media(
    media_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(_admin),
    db: Session = Depends(get_db),
):
    """Retire le filigrane d'un média et restaure la version originale/optimisée.

    Le fichier filigrané n'est pas supprimé du disque (il reste dans
    uploads/watermarks/rendered/) afin de pouvoir être réappliqué sans
    ré-encoder. Seul le pointeur actif est restauré.
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    if (media.type_media or "").upper() != "VIDEO":
        raise HTTPException(
            status_code=422,
            detail="Le filigrane ne s'applique qu'aux vidéos.",
        )
    if media.est_supprime:
        raise HTTPException(status_code=410, detail="Ce média a été supprimé.")

    # Restaure le fichier actif vers l'original ou l'optimisé
    original = (
        getattr(media, "original_file_path", None)
        or getattr(media, "optimized_file_path", None)
        or media.chemin_fichier
    )
    media.chemin_fichier = original
    media.watermarked_file_path = None
    media.watermark_processing_status = "REMOVED"
    media.watermark_error = None
    media.watermark_version = None
    db.commit()
    db.refresh(media)

    enregistrer_audit(
        db=db,
        action="SUPPRESSION_FILIGRANE_INDIVIDUEL",
        details=f"Filigrane retiré du média #{media_id} « {media.titre} ». Fichier actif restauré vers l'original.",
        utilisateur_id=current_user.id,
        element_type="MEDIA",
        element_id=media_id,
        request=request,
    )
    return media

