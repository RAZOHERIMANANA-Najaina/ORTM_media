"""Traitement sûr et idempotent des filigranes vidéo.

Les tâches sont persistées sur ``Media`` pour rester visibles après un redémarrage.
Le verrou local empêche deux tâches FastAPI du même processus d'encoder le même
lot simultanément. Pour un déploiement multi-processus, lancer un seul worker
applicatif est recommandé tant qu'une file dédiée (Celery/RQ) n'est pas ajoutée.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterable
from xml.etree import ElementTree

from sqlalchemy import func
from sqlalchemy.orm import Session

import models
from database import SessionLocal
from services.audit_service import enregistrer_audit


UPLOAD_DIR = Path("uploads")
WATERMARK_DIR = UPLOAD_DIR / "watermarks"
LOGO_DIR = WATERMARK_DIR / "logos"
OUTPUT_DIR = WATERMARK_DIR / "rendered"
BACKUP_DIR = WATERMARK_DIR / "metadata-backups"
MAX_LOGO_BYTES = 5 * 1024 * 1024
SUPPORTED_LOGO_SUFFIXES = {".png", ".svg", ".jpg", ".jpeg"}
POSITIONS = {"CENTER"}
_worker_lock = threading.Lock()
MAX_CONCURRENT_WATERMARK_RENDERS = 3


class WatermarkError(RuntimeError):
    """Erreur affichable à un administrateur, sans chemin ni sortie système."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _render_worker_count(batch_size: int, cpu_count: int | None = None) -> int:
    """Calcule un parallélisme sûr pour les rendus FFmpeg coûteux."""
    cores = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    return min(
        max(1, int(batch_size)),
        MAX_CONCURRENT_WATERMARK_RENDERS,
        max(1, cores // 2),
    )


def _storage_root() -> Path:
    return UPLOAD_DIR.resolve()


def _ensure_dirs() -> None:
    for directory in (LOGO_DIR, OUTPUT_DIR, BACKUP_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _as_storage_path(value: str | Path) -> Path:
    """Résout un chemin DB uniquement s'il reste sous uploads/."""
    raw = Path(str(value).replace("\\", "/"))
    if raw.is_absolute():
        candidate = raw.resolve()
    elif raw.parts and raw.parts[0].lower() == "uploads":
        candidate = raw.resolve()
    else:
        candidate = (_storage_root() / raw).resolve()
    try:
        candidate.relative_to(_storage_root())
    except ValueError as exc:
        raise WatermarkError("Le fichier média ne se trouve pas dans le stockage autorisé.") from exc
    return candidate


def _relative_storage_path(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(_storage_root())
    except ValueError as exc:
        raise WatermarkError("Chemin de stockage invalide.") from exc
    return (Path("uploads") / relative).as_posix()


def _ffmpeg_binary() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise WatermarkError("FFmpeg est requis pour traiter les vidéos.") from exc


def _ffprobe_binary() -> str:
    binary = shutil.which("ffprobe")
    if binary:
        return binary
    raise WatermarkError("FFprobe est requis pour vérifier les vidéos produites.")


def _run(
    args: list[str],
    timeout_seconds: int,
    *,
    capture_stdout: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise WatermarkError("Le traitement vidéo a dépassé le délai autorisé.") from exc
    except OSError as exc:
        raise WatermarkError("Impossible de démarrer le traitement vidéo.") from exc


def validate_video(path: Path) -> dict:
    """Valide le conteneur final avec ffprobe avant sa publication."""
    if not path.is_file() or path.stat().st_size < 1024:
        raise WatermarkError("Le fichier vidéo produit est vide ou introuvable.")
    result = _run(
        [
            _ffprobe_binary(),
            "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,codec_name",
            "-of", "json",
            str(path),
        ],
        timeout_seconds=60,
        capture_stdout=True,
    )
    if result.returncode != 0:
        raise WatermarkError("La vérification FFprobe de la vidéo a échoué.")
    try:
        probe = json.loads(result.stdout.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError as exc:
        raise WatermarkError("FFprobe a retourné un résultat invalide.") from exc
    streams = probe.get("streams") or []
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise WatermarkError("Le fichier produit ne contient pas de piste vidéo valide.")
    duration = (probe.get("format") or {}).get("duration")
    try:
        if float(duration) <= 0:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise WatermarkError("La durée de la vidéo produite est invalide.") from exc
    return probe


def _validate_svg(content: bytes) -> None:
    if re.search(br"<!DOCTYPE|<!ENTITY|<script\b|(?:href|xlink:href)\s*=\s*['\"]https?://", content, re.I):
        raise WatermarkError("Le SVG contient des éléments externes ou non autorisés.")
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise WatermarkError("Le fichier SVG est invalide.") from exc
    if not root.tag.lower().endswith("svg"):
        raise WatermarkError("Le fichier transmis n'est pas un SVG valide.")


def _rasterize_svg(source: Path, destination: Path) -> None:
    """Produit un PNG transparent depuis un SVG sans ouvrir de shell."""
    try:
        from cairosvg import svg2png  # type: ignore

        svg2png(url=str(source), write_to=str(destination), output_width=1024)
        return
    except ImportError:
        # Le fallback reste sûr : chaque argument est transmis séparément.
        result = _run(
            [_ffmpeg_binary(), "-y", "-i", str(source), "-frames:v", "1", str(destination)],
            timeout_seconds=60,
        )
        if result.returncode == 0 and destination.is_file():
            return
    except Exception as exc:
        raise WatermarkError("La conversion du SVG vers PNG a échoué.") from exc
    raise WatermarkError("Impossible de convertir le SVG. Installez CairoSVG ou utilisez un PNG.")


def save_logo(upload: BinaryIO, filename: str) -> tuple[str, str, str]:
    """Stocke l'original et prépare le PNG utilisé par FFmpeg.

    Retourne (chemin_original, chemin_rendu, nom_sûr). Le logo n'est jamais
    exposé par un montage statique : seul l'aperçu admin l'utilise.
    """
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_LOGO_SUFFIXES:
        raise WatermarkError("Le logo doit être un fichier PNG, SVG ou JPEG.")

    _ensure_dirs()
    token = uuid.uuid4().hex
    safe_name = f"logo-{token}{suffix}"
    original = (LOGO_DIR / safe_name).resolve()
    rendered = (LOGO_DIR / f"logo-{token}.png").resolve()
    total = 0
    try:
        with original.open("xb") as target:
            while True:
                chunk = upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_LOGO_BYTES:
                    raise WatermarkError("Le logo dépasse la taille maximale de 5 Mo.")
                target.write(chunk)
        if total == 0:
            raise WatermarkError("Le fichier logo est vide.")
        if suffix == ".svg":
            _validate_svg(original.read_bytes())
            _rasterize_svg(original, rendered)
        else:
            # Pillow valide réellement le contenu, au-delà de l'extension.
            from PIL import Image

            with Image.open(original) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise WatermarkError("Le contenu du logo n'est pas une image PNG ou JPEG valide.")
                if image.width > 4096 or image.height > 4096:
                    raise WatermarkError("Les dimensions du logo ne doivent pas dépasser 4096 px.")
                image.convert("RGBA").save(rendered, "PNG")
        if not rendered.is_file() or rendered.stat().st_size == 0:
            raise WatermarkError("La préparation du logo a échoué.")
        return _relative_storage_path(original), _relative_storage_path(rendered), Path(filename).name
    except Exception:
        for path in (original, rendered):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def get_or_create_settings(db: Session) -> models.WatermarkSettings:
    settings = db.query(models.WatermarkSettings).order_by(models.WatermarkSettings.id.asc()).first()
    if settings:
        # Les anciennes configurations plaçaient le logo dans un coin. La
        # migration est faite à la première lecture pour que la configuration
        # active et le rendu FFmpeg soient toujours cohérents.
        if settings.position != "CENTER":
            settings.position = "CENTER"
            settings.version += 1
            settings.updated_at = _utcnow()
            db.commit()
            db.refresh(settings)
        return settings
    settings = models.WatermarkSettings()
    db.add(settings)
    db.commit()
    db.refresh(settings)
    return settings


def settings_has_usable_logo(settings: models.WatermarkSettings) -> bool:
    if not settings.logo_render_path:
        return False
    try:
        return _as_storage_path(settings.logo_render_path).is_file()
    except WatermarkError:
        return False


def is_ready_for_public_playback(media: models.Media) -> bool:
    """Indique si le fichier qui peut être diffusé publiquement est sûr.

    Une vidéo ne doit jamais basculer vers le portail public tant que la
    sortie FFmpeg n'a pas été validée.  Les autres types de média ne sont pas
    concernés par le filigrane audiovisuel.
    """
    if (media.type_media or "").upper() != "VIDEO":
        return True
    if media.watermark_processing_status == "COMPLETED" and media.watermarked_file_path:
        try:
            return _as_storage_path(media.watermarked_file_path).is_file()
        except WatermarkError:
            return False

    # Si aucun logo n'est configuré, la sortie d'optimisation web validée est
    # diffusable. Un filigrane en attente ou en erreur ne contourne jamais la
    # politique historique de publication.
    if (
        media.watermark_processing_status == "NOT_CONFIGURED"
        and getattr(media, "video_optimization_status", None) == "COMPLETED"
        and getattr(media, "optimized_file_path", None)
    ):
        try:
            return _as_storage_path(media.optimized_file_path).is_file()
        except WatermarkError:
            return False
    return False


def _is_current(media: models.Media, settings: models.WatermarkSettings) -> bool:
    if (
        media.watermark_processing_status != "COMPLETED"
        or media.watermark_version != settings.version
        or not media.watermarked_file_path
    ):
        return False
    try:
        return _as_storage_path(media.watermarked_file_path).is_file()
    except WatermarkError:
        return False


def queue_uploaded_video(media: models.Media) -> None:
    """Prépare un nouvel upload sans attendre son encodage."""
    if (media.type_media or "").upper() != "VIDEO":
        return
    media.original_file_path = media.original_file_path or media.chemin_fichier
    media.watermarked_file_path = None
    media.watermark_processing_status = "PENDING"
    media.watermark_error = None
    media.watermark_source = "UPLOAD"
    media.watermark_migration_id = None


def _overlay_coordinates(position: str, margin_percent: float) -> tuple[str, str]:
    # `overlay_w` et `overlay_h` sont disponibles après scale2ref. Les deux
    # expressions alignent précisément le centre du logo sur celui de l'image.
    return "(main_w-overlay_w)/2", "(main_h-overlay_h)/2"


def _output_for(media: models.Media, version: int) -> Path:
    _ensure_dirs()
    return (OUTPUT_DIR / f"media-{media.id}-watermark-v{version}.mp4").resolve()


def _render_media(media: models.Media, settings: models.WatermarkSettings) -> str:
    if not settings_has_usable_logo(settings):
        raise WatermarkError("Aucun logo préparé n'est disponible pour le traitement.")
    # L'optimiseur s'exécute avant ce worker. Son MP4 H.264/AAC sert donc de
    # source afin que la version accessible conserve les optimisations web.
    source_value = media.optimized_file_path or media.original_file_path or media.chemin_fichier
    source = _as_storage_path(source_value)
    if not source.is_file():
        raise WatermarkError("Le fichier source original est introuvable.")
    logo = _as_storage_path(settings.logo_render_path or "")
    target = _output_for(media, settings.version)
    temporary = target.with_suffix(".partial.mp4")

    # Une réserve conservatrice évite de remplir le disque pendant un encodage.
    required = max(int(source.stat().st_size * 1.25), 64 * 1024 * 1024)
    if shutil.disk_usage(target.parent).free < required:
        raise WatermarkError("Espace disque insuffisant pour produire la version marquée.")

    if target.is_file():
        try:
            validate_video(target)
            return _relative_storage_path(target)
        except WatermarkError:
            target.unlink(missing_ok=True)

    x, y = _overlay_coordinates(settings.position, settings.margin_percent)
    scale = f"main_w*{settings.size_percent / 100:.5f}"
    filter_complex = (
        f"[1:v][0:v]scale2ref=w='{scale}':h=-1[wm][base];"
        f"[wm]format=rgba,colorchannelmixer=aa={settings.opacity:.3f}[wm_alpha];"
        f"[base][wm_alpha]overlay=x='{x}':y='{y}':format=auto[v]"
    )
    command = [
        _ffmpeg_binary(), "-nostdin", "-y", "-i", str(source), "-loop", "1", "-i", str(logo),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "0:a?", "-map_metadata", "0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
        str(temporary),
    ]
    try:
        # Une vidéo longue obtient suffisamment de temps sans laisser une tâche bloquée indéfiniment.
        result = _run(command, timeout_seconds=4 * 60 * 60)
        if result.returncode != 0:
            raise WatermarkError("FFmpeg n'a pas pu créer la version marquée.")
        validate_video(temporary)
        os.replace(temporary, target)
        return _relative_storage_path(target)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def _next_pending(db: Session, migration_id: int | None) -> models.Media | None:
    query = db.query(models.Media).filter(
        func.upper(models.Media.type_media) == "VIDEO",
        models.Media.est_supprime.is_(False),
        models.Media.watermark_processing_status == "PENDING",
    )
    if migration_id is None:
        query = query.filter(models.Media.watermark_migration_id.is_(None))
    else:
        query = query.filter(models.Media.watermark_migration_id == migration_id)
    media = query.order_by(models.Media.date_televersement.asc(), models.Media.id.asc()).first()
    if media:
        media.watermark_processing_status = "PROCESSING"
        media.watermark_error = None
        db.commit()
        db.refresh(media)
    return media


def _update_migration_counts(db: Session, migration: models.WatermarkMigration) -> None:
    rows = (
        db.query(models.Media.watermark_processing_status, func.count(models.Media.id))
        .filter(models.Media.watermark_migration_id == migration.id)
        .group_by(models.Media.watermark_processing_status)
        .all()
    )
    counts = {state: count for state, count in rows}
    migration.completed_total = counts.get("COMPLETED", 0)
    migration.failed_total = counts.get("FAILED", 0)
    migration.skipped_total = counts.get("SKIPPED", 0)
    pending = counts.get("PENDING", 0) + counts.get("PROCESSING", 0)
    if migration.state == "RUNNING" and pending == 0:
        migration.state = "COMPLETED"
        migration.completed_at = _utcnow()
    db.commit()


def recover_interrupted_migrations() -> list[tuple[int, int]]:
    """Replace orphaned processing states after an application restart."""
    db = SessionLocal()
    try:
        migrations = (
            db.query(models.WatermarkMigration)
            .filter(models.WatermarkMigration.state == "RUNNING")
            .order_by(models.WatermarkMigration.id.asc())
            .all()
        )
        if not migrations:
            return []

        migration_ids = [migration.id for migration in migrations]
        db.query(models.Media).filter(
            models.Media.watermark_migration_id.in_(migration_ids),
            models.Media.watermark_processing_status == "PROCESSING",
        ).update(
            {
                models.Media.watermark_processing_status: "PENDING",
                models.Media.watermark_error: "Traitement interrompu par un redémarrage du serveur; relancé automatiquement.",
            },
            synchronize_session=False,
        )
        db.commit()
        return [(migration.id, migration.batch_size) for migration in migrations]
    finally:
        db.close()


def _process_claimed_media(media_id: int, migration_id: int | None = None) -> None:
    db = SessionLocal()
    try:
        media = db.query(models.Media).filter(models.Media.id == media_id).first()
        if not media:
            return
        settings = get_or_create_settings(db)
        if not settings.is_enabled or not settings_has_usable_logo(settings):
            media.watermark_processing_status = "NOT_CONFIGURED"
            media.watermark_error = "Filigrane non configuré."
            db.commit()
            return
        try:
            output_path = _render_media(media, settings)
            media.original_file_path = media.original_file_path or media.chemin_fichier
            media.watermarked_file_path = output_path
            media.chemin_fichier = output_path
            media.watermark_processing_status = "COMPLETED"
            media.watermark_processed_at = _utcnow()
            media.watermark_version = settings.version
            media.watermark_error = None
            existing_version = (
                db.query(models.VersionMedia)
                .filter(
                    models.VersionMedia.media_id == media.id,
                    models.VersionMedia.chemin_fichier == output_path,
                )
                .first()
            )
            if not existing_version:
                number = (db.query(func.max(models.VersionMedia.numero_version)).filter(
                    models.VersionMedia.media_id == media.id
                ).scalar() or 0) + 1
                db.add(models.VersionMedia(
                    numero_version=number,
                    chemin_fichier=output_path,
                    commentaires=f"Version filigranée (configuration logo v{settings.version}).",
                    media_id=media.id,
                ))
            db.commit()
            enregistrer_audit(
                db=db,
                action="FILIGRANE_VIDEO_TERMINE",
                details=f"Version filigranée publiée pour le média #{media.id} (logo v{settings.version}).",
                utilisateur_id=None,
                element_type="MEDIA",
                element_id=media.id,
            )
        except WatermarkError as exc:
            media.watermark_processing_status = "FAILED"
            media.watermark_error = str(exc)[:500]
            db.commit()
            enregistrer_audit(
                db=db,
                action="FILIGRANE_VIDEO_ECHEC",
                details=f"Échec du filigrane pour le média #{media.id}.",
                utilisateur_id=None,
                element_type="MEDIA",
                element_id=media.id,
            )
        except Exception:
            # Le détail système reste seulement dans les journaux serveur, jamais dans l'API.
            media.watermark_processing_status = "FAILED"
            media.watermark_error = "Erreur interne pendant le traitement du filigrane."
            db.commit()
    finally:
        if migration_id:
            migration = db.query(models.WatermarkMigration).filter(models.WatermarkMigration.id == migration_id).first()
            if migration:
                _update_migration_counts(db, migration)
        db.close()


def run_pending_watermarks(migration_id: int | None = None, batch_size: int = 3) -> None:
    """Worker local par lots, idempotent, appelé par BackgroundTasks."""
    if not _worker_lock.acquire(blocking=False):
        return
    try:
        workers = _render_worker_count(batch_size)
        while True:
            db = SessionLocal()
            try:
                if migration_id:
                    migration = db.query(models.WatermarkMigration).filter(
                        models.WatermarkMigration.id == migration_id
                    ).first()
                    if not migration or migration.state != "RUNNING":
                        return
                media_ids = []
                for _ in range(workers):
                    media = _next_pending(db, migration_id)
                    if not media:
                        break
                    media_ids.append(media.id)
            finally:
                db.close()
            if not media_ids:
                if migration_id:
                    db = SessionLocal()
                    try:
                        migration = db.query(models.WatermarkMigration).filter(
                            models.WatermarkMigration.id == migration_id
                        ).first()
                        if migration:
                            _update_migration_counts(db, migration)
                    finally:
                        db.close()
                return

            with ThreadPoolExecutor(max_workers=len(media_ids)) as executor:
                futures = [
                    executor.submit(_process_claimed_media, media_id, migration_id)
                    for media_id in media_ids
                ]
                for future in futures:
                    future.result()
    finally:
        _worker_lock.release()


def eligible_videos(db: Session, settings: models.WatermarkSettings) -> list[models.Media]:
    videos = db.query(models.Media).filter(
        func.upper(models.Media.type_media) == "VIDEO",
        models.Media.est_supprime.is_(False),
    ).all()
    return [media for media in videos if not _is_current(media, settings)]


def _backup_metadata(migration_id: int, medias: Iterable[models.Media]) -> str:
    _ensure_dirs()
    backup = (BACKUP_DIR / f"migration-{migration_id}-{uuid.uuid4().hex}.json").resolve()
    payload = [
        {
            "media_id": media.id,
            "active_path": media.chemin_fichier,
            "original_path": media.original_file_path,
            "watermarked_path": media.watermarked_file_path,
            "watermark_status": media.watermark_processing_status,
            "watermark_version": media.watermark_version,
        }
        for media in medias
    ]
    with backup.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return _relative_storage_path(backup)


def prepare_migration(
    db: Session,
    *,
    requested_by_id: int,
    batch_size: int,
    dry_run: bool,
) -> models.WatermarkMigration:
    settings = get_or_create_settings(db)
    if not settings.is_enabled or not settings_has_usable_logo(settings):
        raise WatermarkError("Importez et activez un logo avant de lancer une migration.")
    batch_size = max(1, min(int(batch_size), 10))
    candidates = eligible_videos(db, settings)
    required = 0
    for media in candidates:
        try:
            source = _as_storage_path(media.original_file_path or media.chemin_fichier)
            if source.is_file():
                required += max(int(source.stat().st_size * 1.25), 64 * 1024 * 1024)
        except WatermarkError:
            # Les fichiers introuvables restent dans le lot et seront signalés individuellement.
            required += 64 * 1024 * 1024
    available = shutil.disk_usage(_storage_root()).free
    migration = models.WatermarkMigration(
        state="SIMULATION" if dry_run else "RUNNING",
        is_dry_run=dry_run,
        batch_size=batch_size,
        detected_total=len(candidates),
        queued_total=0 if dry_run else len(candidates),
        required_disk_bytes=required,
        available_disk_bytes=available,
        started_at=_utcnow(),
        completed_at=_utcnow() if dry_run else None,
        requested_by_id=requested_by_id,
    )
    db.add(migration)
    db.commit()
    db.refresh(migration)
    migration.metadata_backup_path = _backup_metadata(migration.id, candidates)
    if not dry_run and available < required:
        migration.state = "BLOCKED"
        db.commit()
        raise WatermarkError("Espace disque insuffisant : la migration n'a pas été mise en file.")
    if not dry_run:
        for media in candidates:
            media.original_file_path = media.original_file_path or media.chemin_fichier
            media.watermark_processing_status = "PENDING"
            media.watermark_error = None
            media.watermark_source = "MIGRATION"
            media.watermark_migration_id = migration.id
        db.commit()
    else:
        db.commit()
    return migration


def retry_failed(db: Session) -> int:
    rows = db.query(models.Media).filter(
        func.upper(models.Media.type_media) == "VIDEO",
        models.Media.watermark_processing_status == "FAILED",
        models.Media.est_supprime.is_(False),
    ).all()
    for media in rows:
        media.watermark_processing_status = "PENDING"
        media.watermark_error = None
        media.watermark_source = "RETRY"
        media.watermark_migration_id = None
    db.commit()
    return len(rows)
