"""Encodage asynchrone des vidéos d'upload pour la diffusion web.

Le module est volontairement indépendant de l'API HTTP : le routeur met une
vidéo dans l'état ``PENDING`` et le worker local traite ensuite la file. Pour
une installation à plusieurs processus, ces fonctions peuvent être appelées
depuis un worker Celery/RQ en conservant le même contrat d'état en base.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func
from sqlalchemy.orm import Session

import models
from database import SessionLocal
from services.audit_service import enregistrer_audit


UPLOAD_DIR = Path("uploads")
OPTIMIZED_DIR = UPLOAD_DIR / "optimized"
_worker_lock = threading.Lock()


def _bounded_int_from_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


# Ces valeurs respectent le compromis demandé. Elles peuvent être adaptées sans
# redéployer l'application, tout en empêchant une valeur de qualité excessive.
VIDEO_CRF = _bounded_int_from_env("VIDEO_ENCODING_CRF", 23, 23, 24)
VIDEO_PRESET = os.getenv("VIDEO_ENCODING_PRESET", "medium").strip().lower()
if VIDEO_PRESET not in {"medium", "faster"}:
    VIDEO_PRESET = "medium"
VIDEO_TIMEOUT_SECONDS = _bounded_int_from_env(
    "VIDEO_ENCODING_TIMEOUT_SECONDS", 4 * 60 * 60, 60, 8 * 60 * 60
)


class VideoOptimizationError(RuntimeError):
    """Erreur de traitement sûre à stocker et afficher dans le tableau de bord."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _storage_root() -> Path:
    return UPLOAD_DIR.resolve()


def _ensure_dirs() -> None:
    OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)


def _as_storage_path(value: str) -> Path:
    """Résout exclusivement un chemin contenu dans ``uploads``."""
    normalized = (value or "").replace("\\", "/").lstrip("/")
    if normalized.startswith("uploads/"):
        normalized = normalized[len("uploads/") :]
    if not normalized:
        raise VideoOptimizationError("Le chemin de la vidéo est invalide.")
    try:
        candidate = (_storage_root() / Path(normalized)).resolve()
        candidate.relative_to(_storage_root())
    except (OSError, ValueError) as exc:
        raise VideoOptimizationError("Le fichier source ne se trouve pas dans le stockage autorisé.") from exc
    return candidate


def _relative_storage_path(path: Path) -> str:
    try:
        return (Path("uploads") / path.resolve().relative_to(_storage_root())).as_posix()
    except ValueError as exc:
        raise VideoOptimizationError("Chemin de sortie invalide.") from exc


def _ffmpeg_binary() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise VideoOptimizationError("FFmpeg est requis pour optimiser les vidéos.") from exc


def _ffprobe_binary() -> str | None:
    """FFprobe est recommandé, mais FFmpeg reste un fallback utilisable."""
    return shutil.which("ffprobe")


def _run(args: list[str], timeout_seconds: int, *, capture_stdout: bool = False) -> subprocess.CompletedProcess[bytes]:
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
        raise VideoOptimizationError("L'encodage vidéo a dépassé le délai autorisé.") from exc
    except OSError as exc:
        raise VideoOptimizationError("Impossible de démarrer FFmpeg.") from exc


def _validate_web_video(path: Path) -> None:
    """Contrôle le MP4 avant sa publication dans la base de données."""
    if not path.is_file() or path.stat().st_size < 1024:
        raise VideoOptimizationError("Le fichier optimisé est vide ou introuvable.")

    ffprobe = _ffprobe_binary()
    if ffprobe:
        result = _run(
            [
                ffprobe,
                "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,codec_name",
                "-of", "json",
                str(path),
            ],
            timeout_seconds=60,
            capture_stdout=True,
        )
        if result.returncode != 0:
            raise VideoOptimizationError("La vérification de la vidéo optimisée a échoué.")
        try:
            probe = json.loads(result.stdout.decode("utf-8", errors="replace") or "{}")
        except json.JSONDecodeError as exc:
            raise VideoOptimizationError("La vérification de la vidéo optimisée est invalide.") from exc
        streams = probe.get("streams") or []
        video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
        if not video_streams or video_streams[0].get("codec_name") != "h264":
            raise VideoOptimizationError("Le fichier produit n'est pas une vidéo H.264 valide.")
        if any(
            stream.get("codec_type") == "audio" and stream.get("codec_name") != "aac"
            for stream in streams
        ):
            raise VideoOptimizationError("Le fichier produit contient une piste audio non AAC.")
        try:
            if float((probe.get("format") or {}).get("duration")) <= 0:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise VideoOptimizationError("La durée de la vidéo optimisée est invalide.") from exc
        return

    # Les distributions qui fournissent seulement l'exécutable FFmpeg restent
    # prises en charge : FFmpeg décode une seconde de la sortie pour vérifier
    # qu'elle est réellement lisible.
    result = _run(
        [_ffmpeg_binary(), "-v", "error", "-i", str(path), "-map", "0:v:0", "-t", "1", "-f", "null", "-"],
        timeout_seconds=60,
    )
    if result.returncode != 0:
        raise VideoOptimizationError("La vidéo optimisée ne peut pas être relue par FFmpeg.")


def _output_for(media: models.Media) -> Path:
    _ensure_dirs()
    return (OPTIMIZED_DIR / f"media-{media.id}-web.mp4").resolve()


def _encode_for_web(media: models.Media) -> str:
    """Encode puis publie atomiquement une sortie MP4 prête au streaming."""
    source_value = media.original_file_path or media.chemin_fichier
    source = _as_storage_path(source_value or "")
    if not source.is_file():
        raise VideoOptimizationError("Le fichier vidéo original est introuvable.")

    target = _output_for(media)
    temporary = target.with_name(f"{target.stem}-{uuid.uuid4().hex}.partial.mp4")
    required_disk_bytes = max(int(source.stat().st_size * 1.25), 64 * 1024 * 1024)
    if shutil.disk_usage(target.parent).free < required_disk_bytes:
        raise VideoOptimizationError("Espace disque insuffisant pour optimiser cette vidéo.")

    if target.is_file():
        try:
            _validate_web_video(target)
            return _relative_storage_path(target)
        except VideoOptimizationError:
            target.unlink(missing_ok=True)

    command = [
        _ffmpeg_binary(),
        "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", "-map_metadata", "0",
        "-c:v", "libx264", "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(temporary),
    ]
    try:
        result = _run(command, timeout_seconds=VIDEO_TIMEOUT_SECONDS)
        if result.returncode != 0:
            # Les détails FFmpeg peuvent contenir des noms de fichiers et restent
            # dans les logs du processus, pas dans la réponse HTTP ou la base.
            details = result.stderr.decode("utf-8", errors="replace").strip()
            if details:
                print(f"[video-optimization] FFmpeg media #{media.id}: {details[:1000]}")
            raise VideoOptimizationError("FFmpeg n'a pas pu optimiser cette vidéo.")
        _validate_web_video(temporary)
        os.replace(temporary, target)
        return _relative_storage_path(target)
    finally:
        temporary.unlink(missing_ok=True)


def queue_video_optimization(media: models.Media) -> None:
    """Place un nouvel upload vidéo en attente sans démarrer FFmpeg dans HTTP."""
    if (media.type_media or "").upper() != "VIDEO":
        return
    media.original_file_path = media.original_file_path or media.chemin_fichier
    media.optimized_file_path = None
    media.video_optimization_status = "PENDING"
    media.video_optimized_at = None
    media.video_optimization_error = None


def _next_pending(db: Session) -> models.Media | None:
    query = (
        db.query(models.Media)
        .filter(
            func.upper(models.Media.type_media) == "VIDEO",
            models.Media.est_supprime.is_(False),
            models.Media.video_optimization_status == "PENDING",
        )
        .order_by(models.Media.date_televersement.asc(), models.Media.id.asc())
    )
    # PostgreSQL verrouille la ligne pendant le claim. SQLite ignore ce hint,
    # ce qui reste correct pour le worker local protégé par ``_worker_lock``.
    media = query.with_for_update(skip_locked=True).first()
    if media:
        media.video_optimization_status = "PROCESSING"
        media.video_optimization_error = None
        db.commit()
        db.refresh(media)
    return media


def _watermark_is_enabled(db: Session) -> bool:
    """Évite de démarrer le worker de filigrane avant l'encodage web."""
    settings = db.query(models.WatermarkSettings).order_by(models.WatermarkSettings.id.asc()).first()
    if not settings or not settings.is_enabled:
        return False
    try:
        from services.watermark_service import settings_has_usable_logo

        return settings_has_usable_logo(settings)
    except Exception:
        return False


def _start_watermark_worker_if_needed() -> None:
    """Déclenche la suite de pipeline sans rallonger la tâche d'encodage."""
    from services.watermark_service import run_pending_watermarks

    threading.Thread(
        target=run_pending_watermarks,
        name="watermark-after-video-optimization",
        daemon=True,
    ).start()


def _process_claimed_video(media_id: int) -> None:
    db = SessionLocal()
    start_watermark_worker = False
    try:
        media = db.query(models.Media).filter(models.Media.id == media_id).first()
        if not media:
            return
        try:
            output_path = _encode_for_web(media)
            media.original_file_path = media.original_file_path or media.chemin_fichier
            media.optimized_file_path = output_path
            # Le chemin actif reste celui qui sera diffusé si aucun filigrane
            # n'est activé; l'original reste isolé dans original_file_path.
            media.chemin_fichier = output_path
            media.video_optimization_status = "COMPLETED"
            media.video_optimized_at = _utcnow()
            media.video_optimization_error = None

            start_watermark_worker = _watermark_is_enabled(db)
            if start_watermark_worker:
                if media.watermark_processing_status != "COMPLETED":
                    media.watermark_processing_status = "PENDING"
                    media.watermark_error = None
            elif media.watermark_processing_status != "COMPLETED":
                # L'absence de logo ne doit pas rendre l'encodage web inutilisable.
                media.watermark_processing_status = "NOT_CONFIGURED"
                media.watermark_error = None
            db.commit()

            try:
                enregistrer_audit(
                    db=db,
                    action="OPTIMISATION_VIDEO_TERMINEE",
                    details=f"Version web H.264/AAC publiée pour le média #{media.id}.",
                    utilisateur_id=None,
                    element_type="MEDIA",
                    element_id=media.id,
                )
            except Exception as exc:
                print(f"[video-optimization] Audit media #{media.id}: {exc}")
        except VideoOptimizationError as exc:
            media.video_optimization_status = "FAILED"
            media.video_optimization_error = str(exc)[:500]
            db.commit()
            try:
                enregistrer_audit(
                    db=db,
                    action="OPTIMISATION_VIDEO_ECHEC",
                    details=f"Échec de l'optimisation de la vidéo #{media.id}.",
                    utilisateur_id=None,
                    element_type="MEDIA",
                    element_id=media.id,
                )
            except Exception as audit_exc:
                print(f"[video-optimization] Audit échec media #{media.id}: {audit_exc}")
        except Exception:
            media.video_optimization_status = "FAILED"
            media.video_optimization_error = "Erreur interne pendant l'optimisation vidéo."
            db.commit()
    finally:
        db.close()

    if start_watermark_worker:
        _start_watermark_worker_if_needed()


def run_pending_video_optimizations() -> None:
    """Worker local idempotent, destiné à ``BackgroundTasks`` ou à un thread."""
    if not _worker_lock.acquire(blocking=False):
        return
    try:
        while True:
            db = SessionLocal()
            try:
                media = _next_pending(db)
                media_id = media.id if media else None
            finally:
                db.close()
            if media_id is None:
                return
            _process_claimed_video(media_id)
    finally:
        _worker_lock.release()


def recover_interrupted_video_optimizations() -> bool:
    """Remet les tâches interrompues par un redémarrage dans la file locale."""
    db = SessionLocal()
    try:
        recovered = (
            db.query(models.Media)
            .filter(
                func.upper(models.Media.type_media) == "VIDEO",
                models.Media.video_optimization_status == "PROCESSING",
            )
            .update(
                {
                    models.Media.video_optimization_status: "PENDING",
                    models.Media.video_optimization_error: "Traitement interrompu par un redémarrage du serveur; relancé automatiquement.",
                },
                synchronize_session=False,
            )
        )
        has_pending = db.query(models.Media.id).filter(
            func.upper(models.Media.type_media) == "VIDEO",
            models.Media.video_optimization_status == "PENDING",
        ).first() is not None
        if recovered:
            db.commit()
        return has_pending
    finally:
        db.close()
