from fastapi import APIRouter, Depends, HTTPException, Request, status, UploadFile, File, Form, Query, BackgroundTasks
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import and_, or_, func
from database import get_db
from routers.analyses_ia import declencher_analyse_media
from services.ia.search_tfidf import search_engine
import models
import schemas
import shutil
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional
from services.audit_service import (
    enregistrer_audit,
    ACTION_TELEVERSEMENT_MEDIA,
    ACTION_MODIFICATION_MEDIA,
    ACTION_VALIDATION_MEDIA,
    ACTION_REJET_MEDIA,
    ACTION_ARCHIVAGE_MEDIA,
    ACTION_SUPPRESSION_MEDIA,
    ACTION_RESTAURATION_MEDIA,
    ACTION_TELECHARGEMENT_MEDIA,
)

from services.thumbnail_service import (
    extraire_miniature_video,
    extraire_multiples_miniatures,
    obtenir_duree_video,
)
from dependencies.auth import get_current_user, get_optional_current_user
from dependencies.permissions import (
    has_permission,
    is_platform_admin,
    is_validator_or_admin,
    require_media_access,
    require_permissions,
    normalized_role_name,
)
from services.monetisation.access_service import verifier_acces_media, debloquer_media
from services.monetisation.wallet_service import obtenir_ou_creer_wallet
from services.watermark_service import (
    is_ready_for_public_playback,
    queue_uploaded_video,
)
from services.video_optimization_service import (
    queue_video_optimization,
    run_pending_video_optimizations,
)

router = APIRouter(prefix="/medias", tags=["Médias"])

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

EXTENSIONS_AUTORISEES_PAR_TYPE = {
    "VIDEO": {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"},
    "AUDIO": {".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a"},
    "PHOTO": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".jfif"},
    "DOCUMENT": {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".txt", ".csv", ".odt", ".ods", ".odp", ".rtf"},
}


def _get_media_or_404(db: Session, media_id: int) -> models.Media:
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Média introuvable.")
    return media


def _annoter_categorie_ia(media: models.Media) -> None:
    """Injecte la categorie_editoriale issue de la dernière analyse IA si disponible."""
    cat_ia = None
    if hasattr(media, "analyses_ia") and media.analyses_ia:
        derniere = sorted(media.analyses_ia, key=lambda a: a.id, reverse=True)[0]
        cat_ia = getattr(derniere, "categorie_editoriale", None)
    setattr(media, "categorie_ia", cat_ia)


def _safe_upload_path(path: str) -> Path:
    normalized = path.replace("\\", "/").lstrip("/")
    if normalized.startswith("uploads/"):
        normalized = normalized[len("uploads/"):]
        
    upload_root = Path(UPLOAD_DIR).resolve()
    try:
        candidate = (upload_root / Path(normalized)).resolve()
    except (OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chemin de fichier invalide.",
        )
    try:
        upload_root.relative_to(candidate)
        is_parent_or_eq = True
    except ValueError:
        is_parent_or_eq = False
    if not is_parent_or_eq:
        try:
            candidate.relative_to(upload_root)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Fichier introuvable.",
            )
    return candidate


def _public_media_visibility_filter():
    """Empêche d'annoncer une vidéo tant que sa version web n'est pas prête."""
    return or_(
        func.upper(models.Media.type_media) != "VIDEO",
        and_(
            or_(
                # Compatibilité des vidéos déjà filigranées avant l'ajout du
                # pipeline d'optimisation : elles ne doivent pas disparaître.
                and_(
                    models.Media.watermark_processing_status == "COMPLETED",
                    models.Media.watermarked_file_path.isnot(None),
                ),
                # Nouveau flux sans logo : seule la sortie web validée est
                # publiée.
                and_(
                    models.Media.video_optimization_status == "COMPLETED",
                    models.Media.optimized_file_path.isnot(None),
                    models.Media.watermark_processing_status == "NOT_CONFIGURED",
                ),
            ),
        ),
    )


def _public_media_file_or_404(media: models.Media) -> Path:
    """Retourne exclusivement le fichier diffusable dans l'espace client."""
    if not is_ready_for_public_playback(media):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cette vidéo est en préparation et sera publiée après l'application du filigrane.",
        )
    if (media.type_media or "").upper() == "VIDEO":
        # Le filigrane, s'il est configuré, est la version prioritaire. Sans
        # filigrane, la sortie optimisée H.264/AAC devient le fichier diffusé.
        file_path = (
            getattr(media, "watermarked_file_path", None)
            if getattr(media, "watermark_processing_status", None) == "COMPLETED"
            else None
        ) or getattr(media, "optimized_file_path", None) or getattr(media, "watermarked_file_path", None)
    else:
        file_path = media.chemin_fichier
    try:
        path = _safe_upload_path(file_path or "")
    except HTTPException:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Fichier média introuvable.") from None
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Fichier média introuvable.")
    return path


def _file_media_type(path: str) -> str:
    extension = Path(path).suffix.lower()
    if extension in {".mp4", ".webm"}:
        return f"video/{extension[1:]}"
    if extension in {".mp3", ".wav", ".ogg"}:
        return f"audio/{extension[1:]}"
    if extension in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
        return "image/jpeg" if extension == ".jpg" else f"image/{extension[1:]}"
    if extension == ".pdf":
        return "application/pdf"
    return "application/octet-stream"


@router.get("/fichiers")
def lire_fichier_protege(
    path: str,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    """Sert un fichier associé à une ressource autorisée, sans exposer uploads en statique."""
    try:
        # Normalisation du chemin demandé : tout en '/' pour les comparaisons DB
        raw_rel = path.replace("\\", "/").lstrip("/")
        normalized_rel_path = f"uploads/{raw_rel}" if not raw_rel.startswith("uploads/") else raw_rel

        safe_path = _safe_upload_path(path)

        # ── CAS 1 : miniatures (attribuées ou suggestions en attente) ─────────
        # Les miniatures sont des prévisualisations publiques servant à la navigation.
        if "uploads/miniatures/" in normalized_rel_path:
            if not safe_path.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Fichier miniature introuvable sur le serveur.",
                )
            return FileResponse(str(safe_path), media_type=_file_media_type(str(safe_path)))

        # ── CAS 2 : photos de profil (avatars utilisateurs publics) ───────────
        if "uploads/profils/" in normalized_rel_path:
            if not safe_path.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Photo de profil introuvable sur le serveur.",
                )
            return FileResponse(str(safe_path), media_type=_file_media_type(str(safe_path)))

        # ── CAS 3 : fichier principal d'un média ────────────────────────────
        media = (
            db.query(models.Media)
            .filter(
                or_(
                    func.replace(models.Media.chemin_fichier, "\\", "/") == normalized_rel_path,
                    func.replace(models.Media.watermarked_file_path, "\\", "/") == normalized_rel_path,
                    func.replace(models.Media.miniature, "\\", "/") == normalized_rel_path,
                )
            )
            .first()
        )
        if media:
            if not (media.est_public and media.statut == "VALIDE"):
                if not current_user:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Authentification requise.",
                    )
                require_media_access(current_user, media, db, "media.read")
            elif (media.type_media or "").upper() == "VIDEO":
                # Le point d'accès par chemin ne doit jamais pouvoir servir
                # l'original d'une vidéo déclarée publique.
                public_path = _public_media_file_or_404(media)
                if safe_path != public_path:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Fichier média introuvable.",
                    )

            # ── Vérification d'accès pour les contenus payants ──
            if media.type_acces == "PAYANT" and (media.prix_credits or 0) > 0:
                is_admin = is_platform_admin(current_user) if current_user else False
                user_id = current_user.id if current_user else None
                a_acces, motif, prix = verifier_acces_media(
                    db=db,
                    media_id=media.id,
                    utilisateur_id=user_id,
                    current_user=current_user,
                    is_admin=is_admin,
                )
                if not a_acces:
                    if not current_user:
                        raise HTTPException(
                            status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Ce contenu est réservé. Veuillez vous connecter pour le visionner ou le débloquer avec vos crédits.",
                        )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Contenu payant ({prix} crédits). Vous devez d'abord débloquer ce contenu pour le visionner.",
                    )
        else:
            # Ne jamais transformer ce point d'accès en explorateur du dossier
            # uploads : notamment, l'original d'une vidéo marquée ne doit être
            # servi que par la route autorisée /{media_id}/original.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Fichier média introuvable.",
            )

        if not safe_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Fichier introuvable sur le serveur.",
            )
        return FileResponse(str(safe_path), media_type=_file_media_type(str(safe_path)))
    except HTTPException:
        raise
    except Exception as e:
        print(f"[fichiers] Erreur interne serve chemin='{path}' : {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur lors de la lecture du fichier. Réessayez ultérieurement.",
        )


@router.post("/", response_model=schemas.MediaResponse, status_code=status.HTTP_201_CREATED)
def televerser_media(
    request: Request,
    background_tasks: BackgroundTasks,
    titre: str = Form(...),
    description: str = Form(None),
    type_media: str = Form(...),
    proprietaire_id: Optional[int] = Form(None),
    categorie: str = Form(None),
    tags: str = Form(None),
    droits_telchargement: str = Form("PUBLIC"),
    miniature: Optional[str] = Form(None),
    type_acces: str = Form("GRATUIT"),
    prix_credits: int = Form(0),
    est_telechargeable: bool = Form(True),
    file: Optional[UploadFile] = File(None),
    fichier: Optional[UploadFile] = File(None),
    current_user: models.Utilisateur = Depends(require_permissions("media.create")),
    db: Session = Depends(get_db),
):
    upload_file = file or fichier
    if not upload_file:
        raise HTTPException(status_code=400, detail="Aucun fichier n'a été transmis.")

    proprietaire_id = proprietaire_id or current_user.id
    user = db.query(models.Utilisateur).filter(models.Utilisateur.id == proprietaire_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur propriétaire introuvable.")

    if proprietaire_id is not None and proprietaire_id != current_user.id and not is_platform_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Vous ne pouvez téléverser que pour votre propre compte.")
    proprietaire_id = proprietaire_id if is_platform_admin(current_user) and proprietaire_id else current_user.id
    if type_media.upper() not in {"VIDEO", "AUDIO", "PHOTO", "DOCUMENT"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Type de média non autorisé.")
    if droits_telchargement.upper() not in {"PUBLIC", "AUTH", "PRIVE"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Droits de téléchargement invalides.")

    tm_upper = type_media.upper()
    file_ext = Path(upload_file.filename or "").suffix.lower()
    allowed_exts = EXTENSIONS_AUTORISEES_PAR_TYPE.get(tm_upper)
    if allowed_exts and file_ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Fichier non autorisé : pour le type « {tm_upper} », seules les extensions {', '.join(sorted(allowed_exts))} sont permises.",
        )
    safe_filename = f"{int(datetime.now().timestamp())}_{Path(upload_file.filename or 'media').name.replace(' ', '_')}"
    file_path_os = os.path.join(UPLOAD_DIR, safe_filename)
    file_path = file_path_os.replace("\\", "/")
    with open(file_path_os, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    # ── Génération automatique de la miniature et calcul de durée ──
    duree = 0
    miniature_path = miniature
    tm_upper = type_media.upper()

    if tm_upper == "VIDEO":
        duree = obtenir_duree_video(file_path_os)
        if not miniature_path:
            miniature_path = extraire_miniature_video(file_path_os, timestamp_sec=1.0)
    elif tm_upper == "PHOTO" and not miniature_path:
        miniature_path = file_path

    type_acces_val = "PAYANT" if type_acces and type_acces.upper() == "PAYANT" else "GRATUIT"
    prix_val = max(0, prix_credits) if type_acces_val == "PAYANT" else 0

    nouveau_media = models.Media(
        titre=titre,
        description=description,
        type_media=type_media,
        chemin_fichier=file_path,
        statut="EN_ATTENTE",
        proprietaire_id=proprietaire_id,
        categorie=categorie,
        tags=tags,
        droits_telchargement=droits_telchargement,
        miniature=miniature_path,
        duree_secondes=duree,
        type_acces=type_acces_val,
        prix_credits=prix_val,
        est_telechargeable=est_telechargeable,
        vues=0,
        telechargements=0,
    )
    if tm_upper == "VIDEO":
        # L'original est conservé, puis l'encodage web et éventuellement le
        # filigrane seront exécutés après la réponse HTTP.
        queue_uploaded_video(nouveau_media)
        queue_video_optimization(nouveau_media)

    db.add(nouveau_media)
    db.commit()
    db.refresh(nouveau_media)

    if tm_upper == "VIDEO":
        # BackgroundTasks exécute le worker après l'envoi du 201. Le worker
        # maintient sa propre file et ne laisse jamais FFmpeg bloquer HTTP.
        background_tasks.add_task(run_pending_video_optimizations)

    enregistrer_audit(
        db=db,
        action=ACTION_TELEVERSEMENT_MEDIA,
        details=f"Téléversement média #{nouveau_media.id} « {nouveau_media.titre} » ({nouveau_media.type_media})",
        utilisateur_id=current_user.id,
        request=request,
    )

    # ── Indexation initiale TF-IDF ──
    try:
        search_engine.ajouter_ou_mettre_a_jour(
            media_id=nouveau_media.id,
            titre=nouveau_media.titre,
            description=nouveau_media.description or "",
            tags=nouveau_media.tags or "",
            categorie=nouveau_media.categorie or "",
            transcription_stt="",
            synthese_textuelle="",
            recalculer_matrice=True,
        )
    except Exception as err_idx:
        print(f"[TF-IDF] Erreur indexation initiale média #{nouveau_media.id} : {err_idx}")

    # ── Déclenchement automatique immédiat de l'analyse IA en arrière-plan ──
    try:
        declencher_analyse_media(
            media=nouveau_media,
            db=db,
            background_tasks=background_tasks,
            force_background=True,
            request=request,
            current_user_id=current_user.id,
        )
    except Exception as err:
        print(f"[Upload] Avertissement: échec du déclenchement IA pour média #{nouveau_media.id} : {err}")

    return nouveau_media


@router.get("/", response_model=list[schemas.MediaResponse])
def lister_medias(
    skip: int = 0,
    limit: int = 100,
    inclure_supprimes: bool = False,
    q: Optional[str] = None,
    current_user: models.Utilisateur = Depends(require_permissions("media.read")),
    db: Session = Depends(get_db),
):
    query = db.query(models.Media).options(
        joinedload(models.Media.proprietaire),
        joinedload(models.Media.analyses_ia),
    )
    if not inclure_supprimes:
        query = query.filter(models.Media.est_supprime.is_(False))
    elif not is_platform_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès réservé à l'administration.")
    if not is_validator_or_admin(current_user):
        query = query.filter(
            or_(
                models.Media.proprietaire_id == current_user.id,
                (models.Media.est_public.is_(True)) & (models.Media.statut == "VALIDE")
            )
        )

    if q and q.strip():
        # Get candidates IDs
        candidat_ids: set[int] = {m.id for m in query.with_entities(models.Media.id).all()}
        tfidf_results = search_engine.chercher(
            requete=q.strip(),
            limit=1000,
            candidats_ids=candidat_ids if candidat_ids else None,
        )
        if tfidf_results:
            ranked_page = tfidf_results[skip : skip + limit]
            ranked_ids = [r["media_id"] for r in ranked_page]
            score_map = {r["media_id"]: r for r in ranked_page}
            
            db_medias = (
                db.query(models.Media)
                .options(
                    joinedload(models.Media.proprietaire),
                    joinedload(models.Media.analyses_ia),
                )
                .filter(models.Media.id.in_(ranked_ids))
                .all()
            )
            media_by_id = {m.id: m for m in db_medias}
            medias = []
            for mid in ranked_ids:
                m = media_by_id.get(mid)
                if m:
                    info = score_map[mid]
                    setattr(m, "relevance_score", info["relevance_score"])
                    setattr(m, "relevance_percent", info["relevance_percent"])
                    setattr(m, "search_excerpt", info["search_excerpt"])
                    medias.append(m)
        else:
            # Fallback SQL par mots-clés
            mots = [m.strip().lower() for m in q.split() if len(m.strip()) > 1]
            conditions_q = []
            for mot in (mots or [q.strip().lower()]):
                n_mot = f"%{mot}%"
                conditions_q.append(or_(
                    func.lower(models.Media.titre).like(n_mot),
                    func.lower(models.Media.description).like(n_mot),
                    func.lower(models.Media.tags).like(n_mot),
                    func.lower(models.AnalyseIA.transcription_stt).like(n_mot),
                    func.lower(models.AnalyseIA.tags_auto).like(n_mot),
                ))
            query = query.outerjoin(models.AnalyseIA, models.AnalyseIA.media_id == models.Media.id)
            query = query.filter(or_(*conditions_q)).distinct()
            medias = query.order_by(models.Media.date_televersement.desc()).offset(skip).limit(limit).all()
    else:
        medias = query.order_by(models.Media.date_televersement.desc()).offset(skip).limit(limit).all()

    user_reacted_ids = set(
        r[0] for r in db.query(models.ReactionMedia.media_id)
        .filter(models.ReactionMedia.utilisateur_id == current_user.id)
        .all()
    )
    for m in medias:
        setattr(m, "a_reactionne", m.id in user_reacted_ids)
        _annoter_categorie_ia(m)
    return medias


@router.get("/{media_id}", response_model=schemas.MediaResponse)
def obtenir_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("media.read")),
    db: Session = Depends(get_db),
):
    media = _get_media_or_404(db, media_id)
    require_media_access(current_user, media, db, "media.read")
    user_reacted = (
        db.query(models.ReactionMedia)
        .filter(
            models.ReactionMedia.utilisateur_id == current_user.id,
            models.ReactionMedia.media_id == media_id,
        )
        .first() is not None
    )
    setattr(media, "a_reactionne", user_reacted)
    _annoter_categorie_ia(media)
    return media


@router.get("/{media_id}/original")
def telecharger_original_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("media.download")),
    db: Session = Depends(get_db),
):
    """Accès explicite et réservé à la source non filigranée."""
    media = _get_media_or_404(db, media_id)
    if not (is_validator_or_admin(current_user) or media.proprietaire_id == current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="L'accès au fichier original est réservé au propriétaire et aux équipes habilitées.",
        )
    source_value = media.original_file_path or media.chemin_fichier
    source = _safe_upload_path(source_value)
    if not source.is_file():
        raise HTTPException(status_code=404, detail="Fichier original introuvable sur le serveur.")
    return FileResponse(
        str(source),
        media_type=_file_media_type(str(source)),
        filename=source.name,
    )


@router.get("/public/recherche", response_model=schemas.MediaSearchResponse)
def rechercher_medias_publics(
    q: Optional[str] = None,
    type_media: Optional[str] = None,
    categorie: Optional[str] = None,
    periode_jours: Optional[int] = None,
    tri: str = "RECENT",
    skip: int = 0,
    limit: int = 24,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    base_query = db.query(models.Media).options(
        joinedload(models.Media.proprietaire),
        joinedload(models.Media.analyses_ia)
    ).outerjoin(
        models.AnalyseIA, models.AnalyseIA.media_id == models.Media.id
    ).filter(
        models.Media.statut == "VALIDE",
        models.Media.est_public == True,
        models.Media.est_supprime.is_(False),
        _public_media_visibility_filter(),
    )

    if type_media and type_media != "TOUS":
        base_query = base_query.filter(models.Media.type_media == type_media)

    if categorie and categorie not in ("TOUTES", "Autres"):
        cat_lower = categorie.strip().lower()
        SYNONYMES_CAT = {
            "politique": ["politique", "gouvernement", "ministre", "président", "president", "etat", "député"],
            "société": ["société", "societe", "social", "population", "habitants", "migration", "communauté", "police"],
            "sport": ["sport", "football", "foot", "match", "matches", "athlète", "barea"],
            "culture": ["culture", "musique", "chanson", "clip", "art", "spectacle", "danse", "artiste", "sayda", "concert"],
            "économie": ["économie", "economie", "finance", "projet", "commerce", "budget", "industrie"],
            "actualités": ["actualités", "actualites", "info", "news", "journal", "reportage", "direct"],
        }
        termes = SYNONYMES_CAT.get(cat_lower, [cat_lower])
        conditions = [
            func.lower(models.Media.categorie) == cat_lower,
            func.lower(models.AnalyseIA.categorie_editoriale) == cat_lower,
        ]
        for t in termes:
            needle_t = f"%{t}%"
            conditions.append(func.lower(models.Media.titre).like(needle_t))
            conditions.append(func.lower(models.Media.description).like(needle_t))
            conditions.append(func.lower(models.Media.tags).like(needle_t))
            conditions.append(func.lower(models.AnalyseIA.tags_auto).like(needle_t))
            conditions.append(func.lower(models.AnalyseIA.categorie_editoriale).like(needle_t))
        base_query = base_query.filter(or_(*conditions))
    elif categorie == "Autres":
        connues = ["actualités", "sport", "culture", "politique", "économie", "société", "actualites", "economie", "societe"]
        base_query = base_query.filter(
            or_(
                models.Media.categorie.is_(None),
                ~func.lower(models.Media.categorie).in_(connues)
            )
        )

    if periode_jours and periode_jours > 0:
        depuis = datetime.now() - timedelta(days=periode_jours)
        base_query = base_query.filter(models.Media.date_televersement >= depuis)

    # ── Traitement de la recherche : TF-IDF Cosinus ou Listing trié ──────────
    if q and q.strip():
        # Ensemble des IDs respectant les filtres de métadonnées (statut, type, catégorie, date)
        candidat_ids: set[int] = {m.id for m in base_query.with_entities(models.Media.id).all()}

        if tri == "PERTINENCE":
            tfidf_results = search_engine.chercher(
                requete=q.strip(),
                limit=1000,
                candidats_ids=candidat_ids if candidat_ids else None,
            )
            if tfidf_results:
                total = len(tfidf_results)
                ranked_page = tfidf_results[skip : skip + limit]
                ranked_ids = [r["media_id"] for r in ranked_page]
                score_map = {r["media_id"]: r for r in ranked_page}

                db_medias = (
                    db.query(models.Media)
                    .options(
                        joinedload(models.Media.proprietaire),
                        joinedload(models.Media.analyses_ia),
                    )
                    .filter(models.Media.id.in_(ranked_ids))
                    .all()
                )
                media_by_id = {m.id: m for m in db_medias}
                medias = []
                for mid in ranked_ids:
                    m = media_by_id.get(mid)
                    if m:
                        info = score_map[mid]
                        setattr(m, "relevance_score", info["relevance_score"])
                        setattr(m, "relevance_percent", info["relevance_percent"])
                        setattr(m, "search_excerpt", info["search_excerpt"])
                        medias.append(m)
            else:
                # Fallback SQL par mots-clés si le moteur TF-IDF n'a pas de correspondance
                mots = [m.strip().lower() for m in q.split() if len(m.strip()) > 1]
                conditions_q = []
                for mot in (mots or [q.strip().lower()]):
                    n_mot = f"%{mot}%"
                    conditions_q.append(or_(
                        func.lower(models.Media.titre).like(n_mot),
                        func.lower(models.Media.description).like(n_mot),
                        func.lower(models.Media.tags).like(n_mot),
                        func.lower(models.AnalyseIA.transcription_stt).like(n_mot),
                        func.lower(models.AnalyseIA.tags_auto).like(n_mot),
                    ))
                fallback_query = base_query.filter(or_(*conditions_q)).distinct()
                total = fallback_query.count()
                medias = fallback_query.order_by(models.Media.date_televersement.desc()).offset(skip).limit(limit).all()
        else:
            # Tri autre que PERTINENCE (VUES, ANCIEN, POPULAIRE, RECENT) avec filtre textuel
            tfidf_results = search_engine.chercher(
                requete=q.strip(),
                limit=1000,
                candidats_ids=candidat_ids if candidat_ids else None,
            )
            if tfidf_results:
                matched_ids = [r["media_id"] for r in tfidf_results]
                score_map = {r["media_id"]: r for r in tfidf_results}
                filtered_query = base_query.filter(models.Media.id.in_(matched_ids)).distinct()
                total = filtered_query.count()
                if tri == "VUES":
                    query = filtered_query.order_by(models.Media.vues.desc().nullslast(), models.Media.date_televersement.desc())
                elif tri == "ANCIEN":
                    query = filtered_query.order_by(models.Media.date_televersement.asc())
                elif tri == "POPULAIRE":
                    query = filtered_query.order_by(
                        (func.coalesce(models.Media.vues, 0) * 1 + func.coalesce(models.Media.telechargements, 0) * 5).desc(),
                        models.Media.date_televersement.desc(),
                    )
                else:
                    query = filtered_query.order_by(models.Media.date_televersement.desc())
                medias = query.offset(skip).limit(limit).all()
                for m in medias:
                    if m.id in score_map:
                        setattr(m, "relevance_score", score_map[m.id]["relevance_score"])
                        setattr(m, "relevance_percent", score_map[m.id]["relevance_percent"])
                        setattr(m, "search_excerpt", score_map[m.id]["search_excerpt"])
            else:
                mots = [m.strip().lower() for m in q.split() if len(m.strip()) > 1]
                conditions_q = []
                for mot in (mots or [q.strip().lower()]):
                    n_mot = f"%{mot}%"
                    conditions_q.append(or_(
                        func.lower(models.Media.titre).like(n_mot),
                        func.lower(models.Media.description).like(n_mot),
                        func.lower(models.Media.tags).like(n_mot),
                        func.lower(models.AnalyseIA.transcription_stt).like(n_mot),
                        func.lower(models.AnalyseIA.tags_auto).like(n_mot),
                    ))
                fallback_query = base_query.filter(or_(*conditions_q)).distinct()
                total = fallback_query.count()
                medias = fallback_query.offset(skip).limit(limit).all()
    else:
        # Sans mot-clé q : listing classique ordonné
        base_query = base_query.distinct()
        total = base_query.count()
        if tri == "VUES":
            query = base_query.order_by(models.Media.vues.desc().nullslast(), models.Media.date_televersement.desc())
        elif tri == "ANCIEN":
            query = base_query.order_by(models.Media.date_televersement.asc())
        elif tri == "POPULAIRE":
            query = base_query.order_by(
                (func.coalesce(models.Media.vues, 0) * 1 + func.coalesce(models.Media.telechargements, 0) * 5).desc(),
                models.Media.date_televersement.desc(),
            )
        else:
            query = base_query.order_by(models.Media.date_televersement.desc())
        medias = query.offset(skip).limit(limit).all()

    # ── Annotation de l'accès et des réactions utilisateur ───────────────────
    unlocked_ids = set()
    user_reacted_ids = set()
    if current_user:
        user_reacted_ids = set(
            r[0] for r in db.query(models.ReactionMedia.media_id)
            .filter(models.ReactionMedia.utilisateur_id == current_user.id)
            .all()
        )
        # IDs des médias débloqués par l'utilisateur
        media_ids = [m.id for m in medias]
        if media_ids:
            unlocked_ids = set(
                r[0] for r in db.query(models.ContentAccess.media_id)
                .filter(
                    models.ContentAccess.utilisateur_id == current_user.id,
                    models.ContentAccess.media_id.in_(media_ids),
                    or_(models.ContentAccess.date_expiration.is_(None), models.ContentAccess.date_expiration > datetime.now(timezone.utc).replace(tzinfo=None))
                )
                .all()
            )

    is_admin = is_platform_admin(current_user) if current_user else False
    is_internal_staff = False
    if current_user:
        role_norm = normalized_role_name(current_user)
        is_internal_staff = is_admin or (role_norm != "CLIENT")

    for m in medias:
        if current_user:
            setattr(m, "a_reactionne", m.id in user_reacted_ids)
            has_acc = (
                m.type_acces != "PAYANT"
                or (m.prix_credits or 0) == 0
                or is_internal_staff
                or m.proprietaire_id == current_user.id
                or m.id in unlocked_ids
            )
            setattr(m, "a_acces", has_acc)
        else:
            setattr(m, "a_reactionne", False)
            setattr(m, "a_acces", m.type_acces != "PAYANT" or (m.prix_credits or 0) == 0)

    # ── Injection de categorie_ia depuis la dernière analyse IA ──────────────
    # La plupart des médias ont `categorie = null` mais leur dernière AnalyseIA
    # contient `categorie_editoriale` (ex: "Politique", "Sport", "Société" ...).
    # On l'expose comme `categorie_ia` pour que le frontend affiche le bon badge.
    for m in medias:
        _annoter_categorie_ia(m)

    return schemas.MediaSearchResponse(
        total=total,
        skip=skip,
        limit=limit,
        items=medias,
    )



@router.get("/public/categories")
def lister_categories(db: Session = Depends(get_db)):
    rows = (
        db.query(models.Media.categorie, func.count(models.Media.id))
        .filter(
            models.Media.statut == "VALIDE",
            models.Media.est_public == True,
            _public_media_visibility_filter(),
        )
        .group_by(models.Media.categorie)
        .all()
    )
    result = {}
    for cat, count in rows:
        result[cat or "Autres"] = count + result.get(cat or "Autres", 0)
    return result


@router.get("/public/{media_id}", response_model=schemas.MediaResponse)
def obtenir_media_public(
    media_id: int,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    media = (
        db.query(models.Media)
        .options(joinedload(models.Media.proprietaire))
        .filter(
            models.Media.id == media_id,
            models.Media.statut == "VALIDE",
            models.Media.est_public == True,
            _public_media_visibility_filter(),
        )
        .first()
    )
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable ou non publié.")
    if current_user:
        user_reacted = (
            db.query(models.ReactionMedia)
            .filter(
                models.ReactionMedia.utilisateur_id == current_user.id,
                models.ReactionMedia.media_id == media_id,
            )
            .first() is not None
        )
        setattr(media, "a_reactionne", user_reacted)
        a_acces, _, _ = verifier_acces_media(
            db=db,
            media_id=media.id,
            utilisateur_id=current_user.id,
            current_user=current_user,
            is_admin=is_platform_admin(current_user)
        )
        setattr(media, "a_acces", a_acces)
    else:
        setattr(media, "a_acces", media.type_acces != "PAYANT" or (media.prix_credits or 0) == 0)

    _annoter_categorie_ia(media)
    return media


@router.post("/public/{media_id}/vue", response_model=schemas.VueIncrementResponse)
def incrementer_vue(media_id: int, db: Session = Depends(get_db)):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    media.vues = (media.vues or 0) + 1
    db.commit()
    return {"ok": True, "vues": media.vues}


@router.post("/public/{media_id}/reaction")
@router.post("/{media_id}/reaction")
def ajouter_reaction(
    media_id: int,
    action: str = Query("add", pattern="^(add|remove)$"),
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    existing = (
        db.query(models.ReactionMedia)
        .filter(
            models.ReactionMedia.utilisateur_id == current_user.id,
            models.ReactionMedia.media_id == media_id,
        )
        .first()
    )

    if action == "add":
        if not existing:
            new_reaction = models.ReactionMedia(
                utilisateur_id=current_user.id,
                media_id=media_id,
            )
            db.add(new_reaction)
            db.commit()
    elif action == "remove":
        if existing:
            db.delete(existing)
            db.commit()

    # Recalculer le total exact des réactions en base
    count_total = (
        db.query(models.ReactionMedia)
        .filter(models.ReactionMedia.media_id == media_id)
        .count()
    )

    media.reactions = count_total
    db.commit()

    user_has_reacted = (
        db.query(models.ReactionMedia)
        .filter(
            models.ReactionMedia.utilisateur_id == current_user.id,
            models.ReactionMedia.media_id == media_id,
        )
        .first() is not None
    )

    return {
        "ok": True,
        "reactions": count_total,
        "a_reactionne": user_has_reacted,
    }


@router.get("/public/{media_id}/similaires", response_model=list[schemas.MediaResponse])
def medias_similaires(media_id: int, limit: int = 6, db: Session = Depends(get_db)):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    theme_mots = []
    if media.titre:
        theme_mots.extend([w for w in media.titre.split() if len(w) > 3])
    if media.tags:
        theme_mots.extend([t.strip() for t in media.tags.replace(",", " ").replace(";", " ").split() if len(t.strip()) > 2])

    query = (
        db.query(models.Media)
        .options(joinedload(models.Media.proprietaire))
        .filter(
            models.Media.id != media_id,
            models.Media.statut == "VALIDE",
            models.Media.est_public == True,
            _public_media_visibility_filter(),
        )
    )

    if media.categorie:
        query = query.order_by(
            (models.Media.categorie == media.categorie).desc(),
            (models.Media.type_media == media.type_media).desc(),
            models.Media.vues.desc().nullslast(),
            models.Media.date_televersement.desc(),
        )
    else:
        query = query.order_by(
            (models.Media.type_media == media.type_media).desc(),
            models.Media.vues.desc().nullslast(),
            models.Media.date_televersement.desc(),
        )

    result = query.limit(limit).all()
    for m in result:
        _annoter_categorie_ia(m)
    return result


@router.get("/public/{media_id}/telecharger")
def telecharger_media_public(
    media_id: int,
    request: Request,
    authorization: Optional[str] = None,
    current_user: models.Utilisateur = Depends(require_permissions("media.download")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    if media.statut != "VALIDE" or not media.est_public:
        raise HTTPException(status_code=403, detail="Ce média n'est pas accessible publiquement.")

    # ── Vérification si le média autorise le téléchargement ──
    if hasattr(media, "est_telechargeable") and media.est_telechargeable is False:
        if not is_platform_admin(current_user):
            raise HTTPException(status_code=403, detail="Le téléchargement de ce contenu est désactivé par l'administrateur.")

    # ── Vérification d'accès aux médias payants ──
    if media.type_acces == "PAYANT" and (media.prix_credits or 0) > 0:
        a_acces, motif, prix = verifier_acces_media(
            db=db,
            media_id=media.id,
            utilisateur_id=current_user.id,
            current_user=current_user,
            is_admin=is_platform_admin(current_user)
        )
        if not a_acces:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Contenu payant ({prix} crédits). Vous devez débloquer ce contenu avec vos crédits pour le télécharger.",
            )

    require_media_access(current_user, media, db, "media.download")
    droits = (media.droits_telchargement or "PUBLIC").upper()
    if droits == "PRIVE" and not (is_platform_admin(current_user) or current_user.id == media.proprietaire_id):
        raise HTTPException(status_code=403, detail="Téléchargement réservé. Authentification requise.")
    if droits == "AUTH" and not current_user:
        raise HTTPException(status_code=401, detail="Authentification requise pour télécharger ce média.")

    # ── Protection des contenus audiovisuels ──
    type_media = (media.type_media or "").upper()
    if type_media in ("VIDEO", "AUDIO") and not current_user:
        raise HTTPException(
            status_code=401,
            detail="Veuillez vous connecter pour télécharger les contenus vidéo et audio de l'ORTM.",
        )

    public_file = _public_media_file_or_404(media)

    media.telechargements = (media.telechargements or 0) + 1
    db.commit()
    enregistrer_audit(
        db=db,
        action=ACTION_TELECHARGEMENT_MEDIA,
        details=f"Téléchargement du média #{media.id}.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="MEDIA",
        element_id=media.id,
    )

    return FileResponse(
        str(public_file),
        media_type="application/octet-stream",
        filename=public_file.name,
    )


@router.get("/public/{media_id}/fichier")
def lire_media_public(
    media_id: int,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db)
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    if media.statut != "VALIDE" or not media.est_public:
        raise HTTPException(status_code=403, detail="Ce média n'est pas accessible publiquement.")

    # ── Protection des médias payants pour la lecture directe ──
    if media.type_acces == "PAYANT" and (media.prix_credits or 0) > 0:
        is_admin = is_platform_admin(current_user) if current_user else False
        user_id = current_user.id if current_user else None
        a_acces, motif, prix = verifier_acces_media(
            db=db,
            media_id=media.id,
            utilisateur_id=user_id,
            current_user=current_user,
            is_admin=is_admin,
        )
        if not a_acces:
            if not current_user:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Ce contenu est réservé. Veuillez vous connecter pour le visionner ou le débloquer avec vos crédits.",
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Contenu payant ({prix} crédits). Vous devez débloquer ce contenu pour le visionner.",
            )

    public_file = _public_media_file_or_404(media)

    ext = public_file.suffix.lower()
    mt = "application/octet-stream"
    if ext in (".mp4", ".webm"):
        mt = f"video/{ext[1:]}"
    elif ext in (".mp3", ".wav", ".ogg"):
        mt = f"audio/{ext[1:]}"
    elif ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        mt = f"image/{ext[1:] if ext != '.jpg' else 'jpeg'}"
    elif ext == ".pdf":
        mt = "application/pdf"

    return FileResponse(str(public_file), media_type=mt)


@router.get("/{media_id}/acces", response_model=schemas.MediaAccessStatusResponse)
def statut_acces_media(
    media_id: int,
    current_user: Optional[models.Utilisateur] = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    """
    Vérifie le statut d'accès de l'utilisateur au média (gratuit, propriétaire, déjà débloqué, non débloqué),
    ainsi que son solde actuel et si ses crédits sont suffisants pour débloquer.
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    is_admin = is_platform_admin(current_user) if current_user else False
    user_id = current_user.id if current_user else None

    a_acces, motif, prix = verifier_acces_media(
        db=db,
        media_id=media.id,
        utilisateur_id=user_id,
        current_user=current_user,
        is_admin=is_admin,
    )

    solde = None
    peut_debloquer = False
    if current_user:
        wallet = obtenir_ou_creer_wallet(db, current_user.id)
        solde = wallet.solde
        role_norm = normalized_role_name(current_user)
        # Seuls les utilisateurs avec rôle CLIENT sont soumis au déblocage payant
        peut_debloquer = (role_norm == "CLIENT") and (not a_acces) and (solde >= (media.prix_credits or 0))

    return schemas.MediaAccessStatusResponse(
        media_id=media.id,
        type_acces=media.type_acces or "GRATUIT",
        prix_credits=media.prix_credits or 0,
        a_acces=a_acces,
        motif_acces=motif,
        solde_actuel=solde,
        peut_debloquer=peut_debloquer,
        est_telechargeable=media.est_telechargeable if hasattr(media, "est_telechargeable") else True,
    )


@router.post("/{media_id}/debloquer", response_model=schemas.UnlockMediaResponse)
def debloquer_media_avec_credits(
    media_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Débloque un contenu payant en utilisant les crédits de l'utilisateur.
    L'accès conféré est permanent.
    Si l'utilisateur a un rôle interne (ADMIN, JOURNALISTE, VALIDEUR, etc.), aucun crédit n'est débité.
    """
    acces, wallet, debite = debloquer_media(
        db=db,
        media_id=media_id,
        utilisateur_id=current_user.id,
        current_user=current_user,
    )

    solde_restant = wallet.solde if wallet else 0

    enregistrer_audit(
        db=db,
        action="DEBLOCAGE_MEDIA",
        details=f"Déblocage du média #{media_id} pour {debite} crédits (Rôle : {current_user.role.nom if current_user.role else 'Inconnu'}). Nouveau solde : {solde_restant} crédits.",
        utilisateur_id=current_user.id,
        request=request,
        element_type="MEDIA",
        element_id=media_id,
    )

    if debite > 0:
        msg = "Contenu débloqué avec succès !"
    else:
        role_norm = normalized_role_name(current_user)
        if role_norm != "CLIENT":
            msg = "Votre rôle vous donne un accès direct sans débit de crédits."
        else:
            msg = "Vous avez déjà accès à ce contenu."

    return schemas.UnlockMediaResponse(
        succes=True,
        message=msg,
        media_id=media_id,
        credits_debites=debite,
        nouveau_solde=solde_restant,
        acces=acces,
    )


@router.put("/{media_id}", response_model=schemas.MediaResponse)
def modifier_media(
    media_id: int,
    updates: schemas.MediaUpdate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    require_media_access(current_user, media, db, "media.update")
    ancien_statut = media.statut
    data = updates.model_dump(exclude_unset=True)
    if "statut" in data and data["statut"] != ancien_statut and not is_validator_or_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Seul un valideur peut changer le statut éditorial.")

    target_type = str(data.get("type_media", media.type_media) or "").upper()
    target_status = str(data.get("statut", media.statut) or "").upper()
    target_public = bool(data.get("est_public", media.est_public))
    publishing_requested = (
        ("statut" in data and target_status == "VALIDE" and ancien_statut != "VALIDE")
        or ("est_public" in data and target_public and not media.est_public)
        or ("type_media" in data and target_type == "VIDEO" and target_status == "VALIDE" and target_public)
    )
    if target_type == "VIDEO" and target_status == "VALIDE" and target_public and publishing_requested:
        if not is_ready_for_public_playback(media):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="La vidéo doit être filigranée avec succès avant sa publication dans l'espace client.",
            )

    for k, v in data.items():
        if hasattr(media, k) and v is not None:
            setattr(media, k, v)

    db.commit()
    db.refresh(media)

    # Déterminer l'action d'audit appropriée
    action = ACTION_MODIFICATION_MEDIA
    details = f"Modification média #{media.id} « {media.titre} »"
    if "statut" in data and data["statut"] != ancien_statut:
        nouveau_statut = str(data["statut"]).upper()
        if nouveau_statut == "VALIDE":
            action = ACTION_VALIDATION_MEDIA
            details = f"Validation éditoriale du média #{media.id} « {media.titre} »"
        elif nouveau_statut == "REJETE":
            action = ACTION_REJET_MEDIA
            details = f"Rejet du média #{media.id} « {media.titre} »"
        elif nouveau_statut == "ARCHIVE":
            action = ACTION_ARCHIVAGE_MEDIA
            details = f"Archivage du média #{media.id} « {media.titre} »"

    enregistrer_audit(
        db=db,
        action=action,
        details=details,
        utilisateur_id=media.proprietaire_id,
        request=request,
    )

    # ── Mise à jour de l'index TF-IDF ──
    try:
        derniere_analyse = media.analyses_ia[-1] if media.analyses_ia else None
        search_engine.ajouter_ou_mettre_a_jour(
            media_id=media.id,
            titre=media.titre,
            description=media.description or "",
            tags=", ".join(filter(None, [media.tags or "", getattr(derniere_analyse, "tags_auto", None) or ""])),
            categorie=media.categorie or "",
            transcription_stt=getattr(derniere_analyse, "transcription_stt", None) or "",
            synthese_textuelle=getattr(derniere_analyse, "synthese_textuelle", None) or "",
            recalculer_matrice=True,
        )
    except Exception as err_idx:
        print(f"[TF-IDF] Erreur mise à jour index média #{media.id} : {err_idx}")

    return media



@router.delete("/{media_id}", status_code=status.HTTP_204_NO_CONTENT)
def supprimer_media(
    media_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("media.delete")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    require_media_access(current_user, media, db, "media.delete")
    titre_media = media.titre
    type_media = media.type_media
    proprio_id = media.proprietaire_id

    # Soft delete (conservation du fichier physique et des métadonnées pendant 30 jours)
    media.est_supprime = True
    media.date_suppression = datetime.now(timezone.utc).replace(tzinfo=None)
    db.commit()

    enregistrer_audit(
        db=db,
        action=ACTION_SUPPRESSION_MEDIA,
        details=f"Suppression (mise en corbeille rétention 30j) du média #{media_id} « {titre_media} » ({type_media})",
        utilisateur_id=proprio_id,
        request=request,
        element_type="MEDIA",
        element_id=media_id,
    )

    # ── Retrait de l'index TF-IDF ──
    try:
        search_engine.supprimer_media(media_id, recalculer_matrice=True)
    except Exception as err_idx:
        print(f"[TF-IDF] Erreur suppression index média #{media_id} : {err_idx}")

    return None


@router.post("/{media_id}/restaurer", response_model=schemas.MediaResponse)
def restaurer_media(
    media_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
    db: Session = Depends(get_db),
):
    """
    Restaure un média supprimé depuis la corbeille pendant la période de rétention de 30 jours.
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")

    require_media_access(current_user, media, db, "media.update")
    if not media.est_supprime:
        return media

    media.est_supprime = False
    media.date_suppression = None
    db.commit()
    db.refresh(media)

    # Mettre à jour l'entrée d'audit de suppression si existante
    audit_suppr = (
        db.query(models.JournalAudit)
        .filter(
            models.JournalAudit.element_type == "MEDIA",
            models.JournalAudit.element_id == media_id,
            models.JournalAudit.action == ACTION_SUPPRESSION_MEDIA,
            models.JournalAudit.est_restaure == False,
        )
        .order_by(models.JournalAudit.id.desc())
        .first()
    )
    if audit_suppr:
        audit_suppr.est_restaure = True
        db.commit()

    enregistrer_audit(
        db=db,
        action=ACTION_RESTAURATION_MEDIA,
        details=f"Restauration du média #{media.id} « {media.titre} » depuis la corbeille",
        utilisateur_id=media.proprietaire_id,
        request=request,
        element_type="MEDIA",
        element_id=media.id,
    )

    return media


# ── Endpoints de gestion des Miniatures / Thumbnails ─────────────────────────

@router.post("/{media_id}/generer-miniature", response_model=schemas.MediaResponse)
def generer_miniature(
    media_id: int,
    timestamp_sec: float = Query(1.0, ge=0.0),
    request: Request = None,
    db: Session = Depends(get_db),
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
):
    """
    Extrait une miniature d'une vidéo à un timestamp précis et l'associe au média.
    """
    media = _get_media_or_404(db, media_id)
    require_media_access(current_user, media, db, "media.update")

    if media.type_media.upper() != "VIDEO":
        raise HTTPException(status_code=400, detail="L'extraction de miniature s'applique uniquement aux vidéos.")

    if not media.chemin_fichier or not os.path.exists(media.chemin_fichier):
        raise HTTPException(status_code=404, detail="Fichier vidéo introuvable sur le serveur.")

    thumb_path = extraire_miniature_video(media.chemin_fichier, timestamp_sec=timestamp_sec)
    if not thumb_path:
        raise HTTPException(status_code=500, detail="Échec de l'extraction de la miniature vidéo.")

    media.miniature = thumb_path
    db.commit()
    db.refresh(media)

    enregistrer_audit(
        db=db,
        action=ACTION_MODIFICATION_MEDIA,
        details=f"Génération nouvelle miniature pour vidéo #{media.id} « {media.titre} » à {timestamp_sec}s",
        utilisateur_id=current_user.id,
        request=request,
    )

    return media


@router.get("/{media_id}/miniatures-suggestions")
def suggerer_miniatures(
    media_id: int,
    nb_frames: int = Query(4, ge=2, le=8),
    db: Session = Depends(get_db),
    current_user: models.Utilisateur = Depends(require_permissions("media.read")),
):
    """
    Extrait 4 propositions de miniatures à différents moments de la vidéo
    pour permettre à l'utilisateur de choisir la plus attrayante.
    """
    media = _get_media_or_404(db, media_id)
    require_media_access(current_user, media, db, "media.read")

    if media.type_media.upper() != "VIDEO":
        return {"suggestions": []}

    if not media.chemin_fichier or not os.path.exists(media.chemin_fichier):
        return {"suggestions": []}

    suggestions = extraire_multiples_miniatures(media.chemin_fichier, nb_frames=nb_frames)
    return {"suggestions": suggestions}


@router.post("/{media_id}/miniature-upload", response_model=schemas.MediaResponse)
def uploader_miniature_personnalisee(
    media_id: int,
    request: Request,
    file: Optional[UploadFile] = File(None),
    fichier: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
):
    """
    Permet de téléverser une image de couverture/miniature personnalisée pour un média.
    """
    upload_file = file or fichier
    if not upload_file:
        raise HTTPException(status_code=400, detail="Aucun fichier d'image transmis.")

    media = _get_media_or_404(db, media_id)
    require_media_access(current_user, media, db, "media.update")

    ext = os.path.splitext(upload_file.filename or "")[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(status_code=400, detail="Format d'image non autorisé (JPG, PNG, WEBP).")

    os.makedirs("uploads/miniatures", exist_ok=True)
    safe_filename = f"custom_thumb_{media_id}_{int(datetime.now().timestamp())}{ext}"
    thumb_path_os = os.path.join("uploads", "miniatures", safe_filename)
    thumb_path = thumb_path_os.replace("\\", "/")

    with open(thumb_path_os, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    media.miniature = thumb_path
    db.commit()
    db.refresh(media)

    enregistrer_audit(
        db=db,
        action=ACTION_MODIFICATION_MEDIA,
        details=f"Téléversement d'une miniature personnalisée pour média #{media.id} « {media.titre} »",
        utilisateur_id=current_user.id,
        request=request,
    )

    return media


@router.post("/miniatures/auto-generer-toutes")
def auto_generer_toutes_miniatures(
    request: Request,
    db: Session = Depends(get_db),
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
):
    """
    Scanne toutes les vidéos de la base n'ayant pas de miniature et en génère une automatiquement.
    """
    if not is_platform_admin(current_user):
        raise HTTPException(status_code=403, detail="Seul un administrateur peut lancer la génération globale de miniatures.")

    videos_sans_thumb = db.query(models.Media).filter(
        models.Media.type_media == "VIDEO",
        or_(models.Media.miniature.is_(None), models.Media.miniature == ""),
    ).all()

    generes = 0
    for v in videos_sans_thumb:
        if v.chemin_fichier and os.path.exists(v.chemin_fichier):
            thumb = extraire_miniature_video(v.chemin_fichier, timestamp_sec=1.0)
            if thumb:
                v.miniature = thumb
                if not v.duree_secondes:
                    v.duree_secondes = obtenir_duree_video(v.chemin_fichier)
                generes += 1

    if generes > 0:
        db.commit()

    enregistrer_audit(
        db=db,
        action=ACTION_MODIFICATION_MEDIA,
        details=f"Génération automatique globale de {generes} miniatures vidéo",
        utilisateur_id=current_user.id,
        request=request,
    )

    return {"ok": True, "miniatures_generees": generes, "total_scanne": len(videos_sans_thumb)}


@router.get("/rechercher/stats")
def stats_index_tfidf():
    """Retourne l'état opérationnel et les métriques de l'index TF-IDF."""
    return search_engine.get_stats()


@router.post("/rechercher/reconstruire-index")
def reconstruire_index_tfidf(
    request: Request,
    db: Session = Depends(get_db),
    current_user: models.Utilisateur = Depends(require_permissions("media.update")),
):
    """
    Endpoint administrateur : reconstruit l'index TF-IDF depuis la base de données.
    Utile après une importation en masse ou une migration de données.
    """
    if not is_platform_admin(current_user):
        raise HTTPException(status_code=403, detail="Seul un administrateur peut reconstruire l'index TF-IDF.")
    try:
        nb = search_engine.construire_index_depuis_db(db)
        stats = search_engine.get_stats()
        enregistrer_audit(
            db=db,
            action=ACTION_MODIFICATION_MEDIA,
            details=f"Reconstruction manuelle de l'index TF-IDF : {nb} médias indexés",
            utilisateur_id=current_user.id,
            request=request,
        )
        return {"ok": True, "medias_indexes": nb, "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur reconstruction index : {e}")
