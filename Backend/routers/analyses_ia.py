from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Request, status
from sqlalchemy.orm import Session
from database import get_db
import models
import schemas
from services.ai_service import analyser_media_complet
from services.ia.stt import transcrire_fichier, WHISPER_AVAILABLE, diagnostiquer_environnement
from services.ia.stt import (
    initialiser_progression,
    obtenir_progression,
    nettoyer_progression,
    STTProgression,
)
from services.audit_service import (
    enregistrer_audit,
    ACTION_ANALYSE_IA,
    ACTION_TRANSCRIPTION_STT,
)
from dependencies.auth import get_current_user
from dependencies.permissions import require_permissions, require_media_access, is_validator_or_admin, is_platform_admin
import threading
from typing import Optional
import time
import uuid

router = APIRouter(prefix="/analyses", tags=["Analyses IA"])


# Mapping analyse_id <-> job_id pour les progressions STT (thread-safe)
_stt_job_lock = threading.Lock()
_stt_job_par_analyse: dict[int, str] = {}
_STT_JOB_TTL: float = 3600.0  # 1h


def _lier_job_analyse(analyse_id: int, job_id: str) -> None:
    with _stt_job_lock:
        _stt_job_par_analyse[analyse_id] = job_id


def _job_pour_analyse(analyse_id: int) -> Optional[str]:
    with _stt_job_lock:
        return _stt_job_par_analyse.get(analyse_id)


def _nouveau_job_id() -> str:
    return f"stt-{uuid.uuid4().hex}"


def _nettoyer_vieux_jobs() -> None:
    """Best effort : on ne fait rien ici, c'est géré par le TTL du store STT."""
    pass


# ── Helpers ────────────────────────────────────────────────────────────────────

def _save_analyse(db: Session, media: models.Media, resultats: dict) -> models.AnalyseIA:
    """Crée ou met à jour l'enregistrement AnalyseIA pour un média."""
    existing = db.query(models.AnalyseIA).filter(
        models.AnalyseIA.media_id == media.id
    ).first()

    if existing:
        for key, val in resultats.items():
            if not key.startswith("_") and hasattr(existing, key):
                setattr(existing, key, val)
        db.commit()
        db.refresh(existing)
        return existing
    else:
        fields = {k: v for k, v in resultats.items() if not k.startswith("_") and hasattr(models.AnalyseIA, k)}
        analyse = models.AnalyseIA(media_id=media.id, **fields)
        db.add(analyse)
        db.commit()
        db.refresh(analyse)
        return analyse


# ── Helper : Déclenchement automatique / manuel d'analyse ─────────────────────
def declencher_analyse_media(
    media: models.Media,
    db: Session,
    background_tasks: Optional[BackgroundTasks] = None,
    force_background: bool = False,
    request: Optional[Request] = None,
    current_user_id: Optional[int] = None,
) -> models.AnalyseIA:
    """
    Déclenche l'analyse IA complète d'un média (STT Whisper, analyse d'image/document,
    smart tagging, modération prédictive).
    S'exécute en arrière-plan si background_tasks est fourni ou si force_background=True.
    """
    type_upper = (media.type_media or "").upper()
    besoin_stt = type_upper in ("VIDEO", "AUDIO")

    existing = db.query(models.AnalyseIA).filter(models.AnalyseIA.media_id == media.id).first()
    if existing:
        existing.statut_analyse = "EN_COURS"
        existing.transcription_stt = None
        db.commit()
        db.refresh(existing)
        res_analyse = existing
    else:
        analyse = models.AnalyseIA(
            media_id=media.id,
            statut_analyse="EN_COURS",
        )
        db.add(analyse)
        db.commit()
        db.refresh(analyse)
        res_analyse = analyse

    analyse_id = res_analyse.id
    duree_media = getattr(media, "duree_secondes", None) or 0

    # Job ID de suivi progression
    job_id = _nouveau_job_id()
    _lier_job_analyse(analyse_id, job_id)
    if besoin_stt:
        initialiser_progression(
            job_id,
            media_id=media.id,
            analyse_id=analyse_id,
            duree_audio_totale_estimee_sec=float(duree_media or 0),
        )

    media_id_val = media.id
    media_titre = media.titre
    proprietaire_id = current_user_id or media.proprietaire_id

    def _run_analyse_complete():
        from database import SessionLocal
        bg_db = SessionLocal()
        try:
            media_frais = bg_db.query(models.Media).filter(models.Media.id == media_id_val).first()
            if not media_frais:
                return

            resultats = analyser_media_complet(
                media_id=media_frais.id,
                titre=media_frais.titre,
                description=media_frais.description or "",
                type_media=media_frais.type_media,
                chemin_fichier=media_frais.chemin_fichier,
                tags_existants=media_frais.tags or "",
                lancer_stt=besoin_stt,
                job_id=job_id,
            )

            enreg = bg_db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
            if enreg:
                for key, val in resultats.items():
                    if not key.startswith("_") and hasattr(enreg, key):
                        setattr(enreg, key, val)
                bg_db.commit()

            # Auto-remplissage des tags et de la catégorie s'ils sont vides
            modifie = False
            if (not media_frais.tags or not media_frais.tags.strip()) and resultats.get("tags_auto"):
                media_frais.tags = resultats["tags_auto"]
                modifie = True
            if (not media_frais.categorie or not media_frais.categorie.strip()) and resultats.get("categorie_editoriale"):
                media_frais.categorie = resultats["categorie_editoriale"]
                modifie = True
            if modifie:
                bg_db.commit()

            rec = resultats.get("recommandation_ia", "N/A")
            score = resultats.get("score_moderation", 0)
            prio = resultats.get("priorite_moderation", "NORMALE")
            enregistrer_audit(
                db=bg_db,
                action=ACTION_ANALYSE_IA,
                details=f"Analyse IA complète pour média #{media_id_val} « {media_titre} » : Recommandation={rec}, Risque={score}, Priorité={prio}",
                utilisateur_id=proprietaire_id,
            )

            # ── Mise à jour de l'index TF-IDF avec le contenu enrichi ──
            try:
                from services.ia.search_tfidf import search_engine as _se
                bg_db.refresh(media_frais)
                tags_combines = ", ".join(filter(None, [
                    media_frais.tags or "",
                    resultats.get("tags_auto", "") or "",
                ]))
                _se.ajouter_ou_mettre_a_jour(
                    media_id=media_frais.id,
                    titre=media_frais.titre,
                    description=media_frais.description or "",
                    tags=tags_combines,
                    categorie=media_frais.categorie or "",
                    transcription_stt=resultats.get("transcription_stt", "") or "",
                    synthese_textuelle=resultats.get("synthese_textuelle", "") or "",
                    recalculer_matrice=True,
                )
            except Exception as err_idx:
                print(f"[TF-IDF] Erreur post-analyse index média #{media_id_val} : {err_idx}")
        except Exception as e:
            try:
                enreg = bg_db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
                if enreg:
                    enreg.statut_analyse = "ECHEC"
                    enreg.traduction_texte = f"Erreur inattendue : {str(e)}"
                    bg_db.commit()
            except Exception:
                pass
        finally:
            try:
                if besoin_stt:
                    time.sleep(15)
                    nettoyer_progression(job_id)
            except Exception:
                pass
            bg_db.close()

    if besoin_stt or force_background:
        if background_tasks is not None:
            background_tasks.add_task(_run_analyse_complete)
        else:
            t = threading.Thread(target=_run_analyse_complete, daemon=True)
            t.start()
        return res_analyse
    else:
        # Exécution synchrone (ex: PHOTO/DOCUMENT lors d'un appel API POST direct)
        _run_analyse_complete()
        db.refresh(res_analyse)
        return res_analyse


# ── Endpoint 1 : Analyse IA complète (STT + Tagging + Modération) ──────────────
@router.post(
    "/traiter/{media_id}",
    response_model=schemas.AnalyseIAResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Analyse IA complète (STT + Smart Tagging + Modération Prédictive)",
)
def lancer_analyse_ia(
    media_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: models.Utilisateur = Depends(require_permissions("ai.use")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.read")

    return declencher_analyse_media(
        media=media,
        db=db,
        background_tasks=background_tasks,
        force_background=False,
        request=request,
        current_user_id=current_user.id,
    )


# ── Endpoint 2 : STT uniquement ────────────────────────────────────────────────
@router.post(
    "/stt/{media_id}",
    response_model=schemas.AnalyseIAResponse,
    summary="Transcription STT uniquement (Whisper 'tiny') — traitement en arrière-plan",
)
def lancer_stt_uniquement(
    media_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    langue: str | None = None,
    current_user: models.Utilisateur = Depends(require_permissions("ai.use")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.read")

    if media.type_media.upper() not in ("VIDEO", "AUDIO"):
        raise HTTPException(
            status_code=400,
            detail=f"La transcription STT n'est disponible que pour les médias VIDEO et AUDIO (type actuel : {media.type_media}).",
        )

    if not WHISPER_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="Module Whisper non installé sur le serveur. Contactez l'administrateur.",
        )

    # Créer ou mettre à jour l'enregistrement avec statut EN_COURS immédiatement
    existing = db.query(models.AnalyseIA).filter(models.AnalyseIA.media_id == media.id).first()
    if existing:
        existing.statut_analyse = "EN_COURS"
        existing.transcription_stt = None
        db.commit()
        db.refresh(existing)
        res_analyse = existing
    else:
        analyse = models.AnalyseIA(
            media_id=media.id,
            statut_analyse="EN_COURS",
        )
        db.add(analyse)
        db.commit()
        db.refresh(analyse)
        res_analyse = analyse

    analyse_id = res_analyse.id
    chemin = media.chemin_fichier
    media_titre = media.titre
    proprietaire_id = media.proprietaire_id
    duree_media = getattr(media, "duree_secondes", None) or 0

    # Générer un job_id unique et l'associer à analyse_id
    job_id = _nouveau_job_id()
    _lier_job_analyse(analyse_id, job_id)

    # Initialiser l'état de progression (1% = démarrage)
    initialiser_progression(
        job_id,
        media_id=media.id,
        analyse_id=analyse_id,
        duree_audio_totale_estimee_sec=float(duree_media or 0),
    )

    def _run_transcription():
        """Tâche de fond : transcrit le fichier et met à jour la BDD."""
        from database import SessionLocal
        bg_db = SessionLocal()
        try:
            resultat_stt = transcrire_fichier(
                chemin,
                langue=langue,
                job_id=job_id,
            )
            enreg = bg_db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
            if not enreg:
                return
            if resultat_stt["succes"]:
                enreg.transcription_stt = resultat_stt["texte"]
                from services.ia.stt import generer_vtt, generer_srt
                from services.ai_service import generer_synthese_llm
                segments = resultat_stt.get("segments", [])
                enreg.sous_titres_vtt = generer_vtt(segments)
                enreg.sous_titres_srt = generer_srt(segments)
                enreg.synthese_textuelle = generer_synthese_llm(resultat_stt["texte"])
                enreg.statut_analyse = "COMPLETE"
                enreg.traduction_texte = f"Langue détectée : {resultat_stt['langue'].upper()}"
                enregistrer_audit(
                    db=bg_db,
                    action=ACTION_TRANSCRIPTION_STT,
                    details=f"Transcription STT Whisper réussie pour le média #{media_id} « {media_titre} » ({len(resultat_stt['texte'])} caractères)",
                    utilisateur_id=proprietaire_id,
                )
            else:
                enreg.statut_analyse = "ECHEC"
                enreg.traduction_texte = f"Erreur : {resultat_stt['erreur']}"
            bg_db.commit()
        except Exception as e:
            try:
                enreg = bg_db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
                if enreg:
                    enreg.statut_analyse = "ECHEC"
                    enreg.traduction_texte = f"Erreur inattendue : {str(e)}"
                    bg_db.commit()
            except Exception:
                pass
        finally:
            # Nettoyer l'état de progression après ~5 minutes (TTL du store s'en chargera)
            try:
                time.sleep(30)
                nettoyer_progression(job_id)
            except Exception:
                pass
            bg_db.close()

    background_tasks.add_task(_run_transcription)
    return res_analyse


# ── Endpoint 2bis : État de progression STT pour une analyse ───────────────
@router.get(
    "/stt/progression/{analyse_id}",
    summary="Récupérer l'état d'avancement (pourcentage) d'une transcription STT en cours",
)
def get_stt_progression(
    analyse_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("ai.use")),
    db: Session = Depends(get_db),
):
    """
    Retourne l'état de progression d'une transcription STT :
      - pourcentage (0-100)
      - étape textuelle
      - message détaillé
      - audio traité / estimé
    Si aucun job n'est trouvé pour cette analyse, on s'appuie sur le champ
    `statut_analyse` en base pour retourner un état cohérent (0% / 100% etc.)
    """
    analyse = db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
    if not analyse:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")

    # Vérif accès au média lié
    media = db.query(models.Media).filter(models.Media.id == analyse.media_id).first()
    if media:
        require_media_access(current_user, media, db, "media.read")

    job_id = _job_pour_analyse(analyse_id)
    fallback: STTProgression
    statut = (analyse.statut_analyse or "").upper()

    if job_id is not None:
        etat = obtenir_progression(job_id)
        if etat is not None:
            return etat

    # Fallback : déduire l'état depuis la base de données
    if statut == "COMPLETE":
        pct = 100
        etape_txt = "TERMINEE"
        msg = "Transcription terminée."
    elif statut == "ECHEC":
        pct = 100
        etape_txt = "ECHEC"
        msg = analyse.traduction_texte or "La transcription a échoué."
    elif statut == "EN_COURS":
        pct = 5
        etape_txt = "TRANSCRIPTION_EN_COURS"
        msg = "Transcription en cours… (indisponible, réessayez dans quelques secondes)"
    else:
        pct = 0
        etape_txt = "INITIALISATION"
        msg = "En attente de démarrage."

    from datetime import datetime
    iso_now = datetime.now().isoformat()
    fallback = {
        "job_id": job_id or f"fallback-{analyse_id}",
        "pourcentage": pct,
        "etape": etape_txt,
        "sous_etape": "",
        "segments_traites": 0,
        "segments_total_estime": 0,
        "duree_audio_traitee_sec": 0.0,
        "duree_audio_totale_estimee_sec": 0.0,
        "debut_iso": iso_now,
        "derniere_mise_a_jour_iso": iso_now,
        "message": msg,
        "media_id": analyse.media_id,
        "analyse_id": analyse_id,
    }
    return fallback


# ── Endpoint 2ter : État de progression STT pour un media_id ─────────────
@router.get(
    "/stt/progression/media/{media_id}",
    summary="Récupérer l'avancement STT du dernier traitement d'un média",
)
def get_stt_progression_par_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("ai.use")),
    db: Session = Depends(get_db),
):
    """
    Point d'entrée pratique pour le frontend : retrouve la dernière analyse
    d'un média et retourne sa progression STT (ou fallback depuis la BDD).
    """
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if not media:
        raise HTTPException(status_code=404, detail="Média introuvable.")
    require_media_access(current_user, media, db, "media.read")

    derniere_analyse = (
        db.query(models.AnalyseIA)
        .filter(models.AnalyseIA.media_id == media_id)
        .order_by(models.AnalyseIA.id.desc())
        .first()
    )
    if not derniere_analyse:
        from datetime import datetime
        iso_now = datetime.now().isoformat()
        return {
            "job_id": f"fallback-media-{media_id}",
            "pourcentage": 0,
            "etape": "INITIALISATION",
            "sous_etape": "",
            "segments_traites": 0,
            "segments_total_estime": 0,
            "duree_audio_traitee_sec": 0.0,
            "duree_audio_totale_estimee_sec": 0.0,
            "debut_iso": iso_now,
            "derniere_mise_a_jour_iso": iso_now,
            "message": "Aucune analyse IA lancée pour ce média.",
            "media_id": media_id,
            "analyse_id": None,
        }

    return get_stt_progression(
        analyse_id=derniere_analyse.id,
        current_user=current_user,
        db=db,
    )


# ── Endpoint 3 : File de modération priorisée pour les Valideurs ───────────────
@router.get(
    "/moderation/file",
    response_model=list[schemas.AnalyseIAResponse],
    summary="File de modération triée par priorité et score de risque",
)
def get_file_moderation(
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not is_validator_or_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès réservé aux valideurs et administrateurs.")
    priorite_order = {"URGENTE": 0, "NORMALE": 1, "BASSE": 2, None: 3}

    analyses = db.query(models.AnalyseIA).all()
    sorted_analyses = sorted(
        analyses,
        key=lambda a: (
            priorite_order.get(a.priorite_moderation, 3),
            -(a.score_moderation or 0),
        ),
    )
    return sorted_analyses


# ── Endpoint 4 : Récupérer l'analyse d'un média ────────────────────────────────
@router.get(
    "/media/{media_id}",
    response_model=list[schemas.AnalyseIAResponse],
    summary="Historique des analyses IA d'un média",
)
def obtenir_analyse_media(
    media_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("media.read")),
    db: Session = Depends(get_db),
):
    media = db.query(models.Media).filter(models.Media.id == media_id).first()
    if media:
        require_media_access(current_user, media, db, "media.read")
    return db.query(models.AnalyseIA).filter(models.AnalyseIA.media_id == media_id).all()


# ── Endpoint 5 : Statut de Whisper ─────────────────────────────────────────────
@router.get(
    "/stt/statut",
    summary="Vérifier la disponibilité complète du module STT Whisper",
)
def statut_stt():
    diag = diagnostiquer_environnement()
    return {
        "whisper_disponible": diag["whisper_disponible"],
        "modele": diag["modele"] if diag["whisper_disponible"] else None,
        "message": (
            f"Whisper '{diag['modele']}' prêt (ffmpeg OK, mg_natif={diag['mg_supporte_nativement']})."
            if diag["whisper_disponible"] and diag["ffmpeg_disponible"]
            else "Module Whisper ou FFmpeg non installé. Exécutez : pip install openai-whisper imageio-ffmpeg"
        ),
        **diag,
    }

# ── Endpoint 6 : Annuler Transcription STT ─────────────────────────────────────
@router.post(
    "/stt/progression/{job_id}/annuler",
    summary="Annuler une transcription STT en cours",
)
def annuler_stt(
    job_id: str,
    current_user: models.Utilisateur = Depends(require_permissions("ai.use")),
    db: Session = Depends(get_db),
):
    from services.ia.stt import demander_annulation
    demander_annulation(job_id)

    # Réinitialiser / Marquer l'analyse en BDD
    analyse_id = None
    if job_id.startswith("fallback-media-"):
        try:
            m_id = int(job_id.replace("fallback-media-", ""))
            derniere = (
                db.query(models.AnalyseIA)
                .filter(models.AnalyseIA.media_id == m_id)
                .order_by(models.AnalyseIA.id.desc())
                .first()
            )
            if derniere:
                analyse_id = derniere.id
        except ValueError:
            pass
    elif job_id.startswith("fallback-"):
        try:
            analyse_id = int(job_id.replace("fallback-", ""))
        except ValueError:
            pass
    else:
        with _stt_job_lock:
            for aid, jid in _stt_job_par_analyse.items():
                if jid == job_id:
                    analyse_id = aid
                    break

    if analyse_id:
        analyse = db.query(models.AnalyseIA).filter(models.AnalyseIA.id == analyse_id).first()
        if analyse:
            analyse.statut_analyse = "ECHEC"
            analyse.traduction_texte = "Transcription annulée par l'utilisateur."
            db.commit()
    else:
        # Sécurité globale : marquer toutes les analyses 'EN_COURS' comme annulées
        analyses_en_cours = db.query(models.AnalyseIA).filter(models.AnalyseIA.statut_analyse == "EN_COURS").all()
        for a in analyses_en_cours:
            a.statut_analyse = "ECHEC"
            a.traduction_texte = "Transcription annulée par l'utilisateur."
        if analyses_en_cours:
            db.commit()

    return {"succes": True, "message": "Transcription annulée avec succès."}