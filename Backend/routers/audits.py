from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import func, or_
from database import get_db
import models
import schemas
from services.audit_service import enregistrer_audit
from dependencies.permissions import require_permissions, is_platform_admin

router = APIRouter(prefix="/audits", tags=["Journal d'Audit"])


@router.get("/", response_model=list[schemas.JournalAuditResponse])
def lister_audits(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    q: Optional[str] = Query(None, description="Recherche dans action, details, adresse_ip"),
    action: Optional[str] = Query(None, description="Filtrer par type d'action"),
    utilisateur_id: Optional[int] = Query(None, description="Filtrer par ID utilisateur"),
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Retourne la liste chronologique des actions d'audit avec pagination et filtres optionnels.
    """
    query = (
        db.query(models.JournalAudit)
        .options(joinedload(models.JournalAudit.utilisateur))
        .order_by(models.JournalAudit.date_action.desc())
    )

    if action and action.strip():
        query = query.filter(models.JournalAudit.action == action.strip())

    if utilisateur_id:
        query = query.filter(models.JournalAudit.utilisateur_id == utilisateur_id)

    if q and q.strip():
        needle = f"%{q.strip().lower()}%"
        query = query.filter(
            or_(
                func.lower(models.JournalAudit.action).like(needle),
                func.lower(models.JournalAudit.details).like(needle),
                func.lower(models.JournalAudit.adresse_ip).like(needle),
            )
        )

    return query.offset(skip).limit(limit).all()


@router.get("/stats", response_model=schemas.JournalAuditStats)
def statistiques_audits(
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Retourne des métriques d'activité pour le tableau de bord d'administration.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    debut_jour = now.replace(hour=0, minute=0, second=0, microsecond=0)
    sept_jours = now - timedelta(days=7)

    total_actions = db.query(func.count(models.JournalAudit.id)).scalar() or 0

    actions_aujourdhui = (
        db.query(func.count(models.JournalAudit.id))
        .filter(models.JournalAudit.date_action >= debut_jour)
        .scalar()
        or 0
    )

    actions_7_jours = (
        db.query(func.count(models.JournalAudit.id))
        .filter(models.JournalAudit.date_action >= sept_jours)
        .scalar()
        or 0
    )

    # Répartition par type d'action
    counts_by_action = (
        db.query(models.JournalAudit.action, func.count(models.JournalAudit.id))
        .group_by(models.JournalAudit.action)
        .all()
    )
    par_action = {action: count for action, count in counts_by_action}

    # Nombre d'utilisateurs distincts ayant effectué une action
    utilisateurs_actifs = (
        db.query(func.count(func.distinct(models.JournalAudit.utilisateur_id)))
        .filter(models.JournalAudit.utilisateur_id.isnot(None))
        .scalar()
        or 0
    )

    # Nombre d'éléments en corbeille
    medias_corbeille = db.query(func.count(models.Media.id)).filter(models.Media.est_supprime.is_(True)).scalar() or 0
    users_corbeille = db.query(func.count(models.Utilisateur.id)).filter(models.Utilisateur.est_supprime.is_(True)).scalar() or 0
    total_elements_corbeille = medias_corbeille + users_corbeille

    return schemas.JournalAuditStats(
        total_actions=total_actions,
        actions_aujourdhui=actions_aujourdhui,
        actions_7_jours=actions_7_jours,
        par_action=par_action,
        utilisateurs_actifs=utilisateurs_actifs,
        total_elements_corbeille=total_elements_corbeille,
    )


@router.post("/", response_model=schemas.JournalAuditResponse, status_code=status.HTTP_201_CREATED)
def creer_audit(
    audit: schemas.JournalAuditCreate,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Permet d'enregistrer manuellement un événement d'audit (utile pour des événements UI critiques).
    """
    entree = enregistrer_audit(
        db=db,
        action=audit.action,
        details=audit.details,
        utilisateur_id=audit.utilisateur_id,
        adresse_ip=audit.adresse_ip,
        request=request,
    )
    if not entree:
        raise HTTPException(status_code=500, detail="Échec de l'enregistrement de l'audit.")
    return entree


# ── Endpoints Corbeille & Rétention 30 jours ──────────────────────────────────

@router.get("/corbeille", response_model=list[schemas.ElementCorbeilleResponse])
def lister_corbeille(
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Retourne tous les éléments supprimés sous période de rétention de 30 jours (médias et comptes).
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    elements = []

    # 1. Médias supprimés
    medias_suppr = (
        db.query(models.Media)
        .options(joinedload(models.Media.proprietaire))
        .filter(models.Media.est_supprime.is_(True))
        .order_by(models.Media.date_suppression.desc())
        .all()
    )
    for m in medias_suppr:
        date_suppr = m.date_suppression or m.date_televersement or now
        jours_ecoules = (now - date_suppr).days
        jours_restants = max(0, 30 - jours_ecoules)
        elements.append(
            schemas.ElementCorbeilleResponse(
                id=m.id,
                element_type="MEDIA",
                element_id=m.id,
                titre_ou_nom=m.titre,
                details=f"Type: {m.type_media} | Propriétaire: {m.proprietaire.nom if m.proprietaire else 'N/A'}",
                date_suppression=date_suppr,
                jours_restants=jours_restants,
                est_expire=jours_ecoules >= 30,
                media=m,
            )
        )

    # 2. Utilisateurs supprimés
    users_suppr = (
        db.query(models.Utilisateur)
        .filter(models.Utilisateur.est_supprime.is_(True))
        .order_by(models.Utilisateur.date_suppression.desc())
        .all()
    )
    for u in users_suppr:
        date_suppr = u.date_suppression or u.date_creation or now
        jours_ecoules = (now - date_suppr).days
        jours_restants = max(0, 30 - jours_ecoules)
        elements.append(
            schemas.ElementCorbeilleResponse(
                id=u.id,
                element_type="UTILISATEUR",
                element_id=u.id,
                titre_ou_nom=u.nom,
                details=f"Email: {u.email} | Rôle #{u.role_id}",
                date_suppression=date_suppr,
                jours_restants=jours_restants,
                est_expire=jours_ecoules >= 30,
                utilisateur=u,
            )
        )

    # Trier par date de suppression la plus récente
    elements.sort(key=lambda x: x.date_suppression, reverse=True)
    return elements


@router.post("/{audit_id}/restaurer")
def restaurer_depuis_audit(
    audit_id: int,
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Restaure directement l'élément (média ou utilisateur) associé à une ligne d'audit de suppression.
    """
    audit = db.query(models.JournalAudit).filter(models.JournalAudit.id == audit_id).first()
    if not audit:
        raise HTTPException(status_code=404, detail="Entrée d'audit introuvable.")

    if audit.est_restaure:
        return {"ok": True, "message": "Cet élément a déjà été restauré."}

    elem_type = (audit.element_type or "").upper()
    elem_id = audit.element_id

    # Déduire à partir de l'action ou des détails si non explicitement renseigné
    if not elem_type:
        if "MEDIA" in audit.action:
            elem_type = "MEDIA"
        elif "UTILISATEUR" in audit.action:
            elem_type = "UTILISATEUR"

    if not elem_id and audit.details and "#" in audit.details:
        try:
            elem_id = int(audit.details.split("#")[1].split()[0].replace("»", "").replace("«", "").strip())
        except Exception:
            pass

    if not elem_type or not elem_id:
        raise HTTPException(status_code=400, detail="Impossible d'identifier l'élément supprimé à restaurer.")

    now = datetime.now(timezone.utc).replace(tzinfo=None)

    if elem_type == "MEDIA":
        media = db.query(models.Media).filter(models.Media.id == elem_id).first()
        if not media:
            raise HTTPException(status_code=404, detail="Média introuvable en base de données.")

        if media.date_suppression and (now - media.date_suppression).days > 30:
            raise HTTPException(status_code=400, detail="La période de rétention de 30 jours est expirée pour ce média.")

        media.est_supprime = False
        media.date_suppression = None
        audit.est_restaure = True
        db.commit()

        enregistrer_audit(
            db=db,
            action="RESTAURATION_MEDIA",
            details=f"Restauration du média #{media.id} « {media.titre} » depuis l'audit #{audit.id}",
            utilisateur_id=media.proprietaire_id,
            request=request,
            element_type="MEDIA",
            element_id=media.id,
        )

        return {"ok": True, "type": "MEDIA", "id": media.id, "titre": media.titre, "message": "Média restauré avec succès."}

    elif elem_type == "UTILISATEUR":
        user = db.query(models.Utilisateur).filter(models.Utilisateur.id == elem_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="Utilisateur introuvable en base de données.")

        if user.date_suppression and (now - user.date_suppression).days > 30:
            raise HTTPException(status_code=400, detail="La période de rétention de 30 jours est expirée pour ce compte.")

        user.est_supprime = False
        user.date_suppression = None
        audit.est_restaure = True
        db.commit()

        enregistrer_audit(
            db=db,
            action="RESTAURATION_UTILISATEUR",
            details=f"Restauration du compte utilisateur #{user.id} ({user.nom}) depuis l'audit #{audit.id}",
            utilisateur_id=user.id,
            request=request,
            element_type="UTILISATEUR",
            element_id=user.id,
        )

        return {"ok": True, "type": "UTILISATEUR", "id": user.id, "nom": user.nom, "message": "Compte utilisateur restauré avec succès."}

    raise HTTPException(status_code=400, detail=f"Type d'élément non supporté : {elem_type}")


@router.post("/corbeille/tout-restaurer")
def tout_restaurer_corbeille(
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Restaure tous les éléments non expirés de la corbeille.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    restaures_medias = 0
    restaures_users = 0

    medias = db.query(models.Media).filter(models.Media.est_supprime.is_(True)).all()
    for m in medias:
        if not m.date_suppression or (now - m.date_suppression).days <= 30:
            m.est_supprime = False
            m.date_suppression = None
            restaures_medias += 1

    users = db.query(models.Utilisateur).filter(models.Utilisateur.est_supprime.is_(True)).all()
    for u in users:
        if not u.date_suppression or (now - u.date_suppression).days <= 30:
            u.est_supprime = False
            u.date_suppression = None
            restaures_users += 1

    if restaures_medias > 0 or restaures_users > 0:
        db.commit()
        enregistrer_audit(
            db=db,
            action="RESTAURATION_MEDIA",
            details=f"Restauration globale corbeille : {restaures_medias} média(s) et {restaures_users} compte(s)",
            request=request,
        )

    return {
        "ok": True,
        "medias_restaures": restaures_medias,
        "utilisateurs_restaures": restaures_users,
    }


@router.post("/corbeille/vider-expire")
def vider_elements_expires(
    request: Request,
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db),
):
    """
    Purge définitivement les fichiers et enregistrements supprimés depuis plus de 30 jours.
    """
    import os
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    seuil_30j = now - timedelta(days=30)

    medias_expires = (
        db.query(models.Media)
        .filter(models.Media.est_supprime.is_(True), models.Media.date_suppression < seuil_30j)
        .all()
    )
    nb_medias = len(medias_expires)
    for m in medias_expires:
        if m.chemin_fichier and os.path.exists(m.chemin_fichier):
            try:
                os.remove(m.chemin_fichier)
            except Exception:
                pass
        db.delete(m)

    users_expires = (
        db.query(models.Utilisateur)
        .filter(models.Utilisateur.est_supprime.is_(True), models.Utilisateur.date_suppression < seuil_30j)
        .all()
    )
    nb_users = len(users_expires)
    for u in users_expires:
        if u.photo_profil and os.path.exists(u.photo_profil):
            try:
                os.remove(u.photo_profil)
            except Exception:
                pass
        db.delete(u)

    if nb_medias > 0 or nb_users > 0:
        db.commit()
        enregistrer_audit(
            db=db,
            action="PURGE_CORBEILLE",
            details=f"Purge automatique des éléments expirés (+30j) : {nb_medias} média(s) et {nb_users} compte(s)",
            request=request,
        )

    return {
        "ok": True,
        "medias_purges": nb_medias,
        "utilisateurs_purges": nb_users,
    }