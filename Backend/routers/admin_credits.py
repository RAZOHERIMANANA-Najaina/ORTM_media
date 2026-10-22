from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session, joinedload
from typing import List, Optional
from database import get_db
from dependencies.permissions import require_permissions, is_platform_admin
import models
import schemas
from services.monetisation.payment_service import valider_paiement_atomique, rejeter_paiement
from services.monetisation.wallet_service import crediter_wallet, debiter_wallet, obtenir_ou_creer_wallet

router = APIRouter(prefix="/admin", tags=["Administration - Credits & MonÃ©tisation"])

# -- 1. GESTION DES PACKS DE CREDITS -----------------------

@router.get("/credit-packs", response_model=List[schemas.CreditPackResponse])
def admin_lister_packs(
    current_user: models.Utilisateur = Depends(require_permissions("roles.read")),
    db: Session = Depends(get_db)
):
    """Lister tous les packs (actifs et inactifs) pour l'administration."""
    return db.query(models.CreditPack).order_by(models.CreditPack.ordre_affichage.asc(), models.CreditPack.id.asc()).all()

@router.post("/credit-packs", response_model=schemas.CreditPackResponse, status_code=status.HTTP_201_CREATED)
def admin_creer_pack(
    pack_in: schemas.CreditPackCreate,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Creer un nouveau pack de credits."""
    if pack_in.prix_ariary <= 0 or pack_in.credits <= 0:
        raise HTTPException(status_code=400, detail="Le prix en Ariary et le nombre de credits doivent etre positifs.")

    pack = models.CreditPack(
        nom=pack_in.nom.strip(),
        prix_ariary=pack_in.prix_ariary,
        credits=pack_in.credits,
        description=pack_in.description,
        est_actif=pack_in.est_actif if pack_in.est_actif is not None else True,
        ordre_affichage=pack_in.ordre_affichage or 0
    )
    db.add(pack)
    db.commit()
    db.refresh(pack)
    return pack

@router.put("/credit-packs/{pack_id}", response_model=schemas.CreditPackResponse)
def admin_modifier_pack(
    pack_id: int,
    pack_in: schemas.CreditPackUpdate,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Modifier les valeurs d'un pack de credits."""
    pack = db.query(models.CreditPack).filter(models.CreditPack.id == pack_id).first()
    if not pack:
        raise HTTPException(status_code=404, detail="Pack introuvable.")

    if pack_in.nom is not None:
        pack.nom = pack_in.nom.strip()
    if pack_in.prix_ariary is not None:
        if pack_in.prix_ariary <= 0:
            raise HTTPException(status_code=400, detail="Le prix doit etre positif.")
        pack.prix_ariary = pack_in.prix_ariary
    if pack_in.credits is not None:
        if pack_in.credits <= 0:
            raise HTTPException(status_code=400, detail="Le nombre de credits doit etre positif.")
        pack.credits = pack_in.credits
    if pack_in.description is not None:
        pack.description = pack_in.description
    if pack_in.est_actif is not None:
        pack.est_actif = pack_in.est_actif
    if pack_in.ordre_affichage is not None:
        pack.ordre_affichage = pack_in.ordre_affichage

    db.commit()
    db.refresh(pack)
    return pack

@router.delete("/credit-packs/{pack_id}", status_code=status.HTTP_204_NO_CONTENT)
def admin_supprimer_pack(
    pack_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Supprime un pack s'il n'a pas de transactions liees, ou le desactive automatiquement sinon."""
    pack = db.query(models.CreditPack).filter(models.CreditPack.id == pack_id).first()
    if not pack:
        raise HTTPException(status_code=404, detail="Pack introuvable.")

    a_paiements = db.query(models.Payment).filter(models.Payment.credit_pack_id == pack_id).first() is not None
    if a_paiements:
        # Pour preserver l'integrite historique financiere, on desactive simplement
        pack.est_actif = False
        db.commit()
        return None

    db.delete(pack)
    db.commit()
    return None

# -- 2. VALIDATION & GESTION DES PAIEMENTS ------------------

@router.get("/payments", response_model=List[schemas.PaymentResponse])
def admin_lister_paiements(
    statut: Optional[str] = None,
    current_user: models.Utilisateur = Depends(require_permissions("roles.read")),
    db: Session = Depends(get_db)
):
    """Lister l'ensemble des declarations de paiement avec filtres."""
    q = (
        db.query(models.Payment)
        .options(
            joinedload(models.Payment.utilisateur),
            joinedload(models.Payment.credit_pack),
            joinedload(models.Payment.valide_par),
            joinedload(models.Payment.moyen_versement)
        )
    )
    if statut:
        q = q.filter(models.Payment.statut == statut.upper())
    return q.order_by(models.Payment.date_creation.desc()).all()

@router.post("/payments/{payment_id}/valider", response_model=schemas.PaymentResponse)
def admin_valider_paiement(
    payment_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Valide la reception des fonds et credite atomiquement le wallet de l'utilisateur."""
    paiement, wallet = valider_paiement_atomique(db=db, paiement_id=payment_id, admin_id=current_user.id)
    return paiement

@router.post("/payments/{payment_id}/rejeter", response_model=schemas.PaymentResponse)
def admin_rejeter_paiement(
    payment_id: int,
    motif_req: schemas.PaymentRejectRequest,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Rejette une declaration de paiement avec justification."""
    return rejeter_paiement(
        db=db,
        paiement_id=payment_id,
        admin_id=current_user.id,
        motif_rejet=motif_req.motif
    )

# -- 3. AUDIT & AJUSTEMENT MANUEL DE CREDITS ----------------

@router.get("/credit-transactions", response_model=schemas.CreditTransactionListResponse)
def admin_toutes_les_transactions(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    user_id: Optional[int] = None,
    current_user: models.Utilisateur = Depends(require_permissions("audit.read")),
    db: Session = Depends(get_db)
):
    """Grand livre d'audit de l'ensemble des mouvements de credits."""
    q = db.query(models.CreditTransaction)
    if user_id:
        q = q.filter(models.CreditTransaction.utilisateur_id == user_id)
    total = q.count()
    items = q.order_by(models.CreditTransaction.date_creation.desc()).offset(skip).limit(limit).all()
    return schemas.CreditTransactionListResponse(total=total, items=items)

@router.post("/wallet/{user_id}/ajuster", response_model=schemas.WalletResponse)
def admin_ajuster_solde(
    user_id: int,
    ajustement: schemas.AdminCreditAdjustmentRequest,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Permet a un administrateur d'ajouter ou de soustraire manuellement des credits (avec trace d'audit)."""
    user = db.query(models.Utilisateur).filter(models.Utilisateur.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")

    if ajustement.montant == 0:
        raise HTTPException(status_code=400, detail="Le montant d'ajustement ne peut pas etre zero.")

    motif_audit = f"[Admin #{current_user.id}] {ajustement.motif.strip()}"

    if ajustement.montant > 0:
        wallet, tx = crediter_wallet(
            db=db,
            utilisateur_id=user_id,
            montant=ajustement.montant,
            motif=motif_audit,
            reference_type="ADMIN_ADJUST",
            reference_id=current_user.id,
            type_operation="AJUSTEMENT_ADMIN"
        )
    else:
        wallet, tx = debiter_wallet(
            db=db,
            utilisateur_id=user_id,
            montant=abs(ajustement.montant),
            motif=motif_audit,
            reference_type="ADMIN_ADJUST",
            reference_id=current_user.id,
            type_operation="AJUSTEMENT_ADMIN"
        )

    db.commit()
    db.refresh(wallet)
    return wallet


# -- 4. GESTION DES MOYENS DE VERSEMENT ---------------------

@router.get("/payment-methods", response_model=List[schemas.PaymentMethodResponse])
def admin_lister_moyens_paiement(
    current_user: models.Utilisateur = Depends(require_permissions("roles.read")),
    db: Session = Depends(get_db)
):
    """Lister l'ensemble des moyens de versement pour l'administration."""
    return db.query(models.PaymentMethod).order_by(models.PaymentMethod.ordre_affichage.asc(), models.PaymentMethod.id.asc()).all()

@router.post("/payment-methods", response_model=schemas.PaymentMethodResponse, status_code=status.HTTP_201_CREATED)
def admin_creer_moyen_paiement(
    moyen_in: schemas.PaymentMethodCreate,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Créer un nouveau moyen de versement."""
    if not moyen_in.nom.strip() or not moyen_in.numero_compte.strip() or not moyen_in.nom_titulaire.strip():
        raise HTTPException(status_code=400, detail="Le nom, le numéro de compte et le titulaire sont obligatoires.")

    moyen = models.PaymentMethod(
        nom=moyen_in.nom.strip(),
        type_methode=moyen_in.type_methode or "mobile_money",
        numero_compte=moyen_in.numero_compte.strip(),
        nom_titulaire=moyen_in.nom_titulaire.strip(),
        description=moyen_in.description,
        est_actif=moyen_in.est_actif if moyen_in.est_actif is not None else True,
        ordre_affichage=moyen_in.ordre_affichage or 0
    )
    db.add(moyen)
    db.commit()
    db.refresh(moyen)
    return moyen

@router.get("/payment-methods/{moyen_id}", response_model=schemas.PaymentMethodResponse)
def admin_obtenir_moyen_paiement(
    moyen_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("roles.read")),
    db: Session = Depends(get_db)
):
    """Détail d'un moyen de versement."""
    moyen = db.query(models.PaymentMethod).filter(models.PaymentMethod.id == moyen_id).first()
    if not moyen:
        raise HTTPException(status_code=404, detail="Moyen de versement introuvable.")
    return moyen

@router.put("/payment-methods/{moyen_id}", response_model=schemas.PaymentMethodResponse)
def admin_modifier_moyen_paiement(
    moyen_id: int,
    moyen_in: schemas.PaymentMethodUpdate,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """Mettre à jour un moyen de versement."""
    moyen = db.query(models.PaymentMethod).filter(models.PaymentMethod.id == moyen_id).first()
    if not moyen:
        raise HTTPException(status_code=404, detail="Moyen de versement introuvable.")

    if moyen_in.nom is not None:
        moyen.nom = moyen_in.nom.strip()
    if moyen_in.type_methode is not None:
        moyen.type_methode = moyen_in.type_methode
    if moyen_in.numero_compte is not None:
        moyen.numero_compte = moyen_in.numero_compte.strip()
    if moyen_in.nom_titulaire is not None:
        moyen.nom_titulaire = moyen_in.nom_titulaire.strip()
    if moyen_in.description is not None:
        moyen.description = moyen_in.description
    if moyen_in.est_actif is not None:
        moyen.est_actif = moyen_in.est_actif
    if moyen_in.ordre_affichage is not None:
        moyen.ordre_affichage = moyen_in.ordre_affichage

    db.commit()
    db.refresh(moyen)
    return moyen

@router.delete("/payment-methods/{moyen_id}", status_code=status.HTTP_204_NO_CONTENT)
def admin_supprimer_moyen_paiement(
    moyen_id: int,
    current_user: models.Utilisateur = Depends(require_permissions("roles.manage")),
    db: Session = Depends(get_db)
):
    """
    Supprime un moyen de versement.
    Si des paiements y sont rattachés, on désactive pour préserver l'historique financier (Règle #16).
    """
    moyen = db.query(models.PaymentMethod).filter(models.PaymentMethod.id == moyen_id).first()
    if not moyen:
        raise HTTPException(status_code=404, detail="Moyen de versement introuvable.")

    a_paiements = db.query(models.Payment).filter(models.Payment.payment_method_id == moyen_id).first() is not None
    if a_paiements:
        moyen.est_actif = False
        db.commit()
        return None

    db.delete(moyen)
    db.commit()
    return None
