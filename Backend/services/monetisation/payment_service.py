from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from typing import Tuple, Optional
from datetime import datetime, timezone
import models
from services.monetisation.wallet_service import crediter_wallet

def creer_demande_paiement(
    db: Session,
    utilisateur_id: int,
    credit_pack_id: int,
    moyen_paiement: str,
    reference_transaction: str,
    preuve_fichier: Optional[str] = None,
    payment_method_id: Optional[int] = None,
    telephone_emetteur: Optional[str] = None
) -> models.Payment:
    """
    Enregistre une intention de paiement d'un pack de credits par un client.
    Le prix et les credits proviennent STRICTEMENT de la base (credit_packs), jamais du client.
    Enregistre un snapshot immuable du moyen de versement pour garantir la règle #16.
    """
    pack = db.query(models.CreditPack).filter(models.CreditPack.id == credit_pack_id).first()
    if not pack:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Le pack de credits demande n'existe pas."
        )

    if not pack.est_actif:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ce pack de credits n'est plus actif."
        )

    ref_clean = reference_transaction.strip()
    if not ref_clean:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La reference de transaction est obligatoire."
        )

    # Récupérer les informations du moyen de versement pour snapshot historique
    m_nom = moyen_paiement.strip()
    m_compte = None
    m_titulaire = None
    valid_method_id = None

    if payment_method_id:
        methode = db.query(models.PaymentMethod).filter(models.PaymentMethod.id == payment_method_id).first()
        if methode:
            valid_method_id = methode.id
            m_nom = methode.nom
            m_compte = methode.numero_compte
            m_titulaire = methode.nom_titulaire
    else:
        # Tenter de trouver par nom/code si possible
        methode = db.query(models.PaymentMethod).filter(models.PaymentMethod.nom.ilike(m_nom)).first()
        if methode:
            valid_method_id = methode.id
            m_nom = methode.nom
            m_compte = methode.numero_compte
            m_titulaire = methode.nom_titulaire

    paiement = models.Payment(
        utilisateur_id=utilisateur_id,
        credit_pack_id=pack.id,
        payment_method_id=valid_method_id,
        montant_ariary=pack.prix_ariary,
        credits_attribues=pack.credits,
        moyen_paiement=m_nom.upper(),
        moyen_nom=m_nom,
        moyen_compte=m_compte,
        moyen_titulaire=m_titulaire,
        telephone_emetteur=telephone_emetteur.strip() if telephone_emetteur else None,
        reference_transaction=ref_clean,
        preuve_fichier=preuve_fichier,
        statut="EN_ATTENTE"
    )
    db.add(paiement)
    db.commit()
    db.refresh(paiement)
    return paiement

def valider_paiement_atomique(
    db: Session,
    paiement_id: int,
    admin_id: int
) -> Tuple[models.Payment, models.Wallet]:
    """
    Validation administrative d'un paiement en attente :
    - Verrouille la ligne payment
    - Protege formellement contre le double-encaissement
    - Bascule en statut VALIDE
    - Ajoute les credits au wallet
    - Cree la transaction de credit
    - Tout cela dans une seule transaction atomique
    """
    paiement = (
        db.query(models.Payment)
        .filter(models.Payment.id == paiement_id)
        .with_for_update()
        .first()
    )

    if not paiement:
        raise HTTPException(status_code=404, detail="Paiement introuvable.")

    if paiement.statut == "VALIDE":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ce paiement a deja ete valide et ses credits ont deja ete attribues."
        )

    if paiement.statut != "EN_ATTENTE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Impossible de valider un paiement au statut « {paiement.statut} »."
        )

    # Mise a jour statut paiement
    paiement.statut = "VALIDE"
    paiement.valide_par_id = admin_id
    paiement.date_validation = datetime.now(timezone.utc).replace(tzinfo=None)

    # Attribution atomique des credits
    wallet, tx = crediter_wallet(
        db=db,
        utilisateur_id=paiement.utilisateur_id,
        montant=paiement.credits_attribues,
        motif=f"Recharge via {paiement.credit_pack.nom if paiement.credit_pack else 'Pack'} (Ref: {paiement.reference_transaction})",
        reference_type="PAYMENT",
        reference_id=paiement.id,
        type_operation="RECHARGE"
    )

    db.commit()
    db.refresh(paiement)
    db.refresh(wallet)
    return paiement, wallet

def rejeter_paiement(
    db: Session,
    paiement_id: int,
    admin_id: int,
    motif_rejet: str
) -> models.Payment:
    """Rejette une declaration de paiement invalide."""
    paiement = (
        db.query(models.Payment)
        .filter(models.Payment.id == paiement_id)
        .with_for_update()
        .first()
    )

    if not paiement:
        raise HTTPException(status_code=404, detail="Paiement introuvable.")

    if paiement.statut == "VALIDE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Impossible de rejeter un paiement qui a deja ete valide."
        )

    paiement.statut = "REJETE"
    paiement.valide_par_id = admin_id
    paiement.motif_rejet = motif_rejet
    paiement.date_validation = datetime.now(timezone.utc).replace(tzinfo=None)

    db.commit()
    db.refresh(paiement)
    return paiement
