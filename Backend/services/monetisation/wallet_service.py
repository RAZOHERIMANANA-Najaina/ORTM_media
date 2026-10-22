from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from typing import Tuple, Optional
import models

def obtenir_ou_creer_wallet(db: Session, utilisateur_id: int) -> models.Wallet:
    """Recupere le wallet d'un utilisateur ou le cree automatiquement s'il n'existe pas encore."""
    wallet = db.query(models.Wallet).filter(models.Wallet.utilisateur_id == utilisateur_id).first()
    if not wallet:
        wallet = models.Wallet(utilisateur_id=utilisateur_id, solde=0)
        db.add(wallet)
        db.commit()
        db.refresh(wallet)
    return wallet

def crediter_wallet(
    db: Session,
    utilisateur_id: int,
    montant: int,
    motif: str,
    reference_type: Optional[str] = None,
    reference_id: Optional[int] = None,
    type_operation: str = "RECHARGE"
) -> Tuple[models.Wallet, models.CreditTransaction]:
    """
    Ajoute des credits au wallet d'un utilisateur de maniere transactionnelle et atomique.
    Genere la transaction d'audit correspondante.
    """
    if montant <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Le montant a crediter doit etre strictement positif."
        )

    # Verrouillage pessimiste de la ligne wallet pour eviter les race conditions
    wallet = (
        db.query(models.Wallet)
        .filter(models.Wallet.utilisateur_id == utilisateur_id)
        .with_for_update()
        .first()
    )

    if not wallet:
        wallet = models.Wallet(utilisateur_id=utilisateur_id, solde=0)
        db.add(wallet)
        db.flush()

    solde_avant = wallet.solde
    solde_apres = solde_avant + montant
    wallet.solde = solde_apres

    tx = models.CreditTransaction(
        wallet_id=wallet.id,
        utilisateur_id=utilisateur_id,
        type_operation=type_operation,
        montant=montant,
        solde_avant=solde_avant,
        solde_apres=solde_apres,
        motif=motif,
        reference_type=reference_type,
        reference_id=reference_id,
    )
    db.add(tx)
    return wallet, tx

def debiter_wallet(
    db: Session,
    utilisateur_id: int,
    montant: int,
    motif: str,
    reference_type: Optional[str] = None,
    reference_id: Optional[int] = None,
    type_operation: str = "DEBLOCAGE_CONTENU"
) -> Tuple[models.Wallet, models.CreditTransaction]:
    """
    Debite des credits du wallet d'un utilisateur de maniere transactionnelle.
    Empeche formellement tout solde negatif.
    """
    if montant <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Le montant a debiter doit etre strictement positif."
        )

    # Verrouillage pessimiste
    wallet = (
        db.query(models.Wallet)
        .filter(models.Wallet.utilisateur_id == utilisateur_id)
        .with_for_update()
        .first()
    )

    if not wallet:
        wallet = models.Wallet(utilisateur_id=utilisateur_id, solde=0)
        db.add(wallet)
        db.flush()

    solde_avant = wallet.solde
    if solde_avant < montant:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=f"Solde insuffisant. Vous possedez {solde_avant} credit(s), mais {montant} credit(s) sont requis pour cette operation."
        )

    solde_apres = solde_avant - montant
    wallet.solde = solde_apres

    tx = models.CreditTransaction(
        wallet_id=wallet.id,
        utilisateur_id=utilisateur_id,
        type_operation=type_operation,
        montant=-montant,
        solde_avant=solde_avant,
        solde_apres=solde_apres,
        motif=motif,
        reference_type=reference_type,
        reference_id=reference_id,
    )
    db.add(tx)
    return wallet, tx
