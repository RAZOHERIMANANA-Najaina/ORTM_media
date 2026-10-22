from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from typing import Optional
from database import get_db
from dependencies.auth import get_current_user
import models
import schemas
from services.monetisation.wallet_service import obtenir_ou_creer_wallet

router = APIRouter(prefix="/wallet", tags=["Portefeuille & Credits"])

@router.get("", response_model=schemas.WalletResponse)
def get_mon_wallet(
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Renvoie le solde et les informations du portefeuille de l'utilisateur connecte."""
    return obtenir_ou_creer_wallet(db, current_user.id)

@router.get("/transactions", response_model=schemas.CreditTransactionListResponse)
def get_mes_transactions(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Historique complet et auditable de tous les mouvements de credits (debits, recharges, bonus)."""
    q = db.query(models.CreditTransaction).filter(models.CreditTransaction.utilisateur_id == current_user.id)
    total = q.count()
    items = q.order_by(models.CreditTransaction.date_creation.desc()).offset(skip).limit(limit).all()
    return schemas.CreditTransactionListResponse(total=total, items=items)
