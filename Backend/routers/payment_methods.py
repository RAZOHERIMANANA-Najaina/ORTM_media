from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List
from database import get_db
import models
import schemas

router = APIRouter(prefix="/payment-methods", tags=["Moyens de versement"])

@router.get("", response_model=List[schemas.PaymentMethodResponse])
def lister_moyens_paiement_actifs(db: Session = Depends(get_db)):
    """
    Retourne la liste des moyens de versement actifs configurés par l'administration
    (MVola, Orange Money, Airtel Money, Virement Bancaire, etc.) avec leurs coordonnées officielles.
    """
    return (
        db.query(models.PaymentMethod)
        .filter(models.PaymentMethod.est_actif == True)
        .order_by(models.PaymentMethod.ordre_affichage.asc(), models.PaymentMethod.id.asc())
        .all()
    )
