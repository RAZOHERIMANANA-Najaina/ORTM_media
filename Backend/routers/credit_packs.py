from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from database import get_db
import models
import schemas

router = APIRouter(prefix="/credit-packs", tags=["Packs de Credits"])

@router.get("", response_model=List[schemas.CreditPackResponse])
def lister_packs_actifs(db: Session = Depends(get_db)):
    """Renvoie la liste des packs de credits actifs disponibles a l'achat."""
    return (
        db.query(models.CreditPack)
        .filter(models.CreditPack.est_actif == True)
        .order_by(models.CreditPack.ordre_affichage.asc(), models.CreditPack.prix_ariary.asc())
        .all()
    )
