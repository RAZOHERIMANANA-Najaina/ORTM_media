import os
import shutil
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from sqlalchemy.orm import Session, joinedload
from typing import List, Optional
from database import get_db
from dependencies.auth import get_current_user
from core.config import get_settings
import models
import schemas
from core.normalizers import normalize_phone_mg, normalize_transaction_ref
from services.monetisation.payment_service import creer_demande_paiement
from providers.manual import ManualPaymentProvider

router = APIRouter(prefix="/payments", tags=["Paiements & Recharges"])
settings = get_settings()

UPLOAD_PREUVES_DIR = os.path.join("uploads", "preuves_paiements")
os.makedirs(UPLOAD_PREUVES_DIR, exist_ok=True)

MAX_PREUVE_SIZE = 5 * 1024 * 1024  # 5 Mo max pour un justificatif

@router.post("", response_model=schemas.PaymentResponse)
def soumettre_paiement(
    credit_pack_id: int = Form(...),
    moyen_paiement: str = Form(...),
    reference_transaction: str = Form(...),
    payment_method_id: Optional[int] = Form(None),
    telephone_emetteur: Optional[str] = Form(None),
    preuve: Optional[UploadFile] = File(None),
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Enregistre une déclaration de paiement par le client suite à un transfert (MVola, Orange Money, etc.).
    Le prix et les crédits sont strictement récupérés à partir du credit_pack_id en base.
    """
    # Validation et normalisation de la référence
    try:
        ref_norm = normalize_transaction_ref(reference_transaction)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # Validation et normalisation du téléphone
    tel_norm = None
    if telephone_emetteur and telephone_emetteur.strip():
        try:
            tel_norm = normalize_phone_mg(telephone_emetteur, allow_empty=True)
        except ValueError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    preuve_path = None
    if preuve and preuve.filename:
        ext = Path(preuve.filename).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".pdf", ".webp"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Format de preuve invalide (seuls JPG, PNG, WEBP et PDF sont acceptés)."
            )
        
        # Vérification taille de fichier
        content = preuve.file.read()
        if len(content) > MAX_PREUVE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Le fichier justificatif est trop volumineux (maximum {MAX_PREUVE_SIZE // (1024 * 1024)} Mo)."
            )

        safe_name = f"preuve_{current_user.id}_{int(datetime.now().timestamp())}_{Path(preuve.filename).name.replace(' ', '_')}"
        save_path = os.path.join(UPLOAD_PREUVES_DIR, safe_name)
        with open(save_path, "wb") as buffer:
            buffer.write(content)
        preuve_path = f"uploads/preuves_paiements/{safe_name}"

    paiement = creer_demande_paiement(
        db=db,
        utilisateur_id=current_user.id,
        credit_pack_id=credit_pack_id,
        moyen_paiement=moyen_paiement,
        reference_transaction=ref_norm,
        preuve_fichier=preuve_path,
        payment_method_id=payment_method_id,
        telephone_emetteur=tel_norm
    )
    return paiement

@router.get("/mes-paiements", response_model=List[schemas.PaymentResponse])
def mes_paiements(
    current_user: models.Utilisateur = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Liste de toutes les demandes de recharge soumises par l'utilisateur connecte."""
    return (
        db.query(models.Payment)
        .options(
            joinedload(models.Payment.credit_pack),
            joinedload(models.Payment.moyen_versement)
        )
        .filter(models.Payment.utilisateur_id == current_user.id)
        .order_by(models.Payment.date_creation.desc())
        .all()
    )
