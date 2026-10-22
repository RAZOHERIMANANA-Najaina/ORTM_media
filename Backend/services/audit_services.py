from sqlalchemy.orm import Session
import models

def enregistrer_audit(db: Session, action: str, details: str = None, utilisateur_id: int = None, adresse_ip: str = None):
    audit = models.JournalAudit(
        action=action,
        details=details,
        utilisateur_id=utilisateur_id,
        adresse_ip=adresse_ip
    )
    db.add(audit)
    db.commit()