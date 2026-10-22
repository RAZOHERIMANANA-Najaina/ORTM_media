from typing import Dict, Any
from providers.base import PaymentProvider

class ManualPaymentProvider(PaymentProvider):
    """
    Gestion des paiements manuels malagasy :
    - MVola
    - Orange Money
    - Airtel Money
    - Virement bancaire / Depots
    L'utilisateur soumet sa reference de transaction et eventuellement une capture de recu.
    L'administrateur valide la reception effective des fonds pour declencher l'attribution atomique des credits.
    """

    def initier_paiement(self, details: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "statut": "EN_ATTENTE",
            "moyen_paiement": details.get("moyen_paiement", "MVOLA"),
            "reference_transaction": details.get("reference_transaction"),
            "message": "Paiement declare. En attente de validation administrative."
        }

    def verifier_statut(self, reference_transaction: str) -> Dict[str, Any]:
        return {
            "reference_transaction": reference_transaction,
            "verification_automatique": False,
            "mode": "MANUEL"
        }

    def rembourser(self, reference_transaction: str, montant: int) -> Dict[str, Any]:
        return {
            "reference_transaction": reference_transaction,
            "rembourse": True,
            "message": "Remboursement manuel effectue."
        }
