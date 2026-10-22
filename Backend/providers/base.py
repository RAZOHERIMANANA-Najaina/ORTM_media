from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class PaymentProvider(ABC):
    """
    Interface abstraite pour les fournisseurs de paiement (MVola, Orange Money, Airtel Money, Virement manuel, etc.).
    Permet d'ajouter des integrations directes API sans toucher a la logique du wallet ou des credits.
    """

    @abstractmethod
    def initier_paiement(self, details: Dict[str, Any]) -> Dict[str, Any]:
        """Initialise une transaction."""
        raise NotImplementedError

    @abstractmethod
    def verifier_statut(self, reference_transaction: str) -> Dict[str, Any]:
        """Interroge le statut de la transaction."""
        raise NotImplementedError

    @abstractmethod
    def rembourser(self, reference_transaction: str, montant: int) -> Dict[str, Any]:
        """Gere un remboursement si supporte."""
        raise NotImplementedError
