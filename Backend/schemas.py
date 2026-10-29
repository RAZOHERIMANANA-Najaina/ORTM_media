from pydantic import BaseModel, EmailStr, Field, field_validator, model_serializer
from typing import Optional, Any, List, Literal
from datetime import datetime

from core.normalizers import (
    normalize_email,
    normalize_phone_mg,
    normalize_transaction_ref,
    normalize_person_name,
    normalize_clean_string,
)

# --- SCHÉMAS RÔLE ---
class RoleBase(BaseModel):
    nom: str
    description: Optional[str] = None

class RoleCreate(RoleBase):
    pass

class RoleResponse(RoleBase):
    id: int

    class Config:
        from_attributes = True

class UtilisateurLogin(BaseModel):
    email: EmailStr
    mot_de_passe: str

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v):
        if v is None:
            return None
        cleaned = normalize_email(str(v))
        if not cleaned:
            raise ValueError("L'adresse email est requise.")
        if len(cleaned) > 100:
            raise ValueError("L'adresse email ne doit pas dépasser 100 caractères.")
        return cleaned

    @field_validator("mot_de_passe", mode="before")
    @classmethod
    def validate_password(cls, v):
        if not v:
            raise ValueError("Le mot de passe est obligatoire.")
        return v


# --- SCHÉMAS PERMISSION ---
class PermissionBase(BaseModel):
    code: str
    libelle: str
    role_id: int

class PermissionResponse(PermissionBase):
    id: int

    class Config:
        from_attributes = True


# --- SCHÉMAS UTILISATEUR ---
class UtilisateurBase(BaseModel):
    nom: str
    email: EmailStr

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            return None
        cleaned = normalize_person_name(str(v))
        if not cleaned or len(cleaned) < 2:
            raise ValueError("Le nom doit comporter au moins 2 caractères.")
        if len(cleaned) > 100:
            raise ValueError("Le nom ne doit pas dépasser 100 caractères.")
        return cleaned

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v):
        if v is None:
            return None
        cleaned = normalize_email(str(v))
        if not cleaned:
            raise ValueError("L'adresse email est invalide ou vide.")
        if len(cleaned) > 100:
            raise ValueError("L'adresse email ne doit pas dépasser 100 caractères.")
        return cleaned

class UtilisateurCreate(UtilisateurBase):
    mot_de_passe: str
    role_id: Optional[int] = None

    @field_validator("mot_de_passe", mode="before")
    @classmethod
    def validate_password(cls, v):
        if not v or len(v) < 6:
            raise ValueError("Le mot de passe doit comporter au moins 6 caractères.")
        if len(v) > 128:
            raise ValueError("Le mot de passe ne doit pas dépasser 128 caractères.")
        return v

class UtilisateurUpdate(BaseModel):
    nom: Optional[str] = None
    email: Optional[EmailStr] = None
    role_id: Optional[int] = None
    est_verifie: Optional[bool] = None
    photo_profil: Optional[str] = None

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            return None
        cleaned = normalize_person_name(str(v))
        if not cleaned or len(cleaned) < 2:
            raise ValueError("Le nom doit comporter au moins 2 caractères.")
        if len(cleaned) > 100:
            raise ValueError("Le nom ne doit pas dépasser 100 caractères.")
        return cleaned

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v):
        if v is None:
            return None
        cleaned = normalize_email(str(v))
        if not cleaned:
            raise ValueError("L'adresse email est invalide ou vide.")
        if len(cleaned) > 100:
            raise ValueError("L'adresse email ne doit pas dépasser 100 caractères.")
        return cleaned

class UtilisateurSelfUpdate(BaseModel):
    nom: Optional[str] = None
    email: Optional[EmailStr] = None
    mot_de_passe: Optional[str] = None
    photo_profil: Optional[str] = None

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            return None
        cleaned = normalize_person_name(str(v))
        if not cleaned or len(cleaned) < 2:
            raise ValueError("Le nom doit comporter au moins 2 caractères.")
        if len(cleaned) > 100:
            raise ValueError("Le nom ne doit pas dépasser 100 caractères.")
        return cleaned

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v):
        if v is None:
            return None
        cleaned = normalize_email(str(v))
        if not cleaned:
            raise ValueError("L'adresse email est invalide ou vide.")
        if len(cleaned) > 100:
            raise ValueError("L'adresse email ne doit pas dépasser 100 caractères.")
        return cleaned

    @field_validator("mot_de_passe", mode="before")
    @classmethod
    def validate_password(cls, v):
        if v is None or v == "":
            return None
        if len(v) < 6:
            raise ValueError("Le mot de passe doit comporter au moins 6 caractères.")
        if len(v) > 128:
            raise ValueError("Le mot de passe ne doit pas dépasser 128 caractères.")
        return v

class UtilisateurResponse(UtilisateurBase):
    id: int
    est_verifie: bool
    date_creation: datetime
    role_id: int
    photo_profil: Optional[str] = None
    est_supprime: Optional[bool] = False
    date_suppression: Optional[datetime] = None

    class Config:
        from_attributes = True


class AuthenticatedUserResponse(UtilisateurBase):
    id: int
    role_id: int
    est_verifie: bool
    date_creation: datetime
    photo_profil: Optional[str] = None
    role: Optional[RoleResponse] = None
    permissions: list[str] = []

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthenticatedUserResponse


# --- SCHÉMAS MÉDIA ---
class MediaBase(BaseModel):
    titre: str
    description: Optional[str] = None
    type_media: str  # VIDEO, AUDIO, PHOTO, DOCUMENT
    type_acces: Optional[str] = "GRATUIT"  # GRATUIT, PAYANT
    prix_credits: Optional[int] = 0
    est_telechargeable: Optional[bool] = True

    @field_validator("titre", mode="before")
    @classmethod
    def validate_titre(cls, v):
        if v is None:
            raise ValueError("Le titre du média est obligatoire.")
        cleaned = normalize_clean_string(str(v), min_length=2, max_length=200)
        return cleaned

    @field_validator("prix_credits", mode="before")
    @classmethod
    def validate_prix_credits(cls, v):
        if v is None:
            return 0
        val = int(v)
        if val < 0:
            raise ValueError("Le prix en crédits ne peut pas être négatif.")
        return val

class MediaCreate(MediaBase):
    chemin_fichier: str

class MediaUpdate(BaseModel):
    titre: Optional[str] = None
    description: Optional[str] = None
    type_media: Optional[str] = None
    statut: Optional[str] = None
    categorie: Optional[str] = None
    duree_secondes: Optional[int] = None
    tags: Optional[str] = None
    miniature: Optional[str] = None
    est_public: Optional[bool] = None
    droits_telchargement: Optional[str] = None
    reactions: Optional[int] = None
    type_acces: Optional[str] = None
    prix_credits: Optional[int] = None
    est_telechargeable: Optional[bool] = None

    @field_validator("titre", mode="before")
    @classmethod
    def validate_titre(cls, v):
        if v is None:
            return None
        return normalize_clean_string(str(v), min_length=2, max_length=200)

    @field_validator("prix_credits", mode="before")
    @classmethod
    def validate_prix_credits(cls, v):
        if v is None:
            return None
        val = int(v)
        if val < 0:
            raise ValueError("Le prix en crédits ne peut pas être négatif.")
        return val

# --- SCHÉMAS ANALYSE IA ---
class AnalyseIAResponse(BaseModel):
    id: int
    media_id: int

    # STT & Synthèse
    transcription_stt: Optional[str] = None
    sous_titres_vtt: Optional[str] = None
    sous_titres_srt: Optional[str] = None
    synthese_textuelle: Optional[str] = None
    statut_analyse: Optional[str] = "EN_ATTENTE"

    # Smart Tagging
    tags_auto: Optional[str] = None
    tags_entites: Optional[str] = None          # JSON string [{text, label}]
    categorie_editoriale: Optional[str] = None
    score_confiance_tags: Optional[float] = None

    # Modération Prédictive
    score_moderation: Optional[float] = None
    recommandation_ia: Optional[str] = None     # VALIDER | EXAMINER | REJETER
    priorite_moderation: Optional[str] = None   # URGENTE | NORMALE | BASSE
    details_moderation: Optional[str] = None    # JSON string

    # Legacy
    traduction_texte: Optional[str] = None

    class Config:
        from_attributes = True


class MediaResponse(MediaBase):
    id: int
    statut: str
    date_televersement: datetime
    proprietaire_id: int
    chemin_fichier: str
    categorie: Optional[str] = None
    duree_secondes: Optional[int] = 0
    analyses_ia: Optional[list[AnalyseIAResponse]] = []
    vues: Optional[int] = 0
    reactions: Optional[int] = 0
    a_reactionne: Optional[bool] = False
    telechargements: Optional[int] = 0
    tags: Optional[str] = None
    miniature: Optional[str] = None
    est_public: Optional[bool] = True
    droits_telchargement: Optional[str] = "PUBLIC"
    est_supprime: Optional[bool] = False
    date_suppression: Optional[datetime] = None
    proprietaire: Optional[UtilisateurResponse] = None

    # TF-IDF Relevance & Snippet
    relevance_score: Optional[float] = None
    relevance_percent: Optional[int] = None
    search_excerpt: Optional[str] = None

    # Catégorie éditorialeissue de la dernière analyse IA (fallback quand categorie=null)
    categorie_ia: Optional[str] = None

    # Indicateur si l'utilisateur courant a débloqué ce contenu (ou si gratuit)
    a_acces: Optional[bool] = None

    # Etat de la version audiovisuelle diffusée. Les chemins d'origine sont
    # volontairement absents de cette réponse publique.
    watermarked_file_path: Optional[str] = None
    watermark_processing_status: Optional[str] = None
    watermark_processed_at: Optional[datetime] = None
    watermark_version: Optional[int] = None
    optimized_file_path: Optional[str] = None
    video_optimization_status: Optional[str] = None
    video_optimized_at: Optional[datetime] = None
    video_optimization_error: Optional[str] = None

    class Config:
        from_attributes = True


class MediaSearchResponse(BaseModel):
    total: int
    skip: int
    limit: int
    items: list[MediaResponse]


class VueIncrementResponse(BaseModel):
    ok: bool
    vues: int


# --- FILIGRANE AUDIOVISUEL ---
class WatermarkSettingsResponse(BaseModel):
    has_logo: bool = False
    logo_filename: Optional[str] = None
    position: str = "CENTER"
    size_percent: float = 12.0
    margin_percent: float = 3.0
    opacity: float = 0.85
    is_enabled: bool = False
    version: int = 0
    updated_at: Optional[datetime] = None


class WatermarkSettingsUpdate(BaseModel):
    position: Optional[str] = None
    size_percent: Optional[float] = None
    margin_percent: Optional[float] = None
    opacity: Optional[float] = None
    is_enabled: Optional[bool] = None


class WatermarkMigrationStartRequest(BaseModel):
    batch_size: int = 3
    confirmed: bool = False


class WatermarkMigrationResponse(BaseModel):
    id: int
    state: str
    is_dry_run: bool = False
    batch_size: int
    detected_total: int
    queued_total: int
    completed_total: int
    failed_total: int
    skipped_total: int
    required_disk_bytes: int = 0
    available_disk_bytes: int = 0
    started_at: Optional[datetime] = None
    paused_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class WatermarkFailureResponse(BaseModel):
    media_id: int
    titre: str
    error: Optional[str] = None
    updated_at: Optional[datetime] = None


class WatermarkDashboardResponse(BaseModel):
    settings: WatermarkSettingsResponse
    migration: Optional[WatermarkMigrationResponse] = None
    total_videos: int = 0
    pending: int = 0
    processing: int = 0
    completed: int = 0
    failed: int = 0
    not_configured: int = 0
    eligible_for_current_version: int = 0
    available_disk_bytes: int = 0
    failures: list[WatermarkFailureResponse] = []


# --- SCHÉMAS VERSION MÉDIA ---
class VersionMediaResponse(BaseModel):
    id: int
    numero_version: int
    chemin_fichier: str
    date_modification: datetime
    commentaires: Optional[str] = None
    media_id: int

    class Config:
        from_attributes = True


# --- SCHÉMAS FAVORI ---
class FavoriCreate(BaseModel):
    utilisateur_id: int
    media_id: int

class FavoriResponse(BaseModel):
    id: int
    date_ajout: datetime
    utilisateur_id: int
    media_id: int

    class Config:
        from_attributes = True


# --- SCHÉMAS COMMENTAIRE & ANNOTATION ---
class CommentaireCreate(BaseModel):
    contenu: str
    horodatage_debut: Optional[float] = None
    horodatage_fin: Optional[float] = None
    utilisateur_id: int
    media_id: int

class CommentaireResponse(BaseModel):
    id: int
    contenu: str
    horodatage_debut: Optional[float] = None
    horodatage_fin: Optional[float] = None
    date_creation: datetime
    utilisateur_id: int
    media_id: int

    class Config:
        from_attributes = True


# --- SCHÉMAS JOURNAL D'AUDIT ---
class JournalAuditCreate(BaseModel):
    action: str
    details: Optional[str] = None
    utilisateur_id: Optional[int] = None
    adresse_ip: Optional[str] = None

class JournalAuditResponse(BaseModel):
    id: int
    action: str
    adresse_ip: Optional[str] = None
    date_action: datetime
    details: Optional[str] = None
    utilisateur_id: Optional[int] = None
    element_type: Optional[str] = None
    element_id: Optional[int] = None
    est_restaure: Optional[bool] = False
    utilisateur: Optional[UtilisateurResponse] = None

    class Config:
        from_attributes = True

class JournalAuditStats(BaseModel):
    total_actions: int
    actions_aujourdhui: int
    actions_7_jours: int
    par_action: dict[str, int]
    utilisateurs_actifs: int
    total_elements_corbeille: Optional[int] = 0

class ElementCorbeilleResponse(BaseModel):
    id: int
    element_type: str  # MEDIA, UTILISATEUR
    element_id: int
    titre_ou_nom: str
    details: Optional[str] = None
    date_suppression: datetime
    jours_restants: int
    est_expire: bool
    media: Optional[MediaResponse] = None
    utilisateur: Optional[UtilisateurResponse] = None


# ──────────────────────────────────────────────────────────
# SCHÉMAS SYSTÈME DE CRÉDITS & MONÉTISATION
# ──────────────────────────────────────────────────────────

# --- PORTEFEUILLE (WALLET) ---
class WalletResponse(BaseModel):
    id: int
    utilisateur_id: int
    solde: int
    date_creation: datetime
    date_mise_a_jour: datetime

    class Config:
        from_attributes = True


# --- TRANSACTIONS DE CRÉDITS ---
class CreditTransactionResponse(BaseModel):
    id: int
    wallet_id: int
    utilisateur_id: int
    type_operation: str
    montant: int
    solde_avant: int
    solde_apres: int
    motif: str
    reference_type: Optional[str] = None
    reference_id: Optional[int] = None
    date_creation: datetime

    class Config:
        from_attributes = True


class CreditTransactionListResponse(BaseModel):
    total: int
    items: list[CreditTransactionResponse]


# --- PACKS DE CRÉDITS ---
class CreditPackBase(BaseModel):
    nom: str
    prix_ariary: int
    credits: int
    description: Optional[str] = None
    est_actif: Optional[bool] = True
    ordre_affichage: Optional[int] = 0

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            raise ValueError("Le nom du pack est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("prix_ariary", mode="before")
    @classmethod
    def validate_prix(cls, v):
        if v is None:
            raise ValueError("Le prix en Ariary est obligatoire.")
        val = int(v)
        if val <= 0:
            raise ValueError("Le prix en Ariary doit être supérieur à zéro.")
        return val

    @field_validator("credits", mode="before")
    @classmethod
    def validate_credits(cls, v):
        if v is None:
            raise ValueError("Le nombre de crédits est obligatoire.")
        val = int(v)
        if val <= 0:
            raise ValueError("Le nombre de crédits doit être supérieur à zéro.")
        return val


class CreditPackCreate(CreditPackBase):
    pass


class CreditPackUpdate(BaseModel):
    nom: Optional[str] = None
    prix_ariary: Optional[int] = None
    credits: Optional[int] = None
    description: Optional[str] = None
    est_actif: Optional[bool] = None
    ordre_affichage: Optional[int] = None

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            return None
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("prix_ariary", mode="before")
    @classmethod
    def validate_prix(cls, v):
        if v is None:
            return None
        val = int(v)
        if val <= 0:
            raise ValueError("Le prix en Ariary doit être supérieur à zéro.")
        return val

    @field_validator("credits", mode="before")
    @classmethod
    def validate_credits(cls, v):
        if v is None:
            return None
        val = int(v)
        if val <= 0:
            raise ValueError("Le nombre de crédits doit être supérieur à zéro.")
        return val


class CreditPackResponse(CreditPackBase):
    id: int
    date_creation: datetime
    date_mise_a_jour: datetime

    class Config:
        from_attributes = True


# --- MOYENS DE VERSEMENT (PAYMENT METHODS) ---
class PaymentMethodBase(BaseModel):
    nom: str
    type_methode: str = "mobile_money"  # mobile_money, bank, other
    numero_compte: str
    nom_titulaire: str
    description: Optional[str] = None
    est_actif: bool = True
    ordre_affichage: int = 0

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            raise ValueError("Le nom du moyen de versement est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("numero_compte", mode="before")
    @classmethod
    def validate_compte(cls, v):
        if v is None:
            raise ValueError("Le numéro de compte ou téléphone est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("nom_titulaire", mode="before")
    @classmethod
    def validate_titulaire(cls, v):
        if v is None:
            raise ValueError("Le nom du titulaire est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=100)


class PaymentMethodCreate(PaymentMethodBase):
    pass


class PaymentMethodUpdate(BaseModel):
    nom: Optional[str] = None
    type_methode: Optional[str] = None
    numero_compte: Optional[str] = None
    nom_titulaire: Optional[str] = None
    description: Optional[str] = None
    est_actif: Optional[bool] = None
    ordre_affichage: Optional[int] = None

    @field_validator("nom", mode="before")
    @classmethod
    def validate_nom(cls, v):
        if v is None:
            return None
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("numero_compte", mode="before")
    @classmethod
    def validate_compte(cls, v):
        if v is None:
            return None
        return normalize_clean_string(str(v), min_length=2, max_length=100)

    @field_validator("nom_titulaire", mode="before")
    @classmethod
    def validate_titulaire(cls, v):
        if v is None:
            return None
        return normalize_clean_string(str(v), min_length=2, max_length=100)


class PaymentMethodResponse(PaymentMethodBase):
    id: int
    date_creation: datetime
    date_mise_a_jour: datetime

    class Config:
        from_attributes = True


# --- PAIEMENTS ---
class PaymentCreateRequest(BaseModel):
    credit_pack_id: int
    moyen_paiement: str  # MVOLA, ORANGE_MONEY, AIRTEL_MONEY, VIREMENT_BANCAIRE, ESPECES
    reference_transaction: str
    payment_method_id: Optional[int] = None
    telephone_emetteur: Optional[str] = None

    @field_validator("reference_transaction", mode="before")
    @classmethod
    def validate_ref(cls, v):
        if not v:
            raise ValueError("La référence de transaction est obligatoire.")
        return normalize_transaction_ref(str(v))

    @field_validator("telephone_emetteur", mode="before")
    @classmethod
    def validate_tel(cls, v):
        if not v:
            return None
        return normalize_phone_mg(str(v), allow_empty=True)

    @field_validator("credit_pack_id", mode="before")
    @classmethod
    def validate_pack_id(cls, v):
        val = int(v)
        if val <= 0:
            raise ValueError("L'identifiant du pack de crédits est invalide.")
        return val


class PaymentResponse(BaseModel):
    id: int
    utilisateur_id: int
    credit_pack_id: int
    payment_method_id: Optional[int] = None
    montant_ariary: int
    credits_attribues: int
    moyen_paiement: str
    moyen_nom: Optional[str] = None
    moyen_compte: Optional[str] = None
    moyen_titulaire: Optional[str] = None
    telephone_emetteur: Optional[str] = None
    reference_transaction: str
    preuve_fichier: Optional[str] = None
    statut: str
    motif_rejet: Optional[str] = None
    date_validation: Optional[datetime] = None
    date_creation: datetime
    utilisateur: Optional[UtilisateurResponse] = None
    credit_pack: Optional[CreditPackResponse] = None
    valide_par: Optional[UtilisateurResponse] = None
    moyen_versement: Optional[PaymentMethodResponse] = None

    class Config:
        from_attributes = True


class PaymentRejectRequest(BaseModel):
    motif: str

    @field_validator("motif", mode="before")
    @classmethod
    def validate_motif(cls, v):
        if not v:
            raise ValueError("Le motif de rejet est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=255)


# --- ACCÈS AUX CONTENUS ---
class ContentAccessResponse(BaseModel):
    id: int
    utilisateur_id: int
    media_id: int
    credits_payes: int
    type_acces: str
    date_obtention: datetime
    date_expiration: Optional[datetime] = None

    class Config:
        from_attributes = True


class MediaAccessStatusResponse(BaseModel):
    media_id: int
    type_acces: str  # GRATUIT, PAYANT
    prix_credits: int
    a_acces: bool
    motif_acces: str  # GRATUIT, PROPRIETAIRE, ADMIN, DEBLOQUE, NON_DEBLOQUE
    solde_actuel: Optional[int] = None
    peut_debloquer: bool = False
    est_telechargeable: bool = True


class UnlockMediaResponse(BaseModel):
    succes: bool
    message: str
    media_id: int
    credits_debites: int
    nouveau_solde: int
    acces: ContentAccessResponse


class AdminCreditAdjustmentRequest(BaseModel):
    montant: int  # Positif pour crédit, négatif pour débit
    motif: str

    @field_validator("montant", mode="before")
    @classmethod
    def validate_montant(cls, v):
        if v is None:
            raise ValueError("Le montant est obligatoire.")
        val = int(v)
        if val == 0:
            raise ValueError("Le montant d'ajustement ne peut pas être égal à zéro.")
        return val

    @field_validator("motif", mode="before")
    @classmethod
    def validate_motif(cls, v):
        if not v:
            raise ValueError("Le motif d'ajustement est obligatoire.")
        return normalize_clean_string(str(v), min_length=2, max_length=255)


# ──────────────────────────────────────────────────────────
# ASSISTANT VIRTUEL MADA-DAM (Portail Client Public)
# ──────────────────────────────────────────────────────────

class AssistantMediaCard(BaseModel):
    id: int
    title: str
    type_media: Optional[str] = None
    thumbnail_url: Optional[str] = None
    category: Optional[str] = None
    duration: Optional[int] = 0
    view_url: str


class AssistantConversationTurn(BaseModel):
    """Un tour de conversation récent, envoyé par le widget public."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content", mode="before")
    @classmethod
    def validate_content(cls, v):
        cleaned = str(v or "").strip()
        if not cleaned:
            raise ValueError("Le contenu d'un message d'historique ne peut pas être vide.")
        # Tronquage automatique sécurisé pour éviter toute erreur de validation Pydantic
        return cleaned[:2000]


class AssistantChatRequest(BaseModel):
    message: str
    # Le widget peut renvoyer la langue retournée au tour précédent. Elle reste
    # optionnelle pour préserver les clients existants qui envoient l'historique.
    language: Optional[Literal["fr", "mg", "en"]] = None
    # Historique volontairement court : il rend le dialogue cohérent sans
    # ralentir l'appel Gemini ni envoyer un journal de conversation complet.
    history: List[AssistantConversationTurn] = Field(default_factory=list, max_length=12)

    @field_validator("message", mode="before")
    @classmethod
    def validate_message(cls, v):
        if not v or not str(v).strip():
            raise ValueError("Le message ne peut pas être vide.")
        cleaned = normalize_clean_string(str(v), min_length=1, max_length=4000)
        if not cleaned:
            raise ValueError("Le message est invalide.")
        return cleaned


class AssistantChatResponse(BaseModel):
    reply_text: str = Field(..., description="Texte de réponse complet (format historique).")
    media_cards: List[AssistantMediaCard] = Field(
        default_factory=list,
        description="Cartes de médias proposés (format historique).",
    )

    # ── Alias pour respecter la spécification v2 : reply / medias ─────────
    reply: Optional[str] = Field(
        default=None,
        description="Alias synonyme de reply_text (format v2 LLM).",
    )
    medias: Optional[List[AssistantMediaCard]] = Field(
        default=None,
        description="Alias synonyme de media_cards (format v2 LLM).",
    )
    request_id: Optional[str] = Field(default=None, description="Identifiant de corrélation de la requête.")
    language: Optional[Literal["fr", "mg", "en"]] = None
    intent: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: Optional[Literal["llm", "fallback", "business"]] = None
    latency_ms: Optional[int] = Field(default=None, ge=0)

    model_config = {"populate_by_name": True}

    @model_serializer(mode="wrap")
    def _serialize_compat(self, handler):
        data = handler(self)
        # Garantit l'existence des 4 clés dans le JSON final
        data.setdefault("reply", data.get("reply_text"))
        data["reply"] = data["reply"] if data["reply"] is not None else data.get("reply_text")
        if data.get("medias") is None:
            data["medias"] = data.get("media_cards", [])
        if not data.get("media_cards"):
            data["media_cards"] = data.get("medias", [])
        if data.get("reply_text") is None:
            data["reply_text"] = data.get("reply") or ""
        return data

    def __init__(self, **data):
        # Normalisation bidirectionnelle à la construction :
        #   reply_text ↔ reply
        #   media_cards ↔ medias
        if "reply" in data and data.get("reply_text") in (None, ""):
            data["reply_text"] = data["reply"]
        if data.get("reply") in (None, "") and "reply_text" in data:
            data["reply"] = data["reply_text"]
        if "medias" in data and data.get("media_cards") in (None, [], None):
            data["media_cards"] = data["medias"]
        if data.get("medias") in (None, []) and "media_cards" in data:
            data["medias"] = data["media_cards"]
        super().__init__(**data)
