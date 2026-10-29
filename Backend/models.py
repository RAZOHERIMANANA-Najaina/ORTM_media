from sqlalchemy import BigInteger, Column, Integer, String, Text, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from database import Base

class Role(Base):
    __tablename__ = "roles"

    id = Column(Integer, primary_key=True, index=True)
    nom = Column(String(50), unique=True, nullable=False)
    description = Column(Text, nullable=True)

    utilisateurs = relationship("Utilisateur", back_populates="role")
    permissions = relationship("Permission", back_populates="role")

class Permission(Base):
    __tablename__ = "permissions"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(50), unique=True, nullable=False)
    libelle = Column(String(100), nullable=False)
    
    role_id = Column(Integer, ForeignKey("roles.id"), nullable=False)
    role = relationship("Role", back_populates="permissions")

class Utilisateur(Base):
    __tablename__ = "utilisateurs"

    id = Column(Integer, primary_key=True, index=True)
    nom = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    mot_de_passe = Column(String(255), nullable=False)
    photo_profil = Column(String(255), nullable=True)
    est_verifie = Column(Boolean, default=False)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    est_supprime = Column(Boolean, default=False, nullable=False)
    date_suppression = Column(DateTime, nullable=True)

    role_id = Column(Integer, ForeignKey("roles.id"), nullable=False)
    role = relationship("Role", back_populates="utilisateurs")

    medias = relationship("Media", back_populates="proprietaire")
    favoris = relationship("Favori", back_populates="utilisateur")
    commentaires = relationship("CommentaireAnnotation", back_populates="auteur")
    audits = relationship("JournalAudit", back_populates="utilisateur")
    wallet = relationship("Wallet", back_populates="utilisateur", uselist=False, cascade="all, delete-orphan")
    credit_transactions = relationship("CreditTransaction", back_populates="utilisateur", cascade="all, delete-orphan")
    paiements = relationship("Payment", foreign_keys="Payment.utilisateur_id", back_populates="utilisateur", cascade="all, delete-orphan")
    acces_contenus = relationship("ContentAccess", back_populates="utilisateur", cascade="all, delete-orphan")

class Media(Base):
    __tablename__ = "medias"

    id = Column(Integer, primary_key=True, index=True)
    titre = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    type_media = Column(String(50), nullable=False) # VIDEO, AUDIO, PHOTO, DOCUMENT
    chemin_fichier = Column(String(255), nullable=False)
    statut = Column(String(50), default="EN_ATTENTE", nullable=False)
    date_televersement = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    categorie = Column(String(100), nullable=True)
    duree_secondes = Column(Integer, nullable=True, default=0)
    vues = Column(Integer, nullable=True, default=0)
    reactions = Column(Integer, nullable=True, default=0)
    telechargements = Column(Integer, nullable=True, default=0)
    tags = Column(Text, nullable=True)
    miniature = Column(String(255), nullable=True)
    est_public = Column(Boolean, default=True)
    droits_telchargement = Column(String(50), default="PUBLIC") # PUBLIC, AUTH, PRIVE
    est_supprime = Column(Boolean, default=False, nullable=False)
    date_suppression = Column(DateTime, nullable=True)

    # Monétisation & Crédits
    type_acces = Column(String(20), default="GRATUIT", nullable=False) # GRATUIT, PAYANT
    prix_credits = Column(Integer, default=0, nullable=False)
    est_telechargeable = Column(Boolean, default=True, nullable=False)

    # Filigrane audiovisuel. `chemin_fichier` reste le fichier diffusé : il
    # bascule vers la version marquée uniquement après validation du rendu.
    # La source d'origine n'est donc jamais remplacée.
    original_file_path = Column(String(255), nullable=True)
    watermarked_file_path = Column(String(255), nullable=True)
    watermark_processing_status = Column(String(30), default="NOT_CONFIGURED", nullable=False)
    watermark_processed_at = Column(DateTime, nullable=True)
    watermark_version = Column(Integer, nullable=True)
    watermark_error = Column(Text, nullable=True)
    watermark_source = Column(String(30), nullable=True)  # UPLOAD | MIGRATION | RETRY
    watermark_migration_id = Column(Integer, ForeignKey("watermark_migrations.id"), nullable=True)

    # Optimisation web des vidéos. L'original reste disponible pour les
    # traitements ultérieurs et le fichier optimisé est publié atomiquement.
    optimized_file_path = Column(String(255), nullable=True)
    video_optimization_status = Column(String(30), default="NOT_REQUIRED", nullable=False)
    video_optimized_at = Column(DateTime, nullable=True)
    video_optimization_error = Column(Text, nullable=True)

    proprietaire_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False)
    proprietaire = relationship("Utilisateur", back_populates="medias")

    versions = relationship("VersionMedia", back_populates="media", cascade="all, delete-orphan")
    analyses_ia = relationship("AnalyseIA", back_populates="media", cascade="all, delete-orphan")
    favoris = relationship("Favori", back_populates="media", cascade="all, delete-orphan")
    commentaires = relationship("CommentaireAnnotation", back_populates="media", cascade="all, delete-orphan")
    acces_utilisateurs = relationship("ContentAccess", back_populates="media", cascade="all, delete-orphan")

class VersionMedia(Base):
    __tablename__ = "versions_media"

    id = Column(Integer, primary_key=True, index=True)
    numero_version = Column(Integer, nullable=False)
    chemin_fichier = Column(String(255), nullable=False)
    date_modification = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    commentaires = Column(Text, nullable=True)

    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False)
    media = relationship("Media", back_populates="versions")


class WatermarkSettings(Base):
    """Configuration unique et versionnée du logo de diffusion."""

    __tablename__ = "watermark_settings"

    id = Column(Integer, primary_key=True, index=True)
    logo_original_path = Column(String(255), nullable=True)
    logo_render_path = Column(String(255), nullable=True)
    logo_filename = Column(String(255), nullable=True)
    # Le filigrane est volontairement centré afin de rester visible quel que
    # soit le recadrage ou le format de la vidéo.
    position = Column(String(30), default="CENTER", nullable=False)
    size_percent = Column(Float, default=12.0, nullable=False)
    margin_percent = Column(Float, default=3.0, nullable=False)
    opacity = Column(Float, default=0.85, nullable=False)
    is_enabled = Column(Boolean, default=False, nullable=False)
    version = Column(Integer, default=0, nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    updated_by_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=True)


class WatermarkMigration(Base):
    """Historique et contrôle d'une migration de filigrane par lots."""

    __tablename__ = "watermark_migrations"

    id = Column(Integer, primary_key=True, index=True)
    state = Column(String(30), default="IDLE", nullable=False)  # SIMULATION | RUNNING | PAUSED | COMPLETED
    is_dry_run = Column(Boolean, default=False, nullable=False)
    batch_size = Column(Integer, default=3, nullable=False)
    detected_total = Column(Integer, default=0, nullable=False)
    queued_total = Column(Integer, default=0, nullable=False)
    completed_total = Column(Integer, default=0, nullable=False)
    failed_total = Column(Integer, default=0, nullable=False)
    skipped_total = Column(Integer, default=0, nullable=False)
    # Disk sizes are stored in bytes and can exceed PostgreSQL INTEGER's limit.
    required_disk_bytes = Column(BigInteger, default=0, nullable=False)
    available_disk_bytes = Column(BigInteger, default=0, nullable=False)
    metadata_backup_path = Column(String(255), nullable=True)
    started_at = Column(DateTime, nullable=True)
    paused_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    requested_by_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=True)

class AnalyseIA(Base):
    __tablename__ = "analyses_ia"

    id = Column(Integer, primary_key=True, index=True)

    # --- Transcription STT (Whisper) ---
    transcription_stt = Column(Text, nullable=True)
    sous_titres_vtt = Column(Text, nullable=True)
    sous_titres_srt = Column(Text, nullable=True)
    statut_analyse = Column(String(20), default="EN_ATTENTE", nullable=False)  # EN_ATTENTE | EN_COURS | COMPLETE | ECHEC

    # --- Synthèse IA ---
    synthese_textuelle = Column(Text, nullable=True)

    # --- Smart Tagging enrichi ---
    tags_auto = Column(Text, nullable=True)               # Mots-clés simples (liste CSV)
    tags_entites = Column(Text, nullable=True)            # Entités nommées (JSON: [{text, label}])
    categorie_editoriale = Column(String(100), nullable=True)  # Politique, Sport, Culture...
    score_confiance_tags = Column(Float, nullable=True)   # 0.0 – 1.0

    # --- Modération Prédictive ---
    score_moderation = Column(Float, nullable=True)       # 0.0 – 1.0
    recommandation_ia = Column(String(20), nullable=True) # VALIDER | EXAMINER | REJETER
    priorite_moderation = Column(String(20), nullable=True)  # URGENTE | NORMALE | BASSE
    details_moderation = Column(Text, nullable=True)      # JSON: explication des signaux

    # --- Legacy ---
    traduction_texte = Column(Text, nullable=True)

    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False)
    media = relationship("Media", back_populates="analyses_ia")

class Favori(Base):
    __tablename__ = "favoris"

    id = Column(Integer, primary_key=True, index=True)
    date_ajout = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False)
    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False)

    utilisateur = relationship("Utilisateur", back_populates="favoris")
    media = relationship("Media", back_populates="favoris")

class ReactionMedia(Base):
    __tablename__ = "reactions_medias"

    id = Column(Integer, primary_key=True, index=True)
    date_reaction = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False)
    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False)

    utilisateur = relationship("Utilisateur")
    media = relationship("Media")

class CommentaireAnnotation(Base):
    __tablename__ = "commentaires_annotations"

    id = Column(Integer, primary_key=True, index=True)
    contenu = Column(Text, nullable=False)
    horodatage_debut = Column(Float, nullable=True)
    horodatage_fin = Column(Float, nullable=True)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False)
    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False)

    auteur = relationship("Utilisateur", back_populates="commentaires")
    media = relationship("Media", back_populates="commentaires")

class JournalAudit(Base):
    __tablename__ = "journal_audits"

    id = Column(Integer, primary_key=True, index=True)
    action = Column(String(100), nullable=False)
    adresse_ip = Column(String(50), nullable=True)
    date_action = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    details = Column(Text, nullable=True)

    # Référence pour la restauration / corbeille
    element_type = Column(String(50), nullable=True)  # MEDIA, UTILISATEUR
    element_id = Column(Integer, nullable=True)
    est_restaure = Column(Boolean, default=False, nullable=False)

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=True)
    utilisateur = relationship("Utilisateur", back_populates="audits")


# ──────────────────────────────────────────────────────────
# SYSTÈME DE CRÉDITS, PORTEFEUILLE & MONÉTISATION
# ──────────────────────────────────────────────────────────

class Wallet(Base):
    __tablename__ = "wallets"

    id = Column(Integer, primary_key=True, index=True)
    solde = Column(Integer, default=0, nullable=False)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    date_mise_a_jour = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), unique=True, nullable=False, index=True)
    utilisateur = relationship("Utilisateur", back_populates="wallet")
    transactions = relationship("CreditTransaction", back_populates="wallet", cascade="all, delete-orphan")


class CreditPack(Base):
    __tablename__ = "credit_packs"

    id = Column(Integer, primary_key=True, index=True)
    nom = Column(String(100), nullable=False)
    prix_ariary = Column(Integer, nullable=False)
    credits = Column(Integer, nullable=False)
    description = Column(Text, nullable=True)
    est_actif = Column(Boolean, default=True, nullable=False)
    ordre_affichage = Column(Integer, default=0)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    date_mise_a_jour = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    paiements = relationship("Payment", back_populates="credit_pack")


class PaymentMethod(Base):
    __tablename__ = "payment_methods"

    id = Column(Integer, primary_key=True, index=True)
    nom = Column(String(100), nullable=False)              # Ex : MVola, Orange Money, Airtel Money, BNI Madagascar
    type_methode = Column(String(50), default="mobile_money", nullable=False)  # mobile_money, bank, other
    numero_compte = Column(String(100), nullable=False)    # Ex : 034 35 000 00 ou RIB bancaire
    nom_titulaire = Column(String(150), nullable=False)    # Ex : ORTM Mada-DAM
    description = Column(Text, nullable=True)              # Instructions complémentaires pour le client
    est_actif = Column(Boolean, default=True, nullable=False)
    ordre_affichage = Column(Integer, default=0)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    date_mise_a_jour = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    paiements = relationship("Payment", back_populates="moyen_versement")


class Payment(Base):
    __tablename__ = "payments"

    id = Column(Integer, primary_key=True, index=True)
    montant_ariary = Column(Integer, nullable=False)
    credits_attribues = Column(Integer, nullable=False)
    moyen_paiement = Column(String(50), default="MVOLA", nullable=False)  # MVOLA, ORANGE_MONEY, AIRTEL_MONEY, VIREMENT_BANCAIRE, etc.
    
    # ── Snapshot historique du moyen de versement (Règle #16) ──
    # Garantit que même si le moyen est modifié ou supprimé, l'historique du paiement reste intègre.
    moyen_nom = Column(String(100), nullable=True)
    moyen_compte = Column(String(100), nullable=True)
    moyen_titulaire = Column(String(150), nullable=True)
    telephone_emetteur = Column(String(50), nullable=True)  # Numéro / identifiant utilisé par le client

    reference_transaction = Column(String(100), nullable=False, index=True)
    preuve_fichier = Column(String(255), nullable=True)
    statut = Column(String(30), default="EN_ATTENTE", nullable=False, index=True)  # EN_ATTENTE, VALIDE, REJETE, ANNULE
    motif_rejet = Column(Text, nullable=True)
    date_validation = Column(DateTime, nullable=True)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    date_mise_a_jour = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False, index=True)
    utilisateur = relationship("Utilisateur", foreign_keys=[utilisateur_id], back_populates="paiements")

    credit_pack_id = Column(Integer, ForeignKey("credit_packs.id"), nullable=False)
    credit_pack = relationship("CreditPack", back_populates="paiements")

    payment_method_id = Column(Integer, ForeignKey("payment_methods.id", ondelete="SET NULL"), nullable=True)
    moyen_versement = relationship("PaymentMethod", back_populates="paiements")

    valide_par_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=True)
    valide_par = relationship("Utilisateur", foreign_keys=[valide_par_id])


class CreditTransaction(Base):
    __tablename__ = "credit_transactions"

    id = Column(Integer, primary_key=True, index=True)
    type_operation = Column(String(30), nullable=False)  # RECHARGE, DEBLOCAGE_CONTENU, REMBOURSEMENT, AJUSTEMENT_ADMIN, BONUS
    montant = Column(Integer, nullable=False)            # Positif (+) ou Négatif (-)
    solde_avant = Column(Integer, nullable=False)
    solde_apres = Column(Integer, nullable=False)
    motif = Column(String(255), nullable=False)
    reference_type = Column(String(50), nullable=True)   # PAYMENT, MEDIA, ADMIN_ADJUST
    reference_id = Column(Integer, nullable=True)
    date_creation = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    wallet_id = Column(Integer, ForeignKey("wallets.id"), nullable=False, index=True)
    wallet = relationship("Wallet", back_populates="transactions")

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False, index=True)
    utilisateur = relationship("Utilisateur", back_populates="credit_transactions")


class ContentAccess(Base):
    __tablename__ = "content_access"

    id = Column(Integer, primary_key=True, index=True)
    credits_payes = Column(Integer, default=0, nullable=False)
    type_acces = Column(String(30), default="PERMANENT", nullable=False)  # PERMANENT, TEMPORAIRE
    date_obtention = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    date_expiration = Column(DateTime, nullable=True)  # NULL = permanent

    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"), nullable=False, index=True)
    utilisateur = relationship("Utilisateur", back_populates="acces_contenus")

    media_id = Column(Integer, ForeignKey("medias.id"), nullable=False, index=True)
    media = relationship("Media", back_populates="acces_utilisateurs")
