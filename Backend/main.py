import os
import threading
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database import engine
import models
from core.config import get_settings
from routers import auth, utilisateurs, roles, medias, analyses_ia, versions, commentaires, favoris, audits, wallet, credit_packs, payments, admin_credits, payment_methods, assistant, watermarks

# ──────────────────────────────────────────────────────────
# Auto-migration : ajouter les colonnes manquantes
# (compatible PostgreSQL et SQLite, sans casser les bases existantes)
# ──────────────────────────────────────────────────────────
def _auto_migrate():
    from sqlalchemy import BigInteger, inspect, text
    insp = inspect(engine)
    try:
        cols_users = {c["name"] for c in insp.get_columns("utilisateurs")} if insp.has_table("utilisateurs") else set()
        cols_medias = {c["name"] for c in insp.get_columns("medias")} if insp.has_table("medias") else set()
        cols_analyses = {c["name"] for c in insp.get_columns("analyses_ia")} if insp.has_table("analyses_ia") else set()
        cols_audits = {c["name"] for c in insp.get_columns("journal_audits")} if insp.has_table("journal_audits") else set()
        watermark_migration_cols = (
            {column["name"]: column for column in insp.get_columns("watermark_migrations")}
            if insp.has_table("watermark_migrations")
            else {}
        )
    except Exception as e:
        print(f"[migrate] Erreur inspection tables : {e}")
        return

    with engine.begin() as conn:
        if insp.has_table("utilisateurs"):
            user_cols_add = [
                ("photo_profil", "VARCHAR(255)"),
                ("est_supprime", "BOOLEAN DEFAULT FALSE"),
                ("date_suppression", "TIMESTAMP"),
            ]
            for name, dtype in user_cols_add:
                if name not in cols_users:
                    conn.execute(text(f"ALTER TABLE utilisateurs ADD COLUMN IF NOT EXISTS {name} {dtype}"))
                    print(f"[migrate] Colonne utilisateurs.{name} ajoutée.")

        if insp.has_table("medias"):
            media_cols_add = [
                ("categorie", "VARCHAR(100)"),
                ("duree_secondes", "INTEGER DEFAULT 0"),
                ("vues", "INTEGER DEFAULT 0"),
                ("telechargements", "INTEGER DEFAULT 0"),
                ("tags", "TEXT"),
                ("miniature", "VARCHAR(255)"),
                ("est_public", "BOOLEAN DEFAULT TRUE"),
                ("droits_telchargement", "VARCHAR(50) DEFAULT 'PUBLIC'"),
                ("est_supprime", "BOOLEAN DEFAULT FALSE"),
                ("date_suppression", "TIMESTAMP"),
                ("type_acces", "VARCHAR(20) DEFAULT 'GRATUIT'"),
                ("prix_credits", "INTEGER DEFAULT 0"),
                ("est_telechargeable", "BOOLEAN DEFAULT TRUE"),
                ("original_file_path", "VARCHAR(255)"),
                ("watermarked_file_path", "VARCHAR(255)"),
                ("watermark_processing_status", "VARCHAR(30) DEFAULT 'NOT_CONFIGURED'"),
                ("watermark_processed_at", "TIMESTAMP"),
                ("watermark_version", "INTEGER"),
                ("watermark_error", "TEXT"),
                ("watermark_source", "VARCHAR(30)"),
                ("watermark_migration_id", "INTEGER"),
                ("optimized_file_path", "VARCHAR(255)"),
                ("video_optimization_status", "VARCHAR(30) DEFAULT 'NOT_REQUIRED'"),
                ("video_optimized_at", "TIMESTAMP"),
                ("video_optimization_error", "TEXT"),
            ]
            for name, dtype in media_cols_add:
                if name not in cols_medias:
                    conn.execute(text(f"ALTER TABLE medias ADD COLUMN IF NOT EXISTS {name} {dtype}"))
                    print(f"[migrate] Colonne medias.{name} ajoutée.")

        if insp.has_table("journal_audits"):
            audit_cols_add = [
                ("element_type", "VARCHAR(50)"),
                ("element_id", "INTEGER"),
                ("est_restaure", "BOOLEAN DEFAULT FALSE"),
            ]
            for name, dtype in audit_cols_add:
                if name not in cols_audits:
                    conn.execute(text(f"ALTER TABLE journal_audits ADD COLUMN IF NOT EXISTS {name} {dtype}"))
                    print(f"[migrate] Colonne journal_audits.{name} ajoutée.")

        if insp.has_table("analyses_ia"):
            analyse_cols_add = [
                ("transcription_stt", "TEXT"),
                ("sous_titres_vtt", "TEXT"),
                ("sous_titres_srt", "TEXT"),
                ("synthese_textuelle", "TEXT"),
                ("statut_analyse", "VARCHAR(20) DEFAULT 'EN_ATTENTE'"),
                ("tags_auto", "TEXT"),
                ("tags_entites", "TEXT"),
                ("categorie_editoriale", "VARCHAR(100)"),
                ("score_confiance_tags", "FLOAT"),
                ("score_moderation", "FLOAT"),
                ("recommandation_ia", "VARCHAR(20)"),
                ("priorite_moderation", "VARCHAR(20)"),
                ("details_moderation", "TEXT"),
                ("traduction_texte", "TEXT"),
            ]
        if insp.has_table("payments"):
            cols_payments = {c["name"] for c in insp.get_columns("payments")}
            payment_cols_add = [
                ("payment_method_id", "INTEGER"),
                ("moyen_nom", "VARCHAR(100)"),
                ("moyen_compte", "VARCHAR(100)"),
                ("moyen_titulaire", "VARCHAR(150)"),
                ("telephone_emetteur", "VARCHAR(50)"),
            ]
            for name, dtype in payment_cols_add:
                if name not in cols_payments:
                    conn.execute(text(f"ALTER TABLE payments ADD COLUMN IF NOT EXISTS {name} {dtype}"))
                    print(f"[migrate] Colonne payments.{name} ajoutée.")

        # Contraintes d'intégrité et index PostgreSQL
        # Disk sizes are stored in bytes. PostgreSQL INTEGER is limited to
        # 2,147,483,647, so older schemas must be upgraded to BIGINT.
        if engine.dialect.name == "postgresql":
            for name in ("required_disk_bytes", "available_disk_bytes"):
                column = watermark_migration_cols.get(name)
                if column and not isinstance(column["type"], BigInteger):
                    conn.execute(
                        text(
                            f"ALTER TABLE watermark_migrations "
                            f"ALTER COLUMN {name} TYPE BIGINT USING {name}::BIGINT"
                        )
                    )
                    print(f"[migrate] watermark_migrations.{name} converted to BIGINT.")

        try:
            if engine.dialect.name == "postgresql":
                if insp.has_table("utilisateurs"):
                    conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS idx_utilisateurs_lower_email ON utilisateurs (LOWER(email));"))
                if insp.has_table("medias"):
                    conn.execute(text("""
                        DO $$
                        BEGIN
                            IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'check_medias_prix_credits_positif') THEN
                                ALTER TABLE medias ADD CONSTRAINT check_medias_prix_credits_positif CHECK (prix_credits >= 0);
                            END IF;
                        END $$;
                    """))
                if insp.has_table("wallets"):
                    conn.execute(text("""
                        DO $$
                        BEGIN
                            IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'check_wallets_solde_positif') THEN
                                ALTER TABLE wallets ADD CONSTRAINT check_wallets_solde_positif CHECK (solde >= 0);
                            END IF;
                        END $$;
                    """))
        except Exception as e:
            print(f"[migrate] Erreur ajout contraintes / index : {e}")

models.Base.metadata.create_all(bind=engine)
_auto_migrate()

# ──────────────────────────────────────────────────────────
# Garantit que le rôle "Client" existe bien dans la base
# (pour les inscriptions auto : rôle par défaut)
# ──────────────────────────────────────────────────────────
def _ensure_client_role():
    from database import SessionLocal
    from sqlalchemy import text
    db = SessionLocal()
    try:
        from models import Role
        client = db.query(Role).filter(Role.nom == "Client").first()
        if not client:
            # Vérifier s'il y a au moins 3 rôles (Admin, Journaliste, Valideur)
            total = db.query(Role).count()
            if total > 0:
                nouveau = Role(
                    nom="Client",
                    description="Visiteur inscrit qui consulte le portail public, sauvegarde des favoris et commente."
                )
                db.add(nouveau)
                db.commit()
                print(f"[roles] Rôle 'Client' créé (id={nouveau.id}).")
            else:
                # La base est vide : le seed.py s'en chargera à la demande
                print("[roles] Aucun rôle présent, le seed.py créera le rôle 'Client'.")
    except Exception as e:
        print(f"[roles] Impossible de garantir le rôle 'Client' : {e}")
    finally:
        db.close()

_ensure_client_role()

def _ensure_default_credit_packs():
    from database import SessionLocal
    db = SessionLocal()
    try:
        from models import CreditPack
        count = db.query(CreditPack).count()
        if count == 0:
            packs = [
                CreditPack(
                    nom="Pack Découverte",
                    description="Idéal pour consulter quelques contenus et archives exclusifs.",
                    credits=50,
                    prix_ariary=5000.0,
                    est_actif=True,
                    ordre_affichage=1
                ),
                CreditPack(
                    nom="Pack Standard",
                    description="Le pack le plus populaire pour les passionnés d'audiovisuel malagasy.",
                    credits=120,
                    prix_ariary=10000.0,
                    est_actif=True,
                    ordre_affichage=2
                ),
                CreditPack(
                    nom="Pack Premium",
                    description="Accès étendu avec bonus de crédits pour les chercheurs et professionnels.",
                    credits=260,
                    prix_ariary=20000.0,
                    est_actif=True,
                    ordre_affichage=3
                ),
                CreditPack(
                    nom="Pack Pro Archive",
                    description="Accès complet aux trésors de la mémoire audiovisuelle nationale.",
                    credits=700,
                    prix_ariary=50000.0,
                    est_actif=True,
                    ordre_affichage=4
                ),
            ]
            db.add_all(packs)
            db.commit()
            print("[credits] Packs de crédits par défaut initialisés avec succès.")
    except Exception as e:
        print(f"[credits] Erreur initialisation packs par défaut : {e}")
    finally:
        db.close()

_ensure_default_credit_packs()

def _ensure_default_payment_methods():
    from database import SessionLocal
    db = SessionLocal()
    try:
        from models import PaymentMethod
        count = db.query(PaymentMethod).count()
        if count == 0:
            methods = [
                PaymentMethod(
                    nom="MVola",
                    type_methode="mobile_money",
                    numero_compte="034 35 000 00",
                    nom_titulaire="ORTM MADA-DAM",
                    description="Transfert MVola vers le compte marchand ou numéro officiel. Frais d'envoi à la charge de l'acheteur.",
                    est_actif=True,
                    ordre_affichage=1,
                ),
                PaymentMethod(
                    nom="Orange Money",
                    type_methode="mobile_money",
                    numero_compte="032 00 123 45",
                    nom_titulaire="ORTM MADA-DAM",
                    description="Transfert Orange Money officiel. Saisissez la référence du SMS de confirmation.",
                    est_actif=True,
                    ordre_affichage=2,
                ),
                PaymentMethod(
                    nom="Airtel Money",
                    type_methode="mobile_money",
                    numero_compte="033 00 987 65",
                    nom_titulaire="ORTM MADA-DAM",
                    description="Transfert Airtel Money national. Validation manuelle par nos équipes financières sous 24h ouvrées.",
                    est_actif=True,
                    ordre_affichage=3,
                ),
                PaymentMethod(
                    nom="Virement Bancaire (BNI/BFV)",
                    type_methode="bank",
                    numero_compte="00004 00123 12345678901 22",
                    nom_titulaire="OFFICE DE LA RADIO ET TELEVISION MALAGASY",
                    description="Virement bancaire direct. Merci de téléverser l'avis d'opération bancaire en pièce jointe.",
                    est_actif=True,
                    ordre_affichage=4,
                ),
            ]
            db.add_all(methods)
            db.commit()
            print("[payments] Moyens de versement par défaut initialisés avec succès.")
    except Exception as e:
        print(f"[payments] Erreur initialisation moyens de versement par défaut : {e}")
    finally:
        db.close()

_ensure_default_payment_methods()

app = FastAPI(title="Mada-DAM API", version="2.2.0")
settings = get_settings()

# ──────────────────────────────────────────────────────────
# CORS — doit être enregistré AVANT tout autre middleware
# et AVANT le montage des fichiers statiques.
# ──────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

# Création et montage du répertoire de téléversement pour servir les fichiers statiques (médias)
os.makedirs("uploads", exist_ok=True)

# Enregistrement de tous les routeurs du projet
app.include_router(auth.router)
app.include_router(auth.legacy_router)
app.include_router(utilisateurs.router)
app.include_router(roles.router)
app.include_router(medias.router)
app.include_router(watermarks.router)
app.include_router(analyses_ia.router)
app.include_router(versions.router)
app.include_router(commentaires.router)
app.include_router(favoris.router)
app.include_router(audits.router)
app.include_router(wallet.router)
app.include_router(credit_packs.router)
app.include_router(payments.router)
app.include_router(admin_credits.router)
app.include_router(payment_methods.router)
app.include_router(assistant.router)

@app.get("/")
def read_root():
    return {"message": "API Mada-DAM 100% complète : Modules métier, IA et Traçabilité opérationnels !"}


@app.on_event("startup")
def init_tfidf_index():
    """Construit l'index TF-IDF au démarrage de l'application."""
    from database import SessionLocal
    from services.ia.search_tfidf import search_engine
    db = SessionLocal()
    try:
        nb = search_engine.construire_index_depuis_db(db)
        print(f"[TF-IDF] Index démarrage : {nb} médias indexés.")
    except Exception as e:
        print(f"[TF-IDF] Avertissement démarrage index : {e}")
    finally:
        db.close()


@app.on_event("startup")
def resume_watermark_migrations():
    """Reprend les migrations interrompues par l'arrêt du serveur."""
    from services.watermark_service import recover_interrupted_migrations, run_pending_watermarks

    for migration_id, batch_size in recover_interrupted_migrations():
        threading.Thread(
            target=run_pending_watermarks,
            args=(migration_id, batch_size),
            name=f"watermark-migration-{migration_id}",
            daemon=True,
        ).start()


@app.on_event("startup")
def resume_video_optimizations():
    """Reprend les encodages FFmpeg interrompus par un redémarrage."""
    from services.video_optimization_service import (
        recover_interrupted_video_optimizations,
        run_pending_video_optimizations,
    )

    if recover_interrupted_video_optimizations():
        threading.Thread(
            target=run_pending_video_optimizations,
            name="video-optimization-recovery",
            daemon=True,
        ).start()
