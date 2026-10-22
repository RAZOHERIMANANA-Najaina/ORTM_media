import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

# Charge les variables du fichier .env
load_dotenv()

# Récupération des variables pour SQLAlchemy
user = os.getenv("DB_USER", "postgres")
password = os.getenv("DB_PASSWORD", "")
host = os.getenv("DB_HOST", "localhost")
port = os.getenv("DB_PORT", "5432")
database = os.getenv("DB_NAME", "Mada_Dam")

postgresql_url = f"postgresql://{user}:{password}@{host}:{port}/{database}"

# Stratégie de connexion : tentative PostgreSQL puis repli automatique SQLite si indisponible
try:
    engine = create_engine(
        postgresql_url, 
        pool_size=50, 
        max_overflow=50, 
        pool_timeout=30,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"connect_timeout": 5}
    )
    with engine.connect() as conn:
        pass
    print("[OK] Base de données PostgreSQL connectée avec succès.")
except Exception as e:
    sqlite_url = "sqlite:///./mada_dam.db"
    print(f"[INFO] PostgreSQL non accessible ({e}). Basculement automatique sur SQLite ({sqlite_url}).")
    engine = create_engine(
        sqlite_url, 
        pool_size=50, 
        max_overflow=50, 
        pool_timeout=30,
        pool_pre_ping=True,
        connect_args={"check_same_thread": False}
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Fonction utilitaire pour injecter la session dans les routes FastAPI
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()