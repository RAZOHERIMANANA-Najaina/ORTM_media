import sys
import os

# Ajout du chemin courant pour que les imports fonctionnent bien
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import SessionLocal, engine
import models
import bcrypt

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def run_seed():
    db = SessionLocal()
    print("[SEED] Démarrage de l'insertion des données initiales...")

    try:
        # 1. Création des Rôles par défaut
        roles_data = [
            {"nom": "Administrateur", "description": "Accès complet à tous les modules, gestion des utilisateurs et validation finale."},
            {"nom": "Journaliste", "description": "Peut téléverser des médias, ajouter des descriptions et lancer les analyses IA."},
            {"nom": "Valideur", "description": "Vérifie, modère et valide les contenus soumis par les journalistes."},
            {"nom": "Client", "description": "Visiteur inscrit qui consulte le portail public, sauvegarde des favoris et commente."}
        ]

        roles_crees = {}
        for r_data in roles_data:
            role_existant = db.query(models.Role).filter(models.Role.nom == r_data["nom"]).first()
            if not role_existant:
                nouveau_role = models.Role(nom=r_data["nom"], description=r_data["description"])
                db.add(nouveau_role)
                db.commit()
                db.refresh(nouveau_role)
                roles_crees[r_data["nom"]] = nouveau_role.id
                print(f"[OK] Rôle créé : {r_data['nom']}")
            else:
                roles_crees[r_data["nom"]] = role_existant.id
                print(f"[INFO] Le rôle '{r_data['nom']}' existe déjà.")

        # 2. Création d'un Utilisateur Administrateur par défaut
        admin_email = "admin@ortm.mg"
        admin_existant = db.query(models.Utilisateur).filter(models.Utilisateur.email == admin_email).first()
        
        if not admin_existant:
            admin_role_id = roles_crees.get("Administrateur", 1)
            
            admin_user = models.Utilisateur(
                nom="Administrateur ORTM",
                email=admin_email,
                mot_de_passe=hash_password("Admin2026*"), # Mot de passe par défaut sécurisé
                role_id=admin_role_id,
                est_verifie=True
            )
            db.add(admin_user)
            db.commit()
            print(f"[OK] Utilisateur Administrateur créé avec succès ! (Email: {admin_email} / MDP: Admin2026*)")
        else:
            print(f"[INFO] L'administrateur par défaut existe déjà.")

        print("[OK] Seeding terminé avec succès !")

    except Exception as e:
        db.rollback()
        print(f"[ERROR] Erreur lors du seeding : {e}")
    finally:
        db.close()

if __name__ == "__main__":
    run_seed()