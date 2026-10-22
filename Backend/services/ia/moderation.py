"""
Module Modération Prédictive — Aide à la décision pour les Valideurs ORTM
Moteur de règles NLP multi-critères avec scoring pondéré.
"""

import re
import json
from datetime import datetime


# ──────────────────────────────────────────────────────────────
# Terminologie sensible par niveau de gravité
# ──────────────────────────────────────────────────────────────
TERMES_CRITIQUES = [
    "attentat", "bombe", "explosion", "terrorisme", "massacrer", "exécution",
    "meurtre", "assassinat", "génocide", "torture", "viol", "pédophilie",
]

TERMES_SENSIBLES = [
    "violence", "conflit", "émeute", "coup d'état", "manifestation", "répression",
    "arme", "fusil", "blessé", "mort", "décès", "arrestation", "emprisonner",
    "haine", "racisme", "discrimination", "propagande",
]

TERMES_A_SURVEILLER = [
    "grève", "protestation", "opposition", "scandale", "corruption", "détournement",
    "fraude", "fuite", "démission", "polémique", "controverse", "critique",
]

# Types de médias attendus selon le type déclaré
EXTENSIONS_VALIDES = {
    "VIDEO": [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"],
    "AUDIO": [".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a"],
    "PHOTO": [".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"],
    "DOCUMENT": [".pdf", ".doc", ".docx", ".txt", ".xls", ".xlsx"],
}


def _score_terminologie(texte: str) -> tuple[float, list[str]]:
    """Score basé sur la terminologie sensible détectée."""
    texte_lower = texte.lower()
    signaux = []
    score = 0.0

    for terme in TERMES_CRITIQUES:
        if terme in texte_lower:
            score += 0.4
            signaux.append(f"Terme CRITIQUE détecté : « {terme} »")

    for terme in TERMES_SENSIBLES:
        if terme in texte_lower:
            score += 0.15
            signaux.append(f"Terme sensible : « {terme} »")

    for terme in TERMES_A_SURVEILLER:
        if terme in texte_lower:
            score += 0.05
            signaux.append(f"Terme à surveiller : « {terme} »")

    return min(score, 1.0), signaux


def _score_coherence_metadata(titre: str, type_media: str, chemin_fichier: str, description: str) -> tuple[float, list[str]]:
    """Vérifie la cohérence entre le type déclaré et l'extension réelle du fichier."""
    signaux = []
    score = 0.0

    # Vérifier l'extension du fichier vs type déclaré
    ext = "." + chemin_fichier.rsplit(".", 1)[-1].lower() if "." in chemin_fichier else ""
    extensions_attendues = EXTENSIONS_VALIDES.get(type_media.upper(), [])
    if ext and extensions_attendues and ext not in extensions_attendues:
        score += 0.3
        signaux.append(f"Incohérence : type déclaré « {type_media} » mais extension « {ext} »")

    # Vérifier la présence d'une description
    if not description or len(description.strip()) < 10:
        score += 0.1
        signaux.append("Description manquante ou trop courte (< 10 caractères)")

    # Vérifier la longueur du titre
    if len(titre.strip()) < 5:
        score += 0.15
        signaux.append("Titre trop court (< 5 caractères)")
    elif len(titre.strip()) > 200:
        score += 0.05
        signaux.append("Titre anormalement long (> 200 caractères)")

    return min(score, 1.0), signaux


def _score_qualite_metadata(titre: str, description: str, tags: str) -> tuple[float, list[str]]:
    """Évalue la complétude et la qualité des métadonnées."""
    signaux = []
    manquants = []

    if not description or not description.strip():
        manquants.append("description")
    if not tags or not tags.strip():
        manquants.append("tags")

    if manquants:
        score = len(manquants) * 0.1
        signaux.append(f"Métadonnées incomplètes : {', '.join(manquants)} manquant(s)")
    else:
        score = 0.0

    return min(score, 1.0), signaux


def analyser_moderation(
    titre: str,
    description: str = "",
    type_media: str = "VIDEO",
    chemin_fichier: str = "",
    tags: str = "",
    transcription: str = "",
) -> dict:
    """
    Analyse prédictive de modération d'un média ORTM.

    Returns:
        dict avec:
            - score_moderation (float): Score global 0.0–1.0
            - recommandation (str): VALIDER | EXAMINER | REJETER
            - priorite (str): URGENTE | NORMALE | BASSE
            - details (str): JSON avec explication des signaux
            - resume (str): Résumé lisible pour le valideur
    """
    corpus = " ".join(filter(None, [titre, description, transcription]))

    # Calcul des 3 dimensions de scoring
    score_termes, signaux_termes = _score_terminologie(corpus)
    score_coherence, signaux_coherence = _score_coherence_metadata(titre, type_media, chemin_fichier, description)
    score_qualite, signaux_qualite = _score_qualite_metadata(titre, description, tags)

    # Score global pondéré
    score_global = round(
        score_termes * 0.60 +       # Terminologie : poids dominant (60%)
        score_coherence * 0.25 +    # Cohérence métadonnées : 25%
        score_qualite * 0.15,       # Qualité des métadonnées : 15%
        2
    )

    # Recommandation IA
    if score_global >= 0.55:
        recommandation = "REJETER"
        priorite = "URGENTE"
        resume = "Contenu potentiellement problématique détecté. Révision immédiate recommandée."
    elif score_global >= 0.25:
        recommandation = "EXAMINER"
        priorite = "NORMALE" if score_global < 0.40 else "URGENTE"
        resume = "Contenu nécessitant une vérification humaine avant validation."
    else:
        recommandation = "VALIDER"
        priorite = "BASSE"
        resume = "Aucun signal problématique détecté. Validation automatique suggérée."

    # Compilation des détails
    tous_signaux = signaux_termes + signaux_coherence + signaux_qualite
    details = {
        "timestamp": datetime.utcnow().isoformat(),
        "dimensions": {
            "terminologie": {"score": round(score_termes, 2), "signaux": signaux_termes},
            "coherence_metadata": {"score": round(score_coherence, 2), "signaux": signaux_coherence},
            "qualite_metadata": {"score": round(score_qualite, 2), "signaux": signaux_qualite},
        },
        "score_global": score_global,
        "nb_signaux": len(tous_signaux),
        "resume": resume,
    }

    return {
        "score_moderation": score_global,
        "recommandation": recommandation,
        "priorite": priorite,
        "details": json.dumps(details, ensure_ascii=False),
        "resume": resume,
    }
