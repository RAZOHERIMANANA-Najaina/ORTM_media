"""
Module Smart Tagging enrichi — Génération automatique de tags contextuels
Technologie : NLTK + TF-IDF (sklearn) + Entités Nommées (NER regex + lexique ORTM)
"""

import re
import json
import string
from collections import Counter

# --- Setup NLTK ---
try:
    import nltk
    for resource in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find("corpora/stopwords" if resource == "stopwords" else f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    NLTK_OK = True
except Exception:
    NLTK_OK = False

# --- Setup sklearn TF-IDF ---
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False


# ──────────────────────────────────────────────────────────────
# Lexique de catégories éditoriales ORTM (thèmes → mots-clés)
# ──────────────────────────────────────────────────────────────
CATEGORIES_EDITORIALES = {
    "Politique": [
        "gouvernement", "ministre", "parlement", "election", "president", "loi",
        "décret", "senat", "assemblée", "vote", "candidat", "parti", "coalition",
        "premier", "malagasy", "état", "pouvoir", "crise", "politique", "chef",
    ],
    "Économie": [
        "économie", "budget", "finance", "investissement", "croissance", "pib",
        "banque", "entreprise", "emploi", "chômage", "inflation", "exportation",
        "importation", "commerce", "marché", "ariary", "franc", "dollar",
    ],
    "Sport": [
        "football", "sport", "match", "équipe", "champion", "tournoi", "coupe",
        "joueur", "entraîneur", "victoire", "défaite", "compétition", "ligue",
        "olympique", "athlète", "stade", "arbitre", "but", "score",
    ],
    "Culture": [
        "culture", "art", "musique", "film", "théâtre", "exposition", "festival",
        "artiste", "spectacle", "patrimoine", "tradition", "danse", "chant",
        "concert", "cinéma", "littérature", "livre", "auteur",
    ],
    "Santé": [
        "santé", "médecin", "hôpital", "maladie", "épidémie", "vaccin",
        "traitement", "chirurgien", "patient", "soins", "pharmacie", "urgence",
        "médical", "clinique", "covid", "paludisme", "nutrition",
    ],
    "Environnement": [
        "environnement", "forêt", "déforestation", "climat", "biodiversité",
        "écologie", "pollution", "eau", "nature", "plante", "animal",
        "conservation", "récif", "faune", "flore", "baobab",
    ],
    "International": [
        "international", "étranger", "monde", "nation", "onu", "union",
        "africaine", "france", "chine", "états-unis", "europe", "asie",
        "afrique", "diplomatie", "ambassadeur", "accord", "traité",
    ],
    "Société": [
        "société", "social", "famille", "éducation", "école", "université",
        "jeunesse", "femme", "enfant", "pauvreté", "justice", "sécurité",
        "police", "crime", "droit", "humanitaire", "aide",
    ],
    "Agriculture": [
        "agriculture", "riziculture", "riz", "récolte", "paysan", "plantation",
        "élevage", "pêche", "agriculture", "rural", "village", "terre",
        "semence", "irrigation", "vanille", "girofle",
    ],
}

# Patterns pour la détection d'entités nommées (NER simplifié)
NER_PATTERNS = {
    "LIEU": r"\b(?:Antananarivo|Tamatave|Toamasina|Mahajanga|Fianarantsoa|Toliary|Toliara|Diego|Antsiranana|Morondava|Manakara|Ambositra|Madagascar|Mada|France|Afrique|Paris|Dakar|Nairobi|Genève|New York|Bruxelles)\b",
    "ORGANISATION": r"\b(?:ORTM|ONU|UNESCO|UNICEF|OMS|UE|UA|SADC|FMI|BM|Banque Mondiale|Fivondronana|Ministère|Gouvernement|Assemblée|Sénat|Parlement)\b",
    "TITRE": r"\b(?:Président|Ministre|Premier Ministre|Directeur|Général|Colonel|Professeur|Docteur|Père|Evêque|Gouverneur|Député|Sénateur|Maire)\b",
}


def _tokeniser(texte: str) -> list[str]:
    """Tokenisation avec fallback regex si NLTK indisponible."""
    texte_lower = texte.lower()
    if NLTK_OK:
        try:
            mots = word_tokenize(texte_lower, language="french")
            stop = set(stopwords.words("french"))
            return [m for m in mots if m not in stop and m not in string.punctuation and len(m) > 2 and m.isalpha()]
        except Exception:
            pass
    return re.findall(r"\b[a-záàâäãéèêëíìîïóòôöõúùûüçñ]{3,}\b", texte_lower)


def _detecter_entites(texte: str) -> list[dict]:
    """Détecte les entités nommées (lieux, organisations, titres) dans le texte."""
    entites = []
    for label, pattern in NER_PATTERNS.items():
        for match in re.finditer(pattern, texte, re.IGNORECASE):
            entites.append({"texte": match.group(), "label": label})
    # Déduplication
    vus = set()
    uniques = []
    for e in entites:
        key = (e["texte"].lower(), e["label"])
        if key not in vus:
            vus.add(key)
            uniques.append(e)
    return uniques


def _detecter_categorie(texte: str) -> tuple[str, float]:
    """Détecte la catégorie éditoriale dominante et retourne (catégorie, confiance)."""
    texte_lower = texte.lower()
    scores: dict[str, int] = {}
    for categorie, mots_cles in CATEGORIES_EDITORIALES.items():
        score = sum(1 for mot in mots_cles if mot in texte_lower)
        if score > 0:
            scores[categorie] = score
    if not scores:
        return "Général", 0.3
    meilleure = max(scores, key=lambda k: scores[k])
    total = sum(scores.values())
    confiance = round(scores[meilleure] / total, 2) if total > 0 else 0.3
    return meilleure, min(confiance, 1.0)


def generer_tags(titre: str, description: str = "", transcription: str = "") -> dict:
    """
    Génère des tags enrichis pour un média ORTM.

    Args:
        titre: Titre du média
        description: Description textuelle
        transcription: Texte issu de la transcription STT (optionnel)

    Returns:
        dict avec:
            - tags_simples (str): Tags CSV (mots-clés fréquents)
            - tags_entites (str): JSON des entités nommées
            - categorie_editoriale (str): Catégorie dominante
            - score_confiance (float): Confiance globale 0.0–1.0
    """
    # Construire le corpus textuel complet
    corpus = " ".join(filter(None, [titre, description, transcription]))
    if not corpus.strip():
        return {
            "tags_simples": "ORTM, Actualité",
            "tags_entites": "[]",
            "categorie_editoriale": "Général",
            "score_confiance": 0.1,
        }

    # 1. Tags simples — mots les plus fréquents
    mots = _tokeniser(corpus)
    compteur = Counter(mots)

    if SKLEARN_OK and len(corpus.split()) > 20:
        # TF-IDF sur le corpus si assez de contenu
        try:
            vectorizer = TfidfVectorizer(max_features=10, ngram_range=(1, 2), min_df=1)
            tfidf_matrix = vectorizer.fit_transform([corpus.lower()])
            feature_array = vectorizer.get_feature_names_out()
            scores_tfidf = tfidf_matrix.toarray()[0]
            top_indices = scores_tfidf.argsort()[-8:][::-1]
            tags_tfidf = [feature_array[i] for i in top_indices if scores_tfidf[i] > 0]
            # Fusionner TF-IDF + fréquence simple
            tags_freq = [m for m, _ in compteur.most_common(5)]
            tous_tags = list(dict.fromkeys(tags_tfidf[:5] + tags_freq))[:8]
        except Exception:
            tous_tags = [m for m, _ in compteur.most_common(8)]
    else:
        tous_tags = [m for m, _ in compteur.most_common(8)]

    tags_simples = ", ".join(tous_tags) if tous_tags else "ORTM, Actualité"

    # 2. Entités nommées
    entites = _detecter_entites(corpus)
    tags_entites_json = json.dumps(entites, ensure_ascii=False)

    # 3. Catégorie éditoriale
    categorie, confiance_cat = _detecter_categorie(corpus)

    # 4. Score de confiance global
    nb_mots = len(mots)
    confiance_base = min(nb_mots / 50, 1.0)  # Plus de contenu = plus de confiance
    score_confiance = round((confiance_base * 0.5 + confiance_cat * 0.5), 2)

    return {
        "tags_simples": tags_simples,
        "tags_entites": tags_entites_json,
        "categorie_editoriale": categorie,
        "score_confiance": score_confiance,
    }
