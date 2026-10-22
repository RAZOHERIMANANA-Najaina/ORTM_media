"""
Service de Recherche Textuelle Intelligente TF-IDF + Similarité Cosinus — Mada-DAM ORTM.

Ce module calcule la pertinence statistique (TF-IDF) et la similarité cosinus
pour classer les résultats de recherche par ordre de pertinence décroissant.

NOTE ARCHITECTURALE :
TF-IDF est un modèle vectoriel statistique d'extraction d'information (IR).
Il pondère la fréquence d'un terme dans un document (TF) par l'inverse de sa
fréquence dans l'ensemble du corpus (IDF). Il ne remplace pas une analyse
sémantique neuronale (embeddings / LLM) mais fournit un classement statistique
déterministe, rapide et hautement discriminant pour le français.
"""

import logging
import math
import re
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_similarity
    SKLEARN_DISPONIBLE = True
except ImportError:
    SKLEARN_DISPONIBLE = False
    _SklearnTfidfVectorizer = None
    _sklearn_cosine_similarity = None


class NumpyTfidfVectorizer:
    """
    Implémentation TF-IDF vectorielle native haute performance en pur NumPy.
    Garantit le fonctionnement instantané de la recherche Mada-DAM sans dépendre
    obligatoirement de l'installation de scikit-learn.
    """
    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        norm: str = "l2",
        min_df: int = 1,
        max_df: float = 1.0,
    ):
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.min_df = min_df
        self.max_df = max_df
        self.vocabulary_: Dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float32)

    def _extract_ngrams(self, text: str) -> List[str]:
        tokens = text.split()
        res: List[str] = []
        if self.ngram_range[0] <= 1:
            res.extend(tokens)
        if self.ngram_range[1] >= 2 and len(tokens) >= 2:
            res.extend([f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)])
        return res

    def fit_transform(self, raw_documents: List[str]) -> np.ndarray:
        doc_tokens = [self._extract_ngrams(doc) for doc in raw_documents]
        n_docs = len(raw_documents)
        df: Dict[str, int] = {}
        for tokens in doc_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        vocab: Dict[str, int] = {}
        idx = 0
        for term, count in df.items():
            if count >= self.min_df and (n_docs < 10 or (count / n_docs) <= self.max_df):
                vocab[term] = idx
                idx += 1
        self.vocabulary_ = vocab

        # Smooth IDF : ln((1 + N) / (1 + DF)) + 1
        idf_vals = np.zeros(len(vocab), dtype=np.float32)
        for term, term_idx in vocab.items():
            idf_vals[term_idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
        self.idf_ = idf_vals

        # Matrice documents x termes
        matrix = np.zeros((n_docs, len(vocab)), dtype=np.float32)
        for i, tokens in enumerate(doc_tokens):
            term_counts: Dict[str, int] = {}
            for t in tokens:
                if t in vocab:
                    term_counts[t] = term_counts.get(t, 0) + 1
            for t, cnt in term_counts.items():
                col = vocab[t]
                tf = (1.0 + math.log(cnt)) if self.sublinear_tf else float(cnt)
                matrix[i, col] = tf * self.idf_[col]
            norm_val = np.linalg.norm(matrix[i])
            if norm_val > 0:
                matrix[i] /= norm_val

        return matrix

    def transform(self, raw_documents: List[str]) -> np.ndarray:
        n_docs = len(raw_documents)
        matrix = np.zeros((n_docs, len(self.vocabulary_)), dtype=np.float32)
        for i, doc in enumerate(raw_documents):
            tokens = self._extract_ngrams(doc)
            term_counts: Dict[str, int] = {}
            for t in tokens:
                if t in self.vocabulary_:
                    term_counts[t] = term_counts.get(t, 0) + 1
            for t, cnt in term_counts.items():
                col = self.vocabulary_[t]
                tf = (1.0 + math.log(cnt)) if self.sublinear_tf else float(cnt)
                matrix[i, col] = tf * self.idf_[col]
            norm_val = np.linalg.norm(matrix[i])
            if norm_val > 0:
                matrix[i] /= norm_val
        return matrix


logger = logging.getLogger("mada_dam.search_tfidf")

# ─────────────────────────────────────────────────────────────────────────────
# 1. StopWords et Lexique Français
# ─────────────────────────────────────────────────────────────────────────────

# Termes à impérativement CONSERVER (ne jamais supprimer comme stopwords)
# car ils modifient le sens des requêtes documentaires ou juridiques :
MOTS_PROTEGES: Set[str] = {
    "ne", "pas", "non", "sans", "plus", "aucun", "aucune", "contre", "avec", "sous", "sur"
}

# Stopwords français standard par défaut (fallback robuste)
STOPWORDS_FR_DEFAUT: Set[str] = {
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "et",
    "eux", "il", "ils", "je", "la", "le", "les", "leur", "lui", "ma", "mais", "me",
    "même", "mes", "moi", "mon", "nos", "notre", "nous", "on", "ou", "par", "pour",
    "qu", "que", "qui", "sa", "se", "ses", "son", "ta", "te", "tes", "toi", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "m", "n", "s",
    "t", "y", "été", "étée", "étées", "étés", "étant", "étante", "étants", "étantes",
    "suis", "es", "est", "sommes", "êtes", "sont", "serai", "seras", "sera", "serons",
    "serez", "seront", "serais", "serait", "serions", "seriez", "seraient", "étais",
    "était", "étions", "étiez", "étaient", "fus", "fut", "fûmes", "fûtes", "furent",
    "sois", "soit", "soyons", "soyez", "soient", "fusse", "fusses", "fût", "fussions",
    "fussiez", "fussent", "ayant", "ayante", "ayantes", "ayants", "eu", "eue", "eues",
    "eus", "ai", "as", "avons", "avez", "ont", "aurai", "auras", "aura", "aurons",
    "aurez", "auront", "aurais", "aurait", "aurions", "auriez", "auraient", "avais",
    "avait", "avions", "aviez", "avaient", "eut", "eûmes", "eûtes", "eurent", "aie",
    "aies", "ait", "ayons", "ayez", "aient", "eusse", "eusses", "eût", "eussions",
    "eussiez", "eussent"
} - MOTS_PROTEGES

try:
    import nltk
    from nltk.corpus import stopwords
    try:
        nltk_stops = set(stopwords.words("french"))
        STOPWORDS_FR = (nltk_stops | STOPWORDS_FR_DEFAUT) - MOTS_PROTEGES
    except Exception:
        STOPWORDS_FR = STOPWORDS_FR_DEFAUT
except Exception:
    STOPWORDS_FR = STOPWORDS_FR_DEFAUT


# ─────────────────────────────────────────────────────────────────────────────
# 2. Prétraitement Linguistique
# ─────────────────────────────────────────────────────────────────────────────

def normaliser_texte(texte: str, conserver_mots_clefs: bool = True) -> str:
    """
    Normalise une chaîne pour l'analyse TF-IDF :
    - Décomposition Unicode standard (NFKC)
    - Minuscules
    - Remplacement des caractères non-alphanumériques par des espaces
    - Préservation des lettres accentuées courantes en français
    - Compression des espaces multiples
    """
    if not texte:
        return ""
    
    # 1. Unicode standard
    t = unicodedata.normalize("NFKC", str(texte)).lower()
    
    # 2. Remplacer apostrophes et tirets par des espaces (ex: "l'assemblée" -> "l assemblée")
    t = re.sub(r"['’ʼ`\-–—/]", " ", t)
    
    # 3. Retirer les balises HTML/XML éventuelles
    t = re.sub(r"<[^>]+>", " ", t)
    
    # 4. Ne garder que les caractères alphabétiques, chiffres et accents français
    t = re.sub(r"[^\wàâäéèêëîïôöùûüçñ]+", " ", t, flags=re.UNICODE)
    
    # 5. Normalisation des espaces
    tokens = t.split()
    
    # 6. Filtrage stopwords si demandé (conserve les mots protégés)
    if conserver_mots_clefs:
        tokens_filtres = [
            tok for tok in tokens
            if len(tok) > 1 and (tok not in STOPWORDS_FR or tok in MOTS_PROTEGES)
        ]
        # Si tous les mots étaient des stopwords (ex: requête "avec et sans"), on garde les tokens bruts
        if tokens_filtres:
            tokens = tokens_filtres
            
    return " ".join(tokens)


def construire_document_indexable(
    titre: str,
    description: Optional[str] = "",
    tags: Optional[str] = "",
    categorie: Optional[str] = "",
    transcription_stt: Optional[str] = "",
    synthese_textuelle: Optional[str] = "",
    poids_titre: int = 3,
    poids_tags: int = 2,
    poids_categorie: int = 2,
) -> str:
    """
    Construit le document textuel consolidé pour un média en pondérant
    les zones de forte pertinence (titre, tags, catégorie) pour que la
    similarité cosinus favorise les correspondances précises.
    """
    parties: List[str] = []

    # Métadonnées fortes (répétées selon leur poids de pondération)
    if titre and titre.strip():
        titre_clean = titre.strip()
        parties.extend([titre_clean] * max(1, poids_titre))

    if tags and tags.strip():
        tags_clean = " ".join([t.strip() for t in tags.split(",") if t.strip()])
        if tags_clean:
            parties.extend([tags_clean] * max(1, poids_tags))

    if categorie and categorie.strip() and categorie.upper() not in ("TOUTES", "TOUS", "AUTRES"):
        parties.extend([categorie.strip()] * max(1, poids_categorie))

    if description and description.strip():
        parties.append(description.strip())

    if synthese_textuelle and synthese_textuelle.strip():
        # Retirer le formatage markdown lourd
        clean_synth = re.sub(r"[#*`>]+", " ", synthese_textuelle)
        parties.append(clean_synth.strip())

    if transcription_stt and transcription_stt.strip():
        parties.append(transcription_stt.strip())

    return "\n".join(parties)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Extraction d'Extraits Intelligents (Smart Snippet / Excerpt)
# ─────────────────────────────────────────────────────────────────────────────

def extraire_extrait_pertinent(
    texte_source: str,
    termes_requete: List[str],
    taille_max: int = 180,
) -> str:
    """
    Trouve la phrase ou le passage le plus dense en termes recherchés
    pour produire un extrait d'aperçu représentatif.
    """
    if not texte_source or not texte_source.strip():
        return ""

    termes = [t.lower() for t in termes_requete if len(t) > 1 and t.lower() not in STOPWORDS_FR]
    if not termes:
        # Aucun terme significatif, retourner les premières lignes
        debut = texte_source.strip()[:taille_max].strip()
        return debut + ("…" if len(texte_source) > taille_max else "")

    # Découpage par phrases
    phrases = re.split(r"(?<=[.!?\n])\s+", texte_source.strip())
    if not phrases:
        phrases = [texte_source.strip()]

    meilleure_phrase = ""
    meilleur_score = -1

    for phrase in phrases:
        p_clean = phrase.strip()
        if len(p_clean) < 10:
            continue
        p_lower = p_clean.lower()
        score = 0
        for t in termes:
            if t in p_lower:
                # Terme présent dans la phrase
                score += 1 + p_lower.count(t) * 0.5

        if score > meilleur_score:
            meilleur_score = score
            meilleure_phrase = p_clean

    if not meilleure_phrase or meilleur_score <= 0:
        meilleure_phrase = phrases[0].strip()

    # Tronquer proprement à taille_max sans couper un mot
    if len(meilleure_phrase) > taille_max:
        tronque = meilleure_phrase[:taille_max]
        dernier_espace = tronque.rfind(" ")
        if dernier_espace > taille_max // 2:
            tronque = tronque[:dernier_espace]
        return tronque + "…"

    return meilleure_phrase


# ─────────────────────────────────────────────────────────────────────────────
# 4. Moteur de Recherche TF-IDF Singleton (Thread-Safe)
# ─────────────────────────────────────────────────────────────────────────────

class TFIDFSearchEngine:
    """
    Moteur d'indexation et de classement TF-IDF pour Mada-DAM.
    Maintient en mémoire le vocabulaire vectorisé et la matrice des médias.
    """

    def __init__(self, seuil_min_score: float = 0.005):
        self._lock = threading.RLock()
        self.seuil_min_score = seuil_min_score

        # Stockage principal : media_id -> texte brut indexé
        self._media_corpus: Dict[int, str] = {}
        # Stockage des extraits sources bruts : media_id -> texte pour génération d'extraits
        self._media_raw_texts: Dict[int, str] = {}

        # Modèle scikit-learn
        self._vectorizer: Optional[TfidfVectorizer] = None
        # Matrice TF-IDF sparse (lignes = index interne, colonnes = termes)
        self._tfidf_matrix = None
        # Mapping bi-directionnel index interne <-> media_id
        self._index_to_media_id: List[int] = []
        self._media_id_to_index: Dict[int, int] = {}

        # Statistiques & Métriques
        self._derniere_construction: Optional[float] = None
        self._temps_construction_ms: float = 0.0
        self._est_pret: bool = False

    @property
    def est_pret(self) -> bool:
        with self._lock:
            return self._est_pret

    def vider(self) -> None:
        """Vide l'index et réinitialise les structures."""
        with self._lock:
            self._media_corpus.clear()
            self._media_raw_texts.clear()
            self._vectorizer = None
            self._tfidf_matrix = None
            self._index_to_media_id.clear()
            self._media_id_to_index.clear()
            self._est_pret = False

    def ajouter_ou_mettre_a_jour(
        self,
        media_id: int,
        titre: str,
        description: Optional[str] = "",
        tags: Optional[str] = "",
        categorie: Optional[str] = "",
        transcription_stt: Optional[str] = "",
        synthese_textuelle: Optional[str] = "",
        recalculer_matrice: bool = True,
    ) -> None:
        """
        Ajoute ou met à jour un média dans le corpus.
        Si recalculer_matrice=True, met à jour la matrice TF-IDF globale.
        """
        texte_indexable = construire_document_indexable(
            titre=titre,
            description=description,
            tags=tags,
            categorie=categorie,
            transcription_stt=transcription_stt,
            synthese_textuelle=synthese_textuelle,
        )
        texte_normalise = normaliser_texte(texte_indexable)

        # Texte source brut pour générer l'extrait au format naturel
        source_brute = "\n".join(filter(None, [
            titre,
            description,
            tags,
            transcription_stt,
            synthese_textuelle,
        ]))

        with self._lock:
            self._media_corpus[media_id] = texte_normalise
            self._media_raw_texts[media_id] = source_brute
            if recalculer_matrice:
                self._reconstruire_matrice()

    def supprimer_media(self, media_id: int, recalculer_matrice: bool = True) -> bool:
        """
        Supprime un média de l'index TF-IDF.
        """
        with self._lock:
            trouve = False
            if media_id in self._media_corpus:
                del self._media_corpus[media_id]
                trouve = True
            if media_id in self._media_raw_texts:
                del self._media_raw_texts[media_id]

            if trouve and recalculer_matrice:
                self._reconstruire_matrice()
            return trouve

    def _reconstruire_matrice(self) -> None:
        """
        Recalcule la matrice TF-IDF sparse sur l'ensemble du corpus actuel.
        Doit être appelée sous le verrou self._lock.
        """
        t0 = time.perf_counter()
        if not self._media_corpus:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._index_to_media_id = []
            self._media_id_to_index = {}
            self._est_pret = True
            self._temps_construction_ms = 0.0
            self._derniere_construction = time.time()
            return

        # Construction des listes ordonnées
        ordered_ids: List[int] = []
        ordered_docs: List[str] = []

        for mid, text in self._media_corpus.items():
            # Ne pas indexer des documents complètement vides
            doc = text if text.strip() else "media"
            ordered_ids.append(mid)
            ordered_docs.append(doc)

        # Configuration TfidfVectorizer optimisée pour corpus multi-tailles
        # - unigrammes et bigrammes pour capturer expressions fortes
        # - sublinear_tf=True pour amortir logarithmiquement les répétitions massives
        # - min_df=1 pour garantir la prise en compte des petits catalogues
        # - norm='l2' pour projection sur la sphère unitaire (cosine sim = produit scalaire)
        if SKLEARN_DISPONIBLE and _SklearnTfidfVectorizer is not None:
            vectorizer = _SklearnTfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
                min_df=1,
                max_df=0.98 if len(ordered_docs) >= 10 else 1.0,
            )
        else:
            vectorizer = NumpyTfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
                min_df=1,
                max_df=0.98 if len(ordered_docs) >= 10 else 1.0,
            )

        try:
            tfidf_mat = vectorizer.fit_transform(ordered_docs)
            self._vectorizer = vectorizer
            self._tfidf_matrix = tfidf_mat
            self._index_to_media_id = ordered_ids
            self._media_id_to_index = {mid: i for i, mid in enumerate(ordered_ids)}
            self._est_pret = True
        except ValueError as e:
            logger.warning("Corpus trop vide ou non vectorisable : %s", e)
            self._vectorizer = None
            self._tfidf_matrix = None
            self._est_pret = False

        self._temps_construction_ms = (time.perf_counter() - t0) * 1000.0
        self._derniere_construction = time.time()

        nb_docs = len(ordered_ids)
        nb_termes = len(self._vectorizer.vocabulary_) if self._vectorizer else 0
        logger.info(
            "Index TF-IDF Mada-DAM reconstruit : %d documents, %d termes uniques (%.1f ms)",
            nb_docs, nb_termes, self._temps_construction_ms
        )

    def construire_index_depuis_db(self, db) -> int:
        """
        Charge tous les médias valides et publics de la base de données
        et construit l'index TF-IDF en une passe optimisée.
        """
        import models
        from sqlalchemy.orm import joinedload

        t0 = time.perf_counter()
        with self._lock:
            self.vider()

            # Requête SQLAlchemy chargeant les médias avec leurs analyses IA
            medias = (
                db.query(models.Media)
                .options(joinedload(models.Media.analyses_ia))
                .filter(
                    models.Media.est_supprime.is_(False),
                    models.Media.statut == "VALIDE",
                    models.Media.est_public == True,
                )
                .all()
            )

            for m in medias:
                derniere_analyse = m.analyses_ia[-1] if m.analyses_ia else None
                transcription = getattr(derniere_analyse, "transcription_stt", None) or ""
                synthese = getattr(derniere_analyse, "synthese_textuelle", None) or ""
                tags_auto = getattr(derniere_analyse, "tags_auto", None) or ""

                tags_combines = ", ".join(filter(None, [m.tags or "", tags_auto]))

                self.ajouter_ou_mettre_a_jour(
                    media_id=m.id,
                    titre=m.titre,
                    description=m.description or "",
                    tags=tags_combines,
                    categorie=m.categorie or "",
                    transcription_stt=transcription,
                    synthese_textuelle=synthese,
                    recalculer_matrice=False,  # Un seul calcul global à la fin
                )

            # Recalcul final
            self._reconstruire_matrice()

        duree = (time.perf_counter() - t0) * 1000.0
        logger.info("Chargement initial DB terminé : %d médias indexés en %.1f ms", len(self._media_corpus), duree)
        return len(self._media_corpus)

    def _find_similar_terms(self, token: str, seuil: float = 0.30) -> List[Tuple[str, float]]:
        """
        Trouve les termes du vocabulaire TF-IDF proches du token via :
        - Correspondance exacte (score 1.0)
        - Préfixe : token commence le terme ("mada" → "madagascar", score 0.75)
        - Préfixe commun long ("madagogo" → "madagascar", score 0.44)
        - Sous-chaîne ("comore" dans "comores", score 0.65)
        - Distance de Levenshtein ≤ 2 pour fautes de frappe ("presidant" → "president")
        """
        if not self._vectorizer:
            return []
        vocab = self._vectorizer.vocabulary_
        if token in vocab:
            return [(token, 1.0)]
        t_len = len(token)
        if t_len < 2:
            return []

        matches: Dict[str, float] = {}
        for v_term in vocab:
            if " " in v_term:           # ignorer les bigrammes
                continue
            v_len = len(v_term)
            sim = 0.0

            # 1. v_term commence par token ("mada" → "madagascar")
            if t_len >= 3 and v_term.startswith(token):
                sim = max(sim, 0.75)

            # 2. token commence par v_term ("madagascars" → "madagascar")
            elif v_len >= 3 and token.startswith(v_term):
                sim = max(sim, 0.70)

            # 3. Préfixe commun long (ex: "madagogo" et "madagascar" → "madag")
            pfx = 0
            for c1, c2 in zip(token, v_term):
                if c1 == c2:
                    pfx += 1
                else:
                    break
            if pfx >= 4:
                ratio = pfx / max(t_len, v_len)
                sim = max(sim, ratio * 0.80)
                if pfx >= 5:
                    sim = max(sim, (pfx / t_len) * 0.70)
            elif pfx == 3 and min(t_len, v_len) <= 4:
                sim = max(sim, 0.50)

            # 4. Sous-chaîne interne ("comore" dans "comores")
            if t_len >= 3 and token in v_term:
                sim = max(sim, (t_len / v_len) * 0.65)

            # 5. Levenshtein ≤ 2 (fautes de frappe)
            if abs(t_len - v_len) <= 2 and t_len >= 4 and sim < 0.70:
                s1, s2 = (token, v_term) if t_len <= v_len else (v_term, token)
                prev = list(range(len(s2) + 1))
                for i, c1 in enumerate(s1):
                    curr = [i + 1] * (len(s2) + 1)
                    for j, c2 in enumerate(s2):
                        curr[j + 1] = min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2))
                    prev = curr
                d = prev[-1]
                if d == 1:
                    sim = max(sim, 0.85)
                elif d == 2 and min(t_len, v_len) >= 6:
                    sim = max(sim, 0.70)

            if sim >= seuil:
                matches[v_term] = max(matches.get(v_term, 0.0), round(sim, 3))

        return sorted(matches.items(), key=lambda x: x[1], reverse=True)[:8]

    def _construire_vecteur_expanse(self, termes: List[str]) -> np.ndarray:
        """
        Construit un vecteur de requête expansé :
        - Les termes exacts reçoivent leur IDF standard (poids 1.0).
        - Les termes similaires reçoivent leur IDF pondéré par le score de similarité.
        - Le vecteur résultant est normalisé L2 pour conserver la comparabilité cosinus.
        """
        vocab = self._vectorizer.vocabulary_
        idf = self._vectorizer.idf_
        n_features = len(vocab)
        q_arr = np.zeros(n_features, dtype=np.float32)

        for token in termes:
            # Termes exacts : poids plein
            if token in vocab:
                col = vocab[token]
                q_arr[col] += float(idf[col])
                continue

            # Termes similaires : poids pondéré par similarité
            similaires = self._find_similar_terms(token)
            if similaires:
                for sim_term, sim_score in similaires:
                    col = vocab[sim_term]
                    q_arr[col] += float(idf[col]) * sim_score
            # Si aucun terme similaire trouvé, on ignore le token inconnu

        # Normalisation L2
        norm = np.linalg.norm(q_arr)
        if norm > 0:
            q_arr /= norm

        return q_arr

    def chercher(
        self,
        requete: str,
        limit: int = 50,
        seuil_min: Optional[float] = None,
        candidats_ids: Optional[Set[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Effectue une recherche par similarité cosinus TF-IDF :
        1. Prétraite la requête utilisateur
        2. Projette la requête dans l'espace vectoriel TF-IDF
        3. Calcule la similarité cosinus avec les documents du corpus
        4. Filtre par seuil de pertinence et/ou liste de candidats
        5. Trie par pertinence décroissante
        6. Génère l'extrait de contenu ciblé

        Args:
            requete: Texte recherché par l'utilisateur
            limit: Nombre maximum de résultats
            seuil_min: Score cosinus minimum (défaut: self.seuil_min_score)
            candidats_ids: Ensemble optionnel d'IDs autorisés (filtrage SQL préalable)

        Returns:
            Liste ordonnée de dictionnaires:
            [
                {
                    "media_id": 42,
                    "relevance_score": 0.854,
                    "relevance_percent": 85,
                    "search_excerpt": "...phrase représentative..."
                },
                ...
            ]
        """
        seuil = self.seuil_min_score if seuil_min is None else seuil_min
        requete_norm = normaliser_texte(requete, conserver_mots_clefs=True)
        if not requete_norm or not requete_norm.strip():
            return []

        termes_requete = requete_norm.split()

        with self._lock:
            if not self._est_pret or self._vectorizer is None or self._tfidf_matrix is None:
                return []

            # ── Expansion floue de la requête ─────────────────────────────────
            # Pour chaque token de la requête, chercher des termes proches dans le vocabulaire
            # Exemples : "madagogo" → "madagascar" (0.44), "mada" → "madagascar" (0.75)
            #            "presidant" → "president" (0.85)
            q_arr = self._construire_vecteur_expanse(termes_requete)

            # Calcul des similarités cosinus avec le vecteur expansé
            mat = self._tfidf_matrix
            if hasattr(mat, 'toarray'):
                mat_dense = mat.toarray()
            else:
                mat_dense = mat
            cos_scores = np.dot(mat_dense, q_arr)

            resultats: List[Dict[str, Any]] = []

            for internal_idx, score in enumerate(cos_scores):
                score_float = float(score)
                if score_float < seuil:
                    continue

                media_id = self._index_to_media_id[internal_idx]

                # Filtrage éventuel par candidats (ex: permissions SQL, dates, types)
                if candidats_ids is not None and media_id not in candidats_ids:
                    continue

                # Normalisation du score de pertinence :
                # La similarité cosinus est déjà comprise entre 0.0 et 1.0 (vecteurs normés L2).
                # On arrondit à 4 décimales et on calcule le pourcentage entier pour l'UI.
                score_normalise = round(score_float, 4)
                pourcentage = min(100, max(1, int(round(score_float * 100))))

                # Extrait pertinent ciblant la phrase dense en termes recherchés
                texte_source = self._media_raw_texts.get(media_id, "")
                excerpt = extraire_extrait_pertinent(texte_source, termes_requete, taille_max=180)

                resultats.append({
                    "media_id": media_id,
                    "relevance_score": score_normalise,
                    "relevance_percent": pourcentage,
                    "search_excerpt": excerpt,
                })

            # Tri décroissant par pertinence
            resultats.sort(key=lambda x: x["relevance_score"], reverse=True)

            return resultats[:limit]

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les métriques opérationnelles du moteur TF-IDF."""
        with self._lock:
            nb_termes = len(self._vectorizer.vocabulary_) if self._vectorizer else 0
            return {
                "est_pret": self._est_pret,
                "nb_documents_indexes": len(self._media_corpus),
                "nb_termes_vocabulaire": nb_termes,
                "dernier_calcul_timestamp": self._derniere_construction,
                "temps_calcul_ms": round(self._temps_construction_ms, 2),
                "seuil_min_score": self.seuil_min_score,
            }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Instance Globale Unique (Singleton Mada-DAM)
# ─────────────────────────────────────────────────────────────────────────────

search_engine = TFIDFSearchEngine(seuil_min_score=0.005)
