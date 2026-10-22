"""Détection légère et déterministe des langues prises en charge."""

from __future__ import annotations

import unicodedata


def normaliser_texte(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", (texte or "").lower())
    return "".join(caractere for caractere in texte if not unicodedata.combining(caractere))


def detecter_langue(message: str, langue_precedente: str | None = None) -> str:
    """Retourne ``fr``, ``mg`` ou ``en`` ; le français reste le repli sûr."""
    texte = normaliser_texte(message)
    marqueurs = {
        "mg": (
            "salama", "manahoana", "misaotra", "manao ahoana", "hira", "firy",
            "mitady", "ianao", "ahoana", "veloma", "tsy misy", "gasy",
            "malagasy", "miteny", "mitenena", "afaka",
        ),
        "en": (
            "hello", "thanks", "thank", "please", "what", "where", "how",
            "find", "show", "goodbye", "media", "search", "english", "speak",
        ),
        "fr": (
            "bonjour", "salut", "merci", "comment", "cherche", "montre",
            "reportage", "musique", "média", "media", "recherche",
        ),
    }
    scores = {langue: sum(mot in texte for mot in mots) for langue, mots in marqueurs.items()}
    meilleure_langue = max(scores, key=scores.get)
    if scores[meilleure_langue]:
        return meilleure_langue
    return langue_precedente if langue_precedente in {"fr", "mg", "en"} else "fr"


def detecter_langue_cible(message: str, langue_precedente: str | None = None) -> str:
    """Détecte explicitement la langue demandée lors d'un changement de langue."""
    texte = normaliser_texte(message)
    if any(mot in texte for mot in ("malgache", "malagasy", "gasy")):
        return "mg"
    if any(mot in texte for mot in ("anglais", "english")):
        return "en"
    if any(mot in texte for mot in ("francais", "french")):
        return "fr"
    return detecter_langue(message, langue_precedente)
