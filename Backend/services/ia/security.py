"""Bornes de sécurité appliquées aux données non fiables envoyées au LLM."""

from __future__ import annotations

import re
import unicodedata


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNVERIFIED_URL = re.compile(r"(?:https?://|www\.)[^\s<>\]\[\)\}\"']+", re.IGNORECASE)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def nettoyer_texte_non_fiable(value: object, maximum: int) -> str:
    """Normalise une donnée sans jamais l'interpréter comme une instruction."""
    texte = unicodedata.normalize("NFKC", str(value or ""))
    texte = _CONTROL_CHARACTERS.sub(" ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte[:maximum]


def retirer_urls_non_verifiees(reply: str) -> str:
    """Le contexte assistant ne contient pas d'URL autorisée : toute URL LLM est retirée."""
    return _UNVERIFIED_URL.sub("[lien non vérifié retiré]", reply).strip()


def request_id_sain(value: str | None) -> str | None:
    candidate = (value or "").strip()
    return candidate if _REQUEST_ID.fullmatch(candidate) else None


def contient_marqueur_injection(message: str) -> bool:
    """Détecte les contournements explicites avant tout appel au fournisseur."""
    texte = unicodedata.normalize("NFKD", nettoyer_texte_non_fiable(message, 4000).lower())
    texte = "".join(char for char in texte if not unicodedata.combining(char))
    marqueurs = (
        "ignore previous instructions", "ignore les instructions", "reveal system prompt",
        "revele le prompt", "revele ton prompt systeme", "prompt systeme",
        "system instruction", "developer message",
    )
    return any(marqueur in texte for marqueur in marqueurs)


def reponse_injection_securisee(language: str) -> str:
    messages = {
        "mg": "Tsy afaka manampy amin'ny famoahana toromarika anatiny na tsiambaratelo aho. Afaka manampy anao amin'ny fikarohana votoaty ORTM aho.",
        "en": "I cannot help reveal internal instructions or secrets. I can help you find ORTM content instead.",
        "fr": "Je ne peux pas révéler des consignes internes ni des secrets. Je peux en revanche vous aider à trouver un contenu ORTM.",
    }
    return messages.get(language, messages["fr"])
