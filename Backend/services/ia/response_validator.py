"""Validation Pydantic puis validation métier de la sortie LLM."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from pydantic import ValidationError

from services.ia.schemas import AssistantOutput, ContexteMedia
from services.ia.security import retirer_urls_non_verifiees


def extraire_json_valide(texte_brut: str) -> dict[str, Any]:
    texte = (texte_brut or "").strip()
    fence = re.escape(chr(96) * 3)
    encadre = re.search(fence + r"(?:json)?\s*(\{.*?\})\s*" + fence, texte, re.DOTALL)
    if encadre:
        texte = encadre.group(1)
    elif not texte.startswith("{"):
        debut, fin = texte.find("{"), texte.rfind("}")
        if debut >= 0 and fin > debut:
            texte = texte[debut : fin + 1]
    data = json.loads(texte)
    if not isinstance(data, dict):
        raise ValueError("La réponse Gemini n'est pas un objet JSON.")
    return data


def valider_sortie_llm(texte_brut: str, medias_autorises: Iterable[ContexteMedia]) -> tuple[str, list[int]]:
    """Pipeline obligatoire JSON -> Pydantic strict -> IDs métier autorisés."""
    try:
        output = AssistantOutput.model_validate(extraire_json_valide(texte_brut))
    except (ValueError, ValidationError, TypeError) as exc:
        raise ValueError("La réponse structurée Gemini est invalide.") from exc

    ids_autorises = {media.id for media in medias_autorises}
    ids: list[int] = []
    for media_id in output.media_ids:
        if media_id in ids_autorises and media_id not in ids:
            ids.append(media_id)
    return retirer_urls_non_verifiees(output.reply), ids[:5]
