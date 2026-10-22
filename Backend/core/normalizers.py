import re
from typing import Optional


def normalize_email(email: Optional[str]) -> Optional[str]:
    """
    Normalise une adresse email :
    - suppression des espaces superflus avant/arrière
    - conversion en minuscules
    """
    if not email:
        return None
    cleaned = email.strip().lower()
    return cleaned if cleaned else None


# Préfixes valides à Madagascar (sans le premier 0) :
# 20 (fixe), 32 (Orange), 33 (Airtel), 34 (Telma), 37 (Orange), 38 (Telma)
VALID_MG_PREFIXES = ("20", "32", "33", "34", "37", "38")


def normalize_phone_mg(phone: Optional[str], allow_empty: bool = True) -> Optional[str]:
    """
    Normalise un numéro de téléphone malagasy au format canonique international E.164 (+261XXXXXXXXX).
    
    Accepte :
    - Format local : 0341234567, 034 12 345 67, 034-12-345-67
    - Format international : +261 34 12 345 67, 00261341234567, 261341234567
    
    Retourne : '+261341234567'
    Lève ValueError si le numéro est invalide.
    """
    if not phone or not phone.strip():
        if allow_empty:
            return None
        raise ValueError("Le numéro de téléphone est obligatoire.")

    cleaned = re.sub(r"[\s\.\-\(\)\/]", "", phone.strip())

    if cleaned.startswith("+261"):
        digits = cleaned[4:]
    elif cleaned.startswith("00261"):
        digits = cleaned[5:]
    elif cleaned.startswith("261") and len(cleaned) == 12:
        digits = cleaned[3:]
    elif cleaned.startswith("0") and len(cleaned) == 10:
        digits = cleaned[1:]
    elif len(cleaned) == 9:
        digits = cleaned
    else:
        raise ValueError(
            f"Format de téléphone invalide : '{phone}'. Un numéro malagasy doit comporter 10 chiffres (ex: 034 12 345 67) ou le format international (+261 34 12 345 67)."
        )

    if not digits.isdigit() or len(digits) != 9:
        raise ValueError(
            f"Le numéro '{phone}' est invalide (doit contenir 9 chiffres après le préfixe)."
        )

    prefix = digits[:2]
    if prefix not in VALID_MG_PREFIXES:
        raise ValueError(
            f"Préfixe opérateur non reconnu '{prefix}'. Les préfixes autorisés à Madagascar sont : 020, 032, 033, 034, 037, 038."
        )

    return f"+261{digits}"


def format_phone_mg_display(canonical_phone: Optional[str], international: bool = False) -> Optional[str]:
    """
    Formate un numéro normalisé (+261XXXXXXXXX) pour l'affichage :
    - local (défaut) : '034 12 345 67'
    - international : '+261 34 12 345 67'
    """
    if not canonical_phone:
        return ""
    try:
        norm = normalize_phone_mg(canonical_phone, allow_empty=True)
        if not norm:
            return ""
        digits = norm[4:]
        op = digits[:2]
        p1 = digits[2:4]
        p2 = digits[4:7]
        p3 = digits[7:9]
        if international:
            return f"+261 {op} {p1} {p2} {p3}"
        return f"0{op} {p1} {p2} {p3}"
    except ValueError:
        return canonical_phone


def normalize_transaction_ref(ref: Optional[str]) -> Optional[str]:
    """
    Normalise et valide une référence de transaction financière (Mobile Money, virement, etc.) :
    - Retrait des espaces superflus
    - Passage en MAJUSCULES
    - Caractères autorisés : lettres A-Z, chiffres 0-9, points, tirets, underscores
    - Longueur : 4 à 60 caractères
    """
    if not ref or not ref.strip():
        return None
    cleaned = ref.strip().upper()
    cleaned = re.sub(r"\s+", "", cleaned)

    if not (4 <= len(cleaned) <= 60):
        raise ValueError(
            f"La référence de transaction doit comporter entre 4 et 60 caractères (reçu : {len(cleaned)})."
        )

    if not re.match(r"^[A-Z0-9\.\-_]+$", cleaned):
        raise ValueError(
            "La référence de transaction ne doit contenir que des caractères alphanumériques, points, tirets ou tirets bas."
        )

    return cleaned


def normalize_person_name(name: Optional[str]) -> Optional[str]:
    """
    Nettoie et normalise le nom d'une personne :
    - Trim espaces avant/arrière
    - Réduction des espaces multiples intérieurs en un espace simple
    """
    if not name:
        return None
    cleaned = re.sub(r"\s+", " ", name.strip())
    return cleaned if cleaned else None


def normalize_clean_string(text: Optional[str], min_length: Optional[int] = None, max_length: Optional[int] = None) -> Optional[str]:
    """
    Nettoie une chaîne de texte générique (titre, description, etc.) :
    - Trim espaces
    - Validation facultative de taille
    """
    if text is None:
        return None
    cleaned = text.strip()
    if min_length is not None and len(cleaned) < min_length:
        raise ValueError(f"Le texte doit comporter au moins {min_length} caractères.")
    if max_length is not None and len(cleaned) > max_length:
        raise ValueError(f"Le texte ne doit pas dépasser {max_length} caractères.")
    return cleaned
