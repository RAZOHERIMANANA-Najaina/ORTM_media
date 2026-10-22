"""Routeur d'intentions déterministe : les faits métier ne vont pas au LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass

from services.ia.language_detector import normaliser_texte
from services.ia.schemas import AssistantIntent


@dataclass(frozen=True)
class RechercheMedia:
    """Paramètres déterministes de recherche, indépendants du LLM."""

    query: str
    sort: str = "relevance"


def _contains_any(texte: str, expressions: tuple[str, ...]) -> bool:
    return any(expression in texte for expression in expressions)


def detecter_intent(message: str) -> AssistantIntent:
    texte = re.sub(r"[-'’]+", " ", normaliser_texte(message)).strip()
    mots = set(re.findall(r"[a-z]+", texte))

    if _contains_any(
        texte,
        (
            "mitenena gasy", "miteny gasy", "teneno gasy", "parle malgache",
            "parlez malgache", "parle malagasy", "speak malagasy", "speak english",
            "parle anglais", "parlez anglais", "speak french", "parle francais",
        ),
    ):
        return AssistantIntent.LANGUAGE_SWITCH

    if _contains_any(
        texte,
        (
            "combien me reste", "il me reste", "mon solde", "mes credits",
            "mon portefeuille", "solde de mon wallet", "my balance", "my wallet",
            "remaining credits", "my credits", "ny credit", "sisa credit",
            "sisa vola", "ny portefeuille",
        ),
    ):
        return AssistantIntent.WALLET_BALANCE
    if _contains_any(
        texte,
        (
            "prix du pack", "prix de pack", "tarif du pack", "tarif de pack",
            "cout du pack", "combien coute le pack", "price of the pack",
            "pack standard", "pack premium", "pack decouverte", "pack découverte",
        ),
    ) or texte in {"tarif", "tarifs", "prix des packs", "prix pack"}:
        return AssistantIntent.PACK_PRICE
    if _contains_any(
        texte,
        (
            "qu est ce que l ortm", "c est quoi l ortm", "que fait l ortm",
            "qui est l ortm", "what is ortm", "about ortm", "momba ny ortm",
        ),
    ):
        return AssistantIntent.ORTM_INFORMATION

    if _contains_any(texte, ("combien de", "nombre de", "how many", "total number", "firy ny", "isan ny")):
        return AssistantIntent.COUNT_MEDIA
    if _contains_any(texte, ("statistique", "statistics", "repartition", "par categorie")):
        return AssistantIntent.STATISTICS
    if _contains_any(texte, ("droit", "licence", "permission", "copyright", "telechargeable", "download right")):
        return AssistantIntent.MEDIA_RIGHTS
    if _contains_any(texte, ("prix de ce", "prix du", "prix de la", "cout de ce", "combien coute", "how much is this", "price of this")) and not _contains_any(
        texte, ("pack", "credit", "wallet", "portefeuille", "subscription", "abonnement")
    ):
        return AssistantIntent.MEDIA_PRICE
    if _contains_any(texte, ("duree", "date", "auteur", "format", "metadata", "metadonnees")):
        return AssistantIntent.MEDIA_METADATA
    if _contains_any(texte, ("information sur", "informations sur", "parle de ce", "details sur", "about this media")):
        return AssistantIntent.MEDIA_INFORMATION
    if _contains_any(texte, ("resume ce", "resumer ce", "summarize this", "fintino")):
        return AssistantIntent.MEDIA_SUMMARY
    if _contains_any(texte, ("comment utiliser", "comment ca marche", "aide moi", "aidez moi", "how does it work", "help me", "ahoana no")):
        return AssistantIntent.HELP
    if _contains_any(texte, ("qui es tu", "t es qui", "qui etes vous", "c est quoi mada", "who are you", "what is mada", "iza ianao")):
        return AssistantIntent.PRESENTATION
    if _contains_any(texte, ("comment ca va", "tu vas bien", "vas bien", "how are you", "mbola tsara", "tsara ve ianao")):
        return AssistantIntent.SMALL_TALK
    if _contains_any(
        texte,
        (
            "oui je vais bien", "oui ca va", "oui ca va bien", "oui ça va",
            "oui ça va bien", "ca va merci", "ça va merci", "ca va bien merci",
            "ça va bien merci", "oui merci", "yes i m fine", "yes i am fine",
            "fine thanks", "doing well", "tsara fa misaotra", "mbola tsara misaotra",
            "je vais bien", "je vais bien merci", "tout va bien", "tres bien merci",
            "très bien merci", "super merci", "nickel merci",
        ),
    ):
        return AssistantIntent.SMALL_TALK
    if _contains_any(texte, ("au revoir", "a bientot", "a plus", "goodbye", "see you", "veloma")):
        return AssistantIntent.GOODBYE
    if mots.intersection({"merci", "misaotra", "thanks", "thank"}):
        return AssistantIntent.THANKS
    if _contains_any(
        texte,
        (
            "je peux vous poser", "puis je poser", "je peux demander", "je peux poser",
            "je vais vous demander", "je vais vous poser", "est ce que je peux",
            "can i ask you", "can i have a question", "may i ask",
            "je voudrais vous demander", "je voudrais poser",
        ),
    ):
        return AssistantIntent.SMALL_TALK

    if mots.intersection({
        "bonjour", "salut", "bonsoir", "coucou", "hello", "hey", "hi",
        "salama", "manahoana",
        "bonjou", "bonjo", "bonjourr", "bonsoi", "bonsoirrr",
        "helloo", "hellooo", "heyy", "hii", "hiii", "salutt", "saluttt",
    }):
        return AssistantIntent.GREETING

    # ═══ RECHERCHE CONTENUS : placées AVANT les intentions de paiement/promo
    # pour éviter faux positifs : "salegy" ≠ "sale" (promotion anglaise).
    if _contains_any(texte, ("reportage", "documentaire", "report")):
        return AssistantIntent.SEARCH_REPORT
    if _contains_any(texte, ("emission", "programme", "journal tv", "jt")):
        return AssistantIntent.SEARCH_PROGRAM
    if _contains_any(texte, ("musique", "chanson", "salegy", "hira", "concert", "mpihira")):
        return AssistantIntent.SEARCH_MUSIC
    if _contains_any(texte, ("artiste", "chanteur", "chanteuse", "artist")):
        return AssistantIntent.SEARCH_ARTIST
    if _contains_any(texte, ("video", "film", "clip")):
        return AssistantIntent.SEARCH_VIDEO
    if _contains_any(texte, ("audio", "podcast", "radio", "mp3")):
        return AssistantIntent.SEARCH_AUDIO
    if _contains_any(texte, ("photo", "image", "photographie", "galerie")):
        return AssistantIntent.SEARCH_IMAGE
    if _contains_any(texte, ("document", "pdf", "rapport", "communique", "article")):
        return AssistantIntent.SEARCH_DOCUMENT
    if _contains_any(
        texte,
        (
            "cherche", "recherche", "montre", "trouve", "affiche", "liste",
            "find", "search", "show", "mitady", "archive", "archives", "dernier",
            "derniere", "derniers", "dernieres", "actualite", "actualites", "match",
            "football", "foot", "barea", "culture", "politique", "sport", "histoire",
            "patrimoine",
        ),
    ) or len(mots) == 1:
        return AssistantIntent.SEARCH_MEDIA

    # ═══ PAIEMENT / PROMO / MODELE d'ACCES (APRES les recherches de contenus)
    if _contains_any(
        texte,
        (
            "gratuit", "gratuite", "gratuits", "gratuites", "gratuis",
            "maimaim poana", "maimaim-poana", "tsisy vola",
            "free of charge", "is it free", "all free",
            "c est gratuit", "c'est gratuit", "ca coute rien", "ça coûte rien",
            "payant", "payante", "payants", "payantes",
            "est ce payant", "est-ce payant", "c est payant", "c'est payant",
            "mila vola", "mila crédit", "fomba fandoavana",
            "tous les médias sont payants", "tout est payant",
            "version gratuite",
        ),
    ):
        return AssistantIntent.FREE_VS_PAID

    def _mot_entier(text: str, *mots: str) -> bool:
        """Match MOT ENTIER (évite "sale" → "salegy")."""
        for m in mots:
            if re.search(rf"\b{re.escape(m)}\b", text):
                return True
        return False

    if (
        _contains_any(
            texte,
            (
                "promo", "promotion", "promotions",
                "reduction", "réduction", "reductions", "réductions",
                "offre speciale", "offre spéciale", "offres spéciales", "offres speciales",
                "code promo", "coupon",
                "special offer", "reduced price",
                "votro", "fihenam bidin", "fanalahelo vidim",
            ),
        )
        or _mot_entier(texte, "rabais", "solde", "soldes", "discount", "sale")
    ):
        return AssistantIntent.PROMOTION

    if _contains_any(texte, ("credit", "prix", "tarif", "payer", "payment", "wallet", "mvola", "orange money", "airtel")):
        return AssistantIntent.CREDIT_INFORMATION
    return AssistantIntent.UNKNOWN


def extraire_recherche_media(message: str, intent: AssistantIntent) -> RechercheMedia:
    """Retire les mots de commande sans altérer les mots-clés à chercher."""
    texte = re.sub(r"[-'’]+", " ", normaliser_texte(message)).strip()
    sort = "date_desc" if _contains_any(
        texte,
        ("dernier", "derniere", "derniers", "dernieres", "recent", "recente", "latest", "newest"),
    ) else "relevance"
    mots_a_retirer = {
        "cherche", "recherche", "montre", "moi", "trouve", "affiche", "liste",
        "find", "search", "show", "mitady", "les", "des", "de", "du", "la", "le",
        "un", "une", "sur", "dans", "pour", "avec", "et", "the", "a", "an",
        "dernier", "derniere", "derniers", "dernieres", "recent", "recente", "latest", "newest",
    }
    mots_types = {
        AssistantIntent.SEARCH_REPORT: {"reportage", "reportages", "documentaire", "documentaires", "report"},
        AssistantIntent.SEARCH_PROGRAM: {"emission", "emissions", "programme", "programmes", "jt"},
        AssistantIntent.SEARCH_MUSIC: {"musique", "chanson", "chansons", "concert"},
        AssistantIntent.SEARCH_VIDEO: {"video", "videos", "film", "films", "clip", "clips"},
        AssistantIntent.SEARCH_AUDIO: {"audio", "podcast", "radio", "mp3"},
        AssistantIntent.SEARCH_IMAGE: {"photo", "photos", "image", "images", "galerie"},
        AssistantIntent.SEARCH_DOCUMENT: {"document", "documents", "pdf", "rapport", "rapports", "article", "articles"},
    }
    mots_a_retirer.update(mots_types.get(intent, set()))
    query = " ".join(mot for mot in re.findall(r"[a-z0-9]+", texte) if mot not in mots_a_retirer)
    return RechercheMedia(query=query or texte, sort=sort)


def detecter_intentions_compatibles(message: str) -> set[str]:
    """Pont conservé pour les appels historiques du routeur public."""
    intent = detecter_intent(message)
    mapping = {
        AssistantIntent.COUNT_MEDIA: "question_comptage",
        AssistantIntent.SMALL_TALK: "small_talk_cava",
        AssistantIntent.GOODBYE: "au_revoir",
        AssistantIntent.PRESENTATION: "presentation",
        AssistantIntent.HELP: "aide",
        AssistantIntent.THANKS: "remerciement",
        AssistantIntent.GREETING: "salutation",
        AssistantIntent.LANGUAGE_SWITCH: "language_switch",
    }
    return {mapping[intent]} if intent in mapping else set()
