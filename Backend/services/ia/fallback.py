"""Réponses locales déterministes, utilisées quand Gemini n'est pas disponible."""

from __future__ import annotations

import hashlib

from services.ia.intent_detector import detecter_intentions_compatibles
from services.ia.language_detector import detecter_langue
from services.ia.schemas import ContexteMedia, ReponseAssistant


_MOTS_FREQUENTS_FR = {
    "bonjour", "bonjou", "bonjo", "salut", "salam", "hello", "hey",
    "merci", "remerci", "oui", "non", "comment", "pourquoi",
    "quand", "ou", "où", "quel", "quelle", "quels", "quelles",
    "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
    "le", "la", "les", "un", "une", "de", "du", "des",
    "et", "ou", "donc", "car", "ni", "mais", "que", "qui", "quoi", "dont",
    "est", "sont", "ai", "as", "avons", "avez", "ont",
    "suis", "es", "sommes", "êtes", "peux", "peut", "pouvons", "pouvez", "peuvent",
    "veux", "veut", "voulons", "voulez", "veulent",
    "bien", "mal", "plus", "moins", "très", "tres", "aussi", "encore",
    "toujours", "jamais", "ici", "là", "maintenant", "alors",
    "voilà", "voila", "daccord", "d'accord", "ok", "okay", "parfait",
    "cherche", "chercher", "recherche", "rechercher", "trouve", "trouver",
    "montre", "montrer", "affiche", "afficher", "liste", "lister",
    "reportage", "documentaire", "emission", "émission", "programme",
    "journal", "musique", "chanson", "hira", "concert", "artiste",
    "chanteur", "video", "vidéo", "film", "clip", "audio", "podcast",
    "radio", "photo", "image", "photographie", "galerie", "document",
    "pdf", "rapport", "communique", "communiqué", "article",
    "credit", "crédit", "crédits", "prix", "tarif", "cout", "coût",
    "payer", "paiement", "pack", "wallet", "solde", "portefeuille",
    "mvola", "orange", "airtel", "recharge", "abo", "abonnement",
    "promo", "promotion", "rabais", "reduction", "réduction",
    "gratuit", "payant", "combien", "statistique", "nombre",
    "question", "poser", "demander", "aide", "aider",
    "svp", "stp", "bonsoir", "bon apres midi", "salutations",
    "inscription", "compte", "creer", "créer", "oubli", "mdp",
    "mot de passe", "motdepasse", "connexion", "connecter",
    "contenu", "platforme", "plateforme", "application", "appli",
    "ortm", "madadam", "mada dam", "archive", "archives",
    "tvm", "rnm", "radio", "television", "télévision",
    "histoire", "culture", "patrimoine", "sport", "barea", "football",
    "foot", "politique", "economie", "économie", "sante", "santé",
    "education", "éducation", "interview", "invite", "invité",
    "sary", "tatatra", "vola", "mitady", "mahay", "gasy", "malagasy",
}
_MOTS_FREQUENTS_EN = {
    "hello", "hi", "hey", "thanks", "thank", "you", "yes", "no",
    "how", "why", "when", "where", "what", "which", "who", "whom",
    "i", "me", "he", "she", "we", "they", "them",
    "the", "a", "an", "and", "or", "but", "so", "because", "of",
    "to", "in", "on", "at", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "can", "could", "will", "would", "should",
    "may", "might", "must", "good", "bad", "more", "less",
    "very", "too", "also", "still", "just", "now", "here",
    "there", "then", "so", "ok", "okay", "sure", "right",
    "search", "find", "look", "show", "display", "list",
    "video", "audio", "photo", "image", "music", "song", "report",
    "documentary", "program", "programme", "interview", "journal",
    "news", "archive", "archives", "content", "media", "movie", "film",
    "price", "credit", "cost", "payment", "wallet", "balance", "pack",
    "promotion", "discount", "free", "paid", "statistics", "how many",
    "question", "ask", "help", "support", "account", "login",
    "register", "sign up", "password", "subscription", "subscribe",
    "ortm", "madadam", "mada dam", "platform", "application", "app",
    "culture", "history", "heritage", "sport", "football", "soccer",
    "politics", "economy", "health", "education", "radio", "tv",
    "malagasy", "gasy", "madagascar",
}
_MOTS_FREQUENTS_MG = {
    "salama", "manahoana", "misaotra", "eny", "tsia", "inona",
    "iza", "ahoana", "oviana", "aiza", "aho", "ianao", "izy",
    "isika", "anareo", "izy", "ny", "la", "raha", "na", "sy",
    "fa", "satria", "ho", "amin", "any", "eto", "ankim", "dia",
    "no", "misy", "tsy", "mbola", "keo", "izany",
    "tsara", "ratsy", "be", "kely", "indray", "indro", "mazava", "voaray",
    "miteny", "mitenena", "gasy", "malagasy", "teny", "afaka",
    "fanontaniana", "hianao", "izahay", "areo", "iray", "roa", "telo",
    "efatra", "dimy", "enina", "fito", "valo", "sivy", "folo",
    "andro", "alina", "hariva", "atao", "mahay", "tsy azoko",
    "azoko", "dikan", "lahatsoratra", "soraty", "averina",
    "votoaty", "fikarohana", "mitady", "tatatra", "sary",
    "hira", "fandaharana", "sehatra", "mpitari-dalana",
    "portefeuille", "crédit", "vola", "bille", "boîte",
    "mbola", "keo", "dia", "izany", "fa", "satria", "ho", "amin",
    "salegy", "hiragasy", "vaovao", "gazety", "fotoana",
    "fidirana", "mamorona", "kaonty", "tahiry", "rakitra",
    "ortm", "tvm", "rnm", "radio", "televiziona", "madadam",
    "lalana", "fiangonana", "fampianarana", "ahasana", "fahasalamana",
    "politika", "ekonomia", "fiarahamonina", "kolontsaina",
    "za-baovao", "kianja", "fampidirana", "dikanio", "mahafantatra",
    "fantatra", "tsy fantatra", "mazava", "tsy mazava",
    "miala", "tsiny", "indramamy", "misaotra", "tsy misy",
}


def _est_gibberish(user_message: str) -> bool:
    """Détecte un texte sans mots réels (lettres aléatoires, caractères sans sens).

    Heuristique simple : si < 30 % des tokens (> 1 lettre) correspondent
    à un dictionnaire fréquent trilingue, considérer comme incompréhensible.
    """
    import re
    texte = user_message.lower()
    tokens = [t for t in re.findall(r"[a-zàâäéèêëîïôöùûüÿç]+", texte) if len(t) > 2]
    if not tokens:
        return len([c for c in texte if c.isalpha()]) >= 5
    connus = 0
    for tok in tokens:
        if (
            tok in _MOTS_FREQUENTS_FR
            or tok in _MOTS_FREQUENTS_EN
            or tok in _MOTS_FREQUENTS_MG
        ):
            connus += 1
        elif len(tok) <= 5:
            # Les petits tokens (<= 5 lettres) sont tolérés : noms propres,
            # orthographes approximatives, etc.
            connus += 0.5
    ratio = connus / len(tokens)
    return ratio < 0.3


def _variante(user_message: str, compteur_implicite: int = 0) -> int:
    """Index déterministe pour choisir une variante de réponse.

    Garantit reproductibilité (même message → même variante) TOUT EN
    introduisant de la diversité quand le message change.
    """
    digest = hashlib.sha1((user_message + "::" + str(compteur_implicite)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def fallback_local(
    user_message: str,
    medias: list[ContexteMedia],
    contexte_portail: str = "",
    *,
    intent: str = "UNKNOWN",
    request_id: str | None = None,
    language: str | None = None,
) -> ReponseAssistant:
    langue = language if language in {"fr", "mg", "en"} else detecter_langue(user_message)
    intentions = detecter_intentions_compatibles(user_message)

    # ── Variantes multilingues (plusieurs options par intention) ──────
    variantes = {
        "fr": {
            "salut": [
                "Bonjour ! Je suis l'assistant Mada-DAM de l'ORTM. Je peux vous aider à retrouver un reportage, une émission, une musique ou une archive.",
                "Salut ! Bienvenue sur Mada-DAM. Quelle est la recherche ou la question qui vous amène aujourd'hui ?",
                "Bonjour et bienvenue ! Je suis là pour vous guider : reportage, émission, musique, document, photo — parlez-moi de ce que vous cherchez.",
                "Bonjour ! N'hésitez pas : décrivez-moi un contenu, posez une question pratique ou demandez des informations sur l'ORTM. Je suis l'assistant Mada-DAM.",
                "Bonjour ! Ravi de vous accueillir sur Mada-DAM. Quel contenu puis-je vous aider à dénicher ?",
            ],
            "forme": [
                "Je vais très bien, merci ! Je peux vous aider à chercher un reportage, une émission, de la musique ou une archive ORTM.",
                "Ça va super, merci de demander ! 😊 Et vous-même ? Quel contenu cherchez-vous ou quelle question je peux traiter pour vous ?",
                "Très bien, merci ! Ravi d'échanger avec vous. Allez, on y va : cherchez-vous un média (reportage, musique, vidéo…) ou avez-vous une question pratique ?",
            ],
            "merci": [
                "Avec plaisir ! Je reste disponible pour vous aider à chercher un contenu sur Mada-DAM.",
                "Je vous en prie, ça me fait plaisir ! 💛 Si une autre question survient, je suis là.",
                "Tout le plaisir est pour moi. N'hésitez pas si vous voulez poursuivre la recherche ou approfondir un sujet !",
            ],
            "bye": [
                "Au revoir et à bientôt sur Mada-DAM !",
                "Merci pour votre visite. À très vite sur la plateforme !",
                "Ravi de vous avoir aidé. Prenez soin de vous et à très bientôt sur Mada-DAM. 😊",
            ],
            "aide": [
                "Je peux chercher des contenus par thème, artiste ou type de média, expliquer les crédits et vous guider dans les archives ORTM.",
                "Mon rôle : dénicher un reportage, une émission, une musique, un document, une photo ; répondre aux questions sur les crédits et l'ORTM. Laissez-moi un mot-clé, je m'occupe du reste !",
            ],
            "presentation": [
                "Je suis Assistant Mada-DAM, le guide du portail audiovisuel de l'ORTM : reportages, émissions, musiques, photos et documents.",
                "Mada-DAM est la plateforme de diffusion des archives numériques de l'ORTM. Je suis votre guide pour retrouver un contenu, comprendre les crédits ou en savoir plus sur l'ORTM.",
            ],
            "vide": [
                "Je n'ai pas trouvé de média public correspondant. Essayez avec des mots-clés plus simples ou plus précis.",
                "Aucun contenu ne correspond exactement à votre recherche pour le moment. Essayez de reformuler avec d'autres termes !",
            ],
            "insuffisant": [
                "Je n'ai pas trouvé de contenu correspondant suffisamment à votre recherche.",
                "Les résultats sont peu probants pour cette requête. Essayez avec des synonymes ou un mot-clé supplémentaire !",
            ],
            "langue": [
                "Oui, je peux parler français. Comment puis-je vous aider ?",
                "Tout à fait, je m'exprime parfaitement en français. Quelle est votre demande ?",
            ],
            "incompris": [
                "Je n'ai pas bien compris votre demande. Pouvez-vous la reformuler ou préciser le contenu recherché ?",
                "Désolé, je n'ai pas saisi exactement ce que vous cherchiez. Merci de reformuler la demande ou de préciser le thème / type de contenu.",
            ],
            "incomprehensible": [
                "Je n'ai pas saisi votre message. Pouvez-vous reformuler ou préciser ce que vous cherchez ?",
                "Désolé, je n'ai pas pu interpréter ce texte. Merci de réécrire votre question ou votre recherche avec des mots plus clairs.",
            ],
            "intro": [
                "Voici les contenus les plus pertinents pour votre recherche :",
                "J'ai déniché ces contenus qui correspondent à votre demande :",
            ],
        },
        "mg": {
            "salut": [
                "Salama! Izaho no Assistant Mada-DAM avy amin'ny ORTM. Afaka manampy anao hitady vaovao, fandaharana, hira na tahiry aho.",
                "Miarahaba anao! Tongava ao amin'ny Mada-DAM. Inona no tianao hatao na hotadiavo ankehitriny ?",
                "Salama ary tongava! Eto aho hanaraka anao: tatatra, fandaharana, hira, rakitra, sary — lazàmi izay tadiavinao.",
            ],
            "forme": [
                "Tsara aho, misaotra! Afaka manampy anao hitady votoaty ORTM aho.",
                "Tsara fo aho, misaotra ny fanontaniana! 😊 Ary ianao ? Inona no tadiavinao na fanontaniana azoko atao ?",
            ],
            "merci": [
                "Tsy misy fisaorana! Eto aho raha mbola misy zavatra tianao hotadiavina.",
                "Tsy misy fisaorana, fahafinaretro hanampy anao! 💛 Raha misy fanontaniana hafa tonga dia mbola eo aho.",
            ],
            "bye": [
                "Veloma, ary mandra-pihaona ao amin'ny Mada-DAM!",
                "Misaotra ny fitsidihanao. Mandra-pihaona haingana indray eto amin'ny tranokalay!",
            ],
            "aide": [
                "Afaka manampy hitady votoaty araka ny lohahevitra, mpanakanto na karazana média aho, afaka manazava ny crédit sy ny fomba fampiasana ny tahiry ORTM.",
                "Asako: mitady tatatra, fandaharana, hira, rakitra, sary; mamaly ny fanontaniana momba ny crédit sy ny ORTM. Alefaso ny teny fikarohanao.",
            ],
            "presentation": [
                "Izaho no Assistant Mada-DAM, mpitari-dalana ao amin'ny sehatra ORTM ho an'ny vaovao, fandaharana, hira, sary ary tahiry.",
                "Mada-DAM no tranokalana fampidirana angon-drakitra ORTM. Izaho no mpitari-dalanao hitady votoaty, hahatakatra ny crédit na hahafantatra bebe kokoa momba ny ORTM.",
            ],
            "vide": [
                "Tsy nahita média ampahibemaso mifanaraka amin'izany aho. Andramo teny fikarohana mazava kokoa.",
                "Tsy misy votoaty mifanaraka tanteraka amin'ny fikarohanao ankehitriny. Andramo averina amin'ny teny hafa!",
            ],
            "insuffisant": [
                "Tsy nahita votoaty mifanaraka tsara amin'ny fikarohanao aho.",
                "Vetivety ny valiny ho an'ity fangatahana ity. Andramo ampiasaya synonym-na na teny fanampiny!",
            ],
            "langue": [
                "Eny, afaka miteny Malagasy aho. Inona no azoko anampiana anao?",
                "Eny tanteraka, mahay teny Malagasy tsara aho. Inona no fangatahanao ?",
            ],
            "incompris": [
                "Tsy azoko tsara ny fangatahanao. Afaka averina amin'ny fomba hafa ve izany, na lazaina mazava kokoa izay votoaty tadiavinao?",
                "Miala tsiny, tsy azoko tsara izay tadiavinao. Averino amin'ny teny hafa na lazàmi ny lohahevitra / karazana votoaty atidiahinao.",
            ],
            "incomprehensible": [
                "Tsy azoko ny lahatsoratrao. Afaka manoratra amin'ny fomba hafa ve ianao na manazava mazava kokoa izay tadiavinao ?",
                "Miala tsiny, tsy azoko dikan'io lahatsoratra io. Averino soraty ny fanontanianao na ny fikarohanao amin'ny teny mazava kokoa.",
            ],
            "intro": [
                "Ireto ny votoaty tena mifanaraka amin'ny fikarohanao:",
                "Nahita ireo votoaty mifanaraka amin'ny fangatahanao aho:",
            ],
        },
        "en": {
            "salut": [
                "Hello! I am the ORTM Mada-DAM assistant. I can help you find a report, programme, song or archive.",
                "Hi there! Welcome to Mada-DAM. What would you like to search for or ask about today?",
                "Hello and welcome! I'm here to guide you: reports, programmes, music, documents, photos — just tell me what you're after.",
            ],
            "forme": [
                "I am doing well, thank you! I can help you explore ORTM content.",
                "I'm doing great, thanks for asking! 😊 How about you? Are you looking for a specific piece of content or do you have a practical question?",
            ],
            "merci": [
                "You are welcome! I am here if you would like to find more content.",
                "You're so welcome, happy I could help! 💛 If another question comes up, I'm right here.",
            ],
            "bye": [
                "Goodbye, and see you soon on Mada-DAM!",
                "Thanks for stopping by. See you again soon on the platform!",
            ],
            "aide": [
                "I can search content by topic, artist or media type, explain credits, and guide you through ORTM archives.",
                "What I do: help you dig up a report, programme, song, document or photo; answer questions about credits and the ORTM. Give me a keyword and I'll take it from there!",
            ],
            "presentation": [
                "I am Assistant Mada-DAM, your guide to ORTM reports, programmes, music, photos and documents.",
                "Mada-DAM is the digital archive platform for ORTM. I'm your guide to finding content, understanding credits, or learning more about the ORTM.",
            ],
            "vide": [
                "I could not find a matching public item. Please try simpler or more specific keywords.",
                "No content exactly matches your search right now. Try rephrasing with different terms!",
            ],
            "insuffisant": [
                "I could not find content sufficiently relevant to your search.",
                "Results are a bit thin for that query. Try synonyms or an extra keyword!",
            ],
            "langue": [
                "Yes, I can speak English. How can I help you?",
                "Absolutely, I'm fluent in English. What would you like help with?",
            ],
            "incompris": [
                "I did not understand your request. Please rephrase it or specify the content you are looking for.",
                "Sorry, I didn't quite catch what you were after. Could you rephrase the request or clarify the topic / media type?",
            ],
            "incomprehensible": [
                "I couldn't make sense of your message. Could you rephrase it or clarify what you're looking for?",
                "Sorry, I wasn't able to interpret that text. Please rewrite your question or search using clearer words.",
            ],
            "intro": [
                "These are the most relevant items for your search:",
                "I found these pieces of content matching your request:",
            ],
        },
    }

    messages = variantes.get(langue, variantes["fr"])

    def _choisir(cle: str) -> str:
        options = messages[cle]
        idx = _variante(user_message, len(cle)) % len(options)
        return options[idx]

    def response(reply: str, ids: list[int] | None = None) -> ReponseAssistant:
        return ReponseAssistant(reply, ids or [], "fallback", langue, intent, 0.0, request_id)

    if _est_gibberish(user_message):
        return response(_choisir("incomprehensible"))
    if "small_talk_cava" in intentions:
        return response(_choisir("forme"))
    if "au_revoir" in intentions:
        return response(_choisir("bye"))
    if "remerciement" in intentions:
        return response(_choisir("merci"))
    if "aide" in intentions:
        return response(_choisir("aide"))
    if "presentation" in intentions:
        return response(_choisir("presentation"))
    if "salutation" in intentions:
        return response(_choisir("salut"))
    if intent == "LANGUAGE_SWITCH":
        return response(_choisir("langue"))
    if intent == "UNKNOWN":
        return response(_choisir("incompris"))
    if not medias:
        return response(_choisir("insuffisant") if intent.startswith("SEARCH_") else _choisir("vide"))
    titres = "\n".join(f"- {media.titre}" for media in medias[:5])
    return response(f"{_choisir('intro')}\n{titres}", [media.id for media in medias[:5]])
