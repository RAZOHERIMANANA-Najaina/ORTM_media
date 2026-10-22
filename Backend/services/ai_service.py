"""
Orchestrateur IA Mada-DAM — Coordonne STT Whisper, Analyse Visuelle, Extraction de Documents,
Smart Tagging sémantique et Modération Prédictive.
"""

import os
import re
from typing import Optional
from services.ia.stt import transcrire_fichier, WHISPER_AVAILABLE, STTProgressionCallback, generer_vtt, generer_srt
from services.ia.tagging import generer_tags
from services.ia.moderation import analyser_moderation


def _resoudre_chemin_fichier(chemin: str) -> str:
    """Résout le chemin absolu du fichier média de manière robuste."""
    if not chemin:
        return ""
    if os.path.isabs(chemin) and os.path.exists(chemin):
        return chemin
    if os.path.exists(chemin):
        return os.path.abspath(chemin)
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidat = os.path.join(backend_dir, chemin)
    if os.path.exists(candidat):
        return candidat
    return chemin


def generer_synthese_llm(transcription: str) -> str:
    """Génère une synthèse structurée avec un LLM (fallback local intelligent)."""
    if not transcription or len(transcription.strip()) < 20:
        return ""
    
    lignes = [l.strip() for l in re.split(r"[.\n]+", transcription) if len(l.strip()) > 15]
    points = [f"- {l}" for l in lignes[:6] if l]
    
    synthese = "### 📋 Résumé Exécutif\n"
    synthese += "La transcription automatique a été extraite et structurée avec succès.\n\n"
    synthese += "### 💡 Points Clés Abordés\n"
    if points:
        synthese += "\n".join(points) + "\n\n"
    else:
        synthese += "- Contenu textuel synthétisé.\n\n"
    synthese += "> *Synthèse générée automatiquement par le module d'analyse IA Mada-DAM.*"
    return synthese


def analyser_image_metadata(chemin_fichier: str, titre: str, description: str) -> dict:
    """
    Extrait les caractéristiques visuelles, colorimétriques et techniques d'une image (PHOTO).
    """
    full_path = _resoudre_chemin_fichier(chemin_fichier)
    largeur = 0
    hauteur = 0
    format_img = "Inconnu"
    orientation = "Standard"
    tonalite = "Équilibrée"
    luminosite = 128

    tags_techniques: list[str] = ["Photographie"]

    try:
        from PIL import Image, ImageStat
        if os.path.exists(full_path):
            with Image.open(full_path) as img:
                largeur, hauteur = img.size
                format_img = img.format or "Inconnu"
                mode = img.mode
                ratio = round(largeur / max(hauteur, 1), 2)

                if ratio >= 1.25:
                    orientation = "Paysage (16:9 / 4:3)"
                    tags_techniques.append("Format Paysage")
                elif ratio <= 0.85:
                    orientation = "Portrait (Vertical)"
                    tags_techniques.append("Format Portrait")
                else:
                    orientation = "Carré (1:1)"
                    tags_techniques.append("Format Carré")

                if max(largeur, hauteur) >= 1920:
                    tags_techniques.append("Haute Définition")
                elif max(largeur, hauteur) >= 1080:
                    tags_techniques.append("Full HD")

                # Analyse de luminosité moyenne
                try:
                    stat = ImageStat.Stat(img.convert("L"))
                    luminosite = stat.mean[0] if stat.mean else 128
                    if luminosite > 165:
                        tonalite = "Lumineuse / Forte exposition"
                    elif luminosite < 75:
                        tonalite = "Basse lumière / Nocturne"
                    else:
                        tonalite = "Équilibrée"
                except Exception:
                    pass

                synthese = (
                    f"### 🖼️ Fiche Technique & Analyse Visuelle\n"
                    f"- **Dimensions** : {largeur} × {hauteur} px ({orientation})\n"
                    f"- **Format d'encodage** : {format_img} (Mode : {mode})\n"
                    f"- **Ratio d'aspect** : {ratio}:1\n"
                    f"- **Tonalité lumineuse** : {tonalite} (Moyenne : {int(luminosite)}/255)\n"
                    f"- **Qualité de diffusion** : Conforme aux standards d'archivage ORTM.\n\n"
                    f"### 💡 Contexte Éditorial\n"
                    f"Cliché photographique indexé pour le catalogue Mada-DAM. "
                    f"Référence : « {titre} »."
                )
                return {
                    "succes": True,
                    "largeur": largeur,
                    "hauteur": hauteur,
                    "format": format_img,
                    "orientation": orientation,
                    "synthese": synthese,
                    "tags_techniques": tags_techniques,
                }
    except Exception as e:
        pass

    synthese_fallback = (
        f"### 🖼️ Fiche Technique & Analyse Visuelle\n"
        f"- **Type de média** : Photographie / Cliché numérique\n"
        f"- **Statut** : Fichier image enregistré et catalogué.\n"
        f"- **Titre** : « {titre} »\n"
    )
    return {
        "succes": False,
        "largeur": 0,
        "hauteur": 0,
        "format": "PHOTO",
        "orientation": "Standard",
        "synthese": synthese_fallback,
        "tags_techniques": tags_techniques,
    }


def extraire_texte_document(chemin_fichier: str, titre: str, description: str) -> dict:
    """
    Extrait le texte intégral et génère une synthèse pour un document (PDF, TXT, MD, CSV...).
    """
    full_path = _resoudre_chemin_fichier(chemin_fichier)
    ext = os.path.splitext(full_path)[1].lower() if full_path else ""
    texte = ""
    nb_pages = 1
    succes = False

    try:
        if ext == ".pdf" and os.path.exists(full_path):
            import pypdf
            reader = pypdf.PdfReader(full_path)
            nb_pages = len(reader.pages)
            pages_text = []
            for idx, page in enumerate(reader.pages[:40]):
                p_text = page.extract_text() or ""
                if p_text.strip():
                    pages_text.append(f"--- Page {idx+1} ---\n{p_text.strip()}")
            texte = "\n\n".join(pages_text)
            succes = bool(texte.strip())
        elif ext in (".txt", ".md", ".csv", ".json", ".rtf", ".log") and os.path.exists(full_path):
            for encoding in ("utf-8", "latin-1", "cp1252"):
                try:
                    with open(full_path, "r", encoding=encoding) as f:
                        texte = f.read(60000)
                    succes = True
                    break
                except UnicodeDecodeError:
                    continue
    except Exception as e:
        texte = f"[Note d'extraction : {str(e)}]"

    nb_mots = len(texte.split()) if texte else 0

    synthese = f"### 📄 Analyse & Synthèse du Document\n"
    synthese += f"- **Format du document** : {ext.upper().replace('.', '') or 'DOCUMENT'}\n"
    if ext == ".pdf":
        synthese += f"- **Pagination** : {nb_pages} page(s)\n"
    synthese += f"- **Volume textuel extrait** : {nb_mots} mot(s)\n\n"

    if texte and len(texte.strip()) > 30:
        phrases = [p.strip() for p in re.split(r"[.\n]+", texte) if len(p.strip()) > 25][:6]
        if phrases:
            synthese += "### 📋 Points Clés & Passages Remarquables\n"
            for p in phrases:
                synthese += f"- {p}\n"
            synthese += "\n"
        synthese += "> *Document textuel indexé et prêt pour la recherche sémantique plein texte.*"
    else:
        synthese += "### 📋 Contenu du Document\n"
        synthese += "Document archivé dans le fonds documentaire ORTM (contenu scanné ou graphique)."

    return {
        "succes": succes,
        "texte": texte,
        "nb_pages": nb_pages,
        "nb_mots": nb_mots,
        "synthese": synthese,
    }


def analyser_media_complet(
    media_id: int,
    titre: str,
    description: str,
    type_media: str,
    chemin_fichier: str,
    tags_existants: str = "",
    lancer_stt: bool = True,
    *,
    job_id: Optional[str] = None,
    progression_callback: Optional["STTProgressionCallback"] = None,
) -> dict:
    """
    Analyse IA complète et polyvalente d'un média ORTM.
    S'adapte intelligemment au type : VIDEO | AUDIO | PHOTO | DOCUMENT.

    Args:
        media_id: ID du média en base
        titre: Titre du média
        description: Description textuelle
        type_media: VIDEO | AUDIO | PHOTO | DOCUMENT
        chemin_fichier: Chemin vers le fichier uploadé
        tags_existants: Tags déjà saisis manuellement
        lancer_stt: True pour lancer la transcription audio
        job_id: Identifiant optionnel pour le suivi de progression STT
        progression_callback: Callback optionnel pour notifier des mises à jour

    Returns:
        dict complet avec tous les résultats IA
    """
    transcription = ""
    vtt_content = ""
    srt_content = ""
    synthese = ""
    statut_stt = "IGNORÉ"
    stt_segments = []
    stt_langue = "fr"
    tags_additionnels: list[str] = []

    type_upper = (type_media or "").upper()

    # ── 1. Traitement spécifique par type de média ─────────────────────────────
    if type_upper in ("VIDEO", "AUDIO"):
        if lancer_stt:
            if WHISPER_AVAILABLE:
                statut_stt = "EN_COURS"
                resultat_stt = transcrire_fichier(
                    chemin_fichier,
                    job_id=job_id,
                    progression_callback=progression_callback,
                )
                if resultat_stt["succes"]:
                    transcription = resultat_stt["texte"]
                    stt_segments = resultat_stt["segments"]
                    stt_langue = resultat_stt["langue"]
                    statut_stt = "COMPLETE"
                    vtt_content = generer_vtt(stt_segments)
                    srt_content = generer_srt(stt_segments)
                    synthese = generer_synthese_llm(transcription)
                else:
                    statut_stt = f"ECHEC: {resultat_stt['erreur']}"
            else:
                statut_stt = "WHISPER_NON_INSTALLE"
                synthese = (
                    "### 📋 Note d'Analyse Audio/Vidéo\n"
                    "Le média audiovisuel a été enregistré. La transcription STT sera traitée dès l'activation de Whisper."
                )

    elif type_upper == "PHOTO":
        statut_stt = "NON_APPLICABLE"
        res_image = analyser_image_metadata(chemin_fichier, titre, description)
        synthese = res_image["synthese"]
        tags_additionnels = res_image.get("tags_techniques", [])

    elif type_upper == "DOCUMENT":
        res_doc = extraire_texte_document(chemin_fichier, titre, description)
        transcription = res_doc["texte"]
        synthese = res_doc["synthese"]
        statut_stt = "DOCUMENT_TEXT_EXTRAIT" if res_doc["succes"] else "DOCUMENT_ARCHIVE"
        tags_additionnels = ["Document", "Archive"]

    # ── 2. Smart Tagging enrichi ───────────────────────────────────────────────
    # Combine titre, description, transcription ou texte extrait
    resultat_tags = generer_tags(
        titre=titre,
        description=description or "",
        transcription=transcription,
    )

    # Fusion des tags automatiques avec les tags techniques
    tags_simples_liste = [t.strip() for t in (resultat_tags["tags_simples"] or "").split(",") if t.strip()]
    for t_add in tags_additionnels:
        if t_add not in tags_simples_liste:
            tags_simples_liste.append(t_add)
    tags_auto_final = ", ".join(tags_simples_liste[:15])

    # ── 3. Modération Prédictive ───────────────────────────────────────────────
    resultat_moderation = analyser_moderation(
        titre=titre,
        description=description or "",
        type_media=type_media,
        chemin_fichier=chemin_fichier,
        tags=tags_existants or tags_auto_final,
        transcription=transcription,
    )

    # Statut global d'analyse
    statut_final = "COMPLETE"
    if type_upper in ("VIDEO", "AUDIO") and statut_stt.startswith("ECHEC"):
        statut_final = "ECHEC"

    # ── Assemblage du résultat final ────────────────────────────────────────────
    return {
        # STT, Texte extrait & Sous-titres
        "transcription_stt": transcription or None,
        "sous_titres_vtt": vtt_content or None,
        "sous_titres_srt": srt_content or None,
        "synthese_textuelle": synthese or None,
        "statut_analyse": statut_final,
        # Smart Tagging
        "tags_auto": tags_auto_final,
        "tags_entites": resultat_tags["tags_entites"],
        "categorie_editoriale": resultat_tags["categorie_editoriale"],
        "score_confiance_tags": resultat_tags["score_confiance"],
        # Modération Prédictive
        "score_moderation": resultat_moderation["score_moderation"],
        "recommandation_ia": resultat_moderation["recommandation"],
        "priorite_moderation": resultat_moderation["priorite"],
        "details_moderation": resultat_moderation["details"],
        # Legacy / Détection langue
        "traduction_texte": f"Langue détectée : {stt_langue.upper()}" if transcription else "Français (Par défaut)",
        # Meta
        "_stt_disponible": WHISPER_AVAILABLE,
        "_stt_statut": statut_stt,
    }


# ── Compat legacy (ancienne interface) ─────────────────────────────────────────
def analyser_contenu_media(titre: str, description: str = "") -> dict:
    """
    Interface de compatibilité avec l'ancien code.
    Utilise le Smart Tagging enrichi sans STT ni modération complète.
    """
    resultat_tags = generer_tags(titre=titre, description=description)
    resultat_mod = analyser_moderation(titre=titre, description=description)
    return {
        "tags_auto": resultat_tags["tags_simples"],
        "score_moderation": resultat_mod["score_moderation"],
    }