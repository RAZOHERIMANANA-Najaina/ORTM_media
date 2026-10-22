"""
Module STT (Speech-to-Text) — Transcription automatique audio/vidéo
====================================================================

Technologie : OpenAI Whisper (configurable, 100% local, gratuit)
Supporte : MP3, MP4, WAV, OGG, FLAC, AVI, MOV, M4A, WEBM et formats courants.

NOTE SUR LE MALAGASY (mg)
-------------------------
OpenAI Whisper (openai-whisper) ne supporte PAS nativement le code ISO 639-1 "mg"
(Malagasy). La liste des langues supportées est celle fournie par Whisper lors de
l'auto-détection (99 langues, dont le Français "fr", l'Anglais "en", mais PAS "mg").

Comportement de ce module :
  1. Si l'utilisateur fournit langue="mg", on NE force PLUS arbitrairement "fr"
     (contrairement à l'ancien comportement).
  2. On transmet "mg" tel quel à Whisper. Si la version installée de Whisper
     accepte "mg", elle l'utilisera ; sinon Whisper rebasculera en auto-détection.
  3. Pour les futures améliorations, ce module expose une architecture claire
     (_PROVIDER_MAP, _stt_provider) permettant de remplacer/open-source Whisper
     par un modèle STT spécialisé Malagasy (ex: JHU ASpIRE Malagasy, ou un
     modèle HuggingFace dédié) sans modifier les routes FastAPI.
  4. Le champ `langue` de la réponse restitue TOUJOURS le code demandé par
     l'utilisateur lorsqu'il a explicitement fourni "mg" (ou toute autre langue),
     même si Whisper a détecté autre chose en interne.
  5. Une information `modele_natif_mg=False` est ajoutée dans le champ meta
     pour informer l'application que le Malagasy n'était PAS traité nativement
     par le provider sous-jacent. Ce drapeau permet au frontend d'afficher
     un avertissement de transparence : "Qualité Malagasy non garantie".

NOTE SUR LA "CONFANCE" / QUALITE ESTIMEE
----------------------------------------
OpenAI Whisper NE FOURNIT PAS de score de confiance calibré au sens
statistique (probabilité réelle). Les métriques disponibles dans chaque segment
(avg_logprob, no_speech_prob, compression_ratio) sont des indicateurs BRUTS
internes du modèle, pas des probabilités P(texte_correct | audio).

Ce module :
  - Ne nomme PLUS le champ "confiance" (ancien code) comme s'il s'agissait
    d'une probabilité réelle.
  - Il le renomme EN INTERNE : `qualite_estimee` (float [0,1]).
  - Pour la compatibilité ascendante, l'ancien champ `confiance` est CONSERVE
    en sortie (même valeur que `qualite_estimee`), avec un commentaire dans
    le code indiquant qu'il s'agit d'une estimation heuristique, pas d'une
    probabilité calibrée.
  - L'estimation combine : avg_logprob (pondéré), no_speech_prob (pénalisé),
    compression_ratio (hors plage → pénalité).
"""

from __future__ import annotations

import gc
import logging
import os
import shutil
import sys
import time
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict


# ---------------------------------------------------------------------------
# Progression STT — stockage thread-safe + callbacks
# ---------------------------------------------------------------------------

class STTEtape(str):
    """Étapes possibles d'une transcription (pour affichage utilisateur)."""
    INITIALISATION = "INITIALISATION"
    PREPARATION_AUDIO = "PREPARATION_AUDIO"
    TRANSCRIPTION_EN_COURS = "TRANSCRIPTION_EN_COURS"
    POST_TRAITEMENT = "POST_TRAITEMENT"
    TERMINEE = "TERMINEE"
    ECHEC = "ECHEC"
    ANNULEE = "ANNULEE"


class STTProgression(TypedDict):
    """État d'avancement d'une transcription (retourné au frontend)."""
    job_id: str
    pourcentage: int
    etape: str
    sous_etape: str
    segments_traites: int
    segments_total_estime: int
    duree_audio_traitee_sec: float
    duree_audio_totale_estimee_sec: float
    debut_iso: str
    derniere_mise_a_jour_iso: str
    message: str
    media_id: Optional[int]
    analyse_id: Optional[int]


_progression_lock: threading.Lock = threading.Lock()
_progression_store: dict[str, STTProgression] = {}
_annulation_events: dict[str, threading.Event] = {}
_PROGRESSION_TTL_SEC: float = 3600.0


def demander_annulation(job_id: str) -> bool:
    """Demande l'annulation d'un job STT en cours. Retourne True si prise en compte."""
    with _progression_lock:
        ev = _annulation_events.get(job_id)
        if ev is None:
            if job_id not in _progression_store:
                return False
            ev = threading.Event()
            _annulation_events[job_id] = ev
        ev.set()
        etat = _progression_store.get(job_id)
        if etat is not None:
            etat = dict(etat)
            etat["etape"] = STTEtape.ANNULEE
            etat["message"] = "Transcription annulée par l'utilisateur."
            etat["derniere_mise_a_jour_iso"] = _now_iso()
            _progression_store[job_id] = etat
    return True


def est_annule(job_id: Optional[str]) -> bool:
    """Vérifie si une demande d'annulation a été faite pour le job."""
    if not job_id:
        return False
    with _progression_lock:
        ev = _annulation_events.get(job_id)
        return ev is not None and ev.is_set()


def attend_ev(job_id: str, timeout: float) -> bool:
    """Attend timeout secondes ; retourne True si annulé."""
    ev = _annulation_events.get(job_id)
    if ev is None:
        return False
    return ev.wait(timeout=timeout)


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


def _nettoyer_vieilles_progressions() -> None:
    """Supprime les états de progression plus vieux que TTL (best effort)."""
    try:
        now = time.time()
        seuil = _PROGRESSION_TTL_SEC
        with _progression_lock:
            ids_supprimer = [
                jid for jid, p in _progression_store.items()
                if (now - _iso_to_ts(p["derniere_mise_a_jour_iso"])) > seuil
            ]
            for jid in ids_supprimer:
                del _progression_store[jid]
    except Exception:  # noqa: BLE001
        pass


def _iso_to_ts(iso: str) -> float:
    try:
        from datetime import datetime
        return datetime.fromisoformat(iso).timestamp()
    except Exception:  # noqa: BLE001
        return 0.0


def initialiser_progression(
    job_id: str,
    *,
    media_id: Optional[int] = None,
    analyse_id: Optional[int] = None,
    duree_audio_totale_estimee_sec: float = 0.0,
) -> STTProgression:
    """Crée l'état initial de progression pour un nouveau job."""
    _nettoyer_vieilles_progressions()
    from datetime import datetime
    iso_now = datetime.now().isoformat()
    etat: STTProgression = {
        "job_id": job_id,
        "pourcentage": 0,
        "etape": STTEtape.INITIALISATION,
        "sous_etape": "",
        "segments_traites": 0,
        "segments_total_estime": 0,
        "duree_audio_traitee_sec": 0.0,
        "duree_audio_totale_estimee_sec": duree_audio_totale_estimee_sec,
        "debut_iso": iso_now,
        "derniere_mise_a_jour_iso": iso_now,
        "message": "Chargement / Initialisation du modèle Whisper (veuillez patienter)…",
        "media_id": media_id,
        "analyse_id": analyse_id,
    }
    with _progression_lock:
        _progression_store[job_id] = etat
    return etat


def mettre_a_jour_progression(
    job_id: str,
    *,
    pourcentage: Optional[int] = None,
    etape: Optional[str] = None,
    sous_etape: Optional[str] = None,
    segments_traites: Optional[int] = None,
    segments_total_estime: Optional[int] = None,
    duree_audio_traitee_sec: Optional[float] = None,
    duree_audio_totale_estimee_sec: Optional[float] = None,
    message: Optional[str] = None,
) -> Optional[STTProgression]:
    """Met à jour un sous-ensemble de champs de l'état de progression."""
    from datetime import datetime
    with _progression_lock:
        courant = _progression_store.get(job_id)
        if courant is None:
            return None
        if pourcentage is not None:
            courant["pourcentage"] = max(0, min(100, int(pourcentage)))
        if etape is not None:
            courant["etape"] = etape
        if sous_etape is not None:
            courant["sous_etape"] = sous_etape
        if segments_traites is not None:
            courant["segments_traites"] = max(0, int(segments_traites))
        if segments_total_estime is not None:
            courant["segments_total_estime"] = max(0, int(segments_total_estime))
        if duree_audio_traitee_sec is not None:
            courant["duree_audio_traitee_sec"] = max(0.0, float(duree_audio_traitee_sec))
        if duree_audio_totale_estimee_sec is not None:
            courant["duree_audio_totale_estimee_sec"] = max(0.0, float(duree_audio_totale_estimee_sec))
        if message is not None:
            courant["message"] = message
        courant["derniere_mise_a_jour_iso"] = datetime.now().isoformat()
        _progression_store[job_id] = courant
        return courant


def obtenir_progression(job_id: str) -> Optional[STTProgression]:
    """Récupère l'état actuel d'une progression (ou None si inexistante)."""
    with _progression_lock:
        etat = _progression_store.get(job_id)
        return dict(etat) if etat is not None else None


def nettoyer_progression(job_id: str) -> None:
    """Supprime un état de progression (appelé à la fin du job)."""
    with _progression_lock:
        _progression_store.pop(job_id, None)


STTProgressionCallback = Callable[[str, STTProgression], None]
"""
Callback optionnel appelé à chaque mise à jour de la progression.
Signature: callback(job_id: str, etat_actuel: STTProgression) -> None
"""

# ---------------------------------------------------------------------------
# Configuration — constantes & variables d'environnement
# ---------------------------------------------------------------------------

WHISPER_MODEL_NAME: str = os.getenv("WHISPER_MODEL", "tiny")
"""
Nom du modèle Whisper à charger. Valeurs possibles (openai-whisper) :
  tiny   (~39 Mo,  ~1 Go RAM, rapide, moins précis)
  base   (~74 Mo,  ~1 Go RAM)
  small  (~244 Mo, ~2 Go RAM, RECOMMANDÉ pour Core i3-6xxx)
  medium (~769 Mo, ~5 Go RAM, bonne précision si serveur puissant)
  large-v3  (~2.9 Go, ~10 Go RAM, meilleure qualité, lent sur CPU)
  large-v3-turbo (~1.5 Go, ~6 Go RAM, rapide, qualité proche de large-v3)

Modifiable via variable d'environnement sans toucher au code :
  set WHISPER_MODEL=medium    (Windows cmd)
  $env:WHISPER_MODEL="large-v3-turbo"  (PowerShell)
"""

WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu").lower()
""" 'cpu' ou 'cuda' (GPU NVIDIA requis). """

WHISPER_FP16: bool = os.getenv("WHISPER_FP16", "0") in ("1", "true", "True")
"""
fp16=True requiert un GPU NVIDIA avec CUDA. Sur CPU (Core i3), TOUJOURS False
sinon plantage ou dégradation silencieuse.
"""

WHISPER_TIMEOUT_SEC: float = float(os.getenv("WHISPER_TIMEOUT", "1800"))
"""
Durée maximale (en secondes) pour UNE transcription.
Défaut : 30 minutes (fichiers longs acceptés, mais évite les blocages infinis
sur fichiers corrompus / processus planté).
"""

MAX_FILE_SIZE_MB: int = int(os.getenv("WHISPER_MAX_FILE_MB", "2048"))
"""
Taille maximale autorisée par fichier (en Mo). Défaut : 2 Go.
Permet d'éviter de charger un DVD entier ou un dump de 100 Go en mémoire.
"""

# Répertoire uploads autorisé — calculé depuis l'emplacement de stt.py :
#   Backend/services/ia/stt.py  →  Backend/uploads
_UPLOADS_BASE: Path = (
    Path(__file__).resolve().parent.parent.parent / "uploads"
)
"""
Chemin absolu du répertoire `uploads` autorisé. Toute tentative de lire un
fichier hors de ce répertoire (path traversal, chemins absolus arbitraires,
etc.) est rejetée avec une erreur générique côté frontend.
"""

# Extensions supportées (Whisper + FFmpeg peuvent en gérer bien plus)
SUPPORTED_EXTENSIONS: set[str] = {
    # Audio
    ".mp3", ".wav", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".wma",
    ".opus", ".amr", ".aiff", ".au",
    # Vidéo
    ".mp4", ".webm", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".wmv",
    ".flv", ".m4v", ".ts",
}

# Langues explicitement supportées par l'application ORTM (codes ISO 639-1).
# Pour chaque code, on autorise plusieurs alias / variantes saisies par
# l'utilisateur ou envoyées par le frontend.
_LANGUAGE_ALIASES: dict[str, str] = {
    # Français
    "fr": "fr", "fr-fr": "fr", "fr_fr": "fr", "france": "fr",
    "french": "fr", "francais": "fr", "français": "fr",
    # Anglais
    "en": "en", "en-us": "en", "en_us": "en", "en-gb": "en", "en_gb": "en",
    "english": "en", "anglais": "en",
    # Malagasy — IMPORTANT : on préserve "mg" même si Whisper natif ne le supporte pas
    "mg": "mg", "mg-mg": "mg", "mg_mg": "mg",
    "malagasy": "mg", "malgache": "mg", "malag": "mg",
    # Autres utiles pour l'ORTM / région Océan Indien
    "ar": "ar", "arabic": "ar", "arabe": "ar",
    "es": "es", "spanish": "es", "espagnol": "es",
    "pt": "pt", "portuguese": "pt", "portugais": "pt",
    "sw": "sw", "swahili": "sw",
    "de": "de", "german": "de", "allemand": "de",
    "it": "it", "italian": "it", "italien": "it",
    "zh": "zh", "chinese": "zh", "chinois": "zh",
    "hi": "hi", "hindi": "hi",
    "ja": "ja", "japanese": "ja", "japonais": "ja",
    "ko": "ko", "korean": "ko", "coreen": "ko", "coréen": "ko",
    "ru": "ru", "russian": "ru", "russe": "ru",
    # Malay / Indonésien (parlant proche phonétiquement du Malagasy —
    # Whisper supporte bien ms/id. On garde les codes séparés, on ne force
    # PLUS mg → ms ou mg → fr comme avant)
    "ms": "ms", "malay": "ms", "malais": "ms",
    "id": "id", "indonesian": "id", "indonesien": "id",
}


# ---------------------------------------------------------------------------
# Types — TypedDict pour une interface contractuelle avec FastAPI/frontend
# ---------------------------------------------------------------------------

class STTSegment(TypedDict):
    """Segment horodaté d'une transcription."""
    debut: float
    fin: float
    texte: str


class STTResult(TypedDict, total=False):
    """
    Résultat complet d'une transcription STT.

    Champs HISTORIQUES (conservés pour compatibilité frontend) :
      texte, langue, confiance, segments, succes, erreur

    Champs NOUVEAUX (ajoutés, ne cassent rien pour un ancien frontend) :
      qualite_estimee  — même valeur que `confiance`, mais nom correct
      qualite_segments — estimation par segment
      meta             — infos techniques : modèle, device, durée, etc.
      avertissements   — liste de messages d'avertissement non bloquants
                         (ex : "Langue mg non supportée nativement par Whisper")
    """
    # Historique
    texte: str
    langue: str
    confiance: float  # alias de compatibilité → même valeur que qualite_estimee
    segments: list[STTSegment]
    succes: bool
    erreur: Optional[str]
    # Nouveaux
    qualite_estimee: float
    qualite_segments: list[float]
    meta: dict[str, Any]
    avertissements: list[str]


class STTDiagnostic(TypedDict):
    """Résultat de la fonction diagnostiquer_environnement()."""
    whisper_disponible: bool
    whisper_version: Optional[str]
    modele: Optional[str]
    modele_charge: bool
    device: str
    fp16_autorise: bool
    ffmpeg_disponible: bool
    ffmpeg_chemin: Optional[str]
    ffmpeg_version: Optional[str]
    uploads_base: str
    uploads_base_existe: bool
    max_file_size_mb: int
    timeout_sec: float
    mg_supporte_nativement: bool
    memoire_utilisable_estimee_gb: Optional[float]


# ---------------------------------------------------------------------------
# Logging — configuré une seule fois, format propre pour FastAPI
# ---------------------------------------------------------------------------

_logger: logging.Logger = logging.getLogger("ortm.stt")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    _logger.addHandler(_handler)
    _logger.setLevel(os.getenv("STT_LOG_LEVEL", "INFO").upper())
    _logger.propagate = False


# ---------------------------------------------------------------------------
# Providers STT — architecture pour remplacer Whisper à terme (Malagasy, …)
# ---------------------------------------------------------------------------

@dataclass
class STTProvider:
    """Interface minimale d'un provider STT (abstraction Whisper / autre)."""
    nom: str
    transcrire: Callable[..., dict[str, Any]]
    langues_natives: set[str] = field(default_factory=set)
    meta: dict[str, Any] = field(default_factory=dict)
    """
    NOTE sur la signature de `transcrire` :
      transcrire(chemin_fichier: str, langue_whisper: str | None,
                 *, job_id: str | None, progression_callback: Callable | None)
    """


def _construire_resultat_vide(
    succes: bool = False,
    erreur: Optional[str] = None,
    langue_retour: str = "fr",
    meta_extra: Optional[dict[str, Any]] = None,
    avertissements: Optional[list[str]] = None,
) -> STTResult:
    """Factory : construit un résultat STT vide/erreur standardisé."""
    return {
        "texte": "",
        "langue": langue_retour,
        "confiance": 0.0,
        "segments": [],
        "succes": succes,
        "erreur": erreur,
        "qualite_estimee": 0.0,
        "qualite_segments": [],
        "meta": {
            "modele": None,
            "device": None,
            "duree_traitement_sec": 0.0,
            "nb_segments": 0,
            "provider": None,
            **(meta_extra or {}),
        },
        "avertissements": list(avertissements or []),
    }


# ---------------------------------------------------------------------------
# Détection Whisper + FFmpeg
# ---------------------------------------------------------------------------

def _detecter_whisper() -> bool:
    try:
        import whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _detecter_ffmpeg() -> tuple[bool, Optional[str], Optional[str]]:
    """
    Détecte FFmpeg en priorisant :
      1. PATH système (utilisateur a installé FFmpeg manuellement)
      2. imageio_ffmpeg (binaire bundlé, déjà dans requirements.txt)

    Ne COPIE PLUS inutilement l'exécutable (contrairement à l'ancien code) :
    on s'assure juste que le dossier du binaire est dans PATH pour que
    subprocess / la lib Whisper trouvent `ffmpeg` ou `ffmpeg.exe`.

    Retourne : (disponible?, chemin_absolu?, version_texte?)
    """
    # Étape 1 : PATH système standard
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        version = _ffmpeg_version(ffmpeg_exe)
        return True, ffmpeg_exe, version

    # Étape 2 : imageio_ffmpeg (binaire Python bundlé)
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            # Ajouter le répertoire dans PATH pour subprocess/Whisper
            ffmpeg_dir = os.path.dirname(exe)
            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path:
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
                _logger.info("FFmpeg ajouté au PATH via imageio_ffmpeg : %s", ffmpeg_dir)

            # Sous Windows : Whisper cherche "ffmpeg.exe". imageio_ffmpeg fournit
            # un fichier avec un nom précis ; si ce n'est pas "ffmpeg.exe", on
            # crée un .cmd ou on renomme symboliquement via PATH+copie ? — NON :
            # on ajoute un shim BAT/CMD si le nom diffère, UNIQUEMENT si absent.
            if os.name == "nt":
                attendu = os.path.join(ffmpeg_dir, "ffmpeg.exe")
                if not os.path.exists(attendu) and os.path.exists(exe):
                    # Copie sécurisée : uniquement si le fichier source diffère
                    # (évite de recopier à chaque import).
                    if (
                        not os.path.exists(attendu)
                        or os.path.getsize(attendu) != os.path.getsize(exe)
                    ):
                        try:
                            shutil.copyfile(exe, attendu)
                            _logger.info(
                                "Shim ffmpeg.exe créé depuis %s",
                                os.path.basename(exe),
                            )
                        except OSError as exc:
                            _logger.warning(
                                "Impossible de créer shim ffmpeg.exe : %s", exc
                            )

            version = _ffmpeg_version(exe)
            return True, exe, version

    except ImportError:
        pass
    except Exception as exc:
        _logger.warning("Détection imageio_ffmpeg échouée : %s", exc)

    return False, None, None


def _ffmpeg_version(exe: str) -> Optional[str]:
    try:
        import subprocess
        proc = subprocess.run(
            [exe, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.splitlines()[0].strip()
    except Exception:
        pass
    return None


# Détecté à l'import, remis à jour à la demande dans diagnostiquer_environnement
WHISPER_AVAILABLE: bool = _detecter_whisper()
_FFMPEG_DETECTED: tuple[bool, Optional[str], Optional[str]] = _detecter_ffmpeg()
FFMPEG_AVAILABLE: bool = _FFMPEG_DETECTED[0]


# ---------------------------------------------------------------------------
# Whisper : singleton + lazy loading + thread-safe
# ---------------------------------------------------------------------------

_whisper_lock: threading.Lock = threading.Lock()
_whisper_model: Any = None
_whisper_langues_supportees: Optional[set[str]] = None
_whisper_charge: bool = False


def _whisper_langues_disponibles() -> set[str]:
    """
    Récupère l'ensemble des codes de langue (ISO 639-1) supportés par
    la version installée de Whisper. Nécessaire pour savoir si "mg" est
    supporté nativement ou non.
    """
    global _whisper_langues_supportees
    if _whisper_langues_supportees is not None:
        return _whisper_langues_supportees

    if not WHISPER_AVAILABLE:
        _whisper_langues_supportees = set()
        return _whisper_langues_supportees

    try:
        import whisper
        from whisper.tokenizer import LANGUAGES  # type: ignore
        if isinstance(LANGUAGES, dict):
            codes = set(LANGUAGES.keys())
        else:
            codes = set()
        _whisper_langues_supportees = set(c.lower() for c in codes)
    except Exception:
        _whisper_langues_supportees = set()
    return _whisper_langues_supportees


def _charger_whisper_singleton() -> tuple[Any, list[str]]:
    """
    Charge le modèle Whisper UNE SEULE FOIS (lazy, thread-safe).
    Retourne : (modele, liste_avertissements)
    """
    global _whisper_model, _whisper_charge

    avertissements: list[str] = []

    with _whisper_lock:
        if _whisper_model is not None and _whisper_charge:
            return _whisper_model, avertissements

        if not WHISPER_AVAILABLE:
            raise ImportError(
                "openai-whisper n'est pas installé. "
                "Exécutez : pip install openai-whisper"
            )

        import whisper

        # Validation préalable du nom du modèle
        modeles_autorises = {
            "tiny", "base", "small", "medium",
            "large", "large-v1", "large-v2", "large-v3", "large-v3-turbo",
        }
        modele_propose = WHISPER_MODEL_NAME.strip().lower()
        if modele_propose not in modeles_autorises:
            _logger.warning(
                "Modèle '%s' non reconnu, repli sur 'small'", modele_propose
            )
            avertissements.append(
                f"Modèle '{WHISPER_MODEL_NAME}' invalide, repli sur 'small'"
            )
            modele_propose = "small"

        _logger.info(
            "Chargement Whisper : modèle=%s device=%s fp16=%s",
            modele_propose, WHISPER_DEVICE, WHISPER_FP16,
        )
        t0 = time.time()

        try:
            # download_root=None → utilise ~/.cache/whisper par défaut
            _whisper_model = whisper.load_model(modele_propose)
        except Exception as exc:
            _logger.error("Échec chargement modèle Whisper : %s", exc)
            raise

        _whisper_charge = True
        delta = time.time() - t0
        _logger.info("Modèle Whisper '%s' prêt en %.1fs", modele_propose, delta)

        return _whisper_model, avertissements


def decharger_modele() -> None:
    """
    Libère explicitement le modèle Whisper de la mémoire.
    Utile si on veut changer de modèle sans redémarrer l'application FastAPI.
    """
    global _whisper_model, _whisper_charge
    with _whisper_lock:
        if _whisper_model is not None:
            try:
                del _whisper_model
            except Exception:
                pass
            _whisper_model = None
            _whisper_charge = False
            gc.collect()
            _logger.info("Modèle Whisper déchargé (mémoire libérée)")


# ---------------------------------------------------------------------------
# Utilitaires : normalisation langue, sécurité chemins, qualitométrie
# ---------------------------------------------------------------------------

def normaliser_code_langue(langue: Optional[str]) -> Optional[str]:
    """
    Normalise n'importe quel libellé / code langue vers un code ISO 639-1
    en 2 lettres minuscules. Retourne None si aucune correspondance ou None.

    Exemples :
      fr-FR → fr     malagasy → mg     English → en     français → fr
    """
    if langue is None:
        return None
    s = str(langue).strip().lower().replace("_", "-")
    return _LANGUAGE_ALIASES.get(s, None)


def _securiser_chemin_fichier(chemin_fichier: str) -> Path:
    """
    Vérifie que le chemin fourni est bien situé à l'intérieur du dossier
    `uploads/` autorisé et retourne son chemin absolu résolu.

    Formats d'entrée acceptés (tous gérés, pour compatibilité historique) :
      - Relatif avec préfixe : "uploads/monfichier.mp4"   ← format stocké en BDD
      - Relatif Windows :   "uploads\\monfichier.mp4"
      - Nom simple :      "monfichier.mp4"
      - Avec ./ :        "./uploads/monfichier.mp4"
      - Absolu :         "D:\\NJNA\\ORTM\\Backend\\uploads\\monfichier.mp4"
      - Sous-dossiers :   "uploads/miniatures/thumb.jpg"

    Cas rejetés : tout chemin qui, après résolution, n'est pas un descendant
    strict (ou égal à) _UPLOADS_BASE. Path traversal : refusé.

    Lève : ValueError avec message générique (à ne pas transmettre brut au
    frontend) si le chemin est invalide.
    """
    if not isinstance(chemin_fichier, str) or not chemin_fichier.strip():
        raise ValueError("Chemin de fichier invalide")

    brut = chemin_fichier.strip()
    base_resolue = _UPLOADS_BASE.resolve()

    # Étape 1 : normalisation séparateurs + suppression d'un éventuel
    # préfixe "uploads/" redondant (car déjà fourni par _UPLOADS_BASE).
    # Inspiré de _safe_upload_path() dans routers/medias.py.
    norm = brut.replace("\\", "/").lstrip("/").lstrip("\\")
    # Strip des préfixes redondants "uploads/" et "./uploads/" car le chemin
    # final est déjà ancré dans Backend/uploads.
    while True:
        if norm.startswith("uploads/"):
            norm = norm[len("uploads/"):]
        elif norm.startswith("./uploads/"):
            norm = norm[len("./uploads/"):]
        else:
            break

    # Étape 2 : construire le chemin final.
    #   - Si absolu : on prend tel quel (après norm des séparateurs).
    #   - Si relatif : ancrer DANS base_resolue, en conservant la hiérarchie
    #     de `norm` (on ne fait pas de filtrage brutal parts/suppression .. car
    #     .resolve() gère déjà les ../.. dans le path Windows Unix alike).
    p = Path(norm)
    if p.is_absolute():
        # Chemin absolu : on garde Path(brut) plutot que Path(norm) pour conserver
        # l'information de lecteur (C:/..., D:/...) correcte sous Windows.
        candidat = Path(brut).resolve()
    else:
        candidat = (base_resolue / norm).resolve()

    # Étape 3 : vérification finale d'inclusion.
    try:
        # Si candidat == base_resolue : refusé (c'est un dossier, pas un fichier).
        # Sinon, il faut que candidat soit un descendant de base_resolue.
        if candidat == base_resolue:
            raise ValueError("Chemin invalide pointe sur le dossier uploads")
        try:
            candidat.relative_to(base_resolue)
        except ValueError as exc:
            raise ValueError(
                "Acces refuse : chemin hors du dossier autorise"
            ) from exc
    except ValueError:
        raise

    return candidat


def _estimer_qualite_segment(seg: dict[str, Any]) -> float:
    """
    Combine avg_logprob, no_speech_prob et compression_ratio en une
    estimation heuristique de qualité, ramenée sur [0, 1].

    RAPPEL : ce n'est PAS une probabilité calibrée.
    """
    try:
        # avg_logprob : log-probabilité moyenne des tokens (négatif, 0 = parfait)
        # Plage typique : [ -5.0 (mauvais) , -0.1 (excellent) ]
        logprob = float(seg.get("avg_logprob", -5.0))
        # Ramener vers [0,1] : meilleur quand logprob proche de 0
        if logprob >= 0.0:
            score_log = 1.0
        elif logprob <= -5.0:
            score_log = 0.0
        else:
            score_log = 1.0 + logprob / 5.0  # linéaire

        # no_speech_prob : P(segment = non-parole) → pénaliser si élevé
        nospeech = float(seg.get("no_speech_prob", 0.0))
        score_nsp = 1.0 - min(max(nospeech, 0.0), 1.0)

        # compression_ratio : Whisper interne (2-5 typique, bizarre si <1 ou >10)
        cr = float(seg.get("compression_ratio", 3.0))
        if 2.0 <= cr <= 6.0:
            score_cr = 1.0
        elif 1.0 <= cr < 2.0:
            score_cr = 0.7 + 0.3 * (cr - 1.0)  # 0.7 → 1.0
        elif 6.0 < cr <= 10.0:
            score_cr = 1.0 - 0.5 * (cr - 6.0) / 4.0  # 1.0 → 0.5
        else:
            score_cr = 0.2

        # Pondération finale : avg_logprob domine
        qualite = (0.55 * score_log) + (0.25 * score_nsp) + (0.20 * score_cr)
        return max(0.0, min(1.0, round(qualite, 3)))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Provider par défaut : OpenAI Whisper (openai-whisper officiel)
# ---------------------------------------------------------------------------

def _whisper_transcrire_interne(
    chemin_fichier: str,
    langue_whisper: Optional[str],
    *,
    job_id: Optional[str] = None,
    progression_callback: Optional["STTProgressionCallback"] = None,
) -> dict[str, Any]:
    """
    Appelle Whisper.model.transcribe avec le bon set d'options CPU.
    Toute la configuration "perf" est centralisée ici.
    Si job_id + callback sont fournis, on met à jour la progression
    en tirant parti de `verbose=True` avec un wrapper ou via une estimation
    basée sur la position de fin du dernier segment traité.
    """
    modele, _ = _charger_whisper_singleton()

    kwargs: dict[str, Any] = {
        "language": langue_whisper,
        "task": "transcribe",
        "fp16": WHISPER_FP16,
        "verbose": False,
        "temperature": 0.0,
        "best_of": 1,
        "beam_size": None,
        "patience": None,
        "condition_on_previous_text": True,
        "initial_prompt": None,
    }

    mg_natif = "mg" in _whisper_langues_disponibles()
    if langue_whisper == "mg" and not mg_natif:
        kwargs["language"] = None

    # Estimation de la durée totale audio (pour calcul du pourcentage).
    duree_total_estimee_sec: float = 0.0
    try:
        import subprocess as _sp
        _cmd = [
            shutil.which("ffmpeg") or "ffmpeg",
            "-i", str(chemin_fichier),
            "-show_entries", "format=duration",
            "-v", "quiet",
            "-of", "csv=p=0",
        ]
        _pp = _sp.run(_cmd, capture_output=True, text=True, timeout=15)
        if _pp.returncode == 0 and _pp.stdout.strip():
            duree_total_estimee_sec = max(0.0, float(_pp.stdout.strip()))
    except Exception:  # noqa: BLE001
        duree_total_estimee_sec = 0.0

    # Si on a une estimation et un job_id, on initialise l'étape AUDIO.
    if job_id is not None:
        mettre_a_jour_progression(
            job_id,
            etape=STTEtape.PREPARATION_AUDIO,
            pourcentage=5,
            duree_audio_totale_estimee_sec=duree_total_estimee_sec,
            segments_total_estime=max(1, int(duree_total_estimee_sec / 30)) if duree_total_estimee_sec > 0 else 1,
            message=(
                f"Préparation de l'audio… (durée estimée ~{int(duree_total_estimee_sec)}s)"
                if duree_total_estimee_sec > 0
                else "Préparation de l'audio…"
            ),
        )
        if progression_callback is not None:
            try:
                etat = obtenir_progression(job_id)
                if etat is not None:
                    progression_callback(job_id, etat)
            except Exception:  # noqa: BLE001
                pass

    # Whisper n'expose pas directement de callback segment-par-segment avec
    # verbose=False. On utilise donc deux couches :
    #   1. Avant transcribe → 5%  (PREPARATION_AUDIO)
    #   2. On passe condition_on_previous_text=True, et on estime l'avancement
    #      global en utilisant un thread de monitoring basé sur l'horloge
    #      (temps écoulé vs estimation heuristique basée sur taille fichier).
    #   3. Une fois transcribe terminé → 90%
    #   4. Post-traitement → 95-100%.
    # Pour un modèle small sur Core i3, le ratio processing/duration est ~8x
    # (heuristique). On ajuste en fonction de la taille/durée réelle.

    if job_id is not None:
        mettre_a_jour_progression(
            job_id,
            etape=STTEtape.TRANSCRIPTION_EN_COURS,
            pourcentage=10,
            message="Décodage Whisper en cours…",
        )
        if progression_callback is not None:
            try:
                etat = obtenir_progression(job_id)
                if etat is not None:
                    progression_callback(job_id, etat)
            except Exception:  # noqa: BLE001
                pass

    # ── Thread d'avancement heuristique (progress bar "vivante") ─────────
    _avancement_thread: Optional[threading.Thread] = None
    _stop_avancement = threading.Event()
    _annule_local = False

    if job_id is not None and duree_total_estimee_sec > 0:
        ratio_estime = float(os.getenv("WHISPER_RATIO_ESTIME", "12.0"))
        temps_total_estime_sec = max(30.0, duree_total_estimee_sec * ratio_estime)
        t0_local = time.perf_counter()

        def _fmt_duree(sec: float) -> str:
            sec = max(0, int(sec))
            h, rem = divmod(sec, 3600)
            m, s = divmod(rem, 60)
            if h > 0:
                return f"{h}h{m:02d}min"
            if m > 0:
                return f"{m}min{s:02d}s"
            return f"{s}s"

        def _sous_etape_audio(ratio: float) -> str:
            if ratio < 0.15:
                return "Extraction des caractéristiques audio…"
            if ratio < 0.35:
                return "Décodage phonétique (premier tiers)…"
            if ratio < 0.6:
                return "Décodage linguistique (deuxième tiers)…"
            if ratio < 0.85:
                return "Assemblage des segments (dernier tiers)…"
            return "Finalisation du décodage…"

        def _avancement_heuristique() -> None:
            nonlocal _annule_local
            dernier_pct_envoye = -1
            while not _stop_avancement.is_set():
                if est_annule(job_id):
                    _annule_local = True
                    _stop_avancement.set()
                    break
                elapsed = time.perf_counter() - t0_local
                ratio = min(1.0, elapsed / temps_total_estime_sec)
                pct = 10 + int(ratio * 75)
                courant = obtenir_progression(job_id)
                if courant is None:
                    break
                if pct > dernier_pct_envoye and pct > courant["pourcentage"] and not est_annule(job_id):
                    duree_traitee = ratio * duree_total_estimee_sec
                    temps_restant = max(0.0, temps_total_estime_sec - elapsed)
                    audio_traitee_s = int(duree_traitee)
                    audio_totale_s = int(duree_total_estimee_sec)
                    vitesse = duree_traitee / max(0.1, elapsed)
                    sous_etape = _sous_etape_audio(ratio)

                    msg_parts = [
                        f"Transcription… {pct}%",
                        f"audio {audio_traitee_s}s / {audio_totale_s}s",
                    ]
                    if temps_restant > 0:
                        msg_parts.append(f"~{_fmt_duree(temps_restant)} restant")
                    if vitesse > 0:
                        msg_parts.append(f"vitesse x{vitesse:.1f}")

                    mettre_a_jour_progression(
                        job_id,
                        pourcentage=pct,
                        etape=STTEtape.TRANSCRIPTION_EN_COURS,
                        sous_etape=sous_etape,
                        message=" — ".join(msg_parts),
                        duree_audio_traitee_sec=round(duree_traitee, 1),
                    )
                    dernier_pct_envoye = pct
                    if progression_callback is not None:
                        try:
                            etat = obtenir_progression(job_id)
                            if etat is not None:
                                progression_callback(job_id, etat)
                        except Exception:  # noqa: BLE001
                            pass
                if _stop_avancement.wait(timeout=1.0):
                    break

        _avancement_thread = threading.Thread(target=_avancement_heuristique, daemon=True)
        _avancement_thread.start()

    _whisper_result: Optional[dict[str, Any]] = None
    _whisper_exc: Optional[BaseException] = None
    _whisper_cancelled = False

    def _whisper_worker() -> None:
        nonlocal _whisper_result, _whisper_exc
        try:
            _whisper_result = modele.transcribe(chemin_fichier, **kwargs)
        except BaseException as _e:  # noqa: BLE001
            _whisper_exc = _e

    try:
        if job_id is not None and duree_total_estimee_sec > 0:
            th = threading.Thread(target=_whisper_worker, daemon=True)
            th.start()
            while th.is_alive():
                if est_annule(job_id):
                    _whisper_cancelled = True
                    break
                th.join(timeout=0.7)
        else:
            _whisper_result = modele.transcribe(chemin_fichier, **kwargs)
    finally:
        if _avancement_thread is not None:
            _stop_avancement.set()
            try:
                _avancement_thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass

    if _whisper_cancelled and job_id is not None:
        mettre_a_jour_progression(
            job_id,
            etape=STTEtape.ANNULEE,
            pourcentage=100,
            message="Transcription annulée par l'utilisateur.",
        )
        if progression_callback is not None:
            try:
                etat = obtenir_progression(job_id)
                if etat is not None:
                    progression_callback(job_id, etat)
            except Exception:  # noqa: BLE001
                pass
        return {"segments": [], "text": "", "language": langue_whisper}

    if _whisper_exc is not None:
        raise _whisper_exc
    if _whisper_result is None:
        raise RuntimeError("Transcription interrompue sans résultat.")
    resultat = _whisper_result

    if est_annule(job_id) and job_id is not None:
        mettre_a_jour_progression(
            job_id,
            etape=STTEtape.ANNULEE,
            pourcentage=100,
            message="Transcription annulée par l'utilisateur.",
        )
        return {"segments": [], "text": "", "language": langue_whisper}

    # Après transcription, on se base sur les segments réels.
    if job_id is not None:
        segments: list[dict[str, Any]] = list(resultat.get("segments") or [])
        if segments:
            dernier_fin = max(float(s.get("end", 0.0)) for s in segments)
            duree_traitee = max(0.0, dernier_fin)
            nb_seg = len(segments)
            mettre_a_jour_progression(
                job_id,
                pourcentage=90,
                segments_traites=nb_seg,
                segments_total_estime=max(nb_seg, 1),
                duree_audio_traitee_sec=round(duree_traitee, 1),
                message="Post-traitement… (formatage, qualitométrie)",
                etape=STTEtape.POST_TRAITEMENT,
            )
            if progression_callback is not None:
                try:
                    etat = obtenir_progression(job_id)
                    if etat is not None:
                        progression_callback(job_id, etat)
                except Exception:  # noqa: BLE001
                    pass

    return resultat


def _construire_provider_whisper() -> STTProvider:
    return STTProvider(
        nom="openai-whisper",
        transcrire=_whisper_transcrire_interne,
        langues_natives=_whisper_langues_disponibles(),
        meta={"version": _whisper_version_safe()},
    )


def _whisper_version_safe() -> Optional[str]:
    try:
        import whisper  # type: ignore
        return getattr(whisper, "__version__", None) or "inconnu"
    except Exception:
        return None


# Provider actif — abstraction pour future substitution (modèle Malagasy dédié)
_PROVIDER_MAP: dict[str, Callable[[], STTProvider]] = {
    "openai-whisper": _construire_provider_whisper,
}


def _stt_provider() -> STTProvider:
    nom_default = "openai-whisper"
    factory = _PROVIDER_MAP.get(nom_default, _construire_provider_whisper)
    return factory()


# ---------------------------------------------------------------------------
# API PUBLIQUE PRINCIPALE — fonctions exportées vers FastAPI
# ---------------------------------------------------------------------------
def _format_time_vtt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def _format_time_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def generer_vtt(segments: list[STTSegment]) -> str:
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(segments):
        start = _format_time_vtt(seg.get("debut", 0))
        end = _format_time_vtt(seg.get("fin", 0))
        text = seg.get("texte", "").strip()
        lines.append(f"{i + 1}")
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)

def generer_srt(segments: list[STTSegment]) -> str:
    lines = []
    for i, seg in enumerate(segments):
        start = _format_time_srt(seg.get("debut", 0))
        end = _format_time_srt(seg.get("fin", 0))
        text = seg.get("texte", "").strip()
        lines.append(f"{i + 1}")
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)

def transcrire_fichier(
    chemin_fichier: str,
    langue: Optional[str] = None,
    *,
    job_id: Optional[str] = None,
    progression_callback: Optional["STTProgressionCallback"] = None,
) -> STTResult:
    """
    Transcrit un fichier audio ou vidéo en texte.

    Args:
        chemin_fichier: Chemin absolu OU relatif vers le fichier média.
            Les chemins relatifs sont interprétés par rapport à Backend/uploads/.
            Toute tentative de sortir de uploads/ est rejetée (sécurité).
        langue: Code de langue ISO 639-1 (ex: 'fr', 'en', 'mg') OU libellé
            ('français', 'malagasy', 'english').
            None → auto-détection Whisper.
        job_id: Identifiant optionnel pour lier le job à un état de progression.
        progression_callback: Callback optionnel appelé à chaque mise à jour.

    Returns:
        STTResult : dictionnaire typé avec texte, langue, segments, meta, etc.
    """
    # Si job_id fourni mais pas d'initialisation externe, initialiser ici.
    if job_id is not None and obtenir_progression(job_id) is None:
        initialiser_progression(job_id)

    t_debut = time.perf_counter()
    avertissements: list[str] = []
    meta_extra: dict[str, Any] = {
        "modele": WHISPER_MODEL_NAME,
        "device": WHISPER_DEVICE,
        "fp16": WHISPER_FP16,
        "provider": None,
        "fichier": None,
        "taille_octets": None,
        "langue_demandee": None,
        "langue_detectee": None,
        "mg_supporte_nativement": False,
    }

    # -- Étape 0 : langue demandée + avertissements sur support natif
    langue_demandee_norm: Optional[str] = normaliser_code_langue(langue)
    if langue is not None and langue_demandee_norm is None:
        avertissements.append(
            f"Langue '{langue}' non reconnue, basculement en auto-détection."
        )
    meta_extra["langue_demandee"] = langue_demandee_norm

    langues_connues_privees = _whisper_langues_disponibles()
    mg_natif = "mg" in langues_connues_privees
    meta_extra["mg_supporte_nativement"] = mg_natif
    if langue_demandee_norm == "mg" and not mg_natif:
        avertissements.append(
            "Langue Malagasy (mg) non supportée nativement par la version "
            "installée de Whisper. Auto-détection activée : la qualité de "
            "transcription n'est pas garantie."
        )

    # -- Étape 1 : Prérequis logiques
    if not WHISPER_AVAILABLE:
        return _construire_resultat_vide(
            succes=False,
            erreur=(
                "Module Whisper non installé. "
                "Exécutez : pip install openai-whisper"
            ),
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )

    if not FFMPEG_AVAILABLE:
        return _construire_resultat_vide(
            succes=False,
            erreur=(
                "FFmpeg non disponible. Vérifiez l'installation de FFmpeg "
                "ou exécutez : pip install imageio-ffmpeg"
            ),
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )

    # -- Étape 2 : Sécurité + validation du chemin et du fichier
    try:
        chemin_valide = _securiser_chemin_fichier(chemin_fichier)
    except ValueError as exc:
        _logger.warning("Chemin rejeté : %s (fichier=%s)", exc, chemin_fichier)
        return _construire_resultat_vide(
            succes=False,
            erreur="Fichier introuvable ou accès refusé.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )

    if not chemin_valide.is_file():
        _logger.info("Fichier introuvable : %s", chemin_valide)
        return _construire_resultat_vide(
            succes=False,
            erreur="Fichier introuvable ou accès refusé.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra={
                **meta_extra,
                "fichier": chemin_valide.name,
            },
            avertissements=avertissements,
        )

    # Extension supportée ?
    ext = chemin_valide.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return _construire_resultat_vide(
            succes=False,
            erreur=f"Format de fichier non supporté : {ext or 'sans extension'}",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra={
                **meta_extra,
                "fichier": chemin_valide.name,
                "extension": ext,
            },
            avertissements=avertissements,
        )

    # Taille ?
    try:
        taille = chemin_valide.stat().st_size
    except OSError as exc:
        _logger.warning("stat() échoué sur %s : %s", chemin_valide, exc)
        return _construire_resultat_vide(
            succes=False,
            erreur="Fichier illisible (erreur d'accès disque).",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra={**meta_extra, "fichier": chemin_valide.name},
            avertissements=avertissements,
        )

    if taille > MAX_FILE_SIZE_MB * 1024 * 1024:
        return _construire_resultat_vide(
            succes=False,
            erreur=(
                f"Fichier trop volumineux (> {MAX_FILE_SIZE_MB} Mo). "
                "Veuillez utiliser un fichier plus court ou compressé."
            ),
            langue_retour=langue_demandee_norm or "fr",
            meta_extra={
                **meta_extra,
                "fichier": chemin_valide.name,
                "taille_octets": taille,
            },
            avertissements=avertissements,
        )

    meta_extra["fichier"] = chemin_valide.name
    meta_extra["taille_octets"] = taille
    meta_extra["extension"] = ext

    _logger.info(
        "Début transcription : fichier=%s langue=%s taille=%.1fMo modèle=%s",
        chemin_valide.name,
        langue_demandee_norm or "auto",
        taille / (1024 * 1024),
        WHISPER_MODEL_NAME,
    )

    # -- Étape 3 : Transcription effective avec timeout
    provider = _stt_provider()
    meta_extra["provider"] = provider.nom
    meta_extra["mg_supporte_nativement"] = "mg" in provider.langues_natives

    # Déterminer la langue qu'on envoie au provider :
    # - si l'utilisateur a demandé explicitement une langue, l'envoyer ;
    # - si c'est "mg" et non natif → None pour laisser Whisper auto-détecter,
    #   mais on garde "mg" pour le champ `langue` de la réponse.
    langue_pour_provider = langue_demandee_norm
    if (
        langue_pour_provider == "mg"
        and "mg" not in provider.langues_natives
    ):
        langue_pour_provider = None

    try:
        # Boucle de timeout maison : encapsuler l'appel dans un thread
        # join(timeout) pour interrompre proprement si ça traîne.
        resultat_brut: Optional[dict[str, Any]] = None
        exc_interne: Optional[BaseException] = None

        def _worker() -> None:
            nonlocal resultat_brut, exc_interne
            try:
                resultat_brut = provider.transcrire(
                    str(chemin_valide),
                    langue_pour_provider,
                    job_id=job_id,
                    progression_callback=progression_callback,
                )
            except BaseException as _e:  # noqa: BLE001
                exc_interne = _e

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join(timeout=WHISPER_TIMEOUT_SEC)

        if thread.is_alive():
            if job_id is not None:
                mettre_a_jour_progression(
                    job_id,
                    etape=STTEtape.ECHEC,
                    pourcentage=100,
                    message=f"Interrompu après {WHISPER_TIMEOUT_SEC}s (délai maximum).",
                )
            gc.collect()
            raise TimeoutError(
                f"Transcription interrompue après {WHISPER_TIMEOUT_SEC}s."
            )

        if exc_interne is not None:
            raise exc_interne
        if resultat_brut is None:
            raise RuntimeError("Transcription sans résultat (valeur None).")

    # -- Gestion granulée des erreurs
    except ImportError:
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Module Whisper non disponible.",
            )
        return _construire_resultat_vide(
            succes=False,
            erreur="Module Whisper non disponible lors de l'exécution.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )
    except TimeoutError as exc:
        _logger.warning("Timeout transcription : %s", exc)
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Délai maximum dépassé — transcription interrompue.",
            )
        return _construire_resultat_vide(
            succes=False,
            erreur="Transcription interrompue : durée maximale dépassée.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )
    except MemoryError:
        _logger.error(
            "Mémoire insuffisante pendant transcription (modèle=%s)",
            WHISPER_MODEL_NAME,
        )
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Mémoire vive insuffisante — essayer un modèle plus léger.",
            )
        gc.collect()
        return _construire_resultat_vide(
            succes=False,
            erreur=(
                "Mémoire vive insuffisante pour traiter ce fichier. "
                "Essayez un modèle Whisper plus léger (ex: tiny ou base)."
            ),
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )
    except FileNotFoundError:
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Fichier introuvable.",
            )
        return _construire_resultat_vide(
            succes=False,
            erreur="Fichier introuvable ou accès refusé.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )
    except RuntimeError as exc:
        msg = str(exc)
        if "ffmpeg" in msg.lower():
            if job_id is not None:
                mettre_a_jour_progression(
                    job_id, etape=STTEtape.ECHEC, pourcentage=100,
                    message="Erreur FFmpeg : fichier corrompu ou illisible.",
                )
            return _construire_resultat_vide(
                succes=False,
                erreur=(
                    "Erreur FFmpeg : impossible d'extraire l'audio. "
                    "Vérifiez que le fichier n'est pas corrompu."
                ),
                langue_retour=langue_demandee_norm or "fr",
                meta_extra=meta_extra,
                avertissements=avertissements,
            )
        _logger.error("Erreur runtime STT : %s", msg)
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Erreur interne lors de la transcription.",
            )
        return _construire_resultat_vide(
            succes=False,
            erreur="Erreur interne lors de la transcription.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )
    except Exception as exc:  # noqa: BLE001
        # Erreur générique : on loggue mais on ne transmet pas le détail au frontend
        _logger.exception("Erreur inattendue STT")
        if job_id is not None:
            mettre_a_jour_progression(
                job_id, etape=STTEtape.ECHEC, pourcentage=100,
                message="Erreur inattendue.",
            )
        return _construire_resultat_vide(
            succes=False,
            erreur="Erreur inattendue lors de la transcription.",
            langue_retour=langue_demandee_norm or "fr",
            meta_extra=meta_extra,
            avertissements=avertissements,
        )

    # -- Étape 4 : Post-traitement + construction du résultat final
    segments_bruts: list[dict[str, Any]] = list(resultat_brut.get("segments") or [])
    texte_complet: str = str(resultat_brut.get("text") or "").strip()
    langue_detectee_whisper: Optional[str] = resultat_brut.get("language")
    if isinstance(langue_detectee_whisper, str):
        langue_detectee_whisper = langue_detectee_whisper.lower()
    else:
        langue_detectee_whisper = None

    meta_extra["langue_detectee"] = langue_detectee_whisper

    # Règle de restitution de la langue :
    # - Si l'utilisateur a EXPLICITEMENT fourni une langue (mg, fr, en, ...),
    #   on restitue CETTE langue dans le champ `langue` (transparence).
    # - Sinon on prend celle détectée par Whisper.
    langue_reponse: str
    if langue_demandee_norm is not None:
        langue_reponse = langue_demandee_norm
    else:
        langue_reponse = langue_detectee_whisper or "fr"

    # Segments formatés + qualités par segment
    segments_sortie: list[STTSegment] = []
    qualites: list[float] = []
    for seg in segments_bruts:
        try:
            debut = round(float(seg.get("start", 0.0)), 2)
            fin = round(float(seg.get("end", 0.0)), 2)
            texte = str(seg.get("text", "")).strip()
        except (TypeError, ValueError):
            continue
        if fin < debut:
            fin = debut  # robustesse
        segments_sortie.append(STTSegment(debut=debut, fin=fin, texte=texte))
        qualites.append(_estimer_qualite_segment(seg))

    # Qualité globale (moyenne pondérée par la durée des segments)
    qualite_globale: float
    if segments_sortie and qualites:
        durees = [
            max(0.0, s["fin"] - s["debut"]) for s in segments_sortie
        ]
        somme_duree = sum(durees)
        if somme_duree > 0:
            qualite_globale = round(
                sum(q * d for q, d in zip(qualites, durees)) / somme_duree,
                3,
            )
        else:
            qualite_globale = round(sum(qualites) / len(qualites), 3)
    else:
        qualite_globale = 0.0

    duree = time.perf_counter() - t_debut
    meta_extra["duree_traitement_sec"] = round(duree, 2)
    meta_extra["nb_segments"] = len(segments_sortie)

    if job_id is not None:
        mettre_a_jour_progression(
            job_id,
            pourcentage=95,
            etape=STTEtape.POST_TRAITEMENT,
            message="Finalisation… (construction segments + qualitometrie)",
            segments_traites=len(segments_sortie),
            segments_total_estime=max(len(segments_sortie), 1),
        )

    _logger.info(
        "Fin transcription : fichier=%s langue=%s duree=%.1fs segments=%d "
        "qualite≈%.2f",
        chemin_valide.name,
        langue_reponse,
        duree,
        len(segments_sortie),
        qualite_globale,
    )

    resultat = STTResult(
        texte=texte_complet,
        langue=langue_reponse,
        # Compatibilité historique : on garde `confiance` (même valeur que qualite_estimee)
        confiance=qualite_globale,
        segments=segments_sortie,
        succes=True,
        erreur=None,
        qualite_estimee=qualite_globale,
        qualite_segments=qualites,
        meta=meta_extra,
        avertissements=avertissements,
    )

    if job_id is not None:
        mettre_a_jour_progression(
            job_id,
            pourcentage=100,
            etape=STTEtape.TERMINEE,
            message=f"Transcription terminée — {len(segments_sortie)} segments, qualité≈{qualite_globale:.0%}",
            segments_traites=len(segments_sortie),
            segments_total_estime=max(len(segments_sortie), 1),
        )
        if progression_callback is not None:
            try:
                etat = obtenir_progression(job_id)
                if etat is not None:
                    progression_callback(job_id, etat)
            except Exception:  # noqa: BLE001
                pass

    return resultat


# ---------------------------------------------------------------------------
# API PUBLIQUE — Diagnostic & introspection
# ---------------------------------------------------------------------------

def diagnostiquer_environnement() -> STTDiagnostic:
    """
    Retourne un snapshot complet de l'environnement STT. Utile pour :
      - endpoint FastAPI /analyses/stt/statut amélioré
      - debug : comprendre pourquoi la transcription échoue
      - diagnostic DevOps avant mise en production
    """
    # Redétecter FFmpeg au cas où l'utilisateur l'installerait à chaud
    ffmpeg_ok, ffmpeg_chemin, ffmpeg_version = _detecter_ffmpeg()

    # Mémoire estimée disponible (best effort)
    mem_gb: Optional[float] = None
    try:
        import psutil  # type: ignore
        mem_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        pass

    return STTDiagnostic(
        whisper_disponible=WHISPER_AVAILABLE,
        whisper_version=_whisper_version_safe(),
        modele=WHISPER_MODEL_NAME,
        modele_charge=_whisper_charge,
        device=WHISPER_DEVICE,
        fp16_autorise=WHISPER_FP16,
        ffmpeg_disponible=ffmpeg_ok,
        ffmpeg_chemin=ffmpeg_chemin,
        ffmpeg_version=ffmpeg_version,
        uploads_base=str(_UPLOADS_BASE),
        uploads_base_existe=_UPLOADS_BASE.is_dir(),
        max_file_size_mb=MAX_FILE_SIZE_MB,
        timeout_sec=WHISPER_TIMEOUT_SEC,
        mg_supporte_nativement="mg" in _whisper_langues_disponibles(),
        memoire_utilisable_estimee_gb=mem_gb,
    )


# ---------------------------------------------------------------------------
# API PUBLIQUE — Petit testeur rapide (utile pour debug interactif)
# ---------------------------------------------------------------------------

def tester_stt_rapide(
    chemin_fichier: str,
    langue: Optional[str] = None,
    *,
    afficher_segments: bool = False,
) -> None:
    """
    Affiche dans la console un rapport rapide de transcription.
    Usage : dans un shell Python interactif ou un script.
    """
    print("\n" + "=" * 72)
    print(" DIAGNOSTIC ENVIRONNEMENT STT")
    print("=" * 72)
    diag = diagnostiquer_environnement()
    for cle, val in diag.items():
        print(f"  {cle:<32s} : {val}")

    print("\n" + "=" * 72)
    print(f" TRANSCRIPTION : {chemin_fichier} (langue={langue!r})")
    print("=" * 72)
    res = transcrire_fichier(chemin_fichier, langue=langue)
    print(f"  succes      : {res['succes']}")
    print(f"  erreur      : {res['erreur']}")
    print(f"  langue      : {res['langue']}")
    print(f"  qualite≈    : {res.get('qualite_estimee', 'N/A')}")
    print(f"  confiance≈  : {res['confiance']}  (alias compatibilité)")
    print(f"  segments    : {len(res['segments'])}")
    meta = res.get("meta", {})
    print(f"  duree       : {meta.get('duree_traitement_sec', 'N/A')} s")
    for avert in res.get("avertissements", []):
        print(f"  ! avert.    : {avert}")
    if res["texte"]:
        extrait = res["texte"][:500]
        print("\n--- EXTRAIT TRANSCRIPTION (500 car) ---")
        print(extrait)
        if len(res["texte"]) > 500:
            print(f"... [{len(res['texte'])} caractères au total]")
    if afficher_segments and res["segments"]:
        print("\n--- SEGMENTS (10 premiers) ---")
        for i, seg in enumerate(res["segments"][:10]):
            q = (res.get("qualite_segments") or [0.0] * len(res["segments"]))[i]
            print(
                f"  #{i:02d}  [{seg['debut']:>6.2f}s → {seg['fin']:>6.2f}s] "
                f"q≈{q:.2f}  {seg['texte'][:90]}"
            )
    print()


# ---------------------------------------------------------------------------
# Compatibilité ascendante — symboles que l'ancien code importait
# ---------------------------------------------------------------------------

__all__ = [
    "WHISPER_AVAILABLE",
    "FFMPEG_AVAILABLE",
    "WHISPER_MODEL_NAME",
    "WHISPER_DEVICE",
    "WHISPER_FP16",
    "SUPPORTED_EXTENSIONS",
    "STTSegment",
    "STTResult",
    "STTDiagnostic",
    "STTEtape",
    "STTProgression",
    "STTProgressionCallback",
    "transcrire_fichier",
    "diagnostiquer_environnement",
    "tester_stt_rapide",
    "normaliser_code_langue",
    "decharger_modele",
    "initialiser_progression",
    "mettre_a_jour_progression",
    "obtenir_progression",
    "nettoyer_progression",
]
