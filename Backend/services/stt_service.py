"""
Service Speech-to-Text (STT) pour l'ORTM.
Extrait l'audio des fichiers vidéo/audio et produit une transcription textuelle.
Utilise faster-whisper si disponible, sinon openai-whisper en repli.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}

_whisper_model = None


def _ffmpeg_disponible() -> bool:
    return shutil.which("ffmpeg") is not None


def _extraire_audio(fichier_source: str, sortie_wav: str) -> bool:
    """Extrait ou convertit l'audio en WAV mono 16 kHz via ffmpeg."""
    if not _ffmpeg_disponible():
        return False
    cmd = [
        "ffmpeg", "-y", "-i", fichier_source,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        sortie_wav,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return result.returncode == 0 and os.path.exists(sortie_wav)
    except (subprocess.TimeoutExpired, OSError):
        return False


def _charger_whisper():
    """Charge le modèle Whisper (lazy, singleton)."""
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    model_size = os.getenv("WHISPER_MODEL", "base")

    try:
        from faster_whisper import WhisperModel
        device = os.getenv("WHISPER_DEVICE", "cpu")
        compute_type = "int8" if device == "cpu" else "float16"
        _whisper_model = ("faster", WhisperModel(model_size, device=device, compute_type=compute_type))
        return _whisper_model
    except ImportError:
        pass

    try:
        import whisper
        _whisper_model = ("openai", whisper.load_model(model_size))
        return _whisper_model
    except ImportError:
        return None


def _transcrire_fichier_audio(chemin_audio: str) -> str:
    """Transcrit un fichier audio WAV/MP3 avec Whisper."""
    modele = _charger_whisper()
    if modele is None:
        return ""

    kind, model = modele
    langues = os.getenv("WHISPER_LANG", "fr").split(",")

    if kind == "faster":
        segments, _ = model.transcribe(
            chemin_audio,
            language=langues[0] if langues else None,
            beam_size=5,
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    result = model.transcribe(chemin_audio, language=langues[0] if langues else None)
    return (result.get("text") or "").strip()


def transcrire_media(chemin_fichier: str, type_media: str) -> dict:
    """
    Transcrit un média audio ou vidéo.
    Retourne { transcription, source, erreur }.
    """
    if not chemin_fichier or not os.path.exists(chemin_fichier):
        return {
            "transcription": "",
            "source": "none",
            "erreur": "Fichier introuvable.",
        }

    ext = Path(chemin_fichier).suffix.lower()
    type_upper = (type_media or "").upper()

    if type_upper not in ("VIDEO", "AUDIO") and ext not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        return {
            "transcription": "",
            "source": "skipped",
            "erreur": None,
        }

    if _charger_whisper() is None:
        return {
            "transcription": "",
            "source": "unavailable",
            "erreur": "Whisper non installé. Installez faster-whisper ou openai-whisper.",
        }

    with tempfile.TemporaryDirectory() as tmp:
        if ext in AUDIO_EXTENSIONS:
            chemin_audio = chemin_fichier
        else:
            chemin_audio = os.path.join(tmp, "audio.wav")
            if not _extraire_audio(chemin_fichier, chemin_audio):
                if not _ffmpeg_disponible():
                    return {
                        "transcription": "",
                        "source": "unavailable",
                        "erreur": "ffmpeg requis pour extraire l'audio des vidéos.",
                    }
                return {
                    "transcription": "",
                    "source": "error",
                    "erreur": "Impossible d'extraire l'audio du fichier vidéo.",
                }

        try:
            texte = _transcrire_fichier_audio(chemin_audio)
            if not texte:
                return {
                    "transcription": "",
                    "source": "whisper",
                    "erreur": "Aucune parole détectée dans le fichier.",
                }
            return {
                "transcription": texte,
                "source": "whisper",
                "erreur": None,
            }
        except Exception as exc:
            return {
                "transcription": "",
                "source": "error",
                "erreur": f"Erreur STT : {exc}",
            }
