"""
Service de génération et de gestion automatique de miniatures (thumbnails) pour les médias vidéo et photo de Mada-DAM ORTM.
Utilise OpenCV pour extraire des images représentatives haute qualité à des timestamps précis.
"""

import os
import re
import time
import unicodedata
from typing import Optional, List
from PIL import Image

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

THUMBNAILS_DIR = "uploads/miniatures"
os.makedirs(THUMBNAILS_DIR, exist_ok=True)


def _sanitize_nom(nom: str) -> str:
    """Nettoie un nom de fichier pour éviter les problèmes d'encodage et de caractères."""
    if not nom:
        return "media"
    n = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode("ascii")
    n = re.sub(r"[^\w\-\.]", "_", n, flags=re.UNICODE)
    n = re.sub(r"_+", "_", n).strip("_")
    return n or "media"


def extraire_miniature_video(
    chemin_video: str,
    timestamp_sec: float = 1.0,
    largeur_max: int = 1280,
    qualite_jpg: int = 85,
) -> Optional[str]:
    """
    Extrait une image clé d'une vidéo à un instant précis (timestamp_sec).
    Sauvegarde la miniature dans uploads/miniatures et retourne son chemin relatif.
    """
    if not CV2_AVAILABLE:
        print("[THUMBNAIL] OpenCV n'est pas disponible pour l'extraction de miniature.")
        return None

    if not os.path.exists(chemin_video):
        print(f"[THUMBNAIL] Fichier vidéo introuvable : {chemin_video}")
        return None

    try:
        cap = cv2.VideoCapture(chemin_video)
        if not cap.isOpened():
            print(f"[THUMBNAIL] Impossible d'ouvrir la vidéo : {chemin_video}")
            return None

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duree_sec = total_frames / fps if total_frames > 0 else 0

        cible_sec = timestamp_sec
        if duree_sec > 0 and cible_sec >= duree_sec:
            cible_sec = max(0.5, duree_sec * 0.1)

        frame_index = int(cible_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        succes, frame = cap.read()
        if not succes or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            succes, frame = cap.read()
            if not succes or frame is None:
                # Tentative de parcours jusqu'à trouver une frame valide
                for _ in range(min(30, max(1, int(fps)))):
                    succes, frame = cap.read()
                    if succes and frame is not None:
                        break

        cap.release()

        if not succes or frame is None:
            print(f"[THUMBNAIL] Échec de lecture de la frame vidéo (aucune frame valide).")
            return None

        h, w = frame.shape[:2]
        if w > largeur_max:
            new_w = largeur_max
            new_h = int(h * (largeur_max / w))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        base_nom = _sanitize_nom(os.path.splitext(os.path.basename(chemin_video))[0])
        nom_sortie = f"thumb_{base_nom}_{time.time_ns()}.jpg"
        chemin_sortie = os.path.join(THUMBNAILS_DIR, nom_sortie)

        ok = cv2.imwrite(
            chemin_sortie,
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), qualite_jpg],
        )
        if not ok or not os.path.exists(chemin_sortie):
            print(f"[THUMBNAIL] Échec lors de l'écriture du fichier sur le disque.")
            return None

        return chemin_sortie.replace("\\", "/")
    except Exception as e:
        print(f"[THUMBNAIL] Erreur extraction miniature : {e}")
        return None


def extraire_multiples_miniatures(
    chemin_video: str,
    nb_frames: int = 4,
) -> List[str]:
    """
    Extrait plusieurs miniatures à différents moments de la vidéo (ex: 15%, 35%, 60%, 85%)
    permettant à l'utilisateur de choisir la meilleure image pour attirer le public.
    """
    if not CV2_AVAILABLE or not os.path.exists(chemin_video):
        return []

    resultats = []
    try:
        cap = cv2.VideoCapture(chemin_video)
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duree_sec = total_frames / fps if total_frames > 0 else 0
        cap.release()

        if duree_sec <= 0:
            duree_sec = 10.0

        ratios = [0.10, 0.30, 0.60, 0.85][:nb_frames]
        for ratio in ratios:
            t = duree_sec * ratio
            thumb = extraire_miniature_video(chemin_video, timestamp_sec=t)
            if thumb:
                resultats.append(thumb)
    except Exception as e:
        print(f"[THUMBNAIL] Erreur multiples miniatures : {e}")

    return resultats


def obtenir_duree_video(chemin_video: str) -> int:
    """Retourne la durée en secondes d'une vidéo."""
    if not CV2_AVAILABLE or not os.path.exists(chemin_video):
        return 0
    try:
        cap = cv2.VideoCapture(chemin_video)
        if not cap.isOpened():
            return 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return int(total_frames / fps) if fps > 0 else 0
    except Exception:
        return 0
