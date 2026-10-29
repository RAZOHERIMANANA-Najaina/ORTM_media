from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from routers.medias import _public_media_file_or_404


class PublicWatermarkPolicyTests(unittest.TestCase):
    def test_public_video_uses_watermarked_path_instead_of_active_path(self):
        original = Path("uploads/original.mp4")
        watermarked = Path("uploads/watermarks/rendered/video.mp4")
        media = SimpleNamespace(
            type_media="VIDEO",
            chemin_fichier=str(original),
            watermarked_file_path=str(watermarked),
        )

        with (
            patch("routers.medias.is_ready_for_public_playback", return_value=True),
            patch("routers.medias._safe_upload_path", return_value=watermarked),
            patch.object(Path, "is_file", return_value=True),
        ):
            self.assertEqual(_public_media_file_or_404(media), watermarked)

    def test_public_video_is_hidden_until_the_watermark_is_ready(self):
        media = SimpleNamespace(
            type_media="VIDEO",
            chemin_fichier="uploads/original.mp4",
            watermarked_file_path=None,
        )

        with patch("routers.medias.is_ready_for_public_playback", return_value=False):
            with self.assertRaises(HTTPException) as raised:
                _public_media_file_or_404(media)

        self.assertEqual(raised.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
