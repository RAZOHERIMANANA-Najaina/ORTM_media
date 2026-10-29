from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import subprocess

from services import watermark_service


class WatermarkServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.previous_cwd = os.getcwd()
        os.chdir(self.temporary_directory.name)

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.temporary_directory.cleanup()

    def test_overlay_coordinates_center_the_logo(self):
        x, y = watermark_service._overlay_coordinates("CENTER", 3)

        self.assertEqual(x, "(main_w-overlay_w)/2")
        self.assertEqual(y, "(main_h-overlay_h)/2")

    def test_svg_validation_rejects_external_resource(self):
        unsafe = b'<svg xmlns="http://www.w3.org/2000/svg"><image href="https://bad.example/logo.png" /></svg>'

        with self.assertRaises(watermark_service.WatermarkError):
            watermark_service._validate_svg(unsafe)

    def test_safe_storage_path_stays_inside_uploads(self):
        safe = watermark_service._as_storage_path("uploads/watermarks/logo.png")

        self.assertEqual(
            safe.relative_to(watermark_service._storage_root()),
            Path("watermarks/logo.png"),
        )
        with self.assertRaises(watermark_service.WatermarkError):
            watermark_service._as_storage_path("../outside.mp4")

    def test_public_video_requires_a_completed_watermarked_file(self):
        media = SimpleNamespace(
            type_media="VIDEO",
            watermark_processing_status="PENDING",
            watermarked_file_path="uploads/watermarks/rendered/video.mp4",
        )
        self.assertFalse(watermark_service.is_ready_for_public_playback(media))

        os.makedirs("uploads/watermarks/rendered", exist_ok=True)
        with open("uploads/watermarks/rendered/video.mp4", "wb") as handle:
            handle.write(b"watermarked")

        media.watermark_processing_status = "COMPLETED"
        self.assertTrue(watermark_service.is_ready_for_public_playback(media))

    def test_non_video_is_not_blocked_by_video_watermark_policy(self):
        media = SimpleNamespace(
            type_media="PHOTO",
            watermark_processing_status="NOT_CONFIGURED",
            watermarked_file_path=None,
        )

        self.assertTrue(watermark_service.is_ready_for_public_playback(media))

    def test_render_worker_count_is_limited_by_batch_and_cpu(self):
        self.assertEqual(watermark_service._render_worker_count(1, cpu_count=8), 1)
        self.assertEqual(watermark_service._render_worker_count(3, cpu_count=8), 3)
        self.assertEqual(watermark_service._render_worker_count(10, cpu_count=8), 3)
        self.assertEqual(watermark_service._render_worker_count(3, cpu_count=2), 1)

    def test_recovery_resets_interrupted_migration_media(self):
        migration = SimpleNamespace(id=42, batch_size=3)
        query = unittest.mock.MagicMock()
        query.filter.return_value.order_by.return_value.all.return_value = [migration]
        media_query = unittest.mock.MagicMock()
        media_query.filter.return_value.update.return_value = 2
        db = unittest.mock.MagicMock()
        db.query.side_effect = [query, media_query]

        with patch.object(watermark_service, "SessionLocal", return_value=db):
            recovered = watermark_service.recover_interrupted_migrations()

        self.assertEqual(recovered, [(42, 3)])
        db.commit.assert_called_once()
        db.close.assert_called_once()

    def test_ffprobe_run_captures_its_json_output(self):
        completed = SimpleNamespace(returncode=0, stdout=b"{}")
        with patch("services.watermark_service.subprocess.run", return_value=completed) as run:
            result = watermark_service._run(["ffprobe", "-version"], 60, capture_stdout=True)

        self.assertIs(result, completed)
        self.assertIs(run.call_args.kwargs["stdout"], subprocess.PIPE)


if __name__ == "__main__":
    unittest.main()
