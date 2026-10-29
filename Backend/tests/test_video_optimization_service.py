from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from services import video_optimization_service


class VideoOptimizationServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.previous_cwd = os.getcwd()
        os.chdir(self.temporary_directory.name)

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.temporary_directory.cleanup()

    def test_queue_preserves_original_and_sets_pending_status(self):
        media = SimpleNamespace(
            type_media="VIDEO",
            chemin_fichier="uploads/incoming.mov",
            original_file_path=None,
            optimized_file_path="uploads/old.mp4",
            video_optimization_status="COMPLETED",
            video_optimized_at=object(),
            video_optimization_error="old error",
        )

        video_optimization_service.queue_video_optimization(media)

        self.assertEqual(media.original_file_path, "uploads/incoming.mov")
        self.assertIsNone(media.optimized_file_path)
        self.assertEqual(media.video_optimization_status, "PENDING")
        self.assertIsNone(media.video_optimized_at)
        self.assertIsNone(media.video_optimization_error)

    def test_encode_uses_requested_h264_aac_streaming_parameters(self):
        source = Path("uploads/source.mov")
        source.parent.mkdir(parents=True)
        source.write_bytes(b"x" * 2048)
        media = SimpleNamespace(
            id=12,
            original_file_path="uploads/source.mov",
            chemin_fichier="uploads/source.mov",
        )
        commands: list[list[str]] = []

        def fake_run(command, timeout_seconds, *, capture_stdout=False):
            commands.append(command)
            Path(command[-1]).write_bytes(b"encoded" * 512)
            return SimpleNamespace(returncode=0, stderr=b"")

        with (
            patch.object(video_optimization_service, "_ffmpeg_binary", return_value="ffmpeg"),
            patch.object(video_optimization_service, "_run", side_effect=fake_run),
            patch.object(video_optimization_service, "_validate_web_video"),
        ):
            output = video_optimization_service._encode_for_web(media)

        command = commands[0]
        self.assertEqual(command[command.index("-c:v") + 1], "libx264")
        self.assertEqual(command[command.index("-crf") + 1], str(video_optimization_service.VIDEO_CRF))
        self.assertEqual(command[command.index("-c:a") + 1], "aac")
        self.assertEqual(command[command.index("-b:a") + 1], "128k")
        self.assertEqual(command[command.index("-movflags") + 1], "+faststart")
        self.assertEqual(output, "uploads/optimized/media-12-web.mp4")
        self.assertTrue(Path(output).is_file())

    def test_non_video_is_not_queued(self):
        media = SimpleNamespace(type_media="PHOTO")

        video_optimization_service.queue_video_optimization(media)

        self.assertFalse(hasattr(media, "video_optimization_status"))


if __name__ == "__main__":
    unittest.main()
