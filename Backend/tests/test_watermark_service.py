from __future__ import annotations

import os
from tempfile import TemporaryDirectory
import unittest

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

        self.assertTrue(str(safe).startswith(self.temporary_directory.name))
        with self.assertRaises(watermark_service.WatermarkError):
            watermark_service._as_storage_path("../outside.mp4")


if __name__ == "__main__":
    unittest.main()
