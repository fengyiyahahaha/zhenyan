"""离线边界测试，不使用手机、网络或用户截图。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from coc_vision import mobile, screenshot
from coc_vision.detect import zoom
from coc_vision.geometry.gridfit import anchor_table_for

META = Path(__file__).resolve().parents[1] / "mobile_assets/detector.json"
NAMES = json.loads(META.read_text("utf8"))["names"]


class ScreenshotTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "in.png"
        self.image = Image.fromarray(np.random.default_rng(1).integers(15, 240, (360, 800, 3), dtype=np.uint8))
        self.table = anchor_table_for(NAMES)

    def test_asymmetric_bars_with_icons_keep_every_pixel(self):
        canvas = Image.new("RGB", (913, 421), (19, 20, 24))
        canvas.paste(self.image, (75, 39))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((14, 9, 135, 17), fill="white")
        draw.rectangle((900, 160, 907, 241), fill="white")
        canvas.save(self.path)
        result, notes = screenshot.read_image(self.path)
        self.assertEqual(result.tobytes(), self.image.tobytes())
        self.assertEqual(result.size, self.image.size)
        self.assertTrue(notes)

    def test_notches_do_not_remove_buildings_on_same_column(self):
        for box in [(-15, 120, 36, 215), (775, 75, 820, 170), (10, 35, 32, 57)]:
            image = self.image.copy()
            ImageDraw.Draw(image).ellipse(box, fill="black")
            self.assertTrue(screenshot._cutout(image))
            self.assertEqual(screenshot.viewport(image), (0, 0, *image.size))

    def test_exif_and_normalized_preview(self):
        exif = Image.Exif()
        exif[274] = 6
        self.image.transpose(Image.Transpose.ROTATE_90).save(self.path, exif=exif)
        original = self.path.read_bytes()
        scan = screenshot.ScreenScan(self.path, NAMES, self.table, 128)
        self.assertTrue(scan.changed)
        destination = self.path.with_name("preview.png")
        scan.save_preview(destination)
        with Image.open(destination) as preview:
            self.assertEqual(self.image.tobytes(), preview.tobytes())
            self.assertEqual(self.image.size, preview.size)
        self.assertEqual(original, self.path.read_bytes())

    def test_transparent_bar_ignores_hidden_color(self):
        canvas = Image.new("RGBA", (880, 360), (22, 77, 115, 0))
        canvas.paste(self.image, (80, 0))
        canvas.save(self.path)
        visible, _ = screenshot.read_image(self.path)
        self.assertEqual(self.image.tobytes(), visible.tobytes())

    def test_downscale_keeps_aspect(self):
        self.image.save(self.path)
        with patch.object(screenshot, "WORK_PIXELS", 72000):
            result, _ = screenshot.read_image(self.path)
        self.assertEqual(result.size, (400, 180))

    def test_only_failed_wide_search_gets_full_width_retry(self):
        empty = np.zeros((1, 4 + len(NAMES), 1), dtype=np.float32)
        for wide, expected in [(True, [80, 80, 0]), (False, [80, 80])]:
            looker = zoom.Looker(self.image, NAMES, self.table, 128, wide_retry=wide)
            offsets = []
            while looker.next() is not None:
                offsets.append(looker.info.crop_x)
                looker.take(empty)
            self.assertEqual(offsets, expected)

    def test_unproven_rotation_keeps_portrait(self):
        self.image.transpose(Image.Transpose.ROTATE_90).save(self.path)
        empty = np.zeros((1, 4 + len(NAMES), 1), dtype=np.float32)
        result, looks, notes = screenshot.inspect_file(self.path, lambda _: empty, NAMES, self.table, 128)
        self.assertEqual(result.size, (360, 800))
        self.assertFalse(looks.placements)
        self.assertTrue(any("方向无法" in n for n in notes))

    def test_bad_share_cannot_reuse_last_layout(self):
        self.addCleanup(mobile._pending.clear)
        self.image.save(self.path)
        self.assertTrue(mobile.prepare(str(self.path), json.dumps(NAMES), 128))
        self.assertFalse(json.loads(mobile.propose(str(self.path)))["ok"])
        self.path.write_bytes(b"invalid image")
        with self.assertRaises(ValueError):
            mobile.prepare(str(self.path), json.dumps(NAMES), 128)
        self.assertFalse(mobile._pending)
        with self.assertRaises(ValueError):
            mobile.step(b"")
