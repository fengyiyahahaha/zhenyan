"""不加载游戏、安卓或设备的选图与状态检查。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from coc_vision import mobile, restore

NAMES = json.loads((Path(__file__).parents[1] / "mobile_assets/detector.json").read_text("utf8"))["names"]


class RestoreTest(unittest.TestCase):
    def test_grid_precedes_counts_and_ties_keep_original(self):
        prefer = restore.prefer_repair
        old = dict(grid=True, unique=True, buildings=89, solid=84, walls=317, score=140.)
        self.assertFalse(prefer(old, old))
        self.assertFalse(prefer(old, dict(old, score=145., grid=False)))
        self.assertFalse(prefer(old, dict(old, score=145., unique=False)))
        self.assertFalse(prefer(old, dict(old, score=145., solid=83)))
        self.assertFalse(prefer(old, dict(old, score=145., walls=290)))
        self.assertTrue(prefer(old, dict(old, score=144., walls=335)))
        self.assertTrue(prefer(dict(grid=False), old))
        self.assertFalse(prefer(dict(grid=False), dict(grid=False)))

    def test_perspective_round_trip(self):
        p = np.array([[x, y] for x in range(4) for y in range(5)])
        dst = restore._transform(p, np.array([[1, .02, 2], [.01, .98, 4], [.001, .0005, 1]]))
        m = restore._homography(p, dst)
        np.testing.assert_allclose(restore._transform(dst, np.linalg.inv(m)), p, atol=1e-8)
        self.assertIsNone(restore._homography(p[:3], dst[:3]))

    def test_deblur_does_not_create_seams_on_flat_areas(self):
        image = Image.new("RGB", (481, 254), (65, 100, 181))
        self.assertEqual(image.tobytes(), restore._deblur(image).tobytes())

    def setUp(self):
        self.addCleanup(mobile._pending.clear)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.png"
        image = Image.new("RGB", (324, 192), "navy")
        image.paste("yellow", (60, 60, 128, 118))
        image.save(self.path)
        self.empty = np.zeros((1, 4 + len(NAMES), 1), "<f4").tobytes()

    def detect(self, data):
        while data:
            data = mobile.step(self.empty)

    def test_no_grid_and_no_reuse(self):
        self.detect(mobile.prepare(str(self.path), json.dumps(NAMES), 128, True))
        self.detect(mobile.begin_repair())
        result = json.loads(mobile.propose(str(self.path)))
        self.assertTrue(result["ok"])
        self.assertFalse(result["sure"] or result["selected"])
        self.assertIn("手动对齐", result["comparison"])
        self.assertFalse(json.loads(mobile.finish("", selected=True))["ok"])
        mobile._pending["selected"] = object()
        self.path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            mobile.prepare(str(self.path), json.dumps(NAMES), 128, True)
        self.assertFalse(mobile._pending)

    def test_comparison_error_preserves_original(self):
        self.detect(mobile.prepare(str(self.path), json.dumps(NAMES), 128, True))
        base = mobile._pending["image"]
        self.detect(mobile.begin_repair())
        with patch.object(restore, "evaluate", side_effect=ValueError("model input")):
            proposal = json.loads(mobile.propose(str(self.path)))
        self.assertIn("恢复原图", proposal["comparison"])
        self.assertIs(base, mobile._pending["image"])
        self.assertNotIn("candidate", mobile._pending)
        self.assertNotIn("selected", mobile._pending)

    def test_black_frame_clears_previous_selection(self):
        mobile._pending["rec"] = object()
        Image.new("RGB", (324, 192)).save(self.path)
        with self.assertRaisesRegex(ValueError, "纯色"):
            mobile.prepare(str(self.path), json.dumps(NAMES), 128, True)
        self.assertFalse(mobile._pending)
