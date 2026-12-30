"""同类皮肤复核的拒判条件与数据完整性。"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from coc_vision.detect import skin_details as detail
from coc_vision.detect.skins import WATER, OIL
from coc_vision.geometry.gridfit import anchor_table_for
from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import Building


class DetailTest(unittest.TestCase):
    def setUp(self):
        meta = Path(__file__).resolve().parents[1] / "mobile_assets/detector.json"
        self.table = anchor_table_for(json.loads(meta.read_text("utf8"))["names"])
        self.img = Image.new("RGB", (900, 600), "gray")
        self.proj = GridProjection.from_scale(450, 10, 8, 6)
        self.sites = [Building(WATER, 10, y, confidence=.85) for y in (5, 10, 15, 20)]
        self.refs = detail.details()[WATER][0]
        self.series = self.refs[0]["series"]

    def run_detail(self, buildings, previous):
        frozen = deepcopy((buildings, previous))
        result = detail.supplement(self.img, self.proj, self.table, (0, 0, *self.img.size), buildings, previous)
        self.assertEqual(frozen, (buildings, previous))
        return result

    def scores(self, score, normal):
        return [score if r["series"] == self.series else .1 if r["series"] else normal for r in self.refs]

    def markers(self, n):
        return [dict(type=p.type, tx=p.tx, ty=p.ty, series=self.series) for p in self.sites[:n]]

    def test_library_has_regular_controls_and_self_matches(self):
        self.assertEqual(7, len(detail.details()))
        for kind, (refs, patches) in detail.details().items():
            self.assertTrue(any(not r["series"] for r in refs))
            mask = detail.BASE if kind == WATER else detail.MASK
            scores = detail.rank(patches, np.tile(mask / mask.sum(), (len(patches), 1)), patches)
            self.assertTrue(np.allclose(scores, 1))

    def test_unavailable_and_damaged_archive_fail_closed(self):
        self.addCleanup(detail.details.cache_clear)
        with tempfile.TemporaryDirectory() as folder, patch.object(detail, "data_dir", return_value=Path(folder)):
            path = Path(folder) / "cn_details.npz"
            for step in range(3):
                if step == 1:
                    path.write_bytes(b"invalid")
                if step == 2:
                    np.savez(path, patches=np.zeros((1, 20, 20, 3), np.uint8), manifest='[{}]')
                detail.details.cache_clear()
                self.assertFalse(self.run_detail(self.sites, self.markers(1)))

    def test_mask_ignores_hidden_pixels_and_rejects_small_visible_area(self):
        pixels = np.zeros((2, 400, 3), np.float32)
        pixels[:, :80] = 255
        weights = np.full((2, 400), 1/400, np.float32)
        weights[0, :80] = 0
        weights[1, :200] = 0
        template = np.zeros((1, 400, 3), np.float32)
        self.assertAlmostEqual(.94, detail.rank(pixels, weights, template)[0], places=5)
        self.assertEqual([-1], detail.rank(pixels[1:], weights[1:], template))

    def test_ordinary_controls_and_weak_series_cannot_bootstrap(self):
        for scores in (self.scores(.75, .9), self.scores(.53, .35), self.scores(.89, .86)):
            with patch.object(detail, "rank", return_value=scores):
                self.assertFalse(self.run_detail(self.sites, []))

    def test_keeps_original_labels_and_type(self):
        sites = [*self.sites, Building(OIL, 20, 10, confidence=.8)]
        old = self.markers(3)
        old.append(dict(type=OIL, tx=20, ty=10, series="保留原判"))
        with patch.object(detail, "rank", return_value=self.scores(.85, .23)) as rank:
            result = self.run_detail(sites, old)
            rank.assert_called_once()
            self.assertEqual([(WATER, WATER, 10, 20, "detail")],
                             [(r["type"], r["previous"], r["tx"], r["ty"], r["rule"]) for r in result])

    def test_ambiguous_needs_two_peers_and_local_similarity(self):
        with patch.object(detail, "rank", return_value=self.scores(.54, .53)):
            with patch.object(detail, "peer_score", return_value=.65):
                self.assertFalse(self.run_detail(self.sites, self.markers(1)))
                found = self.run_detail(self.sites, self.markers(2))
                self.assertEqual(["peer", "peer"], [r["rule"] for r in found])
            with patch.object(detail, "peer_score", return_value=.4):
                self.assertFalse(self.run_detail(self.sites, self.markers(2)))

    def test_peer_score_uses_second_distinct_building(self):
        args = self.img, (0, 0, *self.img.size), 400, 300, 10, detail.BASE
        self.assertEqual(0, detail.peer_score(*args, [(330, 330), (2, 250)]))
        with patch.object(detail, "rank", return_value=[.82, .39, .25]):
            self.assertEqual(.39, detail.peer_score(*args, [(330, 330), (250, 220), (440, 370)]))
