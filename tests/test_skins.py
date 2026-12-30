"""无需连接设备或下载样本。运行 python -m unittest discover -s tests。"""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from coc_vision.checklist import apply_edits, leave_out
from coc_vision.detect import skins
from coc_vision.detect.evidence import choose
from coc_vision.geometry.gridfit import anchor_table_for
from coc_vision.geometry.projection import GridProjection
from coc_vision.pipeline import max_counts_th19
from coc_vision.schema import Building, Layout

ROOT = Path(__file__).resolve().parents[1]
NAMES = json.loads((ROOT / "mobile_assets/detector.json").read_text("utf8"))["names"]
WATER, OIL = skins.WATER, skins.OIL


class SkinsTest(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (900, 600), "gray")
        self.proj = GridProjection.from_scale(450, 10, 8, 6)
        self.table = anchor_table_for(NAMES)
        self.ev = np.zeros((len(NAMES), 44, 44), np.float32)
        self.limits = max_counts_th19()

    def decide(self, changes=True):
        picks = choose(self.ev, NAMES, self.limits)
        return skins.refine(self.img, self.proj, self.table, (0, 0, *self.img.size),
                            self.ev, NAMES, self.limits, picks, allow_changes=changes)

    def test_archive_and_matching(self):
        refs = skins.library()[0]
        labels = {(r["type"], r["series"]) for r in refs}
        self.assertEqual(34, len(labels))
        self.assertEqual([6, 7, 7, 7, 7], sorted(Counter(s for _, s in labels).values()))
        with np.load(ROOT / "data/cn_skins.npz", allow_pickle=False) as bank:
            samples = bank["patches"]
        for ref, sample in zip(refs, samples):
            tile = Image.fromarray(sample).resize((64, 64), Image.Resampling.NEAREST)
            self.img.paste(tile, (418, 218))
            scores = skins.compare(self.img, 450, 250, 64 / 4.5)
            match = refs[int(scores.argmax())]
            self.assertEqual((ref["type"], ref["series"]), (match["type"], match["series"]))

    def test_missing_and_corrupt(self):
        self.ev[NAMES.index(OIL), 10, 10] = .9
        with tempfile.TemporaryDirectory() as folder, patch.object(skins, "data_dir", return_value=Path(folder)):
            for content in (None, b"invalid"):
                if content:
                    (Path(folder) / "cn_skins.npz").write_bytes(content)
                skins.library.cache_clear()
                picks, meta = self.decide()
                self.assertTrue(meta["skin_unavailable"])
                self.assertEqual(OIL, picks[0].type)
        skins.library.cache_clear()

    def test_plain_image_is_not_a_skin(self):
        self.ev[NAMES.index(OIL), 10, 10] = .8
        picks, meta = self.decide()
        self.assertFalse(meta)
        self.assertEqual([OIL], [p.type for p in picks])

    def test_all_series_weak_alternative_respects_counts_and_score(self):
        refs = skins.library()[0]
        for series in {ref["series"] for ref in refs}:
            idx = next(i for i, r in enumerate(refs) if r["type"] == WATER and r["series"] == series)
            scores = np.zeros(len(refs))
            scores[idx] = .90
            self.ev[NAMES.index(OIL), 10, 10] = .45
            self.ev[NAMES.index(WATER), 10, 10] = .09
            before = self.ev.copy()
            with patch.object(skins, "compare", return_value=scores):
                self.assertEqual(OIL, self.decide(False)[0][0].type)
                picks, result = self.decide()
                self.assertEqual(WATER, picks[0].type)
                self.assertEqual(series, result["skins"][0]["series"])
                self.assertAlmostEqual(.09, picks[0].conf)
                self.assertEqual([], leave_out(picks, lambda p: True)[0])
                self.assertTrue(np.array_equal(before, self.ev))
                self.ev[NAMES.index(OIL), 10, 10] = .88
                self.assertEqual(OIL, self.decide()[0][0].type)

    def test_ambiguous_match_preserves_original(self):
        self.ev[NAMES.index(OIL), 10, 10] = .49
        self.ev[NAMES.index(WATER), 10, 10] = .11
        with patch.object(skins, "compare", return_value=np.full(len(skins.library()[0]), .94)):
            picks, meta = self.decide()
            self.assertEqual(OIL, picks[0].type)
            self.assertFalse(meta)

    def test_manual_change_discards_skin(self):
        data = dict(skins=[dict(type=WATER, tx=3, ty=7)])
        original = Layout([Building(WATER, 3, 7, confidence=.1)], meta=data)
        changed = apply_edits(original, [dict(op="change", tx=3, ty=7, type=OIL)])
        self.assertFalse(changed.meta["skins"])
        self.assertEqual(OIL, changed.buildings[0].type)
        self.assertEqual(1, len(original.meta["skins"]))

    def test_group_requires_context_and_releases_the_oil_slot(self):
        refs = skins.library()[0]
        water, oil = NAMES.index(WATER), NAMES.index(OIL)
        mine = NAMES.index("gold_mine")
        self.ev[mine, 12, [5, 10, 15]] = .92
        self.ev[water, 17, [5, 10, 15]] = .12
        self.ev[oil, 17, [5, 10, 15]] = .76
        self.ev[oil, 22, 10] = .62
        stripe = np.tile(np.arange(450) % 4 * 60, (300, 1)).astype("uint8")
        self.img = Image.fromarray(stripe).convert("RGB").resize((900, 600), Image.Resampling.NEAREST)

        def rank(image, x, y, half):
            values = np.zeros(len(refs))
            cls = "gold_mine" if self.proj.pixel_to_tile(x, y)[1] < 16 else WATER
            i = next(j for j, r in enumerate(refs) if r["series"] == "墨绘山海" and r["type"] == cls)
            values[i] = .90 if cls == "gold_mine" else .41
            return values

        with patch.object(skins, "compare", side_effect=rank):
            picks, meta = self.decide()
            self.assertEqual(3, sum(r["rule"] == "group" for r in meta["skins"]))
            self.assertEqual([22], [p.ty for p in picks if p.type == OIL])
            self.ev[mine, 12, 15] = 0
            picks, _ = self.decide()
            self.assertEqual([17], [p.ty for p in picks if p.type == OIL])
