"""Regression for a one-cell spring with just one green edge sample."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autoplace"), str(ROOT)]
import build
import pad
import place
import remaining as r
import tray
import view


def editor():
    p = pad.Base()
    p.touch, p.raw = Mock(), Mock()
    p.half = Mock(return_value=Image.new("RGB", (1400, 920), (115, 110, 54)))
    s = build.Builder(resume=None, p=p)
    s.G = view.fixed_view(1399.9, 133., 19.)
    s.taken, s.stock_trace = set(), {}
    s.clear_ground = np.zeros((44, 44), bool)
    s.clear_ground[0, 27] = True
    return s


class Spring(unittest.TestCase):
    def setUp(self):
        self.s = editor()
        self.p = self.s.p
        sleep = patch("time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def run_preview(self, scores=(.83, .873, .891, .891, .891, .897),
                    green=1/80, red=0., kind="spring", tied=False):
        with patch.object(place, "Ruler") as model:
            rule = model.return_value
            rule.find.side_effect = [(q, 0, 27, 0.) for q in scores]
            rule.tie = tied
            rule.color.return_value = (green, red)
            result = self.s.put(kind, 1, 0, 27, source=lambda im: 144.)
            return result, rule.find.call_count

    def test_logged_spring_does_not_send_return(self):
        for green in (.013, 1/80):
            self.assertEqual(self.run_preview(green=green), ("ok", 3))
            self.assertEqual(self.p.raw.call_args.args[1], "放")
            self.assertNotIn("撤回仓库", str(self.p.raw.call_args_list))
            self.assertIn("四向", self.s.stock_trace["落点依据"])
            self.assertEqual(self.s.stock_trace["拖动目标"], [886.9, 563.9])

    def test_broken_streak_is_not_carried_forward(self):
        self.assertEqual(self.run_preview((.83, .89, .75, .87, .88, .89)), ("ok", 6))
        self.assertEqual(self.run_preview((.83, .89, .75, .87, .88, .79))[0], "没看准")
        self.assertEqual(self.p.raw.call_args.args[1], "撤回仓库")

    def test_zero_green_red_or_tie_blocks_release(self):
        for controls in (dict(green=0), dict(red=.01), dict(red=.8), dict(tied=True),
                         dict(green=float("nan")), dict(scores=(.75,) * 6)):
            self.assertNotEqual(self.run_preview(**controls)[0], "ok")
            self.assertEqual(self.p.raw.call_args.args[1], "撤回仓库")

    def test_ground_must_be_known_clear_and_unoccupied(self):
        self.s.taken.add((0, 27))
        self.assertNotEqual(self.run_preview()[0], "ok")
        self.s.taken.clear()
        self.s.clear_ground[0, 27] = False
        self.assertNotEqual(self.run_preview()[0], "ok")
        del self.s.clear_ground
        self.assertNotEqual(self.run_preview()[0], "ok")

    def test_unrelated_items_still_require_normal_green(self):
        for kind in ("bomb", "air", "mine", "skeleton", "tornado"):
            self.assertNotEqual(self.run_preview(kind=kind)[0], "ok")
            self.assertEqual(self.run_preview(kind=kind, green=.40), ("ok", 2))

    def test_normal_spring_still_takes_two_frames(self):
        self.assertEqual(self.run_preview(green=.24), ("ok", 2))

    def test_real_masks_one_sample_and_no_sample(self):
        before = self.p.half()
        drag = before.copy()
        for dx, dy in ((1.04, 0), (-1.04, 0), (0, 1.04), (0, -1.04)):
            x, y = [round(float(v)/2) for v in self.s.G.tile_to_pixel(.5+dx, 27.5+dy)]
            drag.paste((65, 235, 35), (x-4, y-3, x+5, y+4))
        self.p.half = lambda: drag if self.s.holding else before
        rule = place.Ruler(self.s.G, 1)
        self.assertEqual(rule.color(drag, 0, 27), (0., 0.))
        self.assertEqual(self.s.put("spring", 1, 0, 27, source=lambda im: 144.), "没看准")
        drag.putpixel((451, 266), (43, 148, 35))
        self.assertEqual(rule.color(drag, 0, 27), (1/80, 0.))
        self.assertEqual(self.s.put("spring", 1, 0, 27, source=lambda im: 144.), "ok")
        self.assertEqual(len(self.s.stock_trace["预览"]), 3)


class AirBomb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = tray.Tray(saved=False)

    def frame(self, *indices, dy=0):
        f = Image.new("RGB", (1400, 920), (40, 43, 41))
        for i, k in enumerate(indices):
            x = round(tray.FIRST + i*tray.PITCH)
            f.paste(Image.fromarray(self.lib.icons[k].astype("uint8")), (x-53, 800+dy))
        return f

    def test_match_same_image_after_shift_despite_template_change(self):
        a = r.Card(216., "air", 6, 68)
        b = r.Card(72., "air", 6, 69)
        first = self.frame(64, 68)
        self.assertFalse(r.same_card(a, b))
        for dy in (-1, 0, 1):
            self.assertTrue(r.same_card(a, b, first, self.frame(68, dy=dy)))
            self.assertFalse(r.same_card(a, b, first, self.frame(69, dy=dy)))
            self.assertFalse(r.same_card(a, b._replace(count=5), first, self.frame(68, dy=dy)))

    def test_one_sample_number_does_not_make_two_levels_equal(self):
        a = r.Card(72., "air", 2, 69)
        self.assertFalse(r.same_card(a, a, self.frame(68), self.frame(69)))
        self.assertFalse(r.same_card(a, a._replace(kind="spring"), self.frame(68), self.frame(68)))

    def test_when_counts_match_only_the_intended_stack_can_decrease(self):
        s = editor()
        first = s.stock_before = self.frame(68, 69)
        a, b = r.Card(72., "air", 2, 69), r.Card(216., "air", 2, 69)
        with patch("time.sleep"), patch.object(r, "read_tray") as read:
            read.return_value = first, [a, b._replace(count=1)]
            with self.assertRaises(pad.Unsafe):
                r.stable(s, self.lib, a, [a, b])
            read.return_value = first, [a._replace(count=1, icon=68), b]
            self.assertEqual(r.stable(s, self.lib, a, [a, b])[1][0].count, 1)

    def test_last_spring_must_still_disappear_from_inventory(self):
        s = editor()
        a = r.Card(72., "spring", 1, 64)
        b = r.Card(216., "spring", 8, 65)
        c = r.Card(360., "spring", 1, 66)
        with patch("time.sleep"), patch.object(r, "read_tray") as read:
            for wrong in ([a, b, c], [a, b], [b], []):
                read.return_value = None, wrong
                with self.assertRaises(pad.Unsafe):
                    r.stable(s, self.lib, a, [a, b, c])
            read.return_value = None, [b, c]
            self.assertEqual(r.stable(s, self.lib, a, [a, b, c])[1], [b, c])


if __name__ == "__main__":
    unittest.main()
