"""Offline regressions for the Android tray planner. No device connection."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autoplace"), str(ROOT)]
import audit
import build
import pad
import place
import remaining as r
import screen
import view


def builder():
    p = pad.Base()
    p.only = False
    p.stayed = Mock(return_value=True)
    p.state = Mock(return_value="closed")
    p.touch = Mock()
    p.raw = Mock()
    p.half = Mock(return_value=Image.new('RGB', (1400, 920)))
    s = build.Builder(resume=None, p=p)
    s.G = view.fixed_view(1400., 133., 19.)
    s.added, s.taken, s.at_start = [], set(), True
    return s


class Sites(unittest.TestCase):
    def setUp(self):
        self.s = builder()
        self.clear = self.s.clear_ground = np.zeros((44, 44), bool)

    def test_visually_full_rim_is_never_a_fallback(self):
        self.clear[18:20, 22:24] = True
        for n in (1, 2):
            edge, inside = r.free_sites(self.s, n, set())
            self.assertFalse(edge)
            self.assertEqual(len(inside), 4 if n == 1 else 1)
            self.assertEqual(r.vacancy(self.s, n, set(), set()), (18, 22))

    def test_single_edge_tile_is_not_enough_for_a_tesla(self):
        self.clear[0, 17] = True
        self.clear[24:26, 20:22] = True
        self.assertEqual(r.vacancy(self.s, 1, set(), set()), (0, 17))
        self.assertEqual(r.vacancy(self.s, 2, set(), set()), (24, 20))
        self.assertIsNone(r.vacancy(self.s, 2, {(25, 21)}, set()))

    def test_precomputed_lists_recheck_all_footprints_after_each_release(self):
        self.clear[:] = True
        used = set()
        pools = {n: r.free_sites(self.s, n, used) for n in (1, 2)}
        for n in (1, 2):
            self.assertEqual(len(pools[n][0]), 4*(44-n))
        for n in (2, 1, 1, 2) * 45:
            spot = r.vacancy(self.s, n, used, set(), pools[n])
            area = r.cells_at(n, *spot)
            self.assertTrue(used.isdisjoint(area))
            self.assertTrue(all(0 <= a < 44 and 0 <= b < 44 for a, b in area))
            used.update(area)
        self.assertEqual(len(used), 450)

    def test_noisy_scenery_cannot_override_occupied_board(self):
        # A bright lava border can wrongly raise the noise threshold for every cell.
        base = Image.new('RGB', (1400, 920), (148, 140, 102))
        board = Image.new('RGB', (1400, 920), (52, 24, 16))
        board.paste((115, 101, 65), (300, 180, 1100, 720))
        board.paste((148, 140, 102), (665, 350, 735, 420))
        clear, _ = audit.untouched(board, base, self.s.G, self.s.G, stock=True)
        self.assertTrue(clear[22, 22])
        self.assertFalse(clear[17, 17])
        self.assertFalse(clear[0, 0])

    def test_split_remapped_target_is_never_touched(self):
        b = NS(map_at=lambda *a: (900, 820), point=lambda *a: (2320, 1300),
               w=2560, hand=(90, 1360), free=lambda *a, **kw: True)
        self.s.p.halved, self.s.p.b = True, b
        self.assertEqual(self.s.put("spring", 1, 10, 10, source=lambda im: 432), "落点不可达")
        self.s.p.touch.assert_not_called()

    def test_wide_tray_lift_is_not_a_valid_map_coordinate(self):
        self.s.p.b = screen.Screen(None, 2560, 1600)
        self.assertTrue(place.stock_visible(self.s.p, (1400, 1250), 1400))
        self.assertFalse(place.stock_visible(self.s.p, (1400, 1410), 1400))
        self.assertFalse(place.stock_visible(self.s.p, (1396, 1410), 1400))
        self.assertTrue(place.stock_visible(self.s.p, (1400, 1410), 432))


class Retry(unittest.TestCase):
    def replay(self, results, *, clear=None, changed=False):
        self.s = s = builder()
        if clear is not None:
            s.clear_ground = clear
        calls = self.calls = []
        card = r.Card(215.85, "spring", 7)
        im = s.p.half()
        def put(name, n, x, y, source):
            calls.append((x, y))
            return results[len(calls)-1]
        def stable(s, lib, before=None, prior=()):
            return im, [] if before or changed and calls else [card]
        s.put = put
        bridge = Mock()
        bridge.confirmRemaining.return_value = 2
        report = {}
        with patch.object(r, "stable", stable), patch.object(r.tray, "cells", return_value=[]), \
             patch.object(place, "deselect"):
            r.offer(bridge, s, [], [], report)
        return report["补摆"]

    def test_all_four_sides_are_tried_after_blocked_corners(self):
        state = self.replay(["红"] * 4 + ["ok"])
        self.assertEqual(self.calls, list(r.positions(1)[:5]))
        self.assertEqual(state["已放"], [("spring", 21, 0)])
        self.assertEqual(state["四周"], 1)

    def test_refused_corners_and_sides_still_reach_interior(self):
        state = self.replay(["红"] * 8 + ["ok"])
        self.assertEqual(self.calls[:8], list(r.positions(1)[:8]))
        self.assertEqual(len(set(self.calls)), 9)
        self.assertTrue(all(0 < c < 43 for c in self.calls[8]))
        self.assertEqual(state["结果"], "完成")
        self.assertEqual(state["内部"], 1)

    def test_empty_map_candidates_never_generate_a_drag(self):
        state = self.replay([], clear=np.zeros((44, 44), bool))
        self.assertFalse(self.calls)
        self.assertFalse(state["已放"])
        self.assertIn(state["结果"], ("部分", "已停止"))

    def test_changed_quantity_after_failed_drag_ends_run(self):
        state = self.replay(["红"], changed=True)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(state["结果"], "已停止")
        self.assertIn("库存", state["原因"])

    def test_bad_card_does_not_consume_a_vacancy(self):
        self.replay(["栏已变", "ok"])
        self.assertEqual(self.calls, [(0, 0), (0, 0)])

    def test_unreadable_tray_is_a_distinct_stop(self):
        state = self.replay(["栏已变"] * 4)
        self.assertEqual(state["结果"], "已停止")
        self.assertIn("仓库卡片", state["原因"])
        self.assertNotIn("落点重试", state)


class Drag(unittest.TestCase):
    def setUp(self):
        self.s = builder()
        self.p = self.s.p
        for name in ("time.sleep", "place.Ruler"):
            stub = patch(name)
            self.mock = stub.start()
            self.addCleanup(stub.stop)
        self.ruler = self.mock.return_value
        self.ruler.tie = False
        self.ruler.color.return_value = (1, 0)
        self.ruler.find.return_value = (.99, 5, 4, .1)

    def put(self, x=5, y=4, n=1):
        return self.s.put("spring" if n == 1 else r.TESLA, n, x, y, source=lambda im: 432.)

    def assert_returned(self):
        self.assertIsNone(self.s.holding)
        ops, action = self.p.raw.call_args.args
        self.assertEqual(action, "撤回仓库")
        self.assertIn("m 0 432.0 1690", ops)
        self.assertTrue(ops.endswith("u 0"))
        self.assertNotIn("2330", str(self.p.raw.call_args_list))

    def test_off_grid_is_rejected_before_grabbing(self):
        for x, y, n in ((-1, 22, 1), (44, 13, 1), (1, 43, 2), (43, 43, 2)):
            self.assertEqual(self.put(x, y, n), "落点不可达")
        self.p.touch.assert_not_called()

    def test_missed_preview_returns_to_card(self):
        self.ruler.find.return_value = (0, 5, 4, 0)
        self.assertEqual(self.put(), "没看准")
        self.assert_returned()

    def test_red_after_good_first_frame_never_releases_on_map(self):
        self.ruler.color.side_effect = [(1, 0), (0, 1)]
        self.assertEqual(self.put(), "红")
        self.assert_returned()

    def test_bounded_correction_never_crosses_grid_edge(self):
        self.ruler.find.return_value = (.97, 1, 4, .1)
        self.assertEqual(self.put(0, 4), "预览偏移")
        self.assertEqual(self.s.stats['纠正'], 0)
        self.assert_returned()

    def test_large_or_repeated_errors_cannot_accumulate(self):
        for actual, moves in ((8, 0), (6, 1)):
            self.s.stats['纠正'] = 0
            self.ruler.find.return_value = (.97, actual, 4, .1)
            self.assertEqual(self.put(), "预览偏移")
            self.assertEqual(self.s.stats['纠正'], moves)
            self.assert_returned()

    def test_one_correction_then_two_valid_frames(self):
        self.ruler.find.side_effect = [(.97, 6, 4, .1)]*2 + [(.94, 5, 4, .2)]*2
        self.assertEqual(self.put(), "ok")
        self.assertEqual(self.ruler.color.call_count, 2)
        self.assertEqual(self.s.stats['纠正'], 1)
        self.assertEqual(self.p.raw.call_args.args[-1], "放")
        self.assertIsNone(self.s.holding)

    def test_exception_has_no_legacy_outside_fallback(self):
        self.ruler.find.side_effect = pad.Unsafe("没有图像")
        with self.assertRaises(pad.Unsafe):
            self.put()
        self.assert_returned()


if __name__ == "__main__":
    unittest.main()
