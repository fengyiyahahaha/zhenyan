"""Run without a device. Test the exact tray checks and diagnostic files used by Android."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autoplace"), str(ROOT)]
import build
import digits
import pad
import phone
import place
import remaining as r
import tray
import view


class Recheck(unittest.TestCase):
    def setUp(self):
        self.a = r.Card(72., "spring", 8, 65)
        self.b = r.Card(216., "spring", 1, 66)
        self.prior = [self.a, self.b]
        self.s = NS(p=NS(check=Mock(), half=Mock(return_value=None)))

    def test_shift_and_partial_motion(self):
        for delta in (-24, -9, 0, 6, 24):
            shifted = [c._replace(x=c.x + delta) for c in self.prior]
            self.assertTrue(r.same_stock(self.prior, shifted))
        for shifted in ([self.a._replace(x=81), self.b], [self.a], [],
                        [self.a._replace(icon=64), self.b], [self.a, self.b._replace(count=None)],
                        [c._replace(x=c.x + 145) for c in self.prior]):
            self.assertFalse(r.same_stock(self.prior, shifted))

    def test_two_stale_frames_then_recovery_without_a_gesture(self):
        for transient in ([], [self.b], [self.a._replace(count=7), self.b]):
            sequence = [(None, transient)] * 2 + [(None, self.prior)] * 2
            with patch("time.sleep"), patch.object(r, "read_tray", side_effect=sequence) as read:
                im, row = r.after_return(self.s, None, self.prior, self.a)
            self.assertEqual(row, self.prior)
            self.assertEqual(read.call_count, 4)

    def test_real_count_change_or_level_substitution_stops(self):
        for changed in ([self.a._replace(count=7), self.b], [self.a._replace(icon=64), self.b], []):
            with patch("time.sleep"), patch.object(r, "read_tray", return_value=(None, changed)) as read:
                with self.assertRaisesRegex(pad.Unsafe, "弹簧陷阱.*库存"):
                    r.after_return(self.s, None, self.prior, self.a)
                self.assertEqual(read.call_count, 6)

    def test_stop_is_checked_before_retry(self):
        self.s.p.check.side_effect = [None, None, None, pad.Stopped("停止")]
        with patch("time.sleep"), patch.object(r, "read_tray", return_value=(None, [])) as read:
            with self.assertRaises(pad.Stopped):
                r.after_return(self.s, None, self.prior, self.a)
            self.assertEqual(read.call_count, 2)

    def test_one_level_consumed_other_level_preserved(self):
        with patch("time.sleep"), patch.object(r, "read_tray", return_value=(None, [self.a])):
            self.assertEqual(r.stable(self.s, None, self.b, self.prior)[1], [self.a])
            with self.assertRaises(pad.Unsafe):
                r.stable(self.s, None, self.a, self.prior)

    def test_wrong_stack_decrement_cannot_confirm_a_release(self):
        wrong = self.a._replace(icon=66, count=7)
        with patch("time.sleep"), patch.object(r, "read_tray", return_value=(None, [wrong, self.b])):
            with self.assertRaises(pad.Unsafe):
                r.stable(self.s, None, self.a, self.prior)


class Logging(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.place = self.root / "place"
        self.place.mkdir()
        self.dir = self.root / "record"
        self.dir.mkdir()
        self.bridge = Mock()
        self.bridge.confirmRemaining.return_value = 2
        saved = os.environ.copy()
        self.addCleanup(self.restore_env, saved.get("COC_RUN"))

    @staticmethod
    def restore_env(old):
        if old is None:
            os.environ.pop("COC_RUN", None)
        else:
            os.environ["COC_RUN"] = old

    def test_cancel_keeps_legacy_report_and_closes_log(self):
        for name in ("report.json", "log.txt"):
            (self.place / name).write_text("legacy", "utf8")
        old = sys.stdout
        self.bridge.ask.return_value = False
        data = json.loads(phone.run(self.bridge, "", str(self.place), 0, phone.CHINA, log_dir=str(self.dir)))
        self.assertIs(sys.stdout, old)
        self.assertFalse(data["ok"])
        self.assertEqual(data, json.loads((self.dir / "report.json").read_text("utf8")))
        self.assertFalse((self.dir / "report.json.tmp").exists())
        self.assertEqual(os.environ["COC_RUN"], str(self.place))
        for name in ("report.json", "log.txt"):
            self.assertEqual((self.place / name).read_text("utf8"), "legacy")
        (self.dir / "log.txt").rename(self.dir / "closed.txt")

    def test_log_storage_unavailable_does_not_overwrite_previous_result(self):
        self.bridge.ask.return_value = False
        for directory in ("", str(self.root / "missing" / "folder")):
            data = phone.run(self.bridge, "", str(self.place), 0, phone.CHINA, log_dir=directory)
            self.assertIn(phone.UNTOUCHED, data)
            self.assertFalse(list(self.place.iterdir()))

    def test_retry_and_abort_capture_stock_not_whole_screen(self):
        library = tray.Tray(saved=False)
        def frame(count):
            im = Image.new("RGB", (1400, 920), (45, 43, 45))
            im.paste((255, 0, 255), (10, 100, 1370, 600))
            im.paste((40, 190, 245), (4, 772, 141, 905))
            im.paste(Image.fromarray(library.icons[65].astype("uint8")), (19, 800))
            for dx, k in zip((-15, 1), ("x", str(count))):
                symbol = digits_reader.v[digits_reader.k.index(k)]
                im.paste(Image.fromarray(symbol.astype("uint8")).convert("RGB"), (72 + dx, 778))
            return im
        digits_reader = digits.Reader()
        before, after = frame(8), frame(7)
        p = pad.Base()
        p.only = False
        p.log_dir = str(self.dir)
        p.stayed = Mock(return_value=True)
        p.state = Mock(return_value="closed")
        p.state_of = Mock(return_value="closed")
        p.touch = Mock()
        p.raw = Mock()
        p.half = lambda: after if p.raw.call_count >= 2 else before
        s = build.Builder(resume=None, p=p)
        s.G = view.fixed_view(1400., 133., 19.)
        s.added, s.taken, s.at_start = [], set(), True
        report = {}
        with patch("time.sleep"), patch.object(place, "Ruler") as ruler:
            ruler.return_value.tie = False
            ruler.return_value.find.return_value = (.91, 0, 0, .13)
            ruler.return_value.color.return_value = (0., .85)
            message = r.offer(self.bridge, s, [], [], report)
        self.assertIn("导出日志", message)
        self.assertEqual(report["补摆"]["已放"], [])
        self.assertEqual(report["补摆"]["结果"], "已停止")
        p.touch.assert_called_once()
        self.assertEqual(p.raw.call_args.args[1], "撤回仓库")
        event = json.loads((self.dir / "stock.jsonl").read_text("utf8"))
        self.assertEqual(event, report["补摆"]["最后尝试"])
        self.assertEqual(event["动作"], "红")
        self.assertGreaterEqual(event["结束毫秒"], event["开始毫秒"])
        self.assertEqual(len(event["图标判读"]), 7)
        self.assertEqual(event["图标判读"][0]["卡片"][0]["index"], 65)
        self.assertLess(event["图标判读"][0]["卡片"][0]["distance"], 18)
        self.assertIn("从 8 件变为 7 件", message)
        self.assertEqual(event["预览"][0]["red"], .85)
        self.assertTrue(event["已发撤回"])
        self.assertEqual(len(event["复读"]), 6)
        self.assertEqual(event["抓取前"][0][2:], [8, 65])
        self.assertEqual(event["复读"][-1][0][2:], [7, 65])
        for tag in ("before", "after"):
            with Image.open(self.dir / f"tray-{tag}.png") as image:
                self.assertEqual(image.size, (1400, 134))
                self.assertFalse(np.any(np.all(np.asarray(image) == [255, 0, 255], axis=2)))

    def test_success_only_logs_text(self):
        s = NS(p=NS(log_dir=str(self.dir)), stock_trace={"核对": "已减少一件"})
        r.save_attempt(s, False)
        self.assertEqual([f.name for f in self.dir.iterdir()], ["stock.jsonl"])
        self.assertIn("已减少一件", (self.dir / "stock.jsonl").read_text("utf8"))


if __name__ == "__main__":
    unittest.main()
