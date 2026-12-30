"""Android completion must be read-only until the separate tray prompt is accepted."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autoplace"), str(ROOT)]

import droid
import fast
import main
import pad
import phone
import place
import quick
import remaining
import tray
import view


def editor(library, icons, offset=0):
    image = Image.new("RGB", (1400, 920), (45, 44, 47))
    image.paste(Image.open(ROOT / 'autoplace/nav/key.png').convert("RGB"), (1304, 410))
    for i, k in enumerate(icons):
        x = round(tray.FIRST + i * tray.PITCH)
        image.paste((43, 190, 241), (x-68, 772+offset, x+69, 905+offset))
        image.paste(Image.fromarray(library.icons[k].astype("uint8")), (x-53, 800+offset))
    return image


def menu(active):
    im = Image.new("RGB", (1400, 920), (72, 73, 68))
    for y in (46, 112, 181, 249, 318, 388, 471, 541):
        color = (245, 89, 92) if y == 541 else (188, 232, 104)
        if active and y == 249:
            color = (113, 161, 52)
        im.paste(color, (1180, y-22, 1390, y+22))
    return im


class DirectFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = tray.Tray(saved=False)
        cls.grid = view.fixed_view(1400., 180., 19.)

    def setUp(self):
        self.events = []
        self.bridge = Mock()
        self.bridge.stopped.return_value = False
        self.bridge.touched.return_value = False
        self.p = droid.Droid(self.bridge)
        self.p.b.on = False
        self.p.only = False
        self.p.stayed = Mock(return_value=True)
        self.p.half = lambda:self.frame
        self.p.tap = self.p.touch = self.p.raw = self.p.many = Mock(side_effect=AssertionError("unexpected input"))
        self.frame = editor(self.library, [12,63])
        self.rows = [12,63]
        self.b = dict(type="town_hall",tx=18,ty=19)
        self.layout = dict(buildings=[self.b],walls=[[0,0],[0,1]])
        self.missing = False
        self.out = {"slot":0}

    def run_mobile(self, mode, answer=2):
        def area(builder):
            builder.G = builder.Gb = self.grid
            builder.base = editor(self.library, [])

        def placed(builder, buildings, walls, road):
            self.events.append('main')
            builder.wall_have = len(walls)
            builder.first = {4:("town_hall",1),12:(remaining.TESLA,1)}
            builder.todo = buildings if self.missing else []
            builder.placed = {"town_hall": [] if self.missing else buildings}
            builder.rest = {remaining.TESLA:1}
            builder.at_start = True
            builder.fast = builder.ledger = mode=="fast"

        def confirm():
            self.events.append("prompt")
            return answer

        def put(builder, kind, n, x, y, source):
            self.assertEqual(self.events[2],"prompt")
            self.assertFalse(remaining.cells_at(n,x,y) & builder.taken)
            self.assertAlmostEqual(source(self.frame), tray.FIRST * 2)
            self.events.append(kind)
            self.rows.pop(0)
            self.frame = editor(self.library,self.rows)
            return "ok"

        cls = fast.Fast if mode=="fast" else quick.Quick
        self.bridge.confirmRemaining.side_effect = confirm
        with tempfile.TemporaryDirectory() as folder, patch('time.sleep'), \
             patch.object(droid,'Droid',return_value=self.p), \
             patch.object(cls,'wipe',side_effect=lambda:self.events.append('wipe')), \
             patch.object(cls,'area',area), patch.object(cls,'place_all',placed), \
             patch.object(cls,'put',put), patch.object(place,'deselect'), \
             patch.object(place,'menu',side_effect=AssertionError("menu opened")), \
             patch.object(quick.Quick,'walls_only',side_effect=AssertionError("walls only")), \
             patch.object(fast.Fast,'snap',side_effect=AssertionError("fast walls only")), \
             patch.object(main,'settle_up',side_effect=AssertionError("legacy reconciliation")), \
             patch.object(phone,'_stuck',return_value=""), patch.object(tray.Tray,'save'):
            path = Path(folder)/"layout.json"
            path.write_text(json.dumps(self.layout),encoding='utf8')
            phone._run(self.bridge,str(path),self.out,phone.CHINA,mode)
        self.p.tap.assert_not_called()
        self.bridge.choose.assert_not_called()

    def test_steady_no_wall_toggle(self):
        self.run_mobile("steady")
        self.assertEqual(self.events,["wipe","main","prompt",remaining.TESLA,"bomb"])
        self.assertTrue(self.out["ok"])
        self.assertEqual(self.out["栏里还剩"], {})

    def test_fast_no_wall_toggle(self):
        self.run_mobile("fast")
        self.assertEqual(self.events,["wipe","main","prompt",remaining.TESLA,"bomb"])
        self.assertTrue(self.out["ok"])

    def test_skip_finishes_without_input(self):
        self.run_mobile("steady",1)
        self.assertEqual(self.events,["wipe","main","prompt"])
        self.assertEqual(self.out["补摆"]["结果"],"跳过")

    def test_brief_overlay_can_settle_without_retrying_the_layout(self):
        self.p.stayed.side_effect = [None, None, True, True, True]
        self.run_mobile("steady")
        self.assertEqual(self.events, ["wipe","main","prompt",remaining.TESLA,"bomb"])

    def test_camera_movement_after_confirmation_does_not_reenter(self):
        self.p.stayed.return_value = False
        self.run_mobile("fast")
        self.assertEqual(self.events, ["wipe","main","prompt"])
        self.assertEqual(self.out["补摆"]["结果"], "已停止")
        self.assertFalse(self.out["ok"])

    def test_unplaced_building_prevents_prompt(self):
        self.missing = True
        self.run_mobile("steady")
        self.assertEqual(self.events,["wipe","main"])
        self.assertFalse(self.out["ok"])

    def test_rejected_building_left_in_tray_prevents_prompt(self):
        self.frame = editor(self.library,[4,12,63])
        self.run_mobile("fast")
        self.assertEqual(self.events,["wipe","main"])
        self.assertEqual(self.out["主阵核对"]["种类差额"],{"town_hall":1})

    def test_extra_wall_prevents_prompt(self):
        self.frame = editor(self.library,[3,12,63])
        self.run_mobile("steady")
        self.assertEqual(self.events,["wipe","main"])
        self.assertEqual(self.out["主阵核对"]["墙数差额"],1)

    def test_already_filtered_never_blindly_toggles(self):
        self.p.only = True
        self.frame = menu(True)
        with self.assertRaises(pad.Unsafe):
            self.run_mobile("steady")
        self.assertEqual(self.events, ["wipe","main"])
        self.p.tap.assert_not_called()

    def test_failure_after_main_cannot_restart_fast_or_steady(self):
        for mode in ("fast","steady"):
            self.events = []
            with patch.object(remaining,'check_main',side_effect=view.Lost("changed")):
                with self.assertRaises(view.Lost):
                    self.run_mobile(mode)
            self.assertEqual(self.events, ["wipe","main"])
            self.bridge.choose.assert_not_called()

    def test_shifted_tray_keeps_counts_and_ignores_normal_buildings(self):
        for dy in (-10, 0, 11):
            frame = editor(self.library,[4,12,13,63,64,65,66,67,68],dy)
            got = remaining.cards(quick.Quick(resume=None,p=self.p),self.library,frame)
            self.assertEqual([c.kind for c in got],
                             [remaining.TESLA,remaining.TESLA,"bomb","spring","spring","spring","giant","air"])
            self.assertTrue(all(c.count==1 for c in got))

    def test_active_green_switch_without_weakening_clear_guard(self):
        im = menu(True)
        self.assertEqual(pad.menu_reading(im),("full",True))
        self.assertEqual(pad.Base.state_of(im),"open")
        self.assertEqual(pad.menu_reading(menu(False)),("full",False))
        with self.assertRaises(pad.Unsafe):
            place.clear_once(self.p, im)
        self.p.tap.assert_not_called()
        im.paste((35,35,35),(1180,227,1390,271))
        self.assertTrue(pad.menu_reading(im)[0].startswith("E6"))

    def test_press_restored_only_before_original_clear(self):
        with patch('time.sleep'), patch.object(place,'clear_once') as clear:
            self.p.half = Mock(side_effect=[menu(True),menu(True),menu(False),menu(False),menu(False)])
            self.p.tap = Mock()
            quick.Quick(resume=None,p=self.p).prepare_editor()
            self.p.tap.assert_called_once()
            self.assertEqual(self.p.tap.call_args.args[2],"恢复显示")
            self.assertFalse(self.p.only)
            clear.assert_called_once()

if __name__=="__main__":
    unittest.main()
