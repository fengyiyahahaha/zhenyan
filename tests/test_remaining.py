"""Offline tests with the shipped tray library. No Android device or game connection."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'autoplace'), str(ROOT)]
import build
import digits
import droid
import pad
import phone
import remaining as r
import tray


def grid():
    return NS(taken=set(), added=[], G=None, px=lambda x, y: (100 + x*20, 100 + y*20),
              p=NS(halved=False, only=False, state=lambda: "closed", state_of=lambda im: "closed",
                   check=Mock(), tell=Mock(), stayed=Mock(return_value=True),
                   hit=lambda: False, b=NS(stopped=lambda: False)))


class Planning(unittest.TestCase):
    def test_complete_rings(self):
        for n in (1, 2):
            points = r.positions(n)
            m = 44 - n
            self.assertEqual(len(points), (m + 1) ** 2)
            self.assertEqual(set(points), {(x,y) for x in range(m+1) for y in range(m+1)})
            self.assertEqual(set(points[:4]), {(0,0), (m,0), (0,m), (m,m)})
            self.assertEqual({(x in (0,m), y in (0,m)) for x,y in points[4:8]}, {(True,False), (False,True)})
            self.assertEqual({(x==0, x==m, y==0, y==m) for x,y in points[4:8]},
                             {tuple(j==i for j in range(4)) for i in range(4)})
            self.assertTrue(all(x in (0,m) or y in (0,m) for x,y in points[:4*m]))

    def test_obstacles_and_corrections(self):
        s = grid()
        s.taken = {(42, 42)}
        s.added = [("wall",0,43), (r.TESLA,10,10)]
        used = r.occupied(s,[dict(type=r.TESLA,tx=0,ty=0)],[(43,0)])
        self.assertEqual(len(used), 11)
        self.assertEqual(r.vacancy(s,2,used,set()),(21,0))
        self.assertEqual(r.vacancy(s,2,used,{(2,21,0)}),(21,42))

    def test_interior_and_full(self):
        s = grid()
        rim = {(x,y) for x,y in r.positions(1) if x in (0,43) or y in (0,43)}
        for n in (1,2):
            self.assertEqual(r.vacancy(s,n,rim,set()), (1,1))
        all_cells = set(r.positions(1))
        self.assertIsNone(r.vacancy(s,1,all_cells,set()))
        self.assertIsNone(r.vacancy(s,2,all_cells-{(19,20)},set()))
        self.assertEqual(r.vacancy(s,2,all_cells-r.cells_at(2,19,20),set()), (19,20))

    def test_viewport(self):
        s = grid()
        s.p.halved = True
        s.p.side = lambda pts: 0 if pts[0][0] > 500 else None
        self.assertEqual(r.vacancy(s,1,set(),set()),(43,43))
        s.p.halved = False
        s.px = lambda x,y: (1400,1700)
        self.assertIsNone(r.vacancy(s,2,set(),set()))


class Inventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = tray.Tray(saved=False)

    def setUp(self):
        self.s = grid()
        self.s.num = digits.Reader()
        self.bridge = Mock()
        self.bridge.confirmRemaining.return_value = 2
        self.out = {}
        self.s.p.half = lambda: self.frame(*self.rows)
        self.s.put = Mock(side_effect=self.put)
        for name in ('time.sleep','remaining.tray.home','remaining.place.deselect'):
            m = patch(name)
            m.start()
            self.addCleanup(m.stop)

    def frame(self, *rows):
        im = Image.new("RGB", (1400,920), (40,43,41))
        for j,i in enumerate(rows):
            x = round(tray.FIRST + j * tray.PITCH)
            im.paste((40,190,245), (x-68,772,x+69,905))
            im.paste(Image.fromarray(self.lib.icons[i].astype("uint8")), (x-53,800))
        return im

    def put(self, name, n, x, y, source):
        center = source(self.s.p.half())
        if center is None:
            return "栏已变"
        index = round((center/2 - tray.FIRST) / tray.PITCH)
        self.assertEqual(r.TYPES[self.rows[index]],name)
        self.assertEqual(n, 2 if name in (r.TESLA,'giant') else 1)
        self.rows.pop(index)
        return "ok"

    def offer(self, *rows, buildings=()):
        self.rows = list(rows)
        r.offer(self.bridge, self.s, buildings, [], self.out)
        return self.out["补摆"]

    def test_library_and_negative_classes(self):
        self.assertEqual(len(self.lib.icons),74)
        self.assertEqual(len(r.TYPES),13)
        for i,a in enumerate(self.lib.icons):
            for delta in (0,4,-4):
                im = np.roll(a.astype('float32'), delta, axis=1)
                self.assertEqual(r.identify(self.lib,im), r.TYPES.get(i), (i,delta))
        self.assertIsNone(r.identify(self.lib,np.zeros_like(im)))
        for seq in ([12,63,64,67,69,70,71,73], [13,65,66,68,72]):
            found = r.cards(self.s,self.lib,self.frame(*seq))
            self.assertEqual([(c.kind,c.count) for c in found], [(r.TYPES[i],1) for i in seq])

    def test_explicit_consent(self):
        for answer in (0,1,3,None):
            self.bridge.confirmRemaining.return_value = answer
            self.assertEqual(self.offer(63,12)["已放"],[])
        self.s.put.assert_not_called()
        tray.home.assert_not_called()
        self.bridge.choose.assert_not_called()

    def test_priorities_and_normal_items(self):
        result = self.offer(3,63,64,67,12,69,70,71,73)
        self.assertEqual(result["结果"],"完成")
        self.assertEqual(self.rows,[3])
        self.assertEqual([t for t,x,y in result["已放"]], [r.TESLA,"giant","bomb","spring","air","mine","skeleton","tornado"])
        used = set()
        for kind,x,y in result["已放"]:
            area = r.cells_at(2 if kind in (r.TESLA,"giant") else 1,x,y)
            self.assertFalse(used & area)
            used.update(area)
        self.assertEqual(len(used),14)

    def test_tesla_cap(self):
        self.s.added = [(r.TESLA,4,4)]
        result = self.offer(12,63,buildings=[dict(type=r.TESLA,tx=0,ty=y) for y in range(0,8,2)])
        self.assertEqual(result["明细"], {"炸弹":1})
        self.assertEqual(self.rows,[12])

    def test_red_cell_retry(self):
        self.s.put.side_effect = lambda *a,**kw: "红" if self.s.put.call_count==1 else self.put(*a,**kw)
        self.assertEqual(self.offer(63)["已放"], [("bomb",43,43)])

    def test_larger_item_does_not_block_smaller(self):
        self.s.taken = set(r.positions(1))-{(13,7)}
        result = self.offer(67,63)
        self.assertEqual(result["已放"],[("bomb",13,7)])
        self.assertEqual(result["放不下"],["巨型炸弹"])

    def test_unknown_quantity(self):
        self.s.num.read = lambda im,x:None
        self.assertTrue(self.offer(71)["未核实"])
        self.s.put.assert_not_called()

    def test_uncertain_or_changed_view(self):
        self.s.p.stayed.return_value = False
        self.assertEqual(self.offer(63)["结果"],"已停止")
        self.assertEqual(self.rows,[63])
        self.s.p.state = lambda: 'open'
        self.assertEqual(self.offer(63)["结果"],"已停止")
        self.assertEqual(self.s.put.call_count,1)

    def test_another_level_replaces_same_slot(self):
        result = self.offer(64,65,66,68,69)
        self.assertEqual(result["明细"], {"弹簧陷阱":3, "空中炸弹":2})

    def test_tray_scroll_second_page_and_camera_retry(self):
        self.s.p.stayed.side_effect = [None,True]
        with patch('tray.scroll', side_effect=lambda *args:self.rows.__setitem__(slice(None),[1,2,67])) as scroll:
            result = self.offer(*range(9))
        self.assertEqual(result["明细"], {"巨型炸弹":1})
        scroll.assert_called_once()
        self.assertEqual(self.s.put.call_count,2)

    def test_stop_after_consent(self):
        self.s.p.check.side_effect = [None, pad.Stopped("停止")]
        self.assertEqual(self.offer(12)["结果"], "已停止")
        tray.home.assert_not_called()
        self.s.put.assert_not_called()

    def test_count_not_reduced(self):
        self.s.put.side_effect = lambda *a,**kw: "ok"
        result = self.offer(63)
        self.assertEqual(result["结果"], "已停止")
        self.assertEqual(result["已放"], [])
        self.assertEqual(self.s.put.call_count,1)

    def test_count_must_decrease_one_at_a_time(self):
        self.s.num.read = lambda im,x:self.count
        def decrement(*a,**kw):
            self.count -= 1
            if self.count == 0: self.rows.clear()
            return "ok"
        self.count = 3
        self.s.put.side_effect = decrement
        self.assertEqual(len(self.offer(67)["已放"]),3)
        self.count = 3
        self.s.put.side_effect = lambda *a,**kw:self.rows.clear() or "ok"
        self.assertEqual(self.offer(67)["结果"],"已停止")

    def test_both_modes_after_audit(self):
        s = self.s
        s.new_look = s.unknown = s.spent = s.total = 0
        s.rest = {r.TESLA:1}
        s.t = Mock()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'layout.json'
            path.write_text(json.dumps(dict(buildings=[],walls=[])),encoding='utf8')
            for mode in ('fast','steady'):
                self.rows = [12,63]
                report = dict(slot=0)
                with patch.object(droid,'Droid',return_value=s.p), \
                     patch.object(phone,'_'+mode,return_value=(s,[],[],[],"",[])), \
                     patch.object(phone,'_faults',return_value=[]):
                    phone._run(self.bridge, str(path), report, phone.CHINA, mode)
                self.assertEqual(report["栏里还剩"], {})
                self.assertTrue(report["ok"])
                self.assertEqual(len(report["补摆"]["已放"]), 2)
                self.assertIn("尚未保存",report["text"])
        self.assertEqual(self.bridge.confirmRemaining.call_count, 2)

    def test_projected_drag_and_real_arrow_masks(self):
        # Only the screen and the Android input sink are simulated. Use the actual
        # projection, tray matcher, badge reader, Builder, arrow search and masks.
        p = self.s.p
        p.state_of = pad.Base.state_of
        p.aim = Mock()
        p.touch = Mock()
        s = build.Builder(resume=None, p=p)
        s.G = r.view.fixed_view(1400.,180.,19.)
        s.taken, s.added = set(), []
        for icon, n in ((12,2), (63,1)):
            frames = []
            for rows in ([icon],[]):
                im = self.frame(*rows)
                im.putpixel((1318,440),(247,249,234))
                im.putpixel((1345,425),(251,253,240))
                frames.append(im)
            drag = frames[0].copy()
            x,y = s.px(n/2,n/2)
            drag.paste((43,148,35),(int(x/2)-27,int(y/2)-27,int(x/2)+28,int(y/2)+28))
            k = n/2+.54
            for u,v in ((0,k),(k,0),(0,-k),(-k,0)):
                x,y = (round(t/2) for t in s.px(n/2+u,n/2+v))
                drag.paste((40,220,45),(x-4,y-3,x+5,y+4))
            def send(ops,why):
                if why == '放':
                    frames.pop(0)
                elif why != '挪':
                    self.fail(why)
            p.raw = send
            p.half = lambda: drag if s.holding else frames[0]
            report = {}
            r.offer(self.bridge, s, [], [], report)
            self.assertEqual(report["补摆"]["已放"],[(r.TYPES[icon],0,0)])
            self.assertIsNone(s.holding)
        self.assertEqual(p.touch.call_count,2)


class Guards(unittest.TestCase):
    def test_incomplete_main_layout(self):
        s = grid()
        self.assertTrue(phone.can_offer(s,s.p,[],[],[],[]))
        for args in (([1],[],[],[]), ([],[1],[],[]), ([],[],[1],[]), ([],[],[],["白圈没查成"]),
                     ([],[],[],[],[[1],[],[],[]])):
            self.assertFalse(phone.can_offer(s,s.p,*args))
        for key in ('over','kinds','wall_short','wall_more','unread'):
            setattr(s,key,1)
            self.assertFalse(phone.can_offer(s,s.p,[],[],[],[]))
            delattr(s,key)
        s.p.b.stopped = lambda: True
        self.assertFalse(phone.can_offer(s,s.p,[],[],[],[]))

    def test_checked_drag_preserves_main_ledger(self):
        s = build.Builder.__new__(build.Builder)
        s.p, s.G, s.holding, s.stats = Mock(),Mock(),None,{"抓放":0}
        s.px = lambda u,v:(700,560)
        s.book = {"prior":(1,())}
        with patch('time.sleep'),patch('place.move'),patch('place.Ruler') as ruler:
            check = ruler.return_value
            check.find.return_value = (1,4,5,0)
            for color,tie,expected in [((0,1),False,'红'),((np.nan,0),False,'没看准'),
                                       ((1,0),True,'没看准'),((1,0),False,'ok')]:
                check.color.return_value,check.tie = color,tie
                self.assertEqual(s.put("bomb",1,4,5,source=lambda im:144),expected)
                self.assertIsNone(s.holding)
            self.assertEqual(s.put("bomb",1,4,5,source=lambda im:None),'栏已变')
        self.assertEqual(s.book,{"prior":(1,())})
        self.assertEqual(s.stats["抓放"],4)


if __name__ == '__main__':
    unittest.main()
