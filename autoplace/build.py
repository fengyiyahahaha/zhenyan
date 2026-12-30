import json, os, time, sys
import numpy as np
from PIL import Image
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
import pad, view, place as P, edges, tray, digits, audit
from coc_vision.schema import building_size
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = pad.RUN; os.makedirs(RUN, exist_ok=True)

class Shifted(Exception):
    pass
def runs(cells):
    left = set(cells); out = []
    while left:
        best = []
        for x, y in sorted(left):
            for dx, dy in ((1, 0), (0, 1)):
                if (x-dx, y-dy) in left: continue
                r = []; a, b = x, y
                while (a, b) in left: r.append((a, b)); a += dx; b += dy
                if len(r) > len(best): best = r
        out.append(best); left -= set(best)
    return out
def rim(cells):
    return min(min(x, y, 43 - x, 43 - y) for x, y in cells)

class Builder:
    def __init__(s, resume=False, p=None):
        s.p = p or pad.Pad(); s.fail = 0; s.holding = None; s.t = tray.Tray(); s.num = digits.Reader(); s.t0 = time.time(); s.trouble = []; s.done = []; s.busy = set(); s.book = {}; s.bounced = []; s.stats = {'抓放': 0, '纠正': 0, '拖排': 0}; s.walls_names()
        if resume is None: return
        if resume:
            z = json.load(open(RUN + '/cam.json')); im = Image.open(RUN + '/ref.png').convert('RGB'); s.base = Image.open(RUN + '/base.png').convert('RGB')
            view.now.update(o=tuple(z['o']), a=z['a'], ref=view.edge(view.gray(im)), im=im); s.sync(); s.done = json.load(open(RUN + '/done.json'))
        else:
            P.clear(s.p); s.anchor()
    def walls_names(s, have=None):
        s.W = [n for n in dict.fromkeys(s.t.names) if n.startswith('wall')]
        if have: s.W.sort(key=lambda n: -have.get(n, 0))
    def say(s, *a): print(f'{time.time()-s.t0:5.0f}s', *a, flush=True)
    def anchor(s):
        x = s.t.find(s.p, 'mortar') or s.t.find(s.p, 'gold_mine'); s.G = edges.locate(s.p, x); s.base = s.p.half()
        s.base.save(RUN + '/base.png'); view.now['im'].save(RUN + '/ref.png'); json.dump({'o': view.now['o'], 'a': view.now['a']}, open(RUN + '/cam.json', 'w')); s.say('外圈验过，一格半宽', round(view.now['a'], 2))
    def px(s, u, v): x, y = s.G.tile_to_pixel(u, v); return float(x), float(y)
    def seat(s):
        h = s.p.half()
        for R in (130, 420):
            try: return view.grid(h, R)
            except view.Lost: pass
        if True:
            keep = dict(view.now)
            try: return view.calibrate(h)
            finally: view.now.clear(); view.now.update(keep)
    def sync(s):
        for t in range(6):
            try: G = s.seat()
            except view.Lost:
                if t == 5: raise
                time.sleep(0.5); continue
            x, y = map(float, G.tile_to_pixel(0, 0)); dx, dy = x - view.now['o'][0], y - view.now['o'][1]
            if max(abs(dx), abs(dy)) < 25: s.G = G; return
            s.say(f'镜头跑了 {dx:.0f},{dy:.0f}，拖回来'); s.trouble.append('镜头跑了')
            step = lambda v, m: max(-m, min(m, v)); ys = P.OUTSIDE[1] if dy > 0 else 900; x0 = P.OUTSIDE[0] if dy > 0 else 2230
            mx, my = step(dx, 600), step(dy, 420)
            s.p.drag([(x0, ys), (x0 - mx, ys - my)], step=16, settle=300, stride=30, why='拖回镜头'); time.sleep(0.6)
        s.G = s.seat()
    def count(s, name):
        x = s.t.find(s.p, name)
        return 0 if x is None else s.num.read(s.p.recent(0.5), x / 2)
    def sure(s, name):
        a = s.count(name)
        for _ in range(4):
            if not a: s.t.gone.discard(name); time.sleep(0.15)
            s.p.half(); b = s.count(name)
            if b is not None and b == a: return a
            a = b
        return None
    def put(s, name, n, tx, ty, *, source=None):
        if source is not None:
            return s._put_stock(name, n, tx, ty, source)
        if name in s.t.gone: return '没有了'
        try: r = s._put(name, n, tx, ty)
        except BaseException:
            s.drop(); raise
        s.fail = 0 if r == 'ok' else s.fail + 1
        if s.fail in (6, 12): s.say('连着', s.fail, '次没放成，核对镜头'); s.sync()
        if s.fail >= 18: raise P.Miss('连着 18 次没放成，停手')
        return r
    def drop(s):
        if s.holding:
            try: P.move(s.p, s.holding, P.OUTSIDE, wiggle=2); s.p.raw('u 0', '出错，拿到外面松手')
            except OSError: pass
            s.holding = None
    def _put_stock(s, name, n, tx, ty, source):
        """A tray item may only be released on its verified tile or back in the tray."""
        p = s.p
        point = P.stock_target(p, s.px, n, tx, ty)
        if point is None:
            return '落点不可达'
        p.aim(point)
        before = p.half()
        x = source(before)
        if x is None or not 112 <= x <= 2688:
            return '栏已变'
        if not P.stock_visible(p, point, x):
            return '落点不可达'
        ruler = P.Ruler(s.G, n)
        clear = getattr(s, 'clear_ground', None)
        spring = (name == 'spring' and n == 1 and clear is not None and bool(clear[tx, ty])
                  and (tx, ty) not in getattr(s, 'taken', ()))
        trace = getattr(s, 'stock_trace', None)
        if trace is not None:
            trace['拖动目标'] = [round(float(v), 1) for v in point]
            trace['预览'] = []
        s.stats['抓放'] += 1
        p.touch(f'd 0 {x:.0f} {tray.Y};w 60', f'抓 {name} {tx},{ty}')
        s.holding = (x, tray.Y)
        try:
            # Lift vertically from the card and go straight to the target, in one stroke.
            u, v = point
            p.raw(f'w 25;m 0 {x:.1f} 1440;w 150;m 0 {u:.1f} {v:.1f};w 80', '挪')
            s.holding = point
            previous = None
            faint = 0
            corrected = False
            for attempt in range(6):
                if attempt:
                    time.sleep(.08)
                p.check()
                im = p.half()
                score, a, b, runner = ruler.find(im, (tx, ty), R=2, before=before)
                if trace is not None:
                    sample = dict(x=int(a), y=int(b), score=round(float(score), 3),
                                  runner=round(float(runner), 3), tie=bool(ruler.tie))
                    trace['预览'].append(sample)
                if not (score >= .24 and score - runner >= .08) or ruler.tie:
                    previous = None
                    faint = 0
                    continue
                if (a, b) != (tx, ty):
                    faint = 0
                    if previous != (a, b):
                        previous = a, b
                        continue
                    dx, dy = tx - a, ty - b
                    if corrected or max(abs(dx), abs(dy)) > 1:
                        return '预览偏移'
                    q = P.stock_target(p, s.px, n, tx + dx, ty + dy)
                    if q is None or not P.stock_visible(p, q, x):
                        return '预览偏移'
                    P.move(p, point, q, settle=90)
                    if trace is not None:
                        sample['纠偏'] = [int(dx), int(dy)]
                    s.holding = q
                    s.stats['纠正'] = s.stats.get('纠正', 0) + 1
                    corrected = True
                    previous = None
                    continue
                green, red = ruler.color(im, tx, ty)
                if trace is not None:
                    sample.update(green=round(green, 3) if green == green else None,
                                  red=round(red, 3) if red == red else None)
                if red > .24:
                    return '红'
                if red <= .24 and green >= .08:
                    faint = 0
                    if previous != (tx, ty):
                        previous = tx, ty
                        continue
                else:
                    # A spring platform can hide almost all of the sampled edge.
                    # Three arrows alone score at most .75. Require all four plus some green.
                    previous = None
                    weak = (spring and not corrected and score >= .80 and red == 0
                            and 1 / 80 <= green < .08)
                    faint = faint + 1 if weak else 0
                    if trace is not None:
                        sample['弹簧连续帧'] = faint
                    if faint < 3:
                        continue
                p.check()
                if trace is not None:
                    trace['落点依据'] = '弹簧空地与四向箭头连续三帧' if faint else '绿色占地连续两帧'
                p.raw('w 30;u 0', '放')
                s.holding = None
                time.sleep(.08)
                return 'ok'
            return '没看准'
        finally:
            if s.holding is not None:
                s.holding = None
                # Never delegate failed stock drags to the old off-map drop routine.
                if getattr(p, 'at', True) is not None:
                    p.check()
                    p.raw(f'w 190;m 0 {x:.1f} {tray.Y};w 65;u 0', '撤回仓库')
                    if trace is not None:
                        trace['已发撤回'] = True
                    time.sleep(.25)

    def _put(s, name, n, tx, ty):
        s.p.aim(s.px(tx + n/2 + P.off(n), ty + n/2 + P.off(n)))
        x = s.t.find(s.p, name)
        if x is None: return '没有了'
        before = s.p.half()
        cell = s.t.cell; left = s.num.read(before, x / 2); old = s.book.get(cell)
        R = P.Ruler(s.G, n); s.stats['抓放'] += 1
        if old and left is not None and left > old[0]:
            s.t.gone.discard(name); s.bounced += [q for q in old[1] if q and q not in s.bounced]; s.trouble.append(f'弹回来了，是这两座里的一座 {old[1]}')
        s.p.touch(f'd 0 {x:.0f} 1690;w 60', f'抓 {name} {tx},{ty}'); cur = s.holding = (x, 1400); P.move(s.p, (x, 1690), cur, settle=0, wiggle=0)
        fu, fv = tx + n/2 + P.off(n), ty + n/2 + P.off(n); got = None; calm = False
        for k in range(6):
            q = s.px(fu, fv); P.move(s.p, cur, q, settle=50 if k == 0 else 90); cur = s.holding = q; im = s.p.half(); f = R.find(im, (tx, ty), before=before)
            if f[0] < 0.24 or f[0] - f[3] < 0.08:
                time.sleep(0.12); continue
            got = f
            if (f[1], f[2]) == (tx, ty):
                g, r = R.color(im, tx, ty)
                if k < 3 and (R.tie or (n > 1 and max(g, r) < 0.2)):
                    if k == 0 or not calm: calm = True; continue
                if r > 0.3 and g < 0.08 and n > 1:
                    P.move(s.p, cur, P.OUTSIDE, wiggle=2); s.p.raw('u 0', '放不下，拿到外面松手'); s.holding = None; time.sleep(0.3); P.deselect(s.p); im.save(RUN + f'/红_{name}_{tx}_{ty}.png'); return '红'
                if n > 1 and max(g, r) < 0.05: s.trouble.append(f'{name} ({tx},{ty}) 放的时候看不见占地块，可能被前面的挡住')
                s.p.raw('w 30;u 0', '放'); s.holding = None; time.sleep(0.08)
                if left is not None: s.book[cell] = (left - 1, ((name, n, tx, ty), old[1][0] if old else None))
                return 'ok'
            s.stats['纠正'] += 1; fu += tx - f[1]; fv += ty - f[2]
        im.save(RUN + f'/没看准_{name}_{tx}_{ty}.png'); P.move(s.p, cur, P.OUTSIDE, wiggle=2); s.p.raw('u 0', '没看准，拿到外面松手'); s.holding = None; time.sleep(0.3); P.deselect(s.p); return '没看准'
    def look(s):
        P.deselect(s.p); s.sync(); im = tray.home(s.p); seen = {}
        for _ in range(12):
            r = s.t.read(im)
            for x, k, name, d in r:
                if 60 < x < 1330 and k not in seen and name != '?': seen[k] = s.num.read(im, x)
            if any(c[2] == '其他' for c in r): break
            tray.scroll(s.p, -1500); im = s.p.half()
        return seen
    def settle(s, what):
        lost = []
        for t in range(3):
            seen = s.look()
            for k, (left, pair) in list(s.book.items()):
                if (seen.get(k) or 0) > left: s.bounced += [q for q in pair if q and q not in s.bounced]; s.trouble.append(f'弹回来了，是这两座里的一座 {pair}')
            s.book = {}; s.t.gone = set(); todo, s.bounced, lost = s.bounced, [], []
            if not todo: return []
            s.say(f'{what}：补弹回来的', [q[0] + str(q[2:]) for q in todo])
            for name, n, tx, ty in todo:
                rec = [name, tx, ty]
                for alt in ([name] if not name.startswith('wall') else [name, *s.W]):
                    r = s.put(alt, n, tx, ty)
                    if r != '没有了': break
                if r == '没看准':
                    lost.append((name, tx, ty, r))
                    if rec in s.done: s.done.remove(rec); json.dump(s.done, open(RUN + '/done.json', 'w'))
        return lost
    def arrow(s, c, d, wait=1.2):
        t = time.time()
        while time.time() - t < wait:
            A = np.asarray(s.p.half(), dtype=np.int16); r, g, b = A[..., 0], A[..., 1], A[..., 2]; m = (g > 212) & (g > b + 38) & (g > r + 12); k = 0
            for K in (2.2, 2.35, 2.5):
                x, y = s.px(c[0] + .5 + K*d[0], c[1] + .5 + K*d[1]); k = max(k, int(m[int(y/2)-4:int(y/2)+5, int(x/2)-6:int(x/2)+7].sum()))
            if k >= 8: return True
            time.sleep(0.08)
        return False
    def singles(s, cells):
        bad = []
        for c in cells:
            for name in [*s.W[1:], s.W[0]]:
                r = s.put(name, 1, *c)
                if r != '没有了': break
            if r != 'ok': bad.append(c); s.trouble.append(f'单块城墙 {c} {r}')
        return bad
    def line(s, r):
        if len(r) < 4: return s.singles(r)
        n = len(r) - 1; big = s.W[0]; have = s.sure(big)
        if have is None or have <= len(r) + 3: return s.singles(r)
        a, d = r[0], (r[1][0] - r[0][0], r[1][1] - r[0][1]); res = s.put(big, 1, *a)
        if res != 'ok': s.trouble.append(f'城墙排头 {a} {res}'); return s.singles(r)
        if not s.arrow(a, d):
            s.trouble.append(f'城墙排 {a} 没有箭头，改一块块放'); return s.singles(r[1:])
        L = n + 1.0; A = s.px(a[0] + .5 + 2.0*d[0], a[1] + .5 + 2.0*d[1]); B = s.px(a[0] + .5 + L*d[0], a[1] + .5 + L*d[1]); s.stats['拖排'] += 1
        s.p.touch(f'd 0 {A[0]:.1f} {A[1]:.1f};w 60', f'拖箭头 {a} {d} {n}'); P.move(s.p, A, B, settle=130); s.p.raw('w 20;u 0', '放一排'); time.sleep(0.25)
        s.sync(); left = s.sure(big); s.book.pop(s.t.cell, None)
        if left is None or left == 0:
            s.trouble.append(f'城墙排 {a} 没读清剩几块'); return []
        used = have - left
        if used == len(r): return []
        s.trouble.append(f'城墙排 {a} 要 {len(r)} 块，用了 {used} 块'); s.say('!!', s.trouble[-1])
        if 0 <= used < len(r): return s.singles(r[max(1, used):])
        if used - len(r) > 3: raise P.Miss(f'城墙排 {a} 多用了 {used - len(r)} 块，不对劲，停手')
        for c in [(r[-1][0] + d[0]*k, r[-1][1] + d[1]*k) for k in range(used - len(r), 0, -1)]: s.take(c)
        return []
    def take(s, c):
        if not (0 <= c[0] < 44 and 0 <= c[1] < 44): return
        P.deselect(s.p); s.p.tap(*s.px(c[0] + .5, c[1] + .35), why=f'选中多的墙 {c}'); time.sleep(0.4); h = s.p.half()
        if min(h.getpixel((720, 735))[:2]) > 170: s.p.tap(1528, 1370, '移除'); time.sleep(0.3)
        P.deselect(s.p)
    def walls(s, W):
        s.busy = set()
        R = sorted(runs(W), key=lambda r: (rim(r) > 1, -len(r), rim(r))); bad = []
        for i, r in enumerate(R):
            if ['wall', *r[0], *r[-1]] in s.done: s.busy |= set(r); continue
            miss = s.line(r) or []; bad += miss; s.busy |= set(r)
            if not miss: s.done.append(['wall', *r[0], *r[-1]]); json.dump(s.done, open(RUN + '/done.json', 'w'))
            if i % 8 == 7: s.say(f'城墙 {i+1}/{len(R)} 排')
        bad += [(q[1], q[2]) for q in s.settle('城墙')]; return bad
    def only_walls(s):
        P.deselect(s.p); P.menu(s.p, True); s.p.tap(2540, 498, '只显示城墙', allow=('open',)); time.sleep(0.8); P.menu(s.p, False); time.sleep(0.4)
        G = view.grid(s.p.half()); im = s.p.shot()
        P.menu(s.p, True); s.p.tap(2540, 498, '恢复显示', allow=('open',)); time.sleep(0.8); P.menu(s.p, False); s.sync(); return im, G
    def patch(s, W):
        s.t.gone = set(); n = sum(s.count(w) or 0 for w in s.W)
        if not n: return 0
        im, G = s.only_walls(); im.save(RUN + '/only_walls.png'); f = audit.detail(im, G, W); order = sorted(W, key=lambda c: f[c]); s.say(f'还剩 {n} 块墙，最像空着的格', order[:n+3])
        for c in order[:n + 12]:
            s.t.gone = set()
            name = next((w for w in s.W if s.count(w)), None)
            if name is None: break
            was = sum(s.count(w) or 0 for w in s.W); s.put(name, 1, *c); time.sleep(0.2); P.deselect(s.p)
            if sum(s.count(w) or 0 for w in s.W) < was: s.trouble.append(f'补上漏掉的墙 {c}')
        s.book = {}; return sum(s.count(w) or 0 for w in s.W)
    def inventory(s):
        s.strangers = False; im = tray.home(s.p); got = {}; read = lambda im: [(x, k, name, s.num.read(im, x)) for x, k, name, d in s.t.read(im)]; key = lambda r: [q[1:] for q in r]
        for _ in range(12):
            r = read(im); end = False
            for _ in range(4):
                again = read(s.p.half()); same = key(again) == key(r); r = again
                if same: break
            else: s.unread = True
            for x, k, name, c in r:
                if name == '其他': end = True
                if name == '?' and 60 < x < 1330 and not end: s.strangers = True
                if name in ('?', '其他') or k in got or not 60 < x < 1330: continue
                got[k] = (name, c)
            if end: break
            tray.scroll(s.p, -1500); im = s.p.half()
        s.slots = {k: (name, c if c is not None else 1) for k, (name, c) in got.items()}; out = {}
        for name, c in got.values(): out[name] = out.get(name, 0) + (c if c is not None else 1)
        return out
    def building(s, b):
        n = building_size(b['type']); r = s.put(b['type'], n, b['tx'], b['ty'])
        if r in ('红', '没看准'):
            s.trouble.append(f"{b['type']} ({b['tx']},{b['ty']}) {r}"); s.say('!!', s.trouble[-1]); s.sync()
        return r
    def buildings(s, B, done=()):
        order = {n: i for i, n in reversed(list(enumerate(s.t.names)))}
        far = lambda b: min(b['tx'], b['ty'], 44 - b['tx'] - building_size(b['type']), 44 - b['ty'] - building_size(b['type']))
        s.busy |= {(q[1]+i, q[2]+j) for q in done if q[0] != 'wall' for i in range(building_size(q[0])) for j in range(building_size(q[0]))}
        lo = sorted(map(far, B))[len(B) // 6] if B else 0; todo = [b for b in B if [b['type'], b['tx'], b['ty']] not in done]; bad = []; k = 0
        for outer in (True, False):
            for b in sorted([b for b in todo if (far(b) <= lo) == outer], key=lambda b: (order.get(b['type'], 99), b['tx'] + b['ty'])):
                r = s.building(b)
                if r == '红' and outer:
                    s.say('外圈放不下，回去重验有效区域'); P.deselect(s.p); x = next((q for q in (s.t.find(s.p, m) for m in ('mortar', 'gold_mine', 'elixir_collector', 'gold_storage')) if q), None)
                    if x and edges.check(s.p, s.G, x, busy=s.busy) not in ((0, 0), None): raise Shifted('有效区域认错了，前面摆的都偏了，要清空重来')
                if r == 'ok': k += 1; s.mark(b)
                else: bad.append((b, r))
                if k % 20 == 0 and r == 'ok': s.say(f'建筑 {k}/{len(todo)}'); s.sync()
            if outer: s.say(f'外圈 {k} 座放完')
        again = []
        for b, r in bad:
            r2 = s.building(b) if r != '没有了' else r
            if r2 == 'ok': s.mark(b)
            else: again.append((b['type'], b['tx'], b['ty'], r2))
        return again + s.settle('建筑')
    def mark(s, b):
        n = building_size(b['type']); s.busy |= {(b['tx'] + i, b['ty'] + j) for i in range(n) for j in range(n)}
        s.done.append([b['type'], b['tx'], b['ty']]); json.dump(s.done, open(RUN + '/done.json', 'w'))
