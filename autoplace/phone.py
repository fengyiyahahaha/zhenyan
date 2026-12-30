import json, os, sys, time, traceback
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
for q in (os.path.join(HERE, ".."), HERE):
    if q not in sys.path: sys.path.insert(0, q)


class Tee:
    def __init__(self, path, old): self.f, self.old, self.t = open(path, "w", encoding="utf-8"), old, time.time()
    def write(self, s):
        if s.strip() and not self.f.closed:
            try:
                self.f.write(f"{time.time() - self.t:6.1f} {s.rstrip()}\n")
                self.f.flush()
            except OSError:
                self.close()
        return self.old.write(s)
    def flush(self): self.old.flush()
    def close(self):
        try: self.f.close()
        except OSError: pass


ENGINE_REV = 19


def _panel(result, im, dialog=False):
    import base64
    import io
    if im is not None:
        buf = io.BytesIO()
        box = (372, 291, 1028, 674) if dialog else (1180, 0, 1400, 600)
        im.crop(box).save(buf, "PNG")
        result["panel"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return json.dumps(result, ensure_ascii=False)


def inspect_editor(bridge, model=None):
    """Read-only path. No navigation, gestures, layout access or screenshot files."""
    import droid
    import pad
    import place
    import screen

    if not bridge.ask("只检测。请进入编辑，展开右侧菜单，再点这里", "菜单已展开"):
        return json.dumps({"text": "已取消检测，未操作游戏"})
    size = screen.real(bridge)
    p = droid.Droid(screen.fit(bridge, size))
    p.menu_model = model
    result = {}
    try:
        im = place.ready(p, "只读检测")
        if not p.opened:
            note = "识别到收起的扳手。请先展开右侧菜单再检测"
        else:
            state, only = pad.menu_reading(im)
            note = "菜单已展开，" + ("移除全部为灰色，场地已清空" if state == "empty" else "移除全部为绿色，建筑在场")
            if only:
                note += "，只显示城墙已开启"
    except pad.Stopped:
        return json.dumps({"text": "已停止检测，未操作游戏"})
    except pad.Unsafe as error:
        note = str(error)
    if p.menu_note:
        note += " · " + p.menu_note
    result["text"] = f"只读 {size[0]}×{size[1]} · {note}。未操作游戏"
    return _panel(result, p.last[1])


def run(bridge, layout, folder, slot, game, mode="", model=None, log_dir=None):
    failed_frame = None
    dialog = False
    os.makedirs(folder, exist_ok=True)
    os.environ["COC_RUN"] = folder
    t0 = time.time()
    out = {"ok": False, "text": "", "slot": int(slot), "engine": ENGINE_REV}
    old = sys.stdout
    if log_dir is None:
        log_dir = folder
    if log_dir:
        try: sys.stdout = Tee(os.path.join(log_dir, "log.txt"), old)
        except OSError: log_dir = ""
    try:
        import screen
        # The app always passes slot 0. Let the user enter the editor first.
        if not int(slot) and not confirm_location(bridge):
            out["text"] = UNTOUCHED
        else:
            if not int(slot):
                bridge.strict(True)
            bridge = screen.fit(bridge)
            if not mode:
                mode = "fast" if os.environ.get("COC_FAST") == "1" or os.path.exists(os.path.join(folder, "fast")) else "steady"
            _run(bridge, layout, out, game, mode, model, log_dir)
    except Exception as e:
        import pad
        kind = {pad.Stopped: "停下了", pad.Unsafe: "停下了"}.get(type(e), "没摆成"); done = out.get("补过") or []
        reason = "E10 切换菜单时未认清画面，未完成勿保存" if str(e) == "不在编辑画面" else str(e)
        hand = out.get("手")
        if isinstance(e, pad.Unsafe) and hand is not None and getattr(hand, "editor_phase", ""):
            failed_frame = hand.last[1]
            dialog = hand.editor_phase == "等待移除确认框"
            if hand.editor_phase not in reason:
                reason = hand.editor_phase + " · " + reason
            if hand.menu_note and "E11" in reason:
                reason += "（" + hand.menu_note + "）"
        more = [getattr(bridge, "stuck", ""), _stuck(bridge, hand) if hand and not getattr(hand, "editor_phase", "") else "",
                f"开始修之前：{out['修之前']}" if out.get("修之前") else "",
                f"照白圈补过 {len(done)} 处，没核实（" +
                "、".join("城墙" if q[0] == "wall" else chinese(q[0]) for q in done) + "）" if done else "",
                "中途离开过编辑画面" if getattr(h := out.pop("手", None), "away", False)
                or getattr(h, "gone", False) else ""]
        out["text"] = f"{kind}：{reason}" + "".join("。" + q for q in more if q)
        out["detail"] = traceback.format_exc(); print(out["detail"], flush=True)
    finally:
        if isinstance(sys.stdout, Tee) and sys.stdout is not old:
            sys.stdout.close()
        sys.stdout = old
        out.pop("手", None)
    out["用时"] = round(time.time() - t0, 1)
    if log_dir:
        try:
            path = os.path.join(log_dir, "report.json")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        except OSError:
            out["text"] += " 诊断报告未写入，请检查存储空间。"
    return _panel(out, failed_frame, dialog)


def _stuck(bridge, p):
    only, menu = getattr(p, "only", False), getattr(p, "opened", False); sure = out = False
    try:
        import place; from droid import Droid, H2, W2; from PIL import Image
        for _ in range(3):
            b = bytes(bridge.shot(False))
            if len(b) == W2 * H2 * 4:
                im = Image.frombuffer("RGBA", (W2, H2), b, "raw", "RGBA", 0, 1).convert("RGB"); st = Droid.state_of(im); sure = True; menu = st == "open"; out = st == "other"; only = place.only_on(im) if menu else only if st == "closed" else False; break
            if b[:1] == bytes([97]): break
    except Exception as e: print("  没看成停在哪：", e, flush=True)
    seen = sure and only is not None
    return "，".join(q for q in ("现在不在编辑画面，扳手键刚按过，这一格可能已经被保存了，去看一眼" if out and getattr(p, "knows_idle", False) and getattr(p, "owed", False) and not getattr(p, "gone", False) and not getattr(p, "away", False) else "",
                                "" if only is False else "画面停在“只显示城墙”，建筑没丢，在菜单里再点一下它就恢复" if seen else "要是看不见建筑，那是“只显示城墙”还开着，在菜单里再点一下就恢复",
                                "" if not menu else "菜单还开着，原来扳手的位置现在是“稍后完成”，点了会保存" if sure else "要是菜单开着，原来扳手的位置就是“稍后完成”，点了会保存") if q)


def run_from(code, bridge, *rest):
    import importlib; names = [f[:-3] for f in os.listdir(code) if f.endswith(".py")]; drop = lambda: [sys.modules.pop(n, None) for n in names]
    drop(); sys.path.insert(0, code)
    try: return importlib.import_module("phone").run(bridge, *rest)
    finally: sys.path[:] = [q for q in sys.path if os.path.abspath(q) not in (os.path.abspath(code), os.path.abspath(os.path.join(code, "..")))]; drop()


def chinese(name):
    path = os.path.join(HERE, "..", "data", "buildings.json")
    with open(path, encoding="utf-8") as file:
        L = json.load(file)
    L = L if isinstance(L, list) else L["buildings"]
    return next((b["name_zh"] for b in L if b["id"] == name), name)


UNTOUCHED = "你点了停止，还没动你的阵型"


def confirm_location(bridge):
    return bridge.ask("请进入备用阵型编辑。确认后将移除这里的全部建筑", "就摆这里")


def _enter(n, p, bridge, out, game):
    """Explicit slot selection for the existing developer interface only."""
    import nav, pad
    if game == CHINA and not getattr(bridge, "other", False): bridge.say("打开阵型编辑器"); where = n.to_list()
    else: where = n.wait(("edit", "menu"), 300, lambda: getattr(bridge, "hint", "请自己点开要用的阵型位，进编辑画面"), after=0, end="等太久没进到编辑画面。准备好以后，回应用再点一次“摆上去”")
    if where in ("edit", "menu"):
        if not bridge.ask("会清空这个位置，别选正在用的", "就摆这里"): out.pop("猜的", None); raise pad.Stopped(UNTOUCHED)
        p.last = (0.0, None)
        p.confirmed_menu = where == "menu"
        bridge.say("核对编辑菜单，请保持画面不动")
        return
    if out["slot"] <= 0:
        words = "点一下要摆到哪一格，再点右边。选中的那格会被清空"
        while True:
            if not bridge.ask(words, "就用它"): out.pop("猜的", None); raise pad.Stopped(UNTOUCHED)
            words = n.here()
            if not words: break
        bridge.say("进你选中的那格"); n.enter(0); return
    while True:
        bridge.say(f"进第 {out['slot']} 个阵型位")
        try: n.pick(out["slot"]); break
        except nav.Taken as e:
            words = str(e); out["slot"] = 0
            while not out["slot"]:
                if not bridge.ask(words, "就用它"): out.pop("猜的", None); raise pad.Stopped(UNTOUCHED)
                k, words = n.which(); out["slot"] = k or 0
    n.enter(out["slot"])


CHINA = "com.tencent.tmgp.supercell.clashofclans"
def _run(bridge, layout, out, game, mode, model=None, log_dir=None):
    bridge.say("准备中"); import droid, main, nav, pad, view, place; view.begin()
    with open(layout, encoding="utf-8") as file:
        L = json.load(file)
    out["猜的"] = guessed(L); B = L["buildings"]; W = [tuple(c[:2]) for c in L["walls"]]; p = out["手"] = droid.Droid(bridge); out["laps"] = laps = [["准备", 0]]; out["trouble"] = []; t = time.time()
    p.log_dir = log_dir
    out["目标数量"] = {"建筑": len(B), "城墙": len(W)}
    p.menu_model = model
    quick = mode == "fast"
    out["模式"] = "快速" if quick else "稳定"
    if out["slot"]:
        _enter(nav.Nav(p, bridge.say), p, bridge, out, game)
        bridge.strict(True)
    else:
        p.confirmed_menu = False  # No assumption about the wrench until a fresh frame arrives.
    laps.append(["进编辑画面", round(time.time() - t, 1)])
    s, bad, left, odd, own, ring = quick and _fast(bridge, p, L, B, W, out) or _steady(bridge, p, B, W, out)
    out.update({"城墙没放好": [list(map(int, c)) for c in bad], "建筑没放上": [list(map(str, q)) for q in left], "建筑没放准": [list(map(str, q)) for q in odd], "摆阵用时": s.spent, "连核对用时": s.total})
    parts = _faults(s, p, L, W, bad, left, odd, ring); kinds = getattr(s, "kinds", {}); short = getattr(s, "wall_short", 0); away = [q for q in left if q[3] == "没放上"]; none = [q for q in left if q[3] != "没放上"]
    spare = {}; owe = Counter(q[0] for q in away) + Counter({n: d for n, d in kinds.items() if d > 0})
    for n, q in getattr(s, "rest", {}).items():
        k = "城墙" if n.startswith("wall") else chinese(n); q -= owe.get(n, 0)
        if q > 0: spare[k] = spare.get(k, 0) + q
    if s.unknown and not none: spare["图标没见过的"] = s.unknown
    lost = _lost(p)
    if lost:
        parts.append("已离开编辑画面，请先检查当前阵型")
    if len(parts) == bool(s.new_look):
        try: s.t.save()
        except OSError as e: print("  新图标没存成，下次再认", e, flush=True)
    if spare.get("城墙") and short > 0: spare["城墙"] -= short; spare = {k: v for k, v in spare.items() if v > 0}
    where = _stuck(bridge, p) if parts else ""
    extra = "本轮未补摆，请先核对主阵，未完成勿保存。"
    if not lost and (not W or s.wall_have >= len(W)) and can_offer(s, p, bad, left, odd, ring):
        import remaining
        extra = remaining.offer(bridge, s, B, W, out)
        tesla = chinese("hidden_tesla")
        count = out["补摆"].get("明细", {}).get(tesla, 0)
        if count and tesla in spare:
            spare[tesla] -= count
            if spare[tesla] <= 0:
                del spare[tesla]
    out["栏里还剩"] = spare; more = "、".join(f"{k} {q}" for k, q in spare.items())
    out["ok"] = not parts and out.get("补摆", {}).get("结果") not in ("已停止", "部分", "取消")
    out["text"] = (where + "。" if where else "") + ("主阵摆放结束，尚未保存。" + own if not parts else "主阵待核对，" + "，".join(parts) + "。") + extra + (f"另请检查仓库：{more}。" if more else "")


def can_offer(s, p, bad, left, odd, ring, final=()):
    return not (bad or left or odd or any(final[:2]) or not hasattr(s, "taken") or
                any(getattr(s, key, False) for key in ("kinds", "over", "wall_more", "wall_short", "unread")) or
                p.hit() or p.b.stopped() or getattr(p, "gone", False) or getattr(p, "away", False) or
                any(word in q for q in ring for word in ("离开", "没查成", "没再看", "栏里多出")))


def _lost(p):
    import pad
    try: return p.state() == "other" and p.state() == "other"
    except (pad.Stopped, pad.Unsafe): return False


def _faults(s, p, L, W, bad, left, odd, ring):
    import audit
    short = getattr(s, "wall_short", 0); lack = max(0, len(W) - s.wall_have); kinds = getattr(s, "kinds", {}); away = [q for q in left if q[3] == "没放上"]; none = [q for q in left if q[3] != "没放上"]
    names = lambda q: "、".join(f"{'城墙' if k == 'wall' else chinese(k)} {v}" for k, v in Counter(q).items()); dim = [q for q in odd if tuple(q[:3]) in s.dim]; off = [q for q in odd if q not in dim]; under = [q for q in dim if any(audit.covered(s.G, (int(q[1]) + i, int(q[2]) + j)) for i in (0, 1) for j in (0, 1))]; low = [*under, *getattr(s, "vague", ())]; dim = [q for q in dim if q not in under]
    return [q for q in [f"号里的城墙不够，少了 {len(bad)} 块" if 0 < len(bad) <= lack else f"{len(bad)} 块城墙没放好" if bad else f"号里的城墙不够，少了 {lack} 块" if lack else "", "建筑栏反复读不清，种类没核对成" if getattr(s, "unread", False) else "", f"栏里多剩 {short} 块墙，看不出缺在哪" if short > 0 and not bad else "", f"城墙多放了 {-short} 块" if short < 0 else "", f"有 {len(s.wall_more)} 块城墙多出来，收不掉" if getattr(s, "wall_more", None) and s.mend else f"多出 {len(s.wall_more)} 块城墙" if getattr(s, "wall_more", None) else "",
             f"没放上的：{names(q[0] for q in away)}" if away else "", (f"栏里找不到的：{names(q[0] for q in none)}" if s.unknown else f"号里没有的：{names(q[0] for q in none)}") if none else "", f"没放准的：{names(q[0] for q in off)}" if off else "", f"被别的建筑挡着、看不清放准没有的：{names(q[0] for q in dim)}，看一眼" if dim else "", f"最下角被提示字盖着、没法核对的：{names(q[0] for q in low)}，看一眼" if low else "", "".join(f"{chinese(n)}{'少放' if d > 0 else '多放'}了 {abs(d)} 座" for n, d in kinds.items() if d - sum(q[0] == n for q in odd)),
             f"有一下没抓起来，那一屏的 {len(s.unsure)} 座里可能有两座互相放反了，看一眼" if s.unsure else "", f"栏里有 {s.unknown} 座的图标没见过，可能就是它们升级后换了样子" if none and s.unknown else "", f"{names(s.new_look)} 换了样子（等级和我见过的不一样），我是照它们在栏里的先后认的，看一眼" if s.new_look else "", *ring, guessed(L), "中途离开过编辑画面，回来以后清空重摆、重新核对过" if getattr(p, "away", False) and not any("离开" in q for q in ring) else ""] if q]


def _finish(s, B, W, out):
    """Once the main placement returns, never go back into wipe/retry or wall-only mode."""
    import remaining
    left = remaining.check_main(s, B, W)
    s.lap("核对仓库")
    s.total = round(time.time() - s.t0, 1)
    out["laps"] += [list(q) for q in s.laps]
    out["trouble"] += s.trouble
    out["主阵核对"] = {"方式": "摆放记录和当前仓库", "种类差额": s.kinds, "墙数差额": s.wall_short}
    notes = ["你中途动过屏幕，请核对建筑位置"] if getattr(s.p, "disturbed", 0) else []
    return s, [], left, [], "", notes


def _steady(bridge, p, B, W, out):
    import main, place, view; from build import Shifted; from quick import Again, Quick, Restart
    error = None; tries = slips = 0
    for _ in range(8):
        s = Quick(resume=None, p=p); s.slow_eye = True; s.tired = slips > 0
        try:
            main.place_main(s, B, W, tries > 0 or slips > 0 and view.learned())
            error = None
            break
        except Restart as e: error = e; print(f"!! 用户动过地图，从头摆：{e}", flush=True); bridge.say("地图被动过，从头摆")
        except Again as e:
            error = e; slips += 1; print(f"!! 没抓住，重来：{e}", flush=True); bridge.say("有一下没抓住，清空重来")
            if slips >= 3: break
        except (Shifted, view.Lost, place.Miss) as e:
            error = e; tries += 1; print(f"!! 第 {tries} 遍停下：{type(e).__name__} {e}", flush=True); bridge.say("位置没对准，重来一遍")
            if tries >= 2: break
    if error:
        out["laps"] += [list(q) for q in s.laps]
        out["trouble"] += s.trouble
        raise RuntimeError(f"试了 {tries + slips} 遍都没摆成（{error}）。阵型位可能已经清空，别保存")
    return _finish(s, B, W, out)


def _fast(bridge, p, L, B, W, out):
    import main, pad, place, view
    from build import Shifted
    from fast import Fast
    s = Fast(resume=None, p=p)
    s.slow_eye = True
    try:
        main.place_main(s, B, W, False)
    except (Shifted, view.Lost, place.Miss) as e:
        out["laps"] += [list(q) for q in s.laps]
        out["trouble"] += [*s.trouble, f"快速没走通：{type(e).__name__} {e}"]
        answer = bridge.choose("快速摆放中断，尚未保存。换「稳定」清空重摆吗？", "不用了", "换稳定重摆")
        if answer != 2 or p.hit() or bridge.stopped():
            raise pad.Stopped("快速摆放中断，未完成勿保存")
        out["模式"] += "，换成稳定"
        return None
    return _finish(s, B, W, out)


def guessed(L):
    have = {(b["type"], b["tx"], b["ty"]) for b in L["buildings"]}; q = [d["type"] for d in L.get("meta", {}).get("doubtful") or [] if d.get("how") in ("mirrored", "inferred") and (d["type"], d["tx"], d["ty"]) in have]
    return f"有 {len(q)} 座原图里看不清，是按对称猜的（" + "、".join(f"{chinese(k)} {v}" for k, v in Counter(q).items()) + "），看一眼对不对" if q else ""


def look(layout, image, folder):
    from PIL import Image, ImageDraw
    from coc_vision.schema import building_size
    from holes import HIDDEN, holes, outline
    os.makedirs(folder, exist_ok=True); L = json.load(open(layout, encoding="utf-8")); cells = {tuple(c[:2]) for c in L["walls"]} | {(b["tx"] + i, b["ty"] + j) for b in L["buildings"] if b["type"] != HIDDEN for i in range(building_size(b["type"])) for j in range(building_size(b["type"]))}
    G = holes(cells); P = L["meta"]["projection"]; at = lambda u, v: (P[0][0] * u + P[0][1] * v + P[0][2], P[1][0] * u + P[1][1] * v + P[1][2])
    if not G: return json.dumps({"n": 0, "count": len(L["buildings"]), "text": "", "image": ""})
    im = Image.open(image).convert("RGB"); step = P[0][0]; w, h = int(step * 16), int(step * 11); show = G[:4]; strip = Image.new("RGB", (len(show) * (w + 12) - 12, h), (255, 255, 255)); d = ImageDraw.Draw(im); line = max(2, int(step / 6))
    for g in show:
        for u, v in outline(g): d.line([at(*u), at(*v)], fill=(255, 40, 40), width=line)
    for k, g in enumerate(show):
        x, y = at(sum(q[0] for q in g) / len(g) + .5, sum(q[1] for q in g) / len(g) + .5); strip.paste(im.crop((int(x - w / 2), int(y - h / 2), int(x - w / 2) + w, int(y - h / 2) + h)), (k * (w + 12), 0))
    path = os.path.join(folder, "holes.jpg"); strip.save(path, quality=90)
    return json.dumps({"n": len(G), "count": len(L["buildings"]), "text": f"阵型里面有 {len(G)} 处空当，红线圈的地方多半漏认了墙或建筑，摆完记得补" + ("（只列出最大的 4 处）" if len(G) > 4 else ""), "image": path}, ensure_ascii=False)


def bench(folder, shot):
    os.makedirs(folder, exist_ok=True); os.environ["COC_RUN"] = folder; t = time.time(); from PIL import Image; import view, tray, digits, audit, quick, pad; r = {"载入": round(time.time() - t, 2)}
    full = Image.open(shot).convert("RGB"); half = full.resize((1400, 920))
    def go(name, f, k=3):
        t = time.time()
        for _ in range(k):
            try: v = f()
            except Exception as e: v = e
        r[name] = round((time.time() - t) / k, 3); return v
    go("对场景", lambda: view.calibrate(half), 1); view.now.update(ref=view.edge(view.gray(half)), o=(1382.0, 166.0), a=18.4, im=half); G = view.fixed_view(1382.0, 166.0, 18.4); T = tray.Tray(); D = digits.Reader()
    go("看镜头", lambda: view.grid(half)); c = go("认一屏图标", lambda: T.read(half)); go("读一屏数字", lambda: [D.read(half, q[0]) for q in c]); go("城墙核对", lambda: audit.walls_wrong(full, G, [(1, 1)]), 1); go("判画面", lambda: pad.Base.state_of(half))
    import numpy as np; W = {(x, y) for x in range(4, 40, 4) for y in range(2, 42)}; F = np.random.rand(1936, 463); F4 = F.astype(np.float32); M = F.T @ F + 30 * np.eye(463); cells = [(x, y) for x in range(44) for y in range(44)]; own = {(x, y) for x in range(1, 40, 8) for y in range(3, 40)}
    go("乘 64 位", lambda: F.T @ F, 1); go("乘 32 位", lambda: F4.T @ F4, 1); go("解方程", lambda: np.linalg.solve(M, F[0]), 1); go("细节", lambda: audit.detail(full, G, cells), 1); go("挡没挡", lambda: [audit.hidden(G, c) for c in cells], 1); go("学城墙", lambda: audit.judge(full, G, W), 1); go("学占地", lambda: audit.ground(full, half, G, G, own, W), 1); go("存图", lambda: full.save(folder + "/bench.png", compress_level=1), 1); return json.dumps(r, ensure_ascii=False)
