import numpy as np
from PIL import Image
def signals(im, base, G, cells):
    d = np.asarray(im.convert('L'), dtype=np.float32) - np.asarray(base.convert('L'), dtype=np.float32); f = d.shape[1] / 2800; out = []
    for x, y in cells:
        q = G.tile_to_pixel(x + .5, y + .5); X, Y = float(q[0]) * f, float(q[1]) * f; w, h = max(2, int(9 * f)), max(2, int(7 * f))
        b = d[int(Y)-h:int(Y)+h+1, int(X)-w:int(X)+w+1]; out.append((float(b.std()), float(np.median(b))) if b.size > 6 else (0.0, 0.0))
    return out
def detail(im, G, cells):
    a = np.asarray(im.convert('L'), dtype=np.float32); out = {}
    for x, y in cells:
        q = G.tile_to_pixel(x + .5, y + .5); X, Y = int(q[0]), int(q[1]); b = a[max(0, Y-9):Y+8, max(0, X-13):X+14]
        out[(x, y)] = float(np.abs(np.diff(b, axis=1)).mean() + np.abs(np.diff(b, axis=0)).mean()) if b.shape[0] > 3 and b.shape[1] > 3 else 0.0
    return out
def occupied(im, base, G, G0):
    A = np.asarray(im.convert('L'), dtype=np.float32); B = np.asarray(base.convert('L'), dtype=np.float32); fa, fb = A.shape[1] / 2800, B.shape[1] / 2800; out = {}
    for x in range(44):
        for y in range(44):
            v = []
            for M, G_, f in ((A, G, fa), (B, G0, fb)):
                q = G_.tile_to_pixel(x + .5, y + .5); X, Y = float(q[0]) * f, float(q[1]) * f; w, h = max(2, int(8 * f)), max(1, int(6 * f)); v.append(float(np.median(M[int(Y)-h:int(Y)+h+1, int(X)-w:int(X)+w+1])))
            out[(x, y)] = v[0] - v[1]
    return out
MENU = False
COVER = []
def covered(G, c):
    if not COVER or c[0] + c[1] < 44: return False
    x, y = map(float, G.tile_to_pixel(c[0] + .5, c[1] + .5)); w = float(G.tile_to_pixel(c[0] + .85, c[1] + .15)[0]) - x; h = float(G.tile_to_pixel(c[0] + .85, c[1] + .85)[1]) - y; return any(a - w < x < d + w and b - h < y < e + h for a, b, d, e in COVER)
def hidden(G, c):
    x, y = map(float, G.tile_to_pixel(c[0] + .5, c[1] + .5)); return covered(G, c) or (1110 < x < 1690 and 1412 < y < 1510) or y > 1510 or y < 100 and 660 < x < 1480 or y < 5 or MENU and ((x > 2120 and 390 < y < 760) or (x > 2265 and y < 1185))
def _learn(F, t, use, k, lam):
    w = np.where(t == 1, 1 / max(1, t[use].sum()), 1 / max(1, (1 - t[use]).sum())) * use.sum() / 2 * use; A = F * w[:, None]; M, V = A.T @ F, A.T @ t; s = np.zeros(len(t)); I = lam * np.eye(F.shape[1])
    for f in np.unique(k): m = k == f; s[m] = F[m] @ np.linalg.solve(M - A[m].T @ F[m] + I, V - A[m].T @ t[m])
    return s
def judge(im, G, W, folds=6):
    a = np.asarray(im, dtype=np.float32) / 255; a = np.pad(a, ((400, 400), (400, 400), (0, 0)), mode='edge'); x, y = np.meshgrid(np.arange(44), np.arange(44), indexing='ij'); q = G.tile_to_pixel(x.ravel() + .5, y.ravel() + .5); X, Y = np.rint(np.asarray(q[0])).astype(int) + 400, np.rint(np.asarray(q[1])).astype(int) + 400
    F = np.stack([a[v-38:v+18, u-22:u+22].reshape(14, 4, 11, 4, 3).mean(axis=(1, 3)).ravel() for u, v in zip(X, Y)])
    cells = list(zip(x.ravel().tolist(), y.ravel().tolist())); t = np.array([c in W for c in cells], dtype=np.float32); use = np.array([not hidden(G, c) for c in cells]); k = np.arange(len(t)) * 7919 % 1009 % folds; F = (F - F[use].mean(0)) / (F[use].std(0) + .02); F = np.c_[F, np.ones(len(F), dtype=np.float32)]
    return _learn(F, t, use, k, 30).reshape(44, 44)
SCENE = {'石板发绿': True}
def plain(e):
    return (np.abs(e).max(-1) < 14) & (np.abs(e[..., 1] - (e[..., 0] + e[..., 2]) / 2) < 3)
def slab(e):
    g = e[..., 1] - (e[..., 0] + e[..., 2]) / 2; return (g >= 3) & (g >= .45 * e.mean(-1))
def untouched(im, base, G, Gb, inside=(), *, stock=False):
    def half(M): return np.asarray(M.convert('RGB') if M.width == 1400 else M.convert('RGB').resize((1400, 920), Image.BOX), dtype=np.float32)
    def look(M, g, u, v):
        px, py = g.tile_to_pixel(u, v); x, y = np.clip(np.asarray(px) / 2, 0, 1398), np.clip(np.asarray(py) / 2, 0, 918); i, j = x.astype(int), y.astype(int); a, b = (x - i)[..., None], (y - j)[..., None]
        return M[j, i] * (1 - a) * (1 - b) + M[j, i + 1] * a * (1 - b) + M[j + 1, i] * (1 - a) * b + M[j + 1, i + 1] * a * b
    A, Z = half(im), half(base); s = (np.arange(8) + .5) / 8 * .7 + .15; du, dv = (q.ravel() for q in np.meshgrid(s, s, indexing='ij'))
    diff = lambda X, Y: look(A, G, X[..., None] + du, Y[..., None] + dv) - look(Z, Gb, X[..., None] + du, Y[..., None] + dv); far = lambda D: np.abs(D).mean((-2, -1))
    X, Y = (q.ravel() for q in np.meshgrid(np.arange(-14, 58, 2), np.arange(-14, 58, 2), indexing='ij')); px, py = (np.asarray(q) for q in G.tile_to_pixel(X + .5, Y + .5)); out = ((X < -2) | (X > 45) | (Y < -2) | (Y > 45)) & (px > 300) & (px < 2400) & (py > 110) & (py < 1400)
    noise = float(np.median(far(diff(X[out], Y[out])))) if out.sum() > 12 else 1.0; X, Y = (q[..., None] for q in np.meshgrid(np.arange(44), np.arange(44), indexing='ij')); a, b = look(A, G, X + du, Y + dv), look(Z, Gb, X + du, Y + dv); still = far(a - b) < 3 * max(noise, .5); at = [c for c in inside if not hidden(G, c)]
    if stock:
        # Moving scenery around the board must not make occupied tiles look empty.
        # In the normal view roofs can hide part of an otherwise usable square.
        delta = np.abs(a - b).mean(axis=-1)
        threshold = min(18., max(12., 3 * noise))
        return ((delta <= threshold).mean(axis=-1) >= .72) & (delta.mean(axis=-1) <= threshold + 3), None
    if not at: return still, None
    flat = lambda M: M - np.median(M, -2, keepdims=True); off = lambda D: np.median(np.abs(flat(D)).mean(-1), -1); slate = np.median(flat(a[tuple(np.array(at).T)]), 0); mine, stone = off(a - b), off(a - slate); return still, mine / (mine + stone + 1e-3)
def ground(im, base, G, Gb, inside, W, folds=6):
    X, Y = np.meshgrid(np.arange(44), np.arange(44), indexing='ij'); dx, dy = np.meshgrid(np.linspace(-9, 9, 7), np.linspace(-6, 6, 5))
    def tone(M, f, g):
        M = np.asarray(M, dtype=np.float32); px, py = g.tile_to_pixel(X + .5, Y + .5); return np.median(M[np.clip((py[..., None] + dy.ravel()) * f, 0, M.shape[0] - 1).astype(int), np.clip((px[..., None] + dx.ravel()) * f, 0, M.shape[1] - 1).astype(int)], axis=2).reshape(-1, 3)
    a, b = tone(im, 1, G), tone(base, base.width / 2800, Gb); e = a - b; same = (np.abs(e).max(1) < 9) & (np.abs(e[:, 1] - (e[:, 0] + e[:, 2]) / 2) < 4); still, rough = untouched(im, base, G, Gb, inside); rough = (1. - still if rough is None else rough).ravel(); same &= still.ravel() & (rough < .5); rough = rough[:, None]; r = (a + 4) / (b + 4); u, v = (X.ravel() - 22) / 22, (Y.ravel() - 22) / 22; one = np.ones(len(u))
    P = np.stack([one, u, v, u * u, v * v, u * v], 1); F = np.concatenate([P * c[:, None] for c in (one, *r.T)] + [b / 128, a / 128, rough, rough ** 2, rough * a / 128, rough * b / 128], 1); F = (F - F.mean(0)) / (F.std(0) + 1e-3); F[:, 0] = 1
    cells = list(zip(X.ravel().tolist(), Y.ravel().tolist())); t = np.array([c in inside for c in cells], dtype=np.float64); clear = np.array([c not in W and not hidden(G, c) for c in cells]); use = clear & ~same; k = (X.ravel() // 3 * 5 + Y.ravel() // 3 * 7) % folds
    own = np.array([c in inside or c in W for c in cells]).reshape(44, 44); z = np.pad(own, 1); rim = (np.any([z[1+i:45+i, 1+j:45+j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0) & ~own).ravel() & np.array([not hidden(G, c) for c in cells])
    if rim.sum() >= 40 and (e.min(1) > 12)[rim].mean() < .2:
        m = slab(e) & (np.abs(e - np.median(e[rim], 0)).max(1) >= 6); at = np.array([c in inside for c in cells]) & use; SCENE['石板发绿'] = at.sum() < 40 or m[at].mean() >= .8
        s = np.where(m, 1., 0.) if SCENE['石板发绿'] else np.where(same, 0., _learn(F, t, clear, k, .5)); return s.reshape(44, 44)
    s = _learn(F, t, use, k, .5); s[same] = 0; return s.reshape(44, 44)
def walls_wrong(im, G, W, inside=(), loose=False):
    W = set(W); f = detail(im, G, [(x, y) for x in range(44) for y in range(44)])
    if len(W) >= 100:
        plain = lambda c: f[c] >= 25 and not any((c[0]+i, c[1]+j) in W for i, j in ((1, 0), (0, 1), (1, 1)))
        s = judge(im, G, W); miss = {c for c in W if (s[c] < .2 or s[c] < .5 and f[c] < 18) and not hidden(G, c) and not plain(c)}; return sorted(miss), sorted(c for c in f if c not in W and c not in inside and s[c] > .5 and not hidden(G, c))
    miss = {c for c in W if f[c] < 15 and not hidden(G, c)}; there = W - miss
    more = {c for c, v in f.items() if c not in W and c not in inside and v > 25 and not hidden(G, c) and not any((c[0]+i, c[1]+j) in there for i, j in ((1, 0), (0, 1), (1, 1)))}
    if loose: more |= {c for c, v in f.items() if c not in W and c not in inside and v > 32 and not hidden(G, c) and any(max(abs(c[0]-m[0]), abs(c[1]-m[1])) <= 2 for m in miss)}
    return sorted(miss), sorted(more)
def _look(im, px, at, r=2):
    x, y = px(at[0] + 1, at[1] + 1); a = (px(1, 0)[0] - px(0, 0)[0]) / 2; x, y, w, up, dn = round(x / 2), round(y / 2), round(2 * a), round(4 * a), round(1.5 * a); L = []
    if y - up - r < 0 or x - w - r < 0 or y + dn + r > im.shape[0] or x + w + r > im.shape[1]: return None
    for i in range(-r, r + 1):
        for j in range(-r, r + 1): c = im[y - up + j:y + dn + j, x - w + i:x + w + i].reshape(-1); c = c - c.mean(); L.append(c / (np.sqrt((c * c).sum()) + 1e-6))
    return np.array(L)
def same_look(im, px, sure, others, spot):
    near = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]; P = [(q, k, v) for q, k in sure if (v := _look(q, px, k)) is not None]
    if len(P) < 2: return False
    def like(q, at, skip=None): v = _look(q, px, at); return -1.0 if v is None else max(float((v @ p[len(p) // 2]).max()) for _, k, p in P if k != skip)
    real = float(np.median([like(q, k, k) for q, k, _ in P])); fake = max([like(q, (k[0] + i, k[1] + j), k) for q, k, _ in P for i, j in near] + [like(im, k) for k in others]); me = like(im, spot); beside = max(like(im, (spot[0] + i, spot[1] + j)) for i, j in near)
    print(f'  点不得的特斯拉 {spot}：像 {me:.2f}，真的一般 {real:.2f}，假的里最像 {fake:.2f}，错开一格 {beside:.2f}', flush=True); return real > fake and me > (real + fake) / 2 and me > beside
