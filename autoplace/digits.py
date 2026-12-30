import os, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
def glyphs(im, x, t=150):
    a = np.asarray(im.crop((int(round(x)) - 40, 774, int(round(x)) + 40, 801)).convert('RGB'), dtype=np.float32).min(2); m = a > t
    seen = np.zeros_like(m, bool); out = []; H, Wd = m.shape; merged = 0
    for i in range(Wd):
        for j in range(H):
            if m[j, i] and not seen[j, i]:
                st = [(j, i)]; seen[j, i] = True; c = []
                while st:
                    y, z = st.pop(); c.append((y, z))
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            u, v = y + dy, z + dz
                            if 0 <= u < H and 0 <= v < Wd and m[u, v] and not seen[u, v]: seen[u, v] = True; st.append((u, v))
                ys = [q[0] for q in c]; zs = [q[1] for q in c]; h = max(ys) - min(ys) + 1; w = max(zs) - min(zs) + 1
                if h >= 8 and (h > 19 or w > 17): merged = max(merged, 1 if w > 60 else 2)
                if len(c) >= 14 and 8 <= h <= 19 and 3 <= w <= 17: out.append((min(zs), min(ys), w, h))
    out.sort(); return [np.asarray(Image.fromarray(a[y:y+h, z:z+w]).resize((12, 16), Image.BILINEAR)) for z, y, w, h in out], [q for q in out], merged
class Reader:
    def __init__(self):
        z = np.load(os.path.join(HERE, 'digits.npz')); self.k = [str(c) for c in z['k']]; self.v = z['v']
    def one(self, im, x, t):
        g, _, merged = glyphs(im, x, t); s = ''
        for c in g:
            d = np.abs(self.v - c).mean((1, 2)); i = int(d.argmin())
            if d[i] < 45: s += self.k[i]
        return s, merged
    def read(self, im, x):
        s, merged = self.one(im, x, 150); fine = lambda q: q[:1] == 'x' and q[1:].isdigit()
        if merged == 1 and not s and not fine(self.one(im, x, 190)[0]): return 1
        if merged == 2 or merged and not s or s and not fine(s):
            s = max([s] + [q for q in (self.one(im, x, t)[0] for t in (170, 190, 205)) if fine(q)], key=lambda q: len(q) if fine(q) else 0)
        return 1 if not s else int(s[1:]) if fine(s) else None
