"""Cut everything that does not change day to day into web/t: base.json (coast, limit, names, first-look depth and depth lines)
and p_<row>_<column>.json per 2.25 degree square (full depth, depth lines, soundings, rocks, wrecks). v_<row>_<column>.json holds the
survey depth lines and depths there, fetched only close in.
Run by hand after seabed.py."""
import glob, json, os
import numpy as np
from shapely.geometry import LineString, box
from common import *
from chart import thin, rnd, HERE
from build import pack, part, coarse, PARTS, CK
from scipy.ndimage import distance_transform_edt
OUT = HERE + '/../web/t/'; J = lambda f: json.load(open(HERE + '/' + f)); size = lambda p: float(np.hypot(*np.diff(np.asarray(p) * [88, 111.2], axis=0).T).sum())
def save(n, o): json.dump(o, open(OUT + n + '.json', 'w'), separators=(',', ':'), ensure_ascii=False); return os.path.getsize(OUT + n + '.json') >> 10

def clip(p, b):
    """The stretches of a line inside a square, points in the same order."""
    if len(p) < 2: return []
    q = np.asarray(p, float); x0, y0, x1, y1 = b.bounds
    if q[:, 0].min() >= x0 and q[:, 0].max() <= x1 and q[:, 1].min() >= y0 and q[:, 1].max() <= y1: return [p]
    g = LineString(q).intersection(b); return [rnd(l.coords) for l in getattr(g, 'geoms', [g]) if l.geom_type == 'LineString' and l.length > 0]

def main():
    with np.load(HERE + '/static.npz') as z: land = z['land']
    depth = np.load(HERE + '/depth.npz')['depth'].astype(float); depth[land] = np.nan; ch = J('chart.json'); ln = J('lines.json'); sv = J('survey.json')
    cont = {}
    for v in ('100', '200', '500', '1000', '2000'):
        for p, k in ln.get(v, []):
            q = rnd(thin(p, .004), 3)
            if size(q) > 14 and len(q) > 1: cont.setdefault(v, []).append([q, k])
    edge = [rnd(thin(p, .003), 3) for p in sv['edge']]; lim = [l for l in ch['limit'] if len(l) > 1]
    print('base', save('base', dict(coast=J('coast.json'), limit=lim, names=ch['names'], reserves=ch['reserves'], contours=cont, edge=edge, depth=pack(coarse(depth, 3), 2), land=pack(np.where(land, 1., np.nan), 1))), 'kB')
    for f in glob.glob(OUT + '[pv]_*.json'): os.remove(f)
    for i, j in PARTS:
        w, n = W + j * CK * D, N - i * CK * D; b = box(w, n - CK * D, w + CK * D, n); inside = lambda x, y: w <= x < w + CK * D and n - CK * D <= y < n
        if not (~part(land, i, j)).any(): continue
        L = {}
        for v, ls in ln.items():
            for m, (p, k) in enumerate(ls):
                c = sv['cut'].get(v, {}).get(m, sv['cut'].get(v, {}).get(str(m)))
                for q in clip(p, b): L.setdefault(v, []).append([q, k])
                if c is not None:          # the same line for the Depth chart, without its surveyed stretches
                    a = L.get(v, []); near = [t for r in c for t in clip(r, b)]; own = len(clip(p, b))
                    if own: a[-own].append(near); [a[-x].append([]) for x in range(own - 1, 0, -1)]
        S = {}
        for v, ls in sv['lines'].items():
            for p in ls:
                for q in clip(p, b): S.setdefault(v, []).append(q)
        i0, j0 = round((w - W) / .1 - .5 + .5), round((N - n) / .1)
        G = {k: g for k, g in sv['grid'].items() if (lambda a, c: w - .1 < W + a * .1 < w + CK * D and n - CK * D - .001 < N - c * .1 - .0001 < n + .1)(*map(int, k.split('_')))}
        s = save(f'p_{i}_{j}', dict(depth=pack(part(depth, i, j), 1), contours=L, sound=[q for q in ch['sound'] if inside(*q[:2])], rocks=[q for q in ch['rocks'] if inside(*q)], wrecks=[q for q in ch['wrecks'] if inside(*q)], more=int(bool(S or G)))); t = save(f'v_{i}_{j}', dict(lines=S, grid=G)) if S or G else 0; print(t, i, j, s, 'kB, survey blocks', len(G))

if __name__ == '__main__': main()
