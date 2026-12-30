"""Cut LINZ charts and detailed seabed surveys into zoomable picture packs for the page. Run by hand after linz_export.py.
Usage: tiles.py charts|surveys   writes web/t/{c,s}<level>_<x>_<y>.json, each up to 8 x 8 tiles of 512 px as base64 webp."""
import glob, io, json, os, sys, base64, math, concurrent.futures as cf
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_bounds
from scipy.ndimage import binary_closing, gaussian_filter
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W, E, S, N
LZ = os.environ['LZ']; OUT = os.path.dirname(os.path.abspath(__file__)) + '/../web/t/'; R = 20037508.342789244
bounds = lambda L, x, y, n=8: (-R + x * n * 512 * 2 * R / (256 << L), R - (y + 1) * n * 512 * 2 * R / (256 << L), -R + (x + 1) * n * 512 * 2 * R / (256 << L), R - y * n * 512 * 2 * R / (256 << L))
hit = lambda a, b: a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
BOX3857 = transform_bounds(4326, 3857, W, S, E, N)

def sources(kinds, LZ=LZ):
    o = []
    for rank, k in enumerate(kinds):
        for f in sorted(glob.glob(f'{LZ}/{k}/**/*.tif*', recursive=True)):
            with rasterio.open(f) as d: o.append((f, rank, d.res[0] * (111200 if d.crs.is_geographic else 1), transform_bounds(d.crs, 3857, *d.bounds)))
    return o
def cells(L, src):
    c = 8 * 512 * 2 * R / (256 << L); q = set()
    for *_, b in src:
        b = (max(b[0], BOX3857[0]), max(b[1], BOX3857[1]), min(b[2], BOX3857[2]), min(b[3], BOX3857[3]))
        if b[0] >= b[2] or b[1] >= b[3]: continue
        q |= {(x, y) for x in range(int((b[0] + R) // c), int((b[2] + R) // c) + 1) for y in range(int((R - b[3]) // c), int((R - b[1]) // c) + 1)}
    return sorted(q)
def save(pre, L, x, y, img, q):
    t = {}
    for j in range(8):
        for i in range(8):
            a = img[j * 512:j * 512 + 512, i * 512:i * 512 + 512]
            if not a[..., 3].any(): continue
            f = io.BytesIO(); Image.fromarray(a if (a[..., 3] < 255).any() else a[..., :3]).save(f, 'webp', quality=q, method=5); t[f'{x * 8 + i}_{y * 8 + j}'] = base64.b64encode(f.getvalue()).decode()
    if not t: return None
    n = f'{pre}{L}_{x}_{y}'; json.dump(t, open(OUT + n + '.json', 'w'), separators=(',', ':')); return n, os.path.getsize(OUT + n + '.json')

def chart(a):
    L, x, y, src = a; b = bounds(L, x, y); T = from_bounds(*b, 4096, 4096); img = np.zeros((4096, 4096, 4), 'u1'); px = 2 * R / (256 << L) * .818
    for f, rank, res, fb in src:                                   # small scale first, better charts painted over
        if not hit(fb, b): continue
        with rasterio.open(f) as d:
            o = np.zeros((4, 4096, 4096), 'f4'); m = 'average' if px > 1.6 * res else 'cubic'
            for k in range(4): reproject(rasterio.band(d, k + 1), o[k], dst_transform=T, dst_crs=3857, resampling=Resampling[m])
        al = o[3] > 250; img[al, :3] = np.clip(o[:3].transpose(1, 2, 0)[al], 0, 255); img[al, 3] = 255
    return save('c', L, x, y, img, 62)

def survey(a):
    from seabed import colour
    L, x, y, src = a; b = bounds(L, x, y); p = 24; k = (b[2] - b[0]) / 4096; T = from_bounds(b[0] - p * k, b[1] - p * k, b[2] + p * k, b[3] + p * k, 4096 + 2 * p, 4096 + 2 * p); n = 4096 + 2 * p; px = k * .818
    z = np.full((n, n), np.nan, 'f4'); sh = np.zeros((n, n, 3), 'u1')
    for f, rank, res, fb in src:
        if not hit(fb, b) or px < res * .3: continue
        with rasterio.open(f) as d:
            i0, j0 = max(int((T.f - fb[3]) / k) - 12, 0), max(int((fb[0] - T.c) / k) - 12, 0); i1, j1 = min(int((T.f - fb[1]) / k) + 12, n), min(int((fb[2] - T.c) / k) + 12, n)          # only where this survey lies
            if i1 - i0 < 2 or j1 - j0 < 2: continue
            o = np.full((i1 - i0, j1 - j0), np.nan, 'f4'); reproject(rasterio.band(d, 1), o, dst_transform=T * rasterio.Affine.translation(j0, i0), dst_crs=3857, resampling=Resampling.average if px > 1.3 * res else Resampling.bilinear, dst_nodata=np.nan)
        o[(o > (-.5 if '/inshore/' in f else 0)) | (o < -5000)] = np.nan; m = np.isfinite(o)
        if not m.any(): continue
        sg = max(1., res / px * .9); w = gaussian_filter(m.astype('f4'), sg); d0 = np.where(m, -o, 0); w2 = gaussian_filter(m.astype('f4'), 6); far = gaussian_filter(d0, 6) / np.maximum(w2, 1e-4)
        g = np.where(w > .05, gaussian_filter(d0, sg) / np.maximum(w, 1e-3), np.where(w2 > .005, far, 5)); m = m | binary_closing(np.pad(m, 4), np.ones((7, 7), bool))[4:-4, 4:-4]          # sonar leaves pinholes: fill them, and light the edges from the real depth
        c = colour(g, px, px, 6 if px > 12 else 4); w_ = slice(i0, i1), slice(j0, j1); sh[w_][m] = c[m]; z[w_][m] = g[m]
    a = np.isfinite(z); img = np.dstack([sh, a.astype('u1') * 255])[p:-p, p:-p]
    return save('s', L, x, y, img, 72)

if __name__ == '__main__':
    kind = sys.argv[1]; idx = json.load(open(OUT + 'tiles.json')) if os.path.exists(OUT + 'tiles.json') else {}
    if kind == 'charts':
        big, mid, fine = sources(['big']), sources(['mid']), sources(['fine']); big.sort(key=lambda s: -s[2]); fine.sort(key=lambda s: -s[2])
        J = [(L, x, y, big + (mid if L > 11 else []) + (fine if L > 13 else [])) for L, s in ((9, big), (11, big), (13, big), (14, mid + fine)) for x, y in cells(L, s)]; fn = chart
    else:
        from seabed import SURV; src = sources(SURV); close = ('gbi', 'knights', 'west', 'boi', 'small', 'gmi', 'motiti'); of = lambda s: s[0].split(LZ)[1].strip('/').split('/')[0]; near = [s for s in src if of(s) in close]; wide = [s for s in src if s[2] <= 10 and of(s) not in close]          # the big surveys stop one level earlier, to keep the site small
        light = sources(SURV, LZ + '13') if os.path.isdir(LZ + '13') else src          # the same surveys at 12 m, for the far-out levels
        J = [(L, x, y, light if L < 14 else src) for L, s in ((11, src), (13, src), (14, wide), (15, near)) for x, y in cells(L, s)]; fn = survey
    pre = kind[0]
    if os.environ.get('ONLY'): J = [j for j in J if f'{j[0]}_{j[1]}_{j[2]}' in os.environ['ONLY'].split()]
    else:
        for f in glob.glob(OUT + pre + '[0-9]*_*.json'): os.remove(f)
    print(len(J), 'cells', flush=True)
    with cf.ProcessPoolExecutor(int(os.environ.get('JOBS', 4))) as x: r = [q for q in x.map(fn, J) if q]
    idx[kind] = sorted(q[0] for q in r); json.dump(idx, open(OUT + 'tiles.json', 'w'), separators=(',', ':')); d = {}
    for n, s in r: d.setdefault(n.split('_')[0], []).append(s >> 10)
    print({k: (len(v), 'files', sum(v) >> 10, 'MB', 'largest kB', max(v)) for k, v in d.items()})
