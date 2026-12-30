"""Seabed for the app: a ~450 m depth grid (GEBCO 2024 pulled onto LINZ soundings and contours), shaded pictures of it, and
depth lines (depthlines.py).
Run by hand after linz.py; writes pipeline/depth.npz, pipeline/lines.json and web/data/depth.webp."""
import json, os, sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, zoom, map_coordinates, distance_transform_edt, binary_opening
import contourpy
from PIL import Image
from common import *
from chart import lines, thin, inbox, rnd, L, SRC, C, HERE
TMP = '/tmp/seabed.npz'; F = 1 / 240; FX, FY = np.arange(170.9 + F / 2, 180 - F / 4, F), np.arange(-33.1 - F / 2, -42.3 + F / 4, -F)
SURV = ('lane4', 'lane2', 'lane1', 'eastcape', 'inshore', 'aex', 'adis', 'wex', 'coro5', 'gbi', 'knights', 'west', 'bop12', 'bop24', 'coro2', 'hb19', 'hb22', 'tai', 'kawau', 'tamaki', 'wfal', 'gmi', 'motiti', 'boi', 'small'); SN = 9000
STOPS = ['#f4fbff', '#d3ebf7', '#a9d3ec', '#79b3dc', '#4c8bc4', '#2f63a5', '#1f3f7c', '#121f4b']

def colour(z, dx, dy, k):
    """Depth palette with light from the north-west; z in metres down, dx and dy the cell size in metres."""
    t = np.clip((np.log10(np.maximum(z, 5)) - .7) / 2.85, 0, 1) * (len(STOPS) - 1); i = np.minimum(t.astype(int), len(STOPS) - 2); f = (t - i)[..., None]
    p = np.array([[int(h[j:j + 2], 16) for j in (1, 3, 5)] for h in STOPS], float); rgb = p[i] * (1 - f) + p[i + 1] * f
    gy, gx = np.gradient(-z); gx, gy = gx / dx * k, -gy / dy * k; n = np.sqrt(gx ** 2 + gy ** 2 + 1); s = (-gx * -.5 + -gy * .5 + .7071) / n - .7071          # 0 on flat ground
    s = np.clip(s * 1.25, -.5, .45)[..., None]; return np.clip(np.where(s > 0, rgb + (255 - rgb) * s, rgb * (1 + s)), 0, 255).astype('u1')

def surveys():
    """LINZ and coastal survey models averaged to 0.001 degree cells, best model on top. Metres down, NaN where nothing was surveyed."""
    import rasterio, glob; from rasterio.warp import reproject, Resampling, transform_bounds; from rasterio.transform import from_origin
    z = np.full((SN, SN), np.nan, 'f4'); T = from_origin(W, N, .001, .001)
    for k in SURV:
        for f in sorted(glob.glob(os.environ['LZ'] + f'/{k}/**/*.tif*', recursive=True)):
            with rasterio.open(f) as d: o = np.full(z.shape, np.nan, 'f4'); reproject(rasterio.band(d, 1), o, dst_transform=T, dst_crs=4326, resampling=Resampling.average, dst_nodata=np.nan, num_threads=4)
            o[(o > -.5) | (o < -5000)] = np.nan; z = np.where(np.isfinite(o), -o, z)
    return z

def merc(la): return np.log(np.tan(np.pi / 4 + np.radians(la) / 2))
def unmerc(m): return np.degrees(2 * np.arctan(np.exp(m)) - np.pi / 2)

def main():
    z = -np.load(SRC + '/gebco.npz')['z'].astype(float); H = lambda p: np.asarray(p, float)[:, :2] * [C, 1]
    snd = np.array([(*f['geometry']['coordinates'][:2], float(f['properties']['depth'])) for f in L('snd350') if f['properties'].get('depth') is not None])
    con = [(float(f['properties'].get('valdco') or 0), np.asarray(l, float)[:, :2]) for f in L('con350') for l in lines(f['geometry']) if len(l) > 1]
    P = [snd]
    for v, p in con:
        if v < 2: continue
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(H(p), axis=0).T))]; q = np.arange(0, d[-1] + 1e-9, .004); P.append(np.c_[np.interp(q, d, p[:, 0]), np.interp(q, d, p[:, 1]), np.full(len(q), v)])
    P = np.concatenate(P); _, u = np.unique(np.round(P[:, :2] / .0015), axis=0, return_index=True); P = P[u]
    gx, gy = np.meshgrid(FX, FY); at = lambda g, x, y: map_coordinates(g, [(FY[0] - y) / F, (x - FX[0]) / F], order=1, mode='nearest')
    # correct the global grid by its misfit at chart points, fading out past the edge of the charts
    base = np.where(z > 0, z, np.nan); fillb = np.where(np.isfinite(base), base, 1.); r = P[:, 2] - at(fillb, P[:, 0], P[:, 1])
    dist = cKDTree(H(P)).query(np.c_[gx.ravel() * C, gy.ravel()], workers=-1)[0].reshape(gx.shape) * 111.2
    t = LinearNDInterpolator(H(P), r)(gx * C, gy); ok = np.isfinite(t); w = np.where(ok, np.clip((14 - dist) / 11, 0, 1), 0); w = w * w * (3 - 2 * w)
    near = np.clip(dist / 3, 0, 1) * 1.0; s = gaussian_filter(np.nan_to_num(t), .8); depth = np.maximum(fillb + w * s, .3)
    # surveyed water replaces the estimate
    sv = surveys(); m = m0 = np.isfinite(sv).astype('f4'); sx, sy = (gx - W) / .001 - .5, (N - gy) / .001 - .5; s1 = gaussian_filter(np.nan_to_num(sv), 1.8); s2 = gaussian_filter(m, 1.8)
    a, b = (map_coordinates(q, [sy, sx], order=1, mode='constant') for q in (s1, s2)); ws = np.clip((b - .35) / .5, 0, 1); depth = np.where(ws > 0, ws * a / np.maximum(b, .1) + (1 - ws) * depth, depth)
    sg = gaussian_filter(np.nan_to_num(sv), 1.1) / np.maximum(gaussian_filter(m, 1.1), 1e-3); sg[m == 0] = np.nan; SX, SY = W + (np.arange(SN) + .5) * .001, N - (np.arange(SN) + .5) * .001; sl = {}
    for v in list(range(10, 300, 10)) + list(range(300, 1000, 50)):
        for p in contourpy.contour_generator(SX, SY, np.ma.masked_invalid(sg), name='serial').lines(v):
            if float(np.hypot(*np.diff(H(p), axis=0).T).sum() * 111.2) > .9: sl.setdefault(v, []).append(rnd(thin(p, .00035)))
    cm = binary_opening(gaussian_filter(m, 3) > .5, iterations=2).astype(float); edge = [rnd(thin(p, .001)) for p in contourpy.contour_generator(SX, SY, cm, name='serial').lines(.5) if len(p) > 60]
    from build import pack
    blk = {f'{i}_{j}': pack(q, .1) for i in range(SN // 100) for j in range(SN // 100) for q in [sv[j * 100:j * 100 + 100, i * 100:i * 100 + 100]] if np.isfinite(q).sum() > 20}
    json.dump(dict(lines=sl, edge=edge, grid=blk), open(HERE + '/survey.json', 'w'), separators=(',', ':')); print('survey', len(edge), 'outlines', sum(map(len, sl.values())), 'lines', len(blk), 'blocks', os.path.getsize(HERE + '/survey.json') >> 10, 'kB', 'share', m.mean().round(3))
    for x, y in ((174.3, -35.17), (175.15, -35.667)): print('check', x, y, at(depth, np.array([x]), np.array([y])).round(1), at(fillb, np.array([x]), np.array([y])).round(1))
    e = at(depth, P[:, 0], P[:, 1]) - P[:, 2]; e0 = -r; print('misfit at chart points, median abs m: before', np.median(abs(e0)).round(1), 'after', np.median(abs(e)).round(1), '95 pct', np.percentile(abs(e0), 95).round(0), np.percentile(abs(e), 95).round(0))
    LONG, LATG = np.meshgrid(LON, LAT); c = at(gaussian_filter(depth, .7), LONG.ravel(), LATG.ravel()).reshape(LONG.shape)
    with np.load(HERE + '/static.npz') as q: land = q['land']
    np.savez_compressed(HERE + '/depth.npz', depth=np.where(land, np.nan, c).astype('f4'), linz=at((dist < 4).astype(float), LONG.ravel(), LATG.ravel()).reshape(LONG.shape) > .5)
    # ---- picture
    PX = 1100; m = np.linspace(merc(N), merc(S), int(PX * (merc(N) - merc(S)) / np.radians(E - W))); x = W + (np.arange(PX) + .5) / PX * (E - W); X, Y = np.meshgrid(x, unmerc(m))
    big = map_coordinates(gaussian_filter(depth, .6), [(FY[0] - Y) / F, (X - FX[0]) / F], order=3, mode='nearest'); cell = (E - W) / PX * 111200 * C
    Image.fromarray(colour(np.maximum(big, .5), cell, cell, 7)).save(HERE + '/../web/data/depth.webp', quality=82, method=6); print('picture', big.shape, os.path.getsize(HERE + '/../web/data/depth.webp') // 1024, 'kB')
    # standard 512 px picture tiles of the same seabed, level 9 (about 240 m a pixel), for closer in
    lon = lambda t: t / 256 * 360 - 180; smooth9 = gaussian_filter(depth, .6); n9 = 0
    m9 = lambda la: (1 - merc(la) / np.pi) / 2 * 256
    for tx in range(int((W + 180) / 360 * 256), int(np.ceil((E + 180) / 360 * 256))):
        for ty in range(int(m9(N)), int(np.ceil(m9(S)))):
            q = (np.arange(-2, 514) + .5) / 512; X, Y = np.meshgrid(lon(tx + q), unmerc(np.pi * (1 - 2 * (ty + q) / 256)))
            b_ = map_coordinates(smooth9, [(FY[0] - Y) / F, (X - FX[0]) / F], order=3, mode='nearest'); c_ = 40075016 / 256 / 512 * np.cos(np.radians(Y[258, 0]))
            Image.fromarray(colour(np.maximum(b_, .5), c_, c_, 7)[2:-2, 2:-2]).save(HERE + f'/../web/t/b9_{tx}_{ty}.webp', quality=78, method=6); n9 += 1
    print('seabed tiles', n9)
    np.savez_compressed(TMP, depth=depth.astype('f4'), dist=dist.astype('f4'), m=m0.astype('f4')); import depthlines; depthlines.main()

if __name__ == '__main__': main()
