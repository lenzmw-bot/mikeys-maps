"""Turn the LINZ downloads into what the page draws, and rebuild the seabed grid from LINZ soundings and contours.
Run by hand after linz.py. Writes pipeline/chart.json and pipeline/depth.npz."""
import json, os, unicodedata, re
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, median_filter, distance_transform_edt
from common import *
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.environ.get('LINZ', 'linz'); C = np.cos(np.radians(MID))
L = lambda k: json.load(open(f'{SRC}/{k}.json')) if os.path.exists(f'{SRC}/{k}.json') else []

def lines(g):
    t, c = g['type'], g['coordinates']
    return [c] if t == 'LineString' else c if t in ('MultiLineString', 'Polygon') else [r for p in c for r in p] if t == 'MultiPolygon' else []

def thin(p, tol):
    """Douglas-Peucker, tolerance in degrees of latitude."""
    p = np.asarray(p, float)[:, :2]; q = p * [C, 1]; keep = np.zeros(len(p), bool); keep[[0, -1]] = True; st = [(0, len(p) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        d = q[b] - q[a]; m = q[a + 1:b] - q[a]; h = np.hypot(*d); e = abs(d[0] * m[:, 1] - d[1] * m[:, 0]) / h if h > 1e-9 else np.hypot(m[:, 0], m[:, 1]); i = int(e.argmax())
        if e[i] > tol: i += a + 1; keep[i] = True; st += [(a, i), (i, b)]
    return p[keep]

inbox = lambda p: (p[:, 0] > W) & (p[:, 0] < E) & (p[:, 1] > S) & (p[:, 1] < N)
rnd = lambda p, n=4: [[round(float(x), n), round(float(y), n)] for x, y in p]

def main():
    with np.load(HERE + '/static.npz') as z: land, etopo = z['land'], z['depth'].astype(float)
    # ---- depths: every sounding, and contour points about every 700 m
    pts = []
    snd = [(*f['geometry']['coordinates'][:2], float(f['properties']['depth'])) for k in ('snd350', 'snd1500') for f in L(k) if f['properties'].get('depth') is not None]
    pts += snd; cons = {k: [(float(f['properties'].get('valdco') or 0), np.asarray(l, float)[:, :2]) for f in L(k) for l in lines(f['geometry'])] for k in ('con350', 'con1500')}
    fine = cKDTree(np.concatenate([p[::4] for _, p in cons['con350']] + [np.array([s[:2] for s in snd if s[2] is not None])]) * [C, 1])
    far = [(v, p) for v, p in cons['con1500'] if len(p) > 1]
    for v, p in cons['con350'] + far:
        d = np.r_[0, np.cumsum(np.hypot(*(np.diff(p, axis=0) * [C, 1]).T))]; q = np.arange(0, d[-1] + 1e-9, .0065); pts += [(np.interp(a, d, p[:, 0]), np.interp(a, d, p[:, 1]), max(v, .5)) for a in q]
    pts = np.array(pts); pts = pts[(pts[:, 0] > W - .3) & (pts[:, 0] < E + .3) & (pts[:, 1] > S - .3) & (pts[:, 1] < N + .3)]
    _, u = np.unique(np.round(pts[:, :2] / .002), axis=0, return_index=True); pts = pts[u]
    f = np.where(land, 0, np.nan_to_num(etopo)); vm = median_filter(f, (15, 1)); base = np.where(~land & (abs(f - vm) > 40) & (vm > 60) & (abs(f - vm) > .6 * vm), vm, etopo)
    gx, gy = np.meshgrid(LON, LAT); g = LinearNDInterpolator(pts[:, :2] * [C, 1], pts[:, 2])(gx * C, gy)
    dist = cKDTree(pts[:, :2] * [C, 1]).query(np.c_[gx.ravel() * C, gy.ravel()], workers=-1)[0].reshape(gx.shape) * 111.2
    w = np.clip((16 - dist) / 10, 0, 1); w[~np.isfinite(g)] = 0; b = np.where(np.isfinite(base) & (base > 0), base, np.where(np.isfinite(g), g, 5))
    depth = np.where(land, np.nan, w * np.nan_to_num(g) + (1 - w) * b); ok = np.isfinite(depth)
    e = b[(dist < 1) & ~land] - g[(dist < 1) & ~land]; print('points', len(pts), 'LINZ share of sea', (w[~land] > .5).mean().round(2), 'old grid minus LINZ, m, 5/50/95 pct', np.nanpercentile(e, [5, 50, 95]).round(0))
    np.savez_compressed(HERE + '/depth.npz', depth=depth.astype('f4'), linz=(w > .5))
    # ---- contour lines straight from the chart; the small-scale chart only where the better one has none
    out = {}
    for k, cc, tol in (('con350', cons['con350'], .0005), ('con1500', far, .0012)):
        for v, p in cc:
            if v < 5 or len(p) < 2: continue
            if k == 'con1500':
                m = fine.query(p * [C, 1])[0] * 111.2 > 5; runs = np.split(np.arange(len(p)), np.nonzero(np.diff(m.astype(int)))[0] + 1); parts = [p[r] for r in runs if m[r[0]] and len(r) > 3]
            else: parts = [p]
            for q in parts:
                if not inbox(q).any(): continue
                q = thin(q, tol); s = float(np.hypot(*(np.diff(q, axis=0) * [C, 1]).T).sum() * 111.2)
                if s > 1.2 and len(q) > 1: out.setdefault(int(v), []).append(rnd(q))
    # ---- soundings, rocks, wrecks: biggest surprises first so thinning keeps the shoal ones
    sm = np.exp(gaussian_filter(np.where(ok, np.log(np.maximum(depth, 1)), 0), 6) / np.maximum(gaussian_filter(ok.astype(float), 6), .05)); S_ = []
    for x, y, d in snd:
        if W < x < E and S < y < N and d > 0: i, j = int((N - y) / D), int((x - W) / D); S_.append((d / max(sm[min(i, NY - 1), min(j, NX - 1)], 1), round(x, 4), round(y, 4), round(d, 1) if d < 31 else round(d)))
    S_.sort(); mark = lambda ks: sorted({(round(f['geometry']['coordinates'][0], 4), round(f['geometry']['coordinates'][1], 4)) for k in ks for f in L(k) if f['geometry']['type'] == 'Point' and inbox(np.array([f['geometry']['coordinates'][:2]]))[0]})
    # ---- names
    T = {**dict.fromkeys(('Seamount', 'Canyon', 'Knoll', 'Trough', 'Sea Valley', 'Ridge', 'Terrace', 'Seachannel'), 1), 'Bank': 1, 'Shoal': 2, 'Reef': 2, 'Marine Reserve': 2, 'Marine Feature': 2, 'Rock': 3, 'Island': 3, 'Cape': 3, 'Point': 4, 'Bay': 4, 'Channel': 4}
    key = lambda s: re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', s.lower()).encode('ascii', 'ignore').decode()); cd = distance_transform_edt(land, sampling=(.83, .66)); sd = distance_transform_edt(~land, sampling=(.83, .66)); nm = []
    for f in sorted(L('names'), key=lambda f: (f['properties']['status'][:4] != 'Offi', f['properties']['name'])):
        p = f['properties']; t = p['feat_type']
        if t not in T or f['geometry']['type'] != 'Point' or 'Harbour Marine Reserve' in p['name'] and 0: continue
        x, y = f['geometry']['coordinates'][:2]
        if not (W < x < E and S < y < N): continue
        i, j = int((N - y) / D), int((x - W) / D); wet = sd[i, j]; lv = T[t]
        if cd[i, j] > (6 if t == 'Island' else 1.2) or (lv == 1 and wet < 3): lv = 4 if cd[i, j] < 1.2 else 9
        if t in ('Rock', 'Reef', 'Shoal') and wet < 1: lv = 4
        if lv > 4 or any(np.hypot((x - a[0]) * 91, (y - a[1]) * 111) < 2.5 and (key(a[2])[:5] == key(p['name'])[:5] or p['status'][:4] != 'Offi') for a in nm): continue
        nm.append([round(x, 4), round(y, 4), p['name'].split(' / ')[0] if t in ('Bay', 'Point', 'Island', 'Channel', 'Cape', 'Rock') else p['name'], lv, 1 if t in ('Marine Reserve', 'Marine Feature') else 0])
    nm.sort(key=lambda a: a[3])
    stop = [rnd(thin(r, .0003)) for k in ('res350', 'res90') for f in L(k) if f['properties'].get('catrea') == '22' and '3' in str(f['properties'].get('restrn')).split(',') for r in lines(f['geometry'])[:1] if inbox(np.array(r)[:, :2]).any()]
    lim = [rnd(thin(l, .0006)) for f in L('limit12') for l in lines(f['geometry']) if inbox(np.array(l)[:, :2]).any()]
    o = dict(contours={str(k): out[k] for k in sorted(out)}, sound=[s[1:] for s in S_], rocks=mark(['rock350']), wrecks=mark(['wreck350']), names=nm, reserves=stop, limit=lim)
    json.dump(o, open(HERE + '/chart.json', 'w'), separators=(',', ':'), ensure_ascii=False); print({k: len(v) for k, v in o.items()}, os.path.getsize(HERE + '/chart.json') // 1024, 'kB'); print({k: (len(v), sum(map(len, v))) for k, v in o['contours'].items()})
    print([a[2] for a in nm if a[3] == 1])

if __name__ == '__main__': main()
