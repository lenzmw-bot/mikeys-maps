"""Every temperature reading on one scale: NOAA's official swaths and hourly maps, set to the level of the IMOS/BoM product."""
import glob, re, datetime as dt
import numpy as np
from scipy.ndimage import uniform_filter, binary_erosion
from common import *

NAMES = dict(n20='VIIRS NOAA-20', n21='VIIRS NOAA-21', mb='Metop-B', mc='Metop-C')
def load(p):
    with np.load(p) as z: return {k: z[k] for k in z.files}

def imos_grid(p, minq=3):
    z = load(p); a = z['sea_surface_temperature'].astype(float) - 273.15
    if 'quality_level' in z: a[~(z['quality_level'] >= minq)] = np.nan
    return to_grid(a, z['lat'], z['lon']).astype('f4')

def nanstd3(a, k=3):
    ok = np.isfinite(a); b = np.where(ok, a, 0).astype(float); n = uniform_filter(ok.astype(float), k)
    m = uniform_filter(b, k) / np.maximum(n, .1); v = uniform_filter(b * b, k) / np.maximum(n, .1) - m * m
    return np.sqrt(np.maximum(v, 0))

def swaths(now, land):
    """Join the 10-minute files of one overpass. rank: 1 km Metop goes under 750 m VIIRS."""
    g = {}
    for p in sorted(glob.glob(CACHE + '/l2p_*.npz') + glob.glob(CACHE + '/metop_*.npz')):
        m = re.search(r'/(l2p|metop)_(\w\w\w?)_(\d{12})', p); t = utc(m[3]) + dt.timedelta(minutes=5)
        if (m[1] == 'l2p') != (m[2][0] == 'n') or (now.date() - t.date()).days > 7: continue
        a = load(p)['sst']
        if a.shape != land.shape or np.isfinite(a).mean() < .0005: continue
        a = np.where(land, np.nan, a)
        for k in g:
            if k[0] == m[2] and abs((k[1] - t).total_seconds()) < 900: g[k] = np.where(np.isfinite(g[k]), g[k], a); break
        else: g[(m[2], t)] = a
    return [dict(src=NAMES[s], cls=NAMES[s], t=t, night=8 <= t.hour < 20, a=a.astype('f4'), fine=True, rank=s[0] == 'n') for (s, t), a in g.items()]

def hourly(now, land):
    o = []
    for p in sorted(glob.glob(CACHE + '/acspo_*.npz')):
        t = utc(p[-16:-4])
        if (now.date() - t.date()).days > 7: continue
        z = load(p); a = to_grid(z['sst'].astype(float), z['lat'], z['lon']); a[land] = np.nan
        o.append(dict(src='Himawari-9', cls='Himawari-9', t=t + dt.timedelta(minutes=5), night=8 <= t.hour < 20, a=a.astype('f4'), fine=False))
    return o

def official(now, land, log=print):
    ref6 = imos_grid(sorted(glob.glob(CACHE + '/imos_*6d_dn*'))[-1], 2); obs = swaths(now, land) + hourly(now, land); mt, st = {}, {}
    for p in glob.glob(CACHE + '/imos_*L3S_GHRSST*1d_*'):
        m = re.search(r'imos_(\d{8})\d+-.*1d_(night|day)', p); mt[m[1], m[2] == 'night'] = imos_grid(p, 4)
    for c in sorted({o['cls'] for o in obs}):
        for night in (True, False):
            q = [o for o in obs if o['cls'] == c and o['night'] == night]; e = []
            for o in q:
                T = mt.get((f"{o['t']:%Y%m%d}", night))
                if T is None: continue
                r = o['a'] - T; r = r[np.isfinite(r)]
                if len(r) > 500: b = np.median(r); e.append((b, 1.4826 * np.median(abs(r - b)), len(r)))
            if not q: continue
            e = np.array(e) if e else np.array([[.17, np.nan, 0]]); off = float(np.clip(np.average(e[:, 0], weights=e[:, 2] + 1), -.5, .5))
            for o in q: o['a'] = o['a'] - np.float32(off)       # readings are just under the skin; the reference is a little cooler
            st[c, night] = dict(offset=round(off, 2), bias=float(abs(e[:, 0] - off).mean()), noise=float(np.nanmean(e[:, 1])), held=int((e[:, 2] > 0).sum())); log(c, 'night' if night else 'day', st[c, night])
    return obs, ref6, st
