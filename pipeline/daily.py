"""Merge every overpass into one temperature map per UTC day (1 pm to 1 pm NZ summer time), and keep them as history."""
import glob, re, os, multiprocessing as mp, datetime as dt
import numpy as np
from scipy.ndimage import distance_transform_edt, zoom as ndi_zoom, gaussian_filter, median_filter, binary_erosion, binary_dilation
from common import *
from sst import official, imos_grid, load, nanstd3
HISTORY = os.environ.get('HISTORY', 'history')

def gsmooth(a, s):
    """Gaussian smooth that ignores gaps. Broad ones are done on 4-cell blocks, which gives the same answer far faster."""
    m = np.isfinite(a); v = np.where(m, a, 0.).astype('f4'); m = m.astype('f4')
    if s < 12 or a.shape[0] % 4 or a.shape[1] % 4: w = gaussian_filter(m, s); return np.where(w > 1e-3, gaussian_filter(v, s) / np.maximum(w, 1e-3), np.nan)
    k = lambda q: gaussian_filter(q.reshape(q.shape[0] // 4, 4, -1, 4).mean((1, 3)), s / 4); w = k(m); r = np.where(w > 1e-3, k(v) / np.maximum(w, 1e-3), np.nan)
    f = distance_transform_edt(np.isnan(r), return_distances=False, return_indices=True) if np.isnan(r).any() else None; q = r if f is None else r[tuple(f)]
    up = lambda q: ndi_zoom(np.pad(q, 1, 'edge'), 4, order=1, grid_mode=True, mode='nearest')[4:-4, 4:-4]
    return np.where(up((w > 1e-3).astype('f4')) > .5, up(q), np.nan)

def level(a, b, sig=40):
    """Shift a onto b's level with a broad offset, so joins do not look like temperature breaks."""
    d = b - a; n = np.isfinite(d).sum()
    if n < 200: return a
    o = gsmooth(np.clip(d, -1.5, 1.5), sig); g = float(np.nanmedian(d)); return a + np.where(np.isfinite(o), o, g)

def observations(now, land, log=print):
    obs, ref6, st = official(now, land, log); ref = np.where(np.isfinite(ref6), ref6, np.nanmedian(ref6))
    for p in sorted(glob.glob(CACHE + '/goes_*.npz')):
        m = re.search(r'goes_(\d{4})(\d{3})(\d{4})', p); t = dt.datetime.strptime(m[0][5:], '%Y%j%H%M').replace(tzinfo=dt.timezone.utc) + dt.timedelta(minutes=30)
        if (now.date() - t.date()).days > 7: continue
        a = load(p)['sst'].copy(); a[land | (nanstd3(a, 5) > .5) | (a - ref < -1.8) | (a - ref > 3)] = np.nan
        a[~binary_erosion(np.isfinite(a) | land, iterations=2, border_value=1)] = np.nan
        obs.append(dict(src='GOES-18', t=t, night=8 <= t.hour < 20, a=a.astype('f4'), fine=False))
    return obs, ref6, st

def cool_skin(o, ref):
    """On calm sunny days the top millimetres heat by up to 3 C. Take the broad part of that off where a daytime
    reading runs more than 0.5 C above the bulk temperature; edges narrower than about 15 km are left alone."""
    e = gsmooth(np.clip(o - ref, -3, 5), 20); return (o - np.maximum(np.nan_to_num(e) - .5, 0)).astype('f4')

def bulk(d, ref6):
    """NASA's bulk temperature for the day, or the newest one before it."""
    for i in range(4):
        p = f"{CACHE}/mur_{d - dt.timedelta(days=i):%Y%m%d}.npz"
        if os.path.exists(p): z = load(p); return level(to_grid(z['sst'].astype(float), z['lat'], z['lon']), ref6)
    return ref6

def day_map(obs, ref6):
    """One day's temperature, newest observation time per pixel, and whether it is 750 m detail."""
    nt = [o['a'] for o in obs if o['night']]; base = np.nanmedian(np.stack(nt), 0) if nt else np.full((NY, NX), np.nan, 'f4')
    if np.isfinite(base).mean() < .05: base = ref6
    for o in obs:                                     # take out afternoon surface warming
        if not o['night']:
            d = base - o['a']; k = np.isfinite(d)
            if k.sum() < 300: d = ref6 - o['a']; k = np.isfinite(d)
            if k.sum() >= 100: o['a'] = o['a'] + np.clip(np.nanmedian(d), -1.5, 1.5)
    co = [o for o in obs if not o['fine'] and np.isfinite(o['a']).any()]; fi = [o for o in obs if o['fine'] and np.isfinite(o['a']).mean() > .002]
    T = np.full((NY, NX), np.nan); A = np.full((NY, NX), np.nan, 'f4'); F = np.zeros((NY, NX), bool)
    if co:
        s = np.stack([o['a'] for o in co]); n = np.isfinite(s).sum(0); T = s_med = np.nanmedian(s, 0); T[n < 2] = np.nan     # one lone look is not trusted
        for o in sorted(co, key=lambda o: o['t']): A[np.isfinite(o['a']) & np.isfinite(T)] = o['t'].timestamp()
    V = np.full((NY, NX), np.nan); tv = A * np.nan
    for o in sorted(fi, key=lambda o: (o['rank'], o['night'], o['t'])):
        a = o['a'] if not np.isfinite(V).any() else level(o['a'], V, 60); k = np.isfinite(a); V[k] = a[k]; tv[k] = o['t'].timestamp()
    if np.isfinite(V).any():
        C = level(T, V); k = np.isfinite(V); T = np.where(k, V, C); A = np.where(k, np.fmax(tv, A), A); F = k
    k = np.isfinite(T); q = median_filter(np.where(k, T, np.nanmedian(T) if k.any() else 0), 3); inner = binary_erosion(k, border_value=1); T = np.where(inner, q, T)   # single-pixel sensor speckle
    return T.astype('f4'), A, F

def front(T, sigma_km=2.2):
    """Temperature change per km, measured only inside truly seen water."""
    g = np.full(T.shape, np.nan, 'f4'); ok = np.isfinite(T)
    from scoring import smooth
    gy, gx = np.gradient(smooth(T, sigma_km / (D * 111.2 * np.cos(np.radians(MID)) ** .5))); g[:] = np.hypot(gx / (D * 111.32 * np.cos(np.radians(LAT)))[:, None], gy / (D * 111.))
    core = binary_erosion(ok, iterations=3, border_value=1); g[~core] = np.nan
    return g

_J = {}
def _one(d):
    ref = bulk(d, _J['ref6'])
    for o in _J['by'][d]:
        if not o['night']: o['a'] = cool_skin(o['a'], ref)
    T, A, F = day_map(_J['by'][d], _J['ref6']); return d, T, A, F, front(T)

def run(now, land, log=print):
    os.makedirs(HISTORY, exist_ok=True); obs, ref6, st = observations(now, land, log)
    by = {}
    for o in obs: by.setdefault(o['t'].date(), []).append(o)
    out = {}
    _J.update(by=by, ref6=ref6)
    with mp.get_context('fork').Pool(min(4, os.cpu_count() or 1)) as x: res = x.map(_one, sorted(by), chunksize=1)
    for d, T, A, F, g in res:
        out[d] = (T, A, F)
        log(d, 'seen', np.isfinite(T).mean().round(2), 'fine', F.mean().round(2), 'front pct 50/75/95', np.nanpercentile(g, [50, 75, 95]).round(3) if np.isfinite(g).any() else None)
        np.savez_compressed(f'{HISTORY}/{d:%Y%m%d}.npz', sst=np.where(np.isfinite(T), np.round(T * 100), -9999).astype('i2'), src=np.array('merged'))
    for p in glob.glob(CACHE + '/imos_*1d_night*'):    # older days come from the official 2 km night product
        d = re.search(r'imos_(\d{8})', p)[1]; q = f'{HISTORY}/{d}.npz'
        if utc(d, '%Y%m%d').date() in by: continue
        if os.path.exists(q):
            with np.load(q) as h:
                if h['sst'].shape == (NY, NX): continue          # else it is from the time the map covered Northland only
        T = imos_grid(p, 4); np.savez_compressed(q, sst=np.where(np.isfinite(T), np.round(T * 100), -9999).astype('i2'), src=np.array('imos'))
    return out, by, ref6, st

if __name__ == '__main__':
    with np.load(os.path.dirname(os.path.abspath(__file__)) + '/static.npz') as z: land = z['land']
    now = dt.datetime.now(dt.timezone.utc); out, by, ref6, st = run(now, land)
