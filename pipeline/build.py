"""Everything the web page needs: daily layers, newest composite, breaks, history, ranked spots."""
import json, zlib, base64, glob, re, os, sys, datetime as dt
import numpy as np, contourpy
from scipy.ndimage import distance_transform_edt, median_filter, binary_erosion, binary_dilation, uniform_filter, label, zoom, gaussian_filter
from skimage.morphology import skeletonize
from common import *
from daily import run, level, front, gsmooth, HISTORY
from sst import load
import scoring as sc

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get('OUT', 'web/data')
DX, DY = D * 111.32 * np.cos(np.radians(MID)), D * 111.0; RES = float(np.sqrt(DX * DY))
BREAK, STRONG = .055, .10                     # degC per km on these maps (NOAA swaths are smoother than the raw bands used before)
NZ = dt.timezone(dt.timedelta(hours=13))      # display only; the page re-formats in Pacific/Auckland
P = json.load(open(HERE + '/scoring_params.json'))
# The study set its ramp on 1 km cloud-free maps and asked for it to be re-fitted to the 50th/95th percentile here.
P['signals']['sst_front']['ramp_c_per_km'] = [.024, .10]; P['persistence']['break_min_c_per_km'] = BREAK

def pack(a, scale, off=0):
    """uint16, 0 = no data, differenced along rows, deflated, base64."""
    q = np.where(np.isfinite(a), np.clip(np.round((np.nan_to_num(a) - off) / scale) + 1, 1, 65535), 0).astype('u2')
    d = q.copy(); d[:, 1:] = q[:, 1:] - q[:, :-1]; b = d.view('u1').reshape(-1, 2)
    c = zlib.compressobj(9, zlib.DEFLATED, -15); z = c.compress(b[:, 0].tobytes() + b[:, 1].tobytes()) + c.flush()
    return dict(w=a.shape[1], h=a.shape[0], scale=scale, off=off, z=base64.b64encode(z).decode())

def save(name, o):
    os.makedirs(OUT, exist_ok=True); json.dump(o, open(f'{OUT}/{name}.json', 'w'), separators=(',', ':'), default=float)

CK = 300; PARTS = [(i, j) for i in range(NY // CK) for j in range(NX // CK)]     # the page fetches full detail in squares of 2.25 degrees
def part(a, i, j, k=1): n = CK // k; return a[i * n:(i + 1) * n, j * n:(j + 1) * n]
def coarse(a, k):
    """Block averages for the first quick look and for when the whole island is in view."""
    b = a.reshape(a.shape[0] // k, k, a.shape[1] // k, k); ok = np.isfinite(b); n = ok.sum((1, 3)); return np.where(n >= k * k / 3, np.where(ok, b, 0).sum((1, 3)) / np.maximum(n, 1), np.nan)

def ll(i, j): return [round(float(W + (j + .5) * D), 4), round(float(N - (i + .5) * D), 4)]

def trace(g):
    """Ridges of the temperature slope as polylines: [strength, holding, points]."""
    s = gaussian_filter(np.nan_to_num(g), 1); gy, gx = np.gradient(s); hy, hxy = np.gradient(gy); _, hx = np.gradient(gx)
    ridge = (hx + hy) / 2 - np.sqrt(((hx - hy) / 2) ** 2 + hxy ** 2) < -.00045
    sk = skeletonize(ridge & (np.nan_to_num(g) >= BREAK)); lab, n = label(sk, np.ones((3, 3))); lines = []
    pts = [[] for _ in range(n + 1)]
    for i, j in zip(*np.nonzero(sk)): pts[lab[i, j]].append((i, j))
    for p in pts[1:]:
        if len(p) < 9: continue
        S_ = set(p); nb = lambda q: [(q[0] + a, q[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (q[0] + a, q[1] + b) in S_]
        while S_:
            ends = [q for q in S_ if len(nb(q)) == 1]; q = ends[0] if ends else next(iter(S_)); path = [q]; S_.discard(q)
            while (m := nb(q)):
                q = min(m, key=lambda r: abs(r[0] - q[0]) + abs(r[1] - q[1])); path.append(q); S_.discard(q)
            if len(path) >= 9: lines.append(path)
    return lines

def iso_lines(a, v):
    """One clean contour through seen water only, small loops dropped."""
    ok = np.isfinite(a); q = np.where(ok, gsmooth(a, 2.5), np.nan); o = []
    for l in contourpy.contour_generator(LON, LAT, q).lines(v):
        if len(l) >= 40: o.append([[round(float(x), 4), round(float(y), 4)] for x, y in np.r_[l[:-1:3], l[-1:]]])
    return o

def smooth_line(p):
    a = np.array(p, float); k = np.ones(5) / 5; q = np.pad(a, ((2, 2), (0, 0)), 'edge'); a2 = np.stack([np.convolve(q[:, i], k, 'valid') for i in (0, 1)], 1); a2[0], a2[-1] = a[0], a[-1]
    return np.r_[a2[:-1:2], a2[-1:]]

PLACES = [('Cape Reinga', -34.42, 172.68), ('North Cape', -34.41, 173.05), ('the Three Kings', -34.16, 172.14), ('Houhora', -34.82, 173.16), ('Cape Karikari', -34.78, 173.41), ('Whangaroa', -35.0, 173.76), ('the Cavalli Islands', -34.98, 173.95), ('Cape Brett', -35.17, 174.33), ('Tutukaka', -35.61, 174.54), ('the Poor Knights', -35.47, 174.74), ('the Mokohinau Islands', -35.91, 175.12), ('Great Barrier Island', -36.2, 175.42), ('Bream Head', -35.85, 174.58), ('Ahipara', -35.17, 173.13), ('Hokianga Heads', -35.54, 173.36), ('Kaipara Heads', -36.4, 174.1), ('Cape Colville', -36.47, 175.35),
    ('the Mercury Islands', -36.62, 175.9), ('Whitianga', -36.8, 175.78), ('the Alderman Islands', -36.97, 176.08), ('Tauranga', -37.62, 176.2), ('Mayor Island', -37.29, 176.25), ('Mōtītī Island', -37.63, 176.42), ('Whakatāne', -37.93, 177.01), ('Whakaari / White Island', -37.52, 177.18), ('Waihau Bay', -37.67, 177.92), ('Cape Runaway', -37.53, 177.98), ('East Cape', -37.69, 178.56), ('Tolaga Bay', -38.38, 178.36), ('Gisborne', -38.71, 178.02), ('Māhia Peninsula', -39.27, 177.87), ('Napier', -39.47, 176.94), ('Cape Kidnappers', -39.64, 177.1), ('Castlepoint', -40.9, 176.24), ('Cape Palliser', -41.61, 175.29), ('Wellington Heads', -41.37, 174.83), ('Kāpiti Island', -40.85, 174.9), ('Whanganui', -39.96, 174.97), ('Cape Egmont', -39.28, 173.74), ('New Plymouth', -39.03, 174.05), ('Kāwhia', -38.08, 174.76), ('Raglan', -37.8, 174.81), ('Manukau Heads', -37.05, 174.5), ('Stephens Island', -40.67, 174.0), ('Farewell Spit', -40.55, 173.05)]
AREAS = ['Northland', 'Hauraki Gulf and Coromandel', 'Bay of Plenty to East Cape', 'Gisborne and Hawke’s Bay', 'Wairarapa and Cook Strait', 'Waikato and Taranaki']
def area(la, lo):
    """Number of the fishing area each place falls in, so every coast gets its own list of spots."""
    return np.select([la > -36.3, (la > -37.3) & (lo > 174.6) & (lo < 176.3), (la > -38.) & (lo > 175.7), (la > -40.1) & (lo > 176.2), (la < -40.1)], [0, 1, 2, 3, 4], 5)

def where(la, lo):
    d = [(np.hypot((la - a) * 111, (lo - b) * 88), n, la - a, (lo - b) * .79) for n, a, b in PLACES]; k, n, y, x = min(d)
    c = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][int(np.round(np.degrees(np.arctan2(x, y)) / 45)) % 8]
    return f'At {n}' if k < 3 else f'{k / 1.852:.0f} nm {c} of {n}'

def static_layers():
    land = np.load(HERE + '/static.npz')['land']; depth = np.load(HERE + '/depth.npz')['depth'].astype(float)      # rebuilt from LINZ soundings and contours by chart.py
    km = distance_transform_edt(~land, sampling=(DY, DX)); ch = json.load(open(HERE + '/chart.json'))
    sm = np.where(land, 0, np.nan_to_num(depth)); edge = binary_dilation(sm >= 200) & (sm < 200) & ~land
    big = zoom(median_filter(sm[::6, ::6], 9), 6, order=1)[:NY, :NX]; big = np.pad(big, ((0, NY - big.shape[0]), (0, NX - big.shape[1])), 'edge')
    bank = (big - sm > 200) & (sm < 700) & (km > 12)
    break_km = distance_transform_edt(~(edge | bank), sampling=(DY, DX))
    lab, n = label(land); size = np.bincount(lab.ravel()); isl = land & (size[lab] < 400)      # small islands and rocks stand in for charted reefs
    for x, y in ch['rocks']: isl[min(int((N - y) / D), NY - 1), min(int((x - W) / D), NX - 1)] = True      # charted rocks
    reef_km = distance_transform_edt(~isl, sampling=(DY, DX))
    return land, depth, km, break_km, reef_km

def chl_days(days):
    out = {}
    for d in days:
        a = np.full((NY, NX), np.nan); t = np.full((NY, NX), np.nan)
        for p in sorted(glob.glob(f'{CACHE}/n21chl_{d:%Y%m%d}*')):
            v = np.log10(load(p)['chl'].astype(float)); k = np.isfinite(v); a[k] = v[k]; t[k] = utc(re.search(r'n21chl_(\d{12})', p)[1]).timestamp()
        n21 = np.isfinite(a).any()
        for p in glob.glob(f'{CACHE}/imos_J.P1D.{d:%Y%m%d}*chl_oci*'):
            z = load(p); v = z['chl_oci'].astype(float); v[(v <= 0) | (v > 100)] = np.nan; v = to_grid(np.log10(v), z['lat'], z['lon'], 0)
            if n21: v = level(v, a)
            k = np.isfinite(v) & ~np.isfinite(a); a[k] = v[k]; t[k] = utc(f'{d:%Y%m%d}0215').timestamp()
        for n, hm in (('NOAA-21', '0200'), ('NOAA-20', '0130'), ('PACE', '0110'), ('Aqua', '0230')):     # same-day NASA maps, 1 km; hour is the usual pass time
            p = f'{CACHE}/gibschl_{n}_{d:%Y%m%d}.npz'
            if not os.path.exists(p): continue
            z = load(p); q = z['chl'].astype(float); k = binary_erosion(np.isfinite(q), np.ones((5, 5)), border_value=1)     # NASA's pictures swell each reading by two cells; undo that
            lb, m = label(k); k &= np.bincount(lb.ravel(), minlength=m + 1)[lb] >= 40; v = to_grid(np.where(k, q, np.nan), z['lat'], z['lon'], 0) + .1; k = np.isfinite(v)     # +0.1: these read about 20% under the NOAA tile
            if not k.any(): continue
            if k.mean() > .002: SEEN.setdefault(d, []).append(n)
            v = level(v, a); k = np.isfinite(v) & ~np.isfinite(a); a[k] = v[k]; t[k] = utc(f'{d:%Y%m%d}{hm}').timestamp()
        a[LAND] = np.nan; out[d] = (a, t)
    return out

SEEN = {}
def filled(d, T):
    """NASA gap-free map on this day's own level, to show behind cloud. Never used for breaks or scores."""
    if not np.isfinite(T).any(): return None
    m = np.full(T.shape, np.nan)
    for i in range(6):          # the newest day's map comes out a day or two late: use the last one, set to this day's level
        p = f'{CACHE}/mur_{d - dt.timedelta(days=i):%Y%m%d}.npz'
        if os.path.exists(p): z = load(p); m = to_grid(z['sst'].astype(float), z['lat'], z['lon']); m[LAND] = np.nan; m = level(m, T); break
    m = np.where(np.isfinite(m), m, T); return m[tuple(distance_transform_edt(~np.isfinite(m), return_distances=False, return_indices=True))]          # harbours and the shore take the nearest water

CUR = os.environ.get('CURRENTS', 'currents/latest.npz')
def hourly_current(now):
    """Copernicus hourly total current and tide, 6 h back to 78 h ahead, [hour, y, x], north first."""
    if not os.path.exists(CUR): return None
    with np.load(CUR) as f: z = {k: f[k] for k in f.files}
    t = z['time']; k = (t >= now.timestamp() - 6 * 3600) & (t <= now.timestamp() + 78 * 3600)
    if k.sum() < 6: return None
    o = {}
    for n in ('utotal', 'vtotal', 'utide', 'vtide'):
        a = z[n][k].astype(float); i = distance_transform_edt(~np.isfinite(a[0]), return_distances=True, return_indices=True); d, ix = i; b = a[:, ix[0], ix[1]]; b[:, d > 1.5] = np.nan      # one cell towards shore
        o.setdefault('grids', {})[n] = b[:, ::-1]
    h = (z['lon'][1] - z['lon'][0]) / 2; o.update(t=[int(x) for x in t[k]], ny=len(z['lat']), box=[z['lon'][0] - h, z['lat'][0] - h, z['lon'][-1] + h, z['lat'][-1] + h]); return o

def newest(maps, lv=True):
    """Newest seen value per pixel, older days shifted onto the newer level first."""
    T = np.full((NY, NX), np.nan); A = T.copy()
    for a, t in maps:
        a = a.astype(float)
        if lv and np.isfinite(T).mean() > .03: a = level(a, T)
        k = np.isfinite(a) & ~np.isfinite(T); T[k] = a[k]; A[k] = t[k]
    return T, A

def main():
    # S inside this function is the temperature map; S0 is the southern edge
    global LAND
    now = dt.datetime.now(dt.timezone.utc); LAND, depth, coast_km, break_km, reef_km = static_layers(); os.makedirs(OUT, exist_ok=True)
    daily, by, ref6, st = run(now, LAND); days = [d for d in sorted(daily) if np.isfinite(daily[d][0]).sum() > .01 * (~LAND).sum()][-7:]          # a day that has only just begun waits for its first pass
    chl = chl_days([now.date() - dt.timedelta(days=i) for i in range(8)][::-1])
    # --- sea level and current
    gk = sorted(glob.glob(CACHE + '/imos_IMOS_OceanCurrent*'))[-1]; z = load(gk); gt = utc(re.search(r'HV_(\d{8})', gk)[1], '%Y%m%d')
    ssh, u, v = [np.where(LAND, np.nan, to_grid(z[k].astype(float), z['lat'], z['lon'])) for k in ('GSLA', 'UCUR', 'VCUR')]
    # --- history of breaks
    hist = []
    for p in sorted(glob.glob(HISTORY + '/*.npz')):
        d = utc(p[-12:-4], '%Y%m%d').date()
        if (now.date() - d).days > 91: continue
        with np.load(p) as h: 
            if h['sst'].shape == (NY, NX): hist.append((d, np.where(h['sst'] > -9999, h['sst'] / 100., np.nan).astype('f4'), str(h['src'])))
    G = [(d, front(T), np.isfinite(T), s) for d, T, s in hist]
    p90 = lambda s: np.nanmedian([np.nanpercentile(g, 90) for _, g, ok, q in G if q == s and ok.mean() > .4] or [np.nan])
    k = p90('merged') / p90('imos'); k = k if np.isfinite(k) else 1.6
    # put every date of the 90 on the timeline so windows are calendar days
    dates = [now.date() - dt.timedelta(days=i) for i in range(90)][::-1]; H = {d: (g * (k if s == 'imos' else 1), ok) for d, g, ok, s in G}
    void = (np.full((NY, NX), np.nan, 'f4'), np.zeros((NY, NX), bool)); step = 2
    grads = [H.get(d, void)[0][::step, ::step] for d in dates]; seen = [H.get(d, void)[1][::step, ::step] for d in dates]
    up = lambda a: np.repeat(np.repeat(a, step, 0), step, 1)[:NY, :NX]
    _, b7, c7 = sc.held(P, grads, seen, RES * step, 7, 3, P['persistence']['short_ramp']); mult, lab, held = sc.persistence(P, grads, seen, RES * step)
    _, b90, c90 = sc.held(P, grads, seen, RES * step, 90, 20, P['persistence']['long_ramp'])
    b7, c7, mult, lab, held, b90, c90 = [up(np.asarray(a)) for a in (b7, c7, mult, lab, held, b90, c90)]
    print('imos gradient scale', round(float(k), 2), 'clear days in 90', np.median(c90[~LAND]), 'history', len(hist))
    # --- newest views
    S, SA = newest([(daily[d][0], daily[d][1]) for d in days[::-1]]); C, CA = newest([chl[d] for d in sorted(chl)[::-1]])
    fill = {d: filled(d, daily[d][0]) for d in days}; fd = max([d for d in days if fill[d] is not None], default=None); fnow = None if fd is None else filled(fd, S)
    ts = now.timestamp(); sage, cage = (ts - SA) / 86400, (ts - CA) / 86400
    g = np.full((NY, NX), np.nan)
    for d in days[::-1]:
        q = H[d][0]; k_ = np.isfinite(q) & ~np.isfinite(g) & (abs((ts - daily[d][1]) / 86400 - sage) < 1.01); g[k_] = q[k_]
    def lines(g, withhold):
        o = []
        for p in trace(g):
            i, j = np.array(p).T; e = [round(float(np.nanmedian(g[i, j])), 3), 0, [ll(a, b) for a, b in smooth_line(p)]]
            if withhold:
                e[1] = int(np.bincount(lab[i, j].astype(int), minlength=4).argmax()); e += [int(np.median(b7[i, j])), int(np.median(c7[i, j])), round(float(np.nanmedian(sage[i, j])), 1)]
            o.append(e)
        return o
    # --- score (a layer on top; never changes the charts)
    s_in = np.where(sage <= P['confidence']['max_age_days']['sst'], S, np.nan); c_in = np.where(cage <= P['confidence']['max_age_days']['chl'], 10 ** C, np.nan)
    L = dict(sst=s_in, chl=c_in, ssh=ssh, depth=np.where(LAND, np.nan, depth), break_km=break_km, reef_km=reef_km, coast_km=coast_km, current=np.hypot(u, v), persist=mult, held=held)
    score, sig = sc.score_all(P, RES, **L); spots = {}
    age = dict(sst=np.where(np.isfinite(sage), sage, 99), chl=np.where(np.isfinite(cage), cage, 99), ssh=np.full((NY, NX), (ts - gt.timestamp()) / 86400), depth=np.zeros((NY, NX)))
    mon = now.astimezone(NZ).month - 1; names = dict(sst_front='temperature break', held_break='break that has held this week', warm_side='warm side of the break', chl_front='chlorophyll edge', ssh_edge='edge of a sea-level high or low', structure='near the shelf edge or a bank', upwelling='cool upwelled water', bait='bait-friendly water close by')
    for n, sp in P['species'].items():
        x = score[n].copy(); x[coast_km < .8] = np.nan; e = 0
        for kk in ('sst', 'chl', 'ssh', 'depth'): pass
        cf = conf(n, age); r = []
        gy, gx = np.meshgrid(LAT, LON, indexing='ij'); zone = area(gy, gx)
        for z_, (i, j, v_) in [(z_, q) for z_ in range(len(AREAS)) for q in sc.pick_spots(P, np.where(zone == z_, x, np.nan), RES)]:
            w = slice(max(i - 4, 0), i + 5), slice(max(j - 4, 0), j + 5); m = lambda a: float(np.nanmedian(a[w])) if np.isfinite(a[w]).any() else None
            parts = []
            for f, wt in sp['features'].items():
                q = sig.get('reef' if f == 'structure' and n == 'kingfish' else f)
                if q is not None and wt: parts.append((wt * (np.nanmax(q[w]) if np.isfinite(q[w]).any() else 0), 'close to islands and rocks' if f == 'structure' and n == 'kingfish' else names[f]))
            la, lo = ll(i, j)[::-1]; why = [t for v2, t in sorted(parts, reverse=True) if v2 > .05][:3]
            r.append(dict(area=z_, lat=la, lon=lo, score=round(v_), conf=round(float(np.nanmean(cf[w])), 2), where=where(la, lo), why=why, sst=m(S), chl=None if m(C) is None else 10 ** m(C), depth=m(depth), age=m(sage), held=[int(b7[i, j]), int(c7[i, j])], lab=int(lab[i, j]) if np.nanmax(np.nan_to_num(g[w])) >= BREAK else 0))
        spots[n] = dict(season=sp['season'][mon], spots=r)
    # --- write
    iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()[:16] + 'Z' if np.isfinite(t) else None
    src = lambda d: sorted({(o['src'], o['t'].isoformat()[:16] + 'Z') for o in by[d] if o['fine'] and np.isfinite(o['a']).mean() > .01}, key=lambda q: q[1])
    sea = ~LAND; cov = lambda a: round(float(np.isfinite(a[sea]).mean()), 2); allt = lambda a: float(np.nanmax(a)) if np.isfinite(a).any() else np.nan
    meta = dict(built=now.isoformat()[:16] + 'Z', box=[W, S0, E, N], nx=NX, ny=NY, d=D, days=[dict(d=f'{d:%Y-%m-%d}', sst=cov(daily[d][0]), chl=cov(chl[d][0]) if d in chl else 0, last=iso(allt(daily[d][1])), chlt=iso(allt(chl[d][1])) if d in chl else None, src=src(d), chlsrc=SEEN.get(d, []), fill=fill[d] is not None) for d in days],
        newest=dict(sst=iso(allt(SA)), chl=iso(allt(CA)), ssh=iso(gt.timestamp()), fill=next((f'{p[-12:-8]}-{p[-8:-6]}-{p[-6:-4]}T09:00Z' for p in sorted(glob.glob(CACHE + '/mur_*.npz'))[::-1]), None), sst24=round(float((sage[sea] < 1).mean()), 2), sst48=round(float((sage[sea] < 2).mean()), 2), sst72=round(float((sage[sea] < 3).mean()), 2), chl48=round(float((cage[sea] < 2).mean()), 2)), check={f'{a} {"night" if b else "day"}': dict(bias=q['bias'], noise=q['noise']) for (a, b), q in st.items() if q})
    hc = hourly_current(now); meta.update(tide=hc is not None, areas=AREAS, ck=CK, parts=[f'{i}_{j}' for i, j in PARTS if part(sea, i, j).mean() > .003]); save('spots', spots); st8 = 4
    for f in glob.glob(OUT + '/*_*_*.json'): os.remove(f)
    first = lambda sst, chl, fill: dict(sst=pack(coarse(sst.astype(float), 3), .02, 5), chl=None if chl is None else pack(coarse(chl, 3), .005, -3), fill=None if fill is None else pack(coarse(fill, 6), .05, 5))
    def pieces(name, sst, chl, fill, **more):
        for i, j in PARTS:
            if f'{i}_{j}' in meta['parts']: save(f'{name}_{i}_{j}', dict(sst=pack(part(sst, i, j), .01, 5), chl=None if chl is None else pack(part(chl, i, j), .002, -3), fill=None if fill is None else pack(part(fill[::2, ::2], i, j, 2), .02, 5), **{k: pack(part(v, i, j, 2), q) for k, (v, q) in more.items()}))
    save('now', dict(first(S, C, fnow), sstAge=pack(coarse(sage, 6), .05), chlAge=pack(coarse(cage, 6), .05)))
    pieces('now', S, C, fnow, sstAge=(sage[::2, ::2], .02), chlAge=(cage[::2, ::2], .02), b7=(b7[::2, ::2].astype(float), 1), c7=(c7[::2, ::2].astype(float), 1))
    save('sea', dict(ssh=pack(ssh[::st8, ::st8], .001, -2), u=pack(u[::st8, ::st8], .005, -3), v=pack(v[::st8, ::st8], .005, -3)))
    save('breaks', dict(now=lines(g, True), t21=iso_lines(S, 21), c03=iso_lines(C, np.log10(.3))))
    q = np.where((c90 >= 10) & sea, b90 / np.maximum(c90, 1), np.nan); save('hold', pack(q[::2, ::2], .01))
    for d in days:
        c = chl[d][0] if d in chl else None; n = f'd{d:%Y%m%d}'; save(n, dict(first(daily[d][0], c, fill[d]), breaks=lines(H[d][0], False), t21=iso_lines(daily[d][0].astype(float), 21), c03=[] if c is None else iso_lines(c, np.log10(.3)))); pieces(n, daily[d][0], c, fill[d])
    if hc:
        m = hc.pop('grids'); T_, h, w = m['utotal'].shape; xs, ys = [[round(n * i / 4) for i in range(5)] for n in (w, h)]; save('tide', dict(hc, nx=w, xs=xs, ys=ys))
        for i in range(4):
            for j in range(4): save(f'tide_{i}_{j}', {k: pack(a[:, ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, xs[j + 1] - xs[j]), .02, -4) for k, a in m.items()})
    save('meta', meta)          # last, so an open page never sees new times with old files
    print(json.dumps(meta['newest'])); print({n: [(s['where'], s['score'], s['conf'], s['why']) for s in v['spots'][:3]] for n, v in spots.items()})

def conf(n, age):
    C, sp = P['confidence'], P['species'][n]; src = dict(sst_front='sst', upwelling='sst', held_break='sst', warm_side='sst', chl_front='chl', ssh_edge='ssh', structure='depth', bait='sst'); w = {}
    for k, v in sp['features'].items(): w[src[k]] = w.get(src[k], 0) + v
    for k in sp['gate']: w[k] = w.get(k, 0) + C['gate_weight'][k]
    return sum(v * np.where(age[k] <= C['max_age_days'].get(k, np.inf), .5 ** (age[k] / C['half_life_days'][k]), 0) for k, v in w.items()) / sum(w.values())

S0 = S
if __name__ == '__main__': main()
