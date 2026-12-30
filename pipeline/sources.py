"""Download each feed and cut out the chart area."""
import re, io, datetime as dt, concurrent.futures as cf
import numpy as np, h5py, fsspec
from scipy.spatial import cKDTree
from common import *

def h5(url, block=2**20):
    return h5py.File(fsspec.filesystem('https', block_size=block, client_kwargs={'trust_env': True}).open(url), 'r')

def cut(url, var, extra=()):
    with h5(url) as f:
        g = lambda *n: next(f[x][:] for x in n if x in f).astype(float)
        la, lo = g('lat', 'latitude', 'LATITUDE'), g('lon', 'longitude', 'LONGITUDE')
        i = np.where((la > S - .3) & (la < N + .3))[0]; j = np.where((lo > W - .3) & (lo < E + .3))[0]
        r = {'lat': la[i], 'lon': lo[j]}
        for v in (var, *extra):
            d = f[v]; a = d[(0,) * (d.ndim - 2) + (slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1))].astype(float)
            fv = d.attrs.get('_FillValue')
            if fv is not None: a[a == np.ravel(fv)[0]] = np.nan
            r[v] = (a * np.ravel(d.attrs.get('scale_factor', 1))[0] + np.ravel(d.attrs.get('add_offset', 0))[0]).astype('f4')
    return r

# chlorophyll file names also match derived productivity files, so fetch.py filters on '.aust.chl_oci'
def imos(key, var, extra=()): return cached('imos_' + key.split('/')[-1] + '_' + var, lambda: cut(IMOS + key, var, extra))

def noaa_chl(key):
    """NOAA-21 750 m chlorophyll, tile ZX00 (120-180E, 45S-0)."""
    def f():
        with h5(NOAA % 'n21' + key) as f:
            la0, lo0 = 0.10875 - D / 2, 119.96625 + D / 2
            i0 = int((la0 - N) / D) - 2; j0 = int((W - lo0) / D) - 2
            d = f['chlor_a']; a = d[0, 0, i0:i0 + NY + 6, j0:j0 + NX + 6].astype('f4')
            q = f['qa_score'][0, 0, i0:i0 + NY + 6, j0:j0 + NX + 6] if 'qa_score' in f else None
            a[(a <= 0) | (a > 100)] = np.nan
            lat = la0 - D * np.arange(i0, i0 + a.shape[0]); lon = lo0 + D * np.arange(j0, j0 + a.shape[1])
            return {'chl': to_grid(a, lat, lon, 0).astype('f4')}
    return cached('n21chl_' + re.search(r's(\d{12})', key)[1], f)

# ---- VIIRS 750 m thermal passes -------------------------------------------------
PERIOD = 101.44   # minutes per orbit
def header(sat, key):
    with h5(NOAA % sat + key, 2**18) as f:
        p = np.array(re.findall(r'(-?[\d.]+) (-?[\d.]+)', f.attrs['geospatial_bounds'].decode()), float)[:4]
    lon = np.degrees(np.angle(np.exp(1j * np.radians(p[:, 0])).mean())) % 360
    return lon, p[:, 1].mean(), p

def gran_time(k): return utc(re.search(r'_s(\d{12})', k)[1]) + dt.timedelta(seconds=42)

def passes(sat, day):
    """Granules whose swath covers the chart on one UTC day, found from the orbit phase of a single file."""
    ks = [k for k, _ in ls(NOAA % sat, f'VIIRS-JRR-CloudMask/{day:%Y/%m/%d}/')]
    if not ks: return []
    ks.sort(key=gran_time)
    near = []
    inc = np.radians(98.7)
    for q in (.5, .37, .63, .45, .56, .3):      # need a file away from the poles for a clean phase
        ref = ks[int(len(ks) * q)]; lon, lat, p = header(sat, ref)
        if abs(lat) < 45: break
    # phase angle u from the ascending node; corners 0,1 are the first scan, 2,3 the last: direction of travel
    f0 = p[0, 1] + p[1, 1]; f1 = p[2, 1] + p[3, 1]
    s = np.clip(np.sin(np.radians(lat)) / np.sin(inc), -1, 1); u = np.arcsin(s)
    if f1 < f0: u = np.pi - u
    node = lambda u: np.degrees(np.arctan2(np.cos(inc) * np.sin(u), np.cos(u)))
    t0 = gran_time(ref)
    for k in ks:
        m = (gran_time(k) - t0).total_seconds() / 60
        v = u + 2 * np.pi * m / PERIOD
        la = np.degrees(np.arcsin(np.sin(inc) * np.sin(v)))
        lo = lon + (node(v) - node(u)) - m * 360 / 1436.07 - m * -0.9856 / 1440
        off = (lo - (W + E) / 2 + 180) % 360 - 180
        if abs(la - (S + N) / 2) < 7.8 and abs(off) < 19: near.append(k)
    return near

# ---- GOES-18 official hourly sea temperature (seen from the east, on file ~3 minutes after the hour) ----
GOES = 'https://noaa-goes18.s3.amazonaws.com/'
def goes_keys(t): return [k for k, _ in ls(GOES, f'ABI-L2-SSTF/{t:%Y/%j/%H}/')]
def goes(key):
    def f():
        with h5(GOES + key) as f:
            H = 35786023. + 6378137; gy, gx = np.meshgrid(LAT, LON, indexing='ij')
            p = np.arctan(.99330562 * np.tan(np.radians(gy))); r = 6356752.31414 / np.sqrt(1 - .0066943799 * np.cos(p) ** 2)
            d = np.radians(gx) - np.radians(float(np.ravel(f['goes_imager_projection'].attrs['longitude_of_projection_origin'])[0]))
            sx = H - r * np.cos(p) * np.cos(d); sy = -r * np.cos(p) * np.sin(d); sz = r * np.sin(p)
            ax = lambda v: f[v][:] * np.ravel(f[v].attrs['scale_factor'])[0] + np.ravel(f[v].attrs['add_offset'])[0]
            xv, yv = ax('x'), ax('y')
            j = np.interp(np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2)), xv, np.arange(len(xv)))
            i = np.interp(np.arctan(sz / sx), yv[::-1], np.arange(len(yv))[::-1])
            i0, i1, j0, j1 = int(i.min()) - 1, int(i.max()) + 3, int(j.min()) - 1, int(j.max()) + 3
            a, q, s = f['SST'][i0:i1, j0:j1].astype('u2'), f['DQF'][i0:i1, j0:j1], dict(f['SST'].attrs)
        v = np.where((a == 65535) | (q > 0), np.nan, a * np.ravel(s['scale_factor'])[0] + np.ravel(s['add_offset'])[0] - 273.15)
        i -= i0; j -= j0; ii = i.astype(int); jj = j.astype(int); wi = i - ii; wj = j - jj; num = den = 0
        for m in (0, 1):
            for n in (0, 1):
                z = v[ii + m, jj + n]; k = (wi if m else 1 - wi) * (wj if n else 1 - wj); ok = np.isfinite(z)
                num = num + np.where(ok, z, 0) * k; den = den + ok * k
        return {'sst': np.where(den > .5, num / np.maximum(den, 1e-6), np.nan).astype('f4')}
    return cached('goes_' + re.search(r'_s(\d{4})(\d{3})(\d{4})', key)[0][2:], f)


ERD = 'https://coastwatch.pfeg.noaa.gov/erddap/griddap/'
def _again(name, fn, fresh):
    """Like cached, but a day that is still filling up is fetched again; the old copy stays if that fails."""
    p = os.path.join(CACHE, name + '.npz')
    if os.path.exists(p) and not fresh:
        with np.load(p) as z: return {k: z[k] for k in z.files}
    r = fn(); np.savez_compressed(p + '.tmp.npz', **r); os.replace(p + '.tmp.npz', p); return r

def gibs_chl(sensor, day, fresh=False):
    import gibs
    return _again(f'gibschl_{sensor}_{day.replace("-", "")}', lambda: gibs.chl(sensor, day), fresh)

def mur(day):
    """NASA MUR: 1 km gap-free temperature for 09:00 UTC. Microwave readings see through cloud, at about 25 km."""
    def f():
        from scipy.io import netcdf_file
        b = get(f'{ERD}jplMURSST41.nc?analysed_sst%5B({day}T09:00:00Z)%5D%5B({S - .1:.2f}):1:({N + .1:.2f})%5D%5B({W - .1:.2f}):1:({min(E + .1, 179.99):.2f})%5D')
        f = netcdf_file(io.BytesIO(b), mmap=False).variables; a = np.array(f['analysed_sst'][:][0], 'f4'); a[(a < 5) | (a > 40)] = np.nan
        return dict(sst=a, lat=np.array(f['latitude'][:], float), lon=np.array(f['longitude'][:], float))
    return cached('mur_' + day.replace('-', ''), f)

ACSPO = 'https://coastwatch.noaa.gov/data/pub0014/coastwatch/sst/nrt/ahi/h09/l3c/'
def acspo_keys(day):
    """NOAA's hourly Himawari-9 temperature, 2 km, about 2.3 h after each scan. About 8 days are kept."""
    try: x = get(f'{ACSPO}{day:%Y/%j}/', 2).decode()
    except Exception: return []
    return [f'{day:%Y/%j}/' + k for k in sorted(set(re.findall(r'href="(\d{14}-STAR-L3C[^"]+\.nc)"', x)))]

def acspo(key):
    def f():
        r = cut(ACSPO + key, 'sea_surface_temperature', ('quality_level', 'sses_bias'))
        q = r.pop('quality_level'); b = r.pop('sses_bias'); a = r['sea_surface_temperature'] - np.nan_to_num(b)
        if np.nanmedian(a) > 200: a = a - 273.15
        a[~(q >= 5)] = np.nan; return dict(sst=a.astype('f4'), lat=r['lat'], lon=r['lon'])
    return cached('acspo_' + key.split('/')[-1][:12], f)

L2P = 'https://coastwatch.noaa.gov/data/pub0012/coastwatch/sst/nrt/viirs/'
L2 = {'n20': (L2P + 'n20', 'VIIRS_N20'), 'n21': (L2P + 'n21', 'VIIRS_N21'), 'mb': (L2P.replace('viirs/', 'avhrr_frac/metopb'), 'AVHRRF_MB'), 'mc': (L2P.replace('viirs/', 'avhrr_frac/metopc'), 'AVHRRF_MC')}
def l2p(sat, t):
    """NOAA's own 750 m temperature for one 10-minute stretch of orbit, on file about 45 minutes after the pass."""
    def f():
        ver = '2.80'; u = f'{L2[sat][0]}/l2p/{t:%Y/%j}/'; n = f'{t:%Y%m%d%H%M}00-STAR-L2P_GHRSST-SSTsubskin-{L2[sat][1]}-ACSPO_V'
        try: b = get(f'{u}{n}{ver}-v02.0-fv01.0.nc', 1)
        except Exception:      # version number moved on: look the name up
            k = [k for k in re.findall(r'href="([^"]+\.nc)"', get(u).decode()) if k.startswith(n)]
            if not k: raise FileNotFoundError(n)
            b = get(u + k[0])
        with h5py.File(io.BytesIO(b), 'r') as g:
            la, lo = g['lat'][:], g['lon'][:] % 360; m = (la > S - .02) & (la < N + .02) & (lo > W - .02) & (lo < E + .02); z = np.full((NY, NX), np.nan, 'f4')
            if m.sum() < 500: return dict(sst=z, ql=z, sec=z)
            def v(k): d = g[k]; a = d[0].astype('f4'); a[a == np.ravel(d.attrs['_FillValue'])[0]] = np.nan; return a * np.ravel(d.attrs.get('scale_factor', 1))[0] + np.ravel(d.attrs.get('add_offset', 0))[0]
            s = v('sea_surface_temperature') - np.nan_to_num(v('sses_bias')); q = v('quality_level'); za = v('satellite_zenith_angle')
        s = s - 273.15 if np.nanmedian(s) > 200 else s; ok = m & np.isfinite(s) & (q >= 5)
        c = np.cos(np.radians(MID)); gy, gx = np.meshgrid(LAT, LON, indexing='ij')
        if ok.sum() < 200: return dict(sst=z, ql=z, sec=z)
        # nearest reading of any kind first, so clear pixels never spread over cloud
        d, i = cKDTree(np.c_[la[m], lo[m] * c]).query(np.c_[gy.ravel(), gx.ravel() * c], distance_upper_bound=.013); hit = np.isfinite(d); i = np.where(hit, i, 0)
        put = lambda a: np.where(hit, a[m][i], np.nan).reshape(NY, NX).astype('f4'); s[~ok] = np.nan
        return dict(sst=put(s), ql=put(q), sec=put(1 / np.cos(np.radians(za))))
    return cached(f'l2p_{sat}_{t:%Y%m%d%H%M}', f)

def metop_keys(sat, day):
    """Metop-B and C cross the North Island about 9 to 12 in the morning and at night, NZ summer time."""
    u = f'{L2[sat][0]}/l3u/{day:%Y/%j}/'
    try: x = get(u, 2).decode()
    except Exception: return []
    return [u + k for k in sorted(set(re.findall(r'href="(\d{14}-STAR-L3U[^"]+\.nc)"', x))) if '08' <= k[8:10] <= '11' or k[8:10] >= '20']

def metop(sat, url):
    """Look in the small 2 km file first; fetch the 1 km swath only if the pass saw our water."""
    t = url.split('/')[-1][:12]
    def f():
        if (cut(url, 'quality_level')['quality_level'] >= 5).mean() < .01: return dict(sst=np.zeros(0, 'f4'))
        return l2p(sat, utc(t))
    return cached(f'metop_{sat}_{t}', f)
