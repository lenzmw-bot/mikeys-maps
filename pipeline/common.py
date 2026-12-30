"""Shared settings and helpers. All sources are public, anonymous S3 buckets."""
import os, re, datetime as dt, urllib.request, urllib.parse
import numpy as np

W, E, S, N, D = 171.0, 180.0, -42.2, -33.2, 0.0075     # the whole North Island and the water around it, ~750 m cells
MID = -37.7                                              # latitude used where one number has to stand for the whole chart
LON = np.arange(W + D / 2, E, D)
LAT = np.arange(N - D / 2, S, -D)                        # north first
NY, NX = len(LAT), len(LON)
CACHE = os.environ.get('CACHE', 'cache')
IMOS = 'https://imos-data.s3-ap-southeast-2.amazonaws.com/'
NOAA = 'https://noaa-nesdis-%s-pds.s3.amazonaws.com/'

def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1: raise

def ls(base, prefix):
    out, tok = [], ''
    while True:
        q = f'?list-type=2&prefix={urllib.parse.quote(prefix)}' + (f'&continuation-token={urllib.parse.quote(tok, safe="")}' if tok else '')
        x = get(base + q).decode()
        out += re.findall(r'<Key>([^<]+)</Key><LastModified>([^<]+)<', x)
        m = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not m: return out
        tok = m[1]

def cached(name, fn):
    """Run fn once per remote file; remember the small Northland cut-out."""
    p = os.path.join(CACHE, re.sub(r'[^\w.-]', '_', name) + '.npz')
    if os.path.exists(p):
        with np.load(p) as z: return {k: z[k] for k in z.files}
    r = fn()
    np.savez_compressed(p + '.tmp.npz', **r); os.replace(p + '.tmp.npz', p)
    return r

def utc(s, f='%Y%m%d%H%M'): return dt.datetime.strptime(s, f).replace(tzinfo=dt.timezone.utc)

def to_grid(a, lat, lon, order=1):
    """Regular lat/lon array to chart grid; NaN-aware bilinear."""
    fy = np.interp(-LAT, -lat if lat[0] > lat[-1] else lat[::-1] * -1, np.arange(len(lat)))
    if lat[0] < lat[-1]: a = a[::-1]
    fx = np.interp(LON, lon, np.arange(len(lon)))
    if order == 0:
        return a[np.rint(fy).astype(int)][:, np.rint(fx).astype(int)]
    y0 = np.clip(fy.astype(int), 0, len(lat) - 2); x0 = np.clip(fx.astype(int), 0, len(lon) - 2)
    wy = (fy - y0)[:, None]; wx = (fx - x0)[None]
    v = w = 0
    for i in (0, 1):
        for j in (0, 1):
            q = a[y0 + i][:, x0 + j]; k = (wy if i else 1 - wy) * (wx if j else 1 - wx)
            ok = np.isfinite(q); v = v + np.where(ok, q, 0) * k; w = w + ok * k
    return np.where(w > .5, v / np.maximum(w, 1e-6), np.nan)
