"""NASA GIBS chlorophyll pictures (1 km), turned back into values with the published colour table. No account needed."""
import io, re, datetime as dt, concurrent.futures as cf
import numpy as np
from PIL import Image
from common import *
G = 'https://gibs.earthdata.nasa.gov/'
R = 4.5 / 512
LAYERS = {'NOAA-20': 'VIIRS_NOAA20_Chlorophyll_a', 'NOAA-21': 'VIIRS_NOAA21_Chlorophyll_a', 'PACE': 'OCI_PACE_Chlorophyll_a', 'Aqua': 'MODIS_Aqua_L2_Chlorophyll_A'}
_T = {}
def table():
    if not _T:
        x = get(G + 'colormaps/v1.3/MODIS_Chlorophyll.xml').decode()
        for e in re.findall(r'<ColorMapEntry [^>]+>', x):
            rgb = re.search(r'rgb="(\d+),(\d+),(\d+)"', e); v = re.search(r' value="[\[(]([-\d.INF+]+)(?:,([-\d.INF+]+))?', e)
            if not v or 'transparent="true"' in e: continue
            q = [float(s) for s in v.groups() if s and 'INF' not in s]
            if q and min(q) > 0: _T[tuple(map(int, rgb.groups()))] = float(np.mean(np.log10(q)))
    return _T
def tile(layer, day, r, c):
    b = get(f'{G}wmts/epsg4326/best/{layer}/default/{day}/1km/6/{r}/{c}.png')
    a = np.array(Image.open(io.BytesIO(b)).convert('RGBA')).astype(int); k = a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]
    o = np.full(k.shape, np.nan); t = table(); u = np.unique(k[a[..., 3] > 0]); miss = 0
    for q in u:
        v = t.get((q >> 16, q >> 8 & 255, q & 255)); m = (k == q) & (a[..., 3] > 0)
        if v is None: miss += m.sum()
        else: o[m] = v
    return o
def chl(name, day):
    """log10 mg/m3 on a 0.0088 degree grid, north first."""
    r0, c0 = 27, 78; q = [[tile(LAYERS[name], day, r, c) for c in (c0, c0 + 1)] for r in (r0, r0 + 1, r0 + 2)]; a = np.block(q)
    la = 90 - r0 * 4.5 - (np.arange(1536) + .5) * R; lo = -180 + c0 * 4.5 + (np.arange(1024) + .5) * R
    i = np.where((la > S - .1) & (la < N + .1))[0]; j = np.where((lo > W - .1) & (lo < E + .1))[0]
    return dict(chl=a[np.ix_(i, j)].astype('f4'), lat=la[i], lon=lo[j])
