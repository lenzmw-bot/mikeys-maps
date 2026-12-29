"""Warm the cache in parallel. Usage: fetch.py [days]"""
import sys, os, time, datetime as dt, concurrent.futures as cf, json
from common import *
import sources as so

def job(a):
    t = time.time()
    try:
        r = getattr(so, a[0])(*a[1:]); n = [float(np.isfinite(v).mean().round(2)) for k, v in r.items() if v.ndim == 2][:1]
        return a[0], f'{a[1]} {a[2]:%d %H:%M}' if a[0] == 'l2p' else str(a[-1])[-90:-60] if a[0] == 'metop' else str(a[1]), n, round(time.time() - t), None
    except Exception as e: return a[0], a[1:], None, round(time.time() - t), repr(e)

if __name__ == '__main__':
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(CACHE, exist_ok=True); now = dt.datetime.now(dt.timezone.utc)
    ds = [(now - dt.timedelta(days=i)).date() for i in range(days)]; yr = sorted({d.year for d in ds} | {(now - dt.timedelta(days=12)).year})
    HIST = 92; yr = sorted(set(yr) | {(now - dt.timedelta(days=95)).year}); jobs = []; G = 'IMOS/SRS/SST/ghrsst/'
    L = lambda p: sorted(k for y in yr for k, _ in ls(IMOS, p % y))
    with cf.ThreadPoolExecutor(12) as x:
        a = x.submit(L, G + 'L3SM-1d/ngt/%d/'); b = x.submit(L, G + 'L3SM-1d/day/%d/'); c = x.submit(L, G + 'L3SM-6d/dn/%d/')
        g = x.submit(L, 'IMOS/OceanCurrent/GSLA/NRT/%d/')
        oc = x.submit(L, 'IMOS/SRS/OC/gridded/noaa20/P1D/%d/')
        zx = [x.submit(ls, NOAA % 'n21', f'VR2VCW_ZX00_chlora_nc/{d:%Y/%m/%d}/') for d in ds]
        ps = [(s, x.submit(so.passes, s, d)) for s in ('n20', 'n21') for d in ds]
        gk = list(x.map(so.goes_keys, [now - dt.timedelta(hours=i) for i in range(int(os.environ.get('GOES_HOURS', 150)))]))
        jobs += [('goes', k) for l in gk for k in l]
        jobs += [('imos', k, 'sea_surface_temperature', ('quality_level',)) for k in a.result()[-HIST:] + b.result()[-days:] + c.result()[-1:]]
        jobs += [('imos', k, 'GSLA', ('UCUR', 'VCUR')) for k in g.result()[-8::7]]
        jobs += [('imos', k, 'chl_oci') for k in oc.result() if k.endswith('.aust.chl_oci.nc')][-days:]
        jobs += [('gibs_chl', n, str(d), i < 3) for i, d in enumerate(ds) for n in ('NOAA-20', 'NOAA-21', 'PACE', 'Aqua')] + [('mur', str(d)) for d in ds[1:]]
        for z in zx: jobs += [('noaa_chl', k) for k, _ in z.result() if '0000' <= re.search(r'_s\d{8}(\d{4})', k)[1] <= '0400']
        hk = [x.submit(so.acspo_keys, d) for d in ds]; mk = [(m, x.submit(so.metop_keys, m, d)) for m in ('mb', 'mc') for d in ds]
        tm = sorted({(s, t.replace(minute=t.minute // 10 * 10, second=0)) for s, p in ps for k in p.result() for t in (so.gran_time(k) - dt.timedelta(seconds=42), so.gran_time(k) + dt.timedelta(seconds=43))})
        jobs = [('l2p', s, t) for s, t in tm] + jobs + [('metop', m, u) for m, q in mk for u in q.result()] + [('acspo', k) for q in hk for k in q.result()]
    jobs = list(dict.fromkeys(map(lambda j: tuple(tuple(x) if isinstance(x, list) else x for x in j), jobs)))
    print(len(jobs), 'files', f'{(dt.datetime.now(dt.timezone.utc) - now).total_seconds():.0f}s', flush=True)
    with cf.ProcessPoolExecutor(int(os.environ.get('WORKERS', 12))) as x:
        rs = list(x.map(job, jobs, chunksize=1))
    for r in rs:
        if r[-1] or (r[0] == 'l2p' and r[2] and r[2][0] > 0): print(*r)
    print('done', sum(r[-1] is None for r in rs), 'ok', sum(r[-1] is not None for r in rs), 'failed')
