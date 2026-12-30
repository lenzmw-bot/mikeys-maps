"""Depth lines for the page. One source per place: the LINZ chart lines where a chart covers, the seabed grid elsewhere (kind 1,
approximate). Pieces are joined one to one, and a join may never cross a line of another depth. Run through seabed.py.
Writes pipeline/lines.json {depth: [[points, kind]]} and adds `cut` to pipeline/survey.json: the same lines without their surveyed parts."""
import heapq, json, os, numpy as np, contourpy
from collections import Counter
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_closing, binary_opening
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
from common import *
from chart import lines, thin, inbox, rnd, L, C, HERE
K = np.array([C * 111.2, 111.2]); k_ = lambda p: np.asarray(p, float) * K
size = lambda p: float(np.hypot(*np.diff(k_(p), axis=0).T).sum()); shut = lambda p: np.hypot(*(k_(p[0]) - k_(p[-1]))) < .03

def turn(p, side, to):
    """Angle in degrees between the way a line leaves its end and the way to the join."""
    q = k_(p if side else p[::-1]); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q[::-1], axis=0).T))]; b = q[::-1][min(int(np.searchsorted(d, .3)), len(q) - 1)]
    u, v = q[-1] - b, k_(to) - q[-1]; return float(np.degrees(np.arccos(np.clip(u @ v / max(np.hypot(*u) * np.hypot(*v), 1e-9), -1, 1))))

def trim(p, side, km):
    q = p if side else p[::-1]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(k_(q), axis=0).T))]; n = max(int(np.searchsorted(d, d[-1] - km)), 2); q = q[:n]; return q if side else q[::-1]

def cliffs(con, reach=6.):
    """On steep ground the chart draws one line where several depths fall together, so the others stop at it. Carry each one along
    the shared line to the end where it leaves again."""
    key = lambda q: (round(q[0], 6), round(q[1], 6)); net = {}
    for v, ls in con.items():
        for p in ls:
            t = [key(q) for q in p]
            for a, b in zip(t, t[1:]):
                if a != b: d = float(np.hypot((a[0] - b[0]) * K[0], (a[1] - b[1]) * K[1])); net.setdefault(a, {})[b] = d; net.setdefault(b, {})[a] = d
    n = 0
    for v, ls in con.items():
        deg = Counter(key(p[i]) for p in ls if key(p[0]) != key(p[-1]) for i in (0, -1)); free = {k for k, c in deg.items() if c % 2}; got = []
        for a in free:
            best, par, q = {a: 0.}, {}, [(0., a)]
            while q:
                d, x = heapq.heappop(q)
                if d > best[x]: continue
                if x in free and x != a: got.append((d, a, x, par)); break
                for y, w in net[x].items():
                    if d + w < min(best.get(y, 1e9), reach): best[y] = d + w; par[y] = x; heapq.heappush(q, (d + w, y))
        gone = set()
        for d, a, x, par in sorted(got, key=lambda g: g[0]):
            if a in gone or x in gone: continue
            gone |= {a, x}; w = [x]
            while w[-1] != a: w.append(par[w[-1]])
            ls.append(np.array(w)); n += 1
    return n

def dbg(v, d, *a):
    if v >= 100 and d < 3 and os.environ.get('DBG'): print(v, round(d, 2), *a)

def main():
    from seabed import FX, FY, F, TMP
    with np.load(TMP) as z: depth, dist, m = z['depth'].astype(float), z['dist'], z['m']
    con = {}
    for f in L('con350'):
        v = int(float(f['properties']['valdco'] or 0))
        con.setdefault(v, []).extend(np.asarray(l, float)[:, :2] for l in lines(f['geometry']) if len(l) > 1)
    cl = cliffs(con); print('carried along a shared line:', cl); con = {v: ls for v, ls in con.items() if v >= 5}
    near = distance_transform_edt(dist < 4) * F * 111.2 > 4.5; cov = distance_transform_edt(~near) * F * 111.2 < 4.6          # lone soundings do not make a chart
    sm = gaussian_filter(depth, 1.1); every = {}; note = Counter()
    for v in sorted(con):
        seen = set(); ls = []
        for p in con[v]:
            k = tuple(sorted([tuple(p[0].round(4)), tuple(p[-1].round(4))])) + (len(p),)
            if k in seen: note['same line twice'] += 1; continue
            seen.add(k); ls.append([p, 0])
        if v >= 20:          # neighbouring sheets sometimes both carry the line: keep the longer one
            g = [LineString(k_(p)) for p, _ in ls]
            for i in sorted(range(len(ls)), key=lambda i: g[i].length):
                if g[i].length > (0 if v >= 100 else 1.5) and not shut(ls[i][0]) and any(j != i and g[j] is not None and g[j].length > g[i].length and max(g[j].distance(Point(c)) for c in g[i].coords) < (1.4 if v >= 100 else .9) and min(Point(g[i].coords[e]).distance(g[j]) for e in (0, -1)) > .05 for j in range(len(ls))): g[i] = LineString([(1e6, 1e6), (1e6, 1e6 + 1e-9)]); ls[i] = None; note['parallel copy dropped'] += 1
            ls = [x for x in ls if x is not None]; own = cKDTree(np.concatenate([k_(p) for p, _ in ls]))
            for p in contourpy.contour_generator(FX, FY, sm, name='serial').lines(v):
                p = np.asarray(p); iy, ix = np.clip(((FY[0] - p[:, 1]) / F).round().astype(int), 0, len(FY) - 1), np.clip(((p[:, 0] - FX[0]) / F).round().astype(int), 0, len(FX) - 1); keep = (~cov[iy, ix] if v >= 50 else (p[:, 0] < 174.9) & (p[:, 1] < -35.5)) & (own.query(k_(p))[0] > 1)          # LINZ leaves out some 20 and 30 m stretches on the west coast
                if shut(p) and keep.any() and not keep.all(): r = int(np.nonzero(~keep)[0][0]); p, keep = np.r_[p[r:-1], p[:r + 1]], np.r_[keep[r:-1], keep[:r + 1]]
                for q in np.split(np.arange(len(p)), np.nonzero(np.diff(keep.astype(int)))[0] + 1):
                    if keep[q[0]] and len(q) > 3 and size(p[q]) > (7 if shut(p[q]) else 4): ls.append([p[q], 1])
        every[v] = ls
    G = [(v, LineString(k_(p))) for v, ls in every.items() for p, _ in ls]; T = STRtree([g for _, g in G]); gv = np.array([v for v, _ in G])
    out = {}
    for v, ls in every.items():
        lim = 20 if v >= 1000 else 13 if v >= 200 else 8 if v == 100 else 5 if v >= 20 else 2 if v == 10 else 1.2
        for rnd_ in range(6):          # nearest free ends first, then again with the joined lines
            e = [(i, s) for i, (p, _) in enumerate(ls) if not shut(p) for s in (0, -1)]; q = np.array([k_(ls[i][0][s]) for i, s in e]) if e else np.zeros((0, 2))
            pairs = sorted((d * (.3 if v >= 1000 and not ls[e[i][0]][1] and not ls[e[j][0]][1] else 1), d, i, j) for i, j in cKDTree(q).query_pairs(lim) for d in [float(np.hypot(*(q[i] - q[j])))]) if len(e) else []
            gone, link = set(), {}
            for _, d, i, j in pairs:
                a, b = e[i], e[j]
                if i in gone or j in gone: continue
                ka, kb = ls[a[0]][1], ls[b[0]][1]; pa, pb = ls[a[0]][0], ls[b[0]][0]
                if d > .04:
                    if not (ka or kb) and d > (8 if v >= 1000 else 5 if v >= 200 else 5 if v >= 20 else 2): continue
                    if a[0] == b[0] and d > .45 * size(pa): continue
                    A = 181 if d < .8 else 150 if v >= 1000 or v >= 50 and d < 2 else 125
                    if turn(pa, a[1], pb[b[1]]) > A or turn(pb, b[1], pa[a[1]]) > A: note['join refused: sharp turn'] += 1; dbg(v, d, 'turn', pa[a[1]], pb[b[1]], turn(pa, a[1], pb[b[1]]), turn(pb, b[1], pa[a[1]])); continue
                    g = LineString([q[i], q[j]]); hit = T.query(g, predicate='intersects')
                    if (gv[hit] != v).any(): note['join refused: crosses'] += 1; dbg(v, d, 'cross', pa[a[1]], pb[b[1]], set(gv[hit])); continue
                    if any(G[h][1].intersection(g).distance(p_) > .06 and G[h][1].intersection(g).distance(q_) > .06 for h in hit for p_, q_ in [(Point(q[i]), Point(q[j]))]): note['join refused: crosses itself'] += 1; continue
                    if not (ka or kb) and a[0] != b[0] and d < .8 and turn(pa, a[1], pb[b[1]]) > 110:          # the two sheets overlap sideways: ease one into the other
                        for n_, s_ in (a, b): ls[n_][0] = trim(ls[n_][0], s_, .8 * d)
                gone |= {i, j}; link[i] = j; link[j] = i
            if not link: break
            while True:          # two joins that cross swap partners
                seg = [(i, j, LineString([q[i], q[j]])) for i, j in link.items() if i < j and np.hypot(*(q[i] - q[j])) > .04]; x = next(((a, b) for n, a in enumerate(seg) for b in seg[n + 1:] if a[2].crosses(b[2])), None)
                if x is None: break
                (i, j, _), (k, l, _) = x; pick = min(((i, k, j, l), (i, l, j, k)), key=lambda o: np.hypot(*(q[o[0]] - q[o[1]])) + np.hypot(*(q[o[2]] - q[o[3]])) + 99 * (e[o[0]][0] == e[o[1]][0] or e[o[2]][0] == e[o[3]][0])); note['joins uncrossed'] += 1
                for a, b in (pick[:2], pick[2:]): link[a] = b; link[b] = a
            # pieces of one kind merge; between kinds the approximate piece reaches to the chart piece
            par = {}; new = []; used = set(); idx = {x: n for n, x in enumerate(e)}
            for n, x in enumerate(e):
                if n in link and link[n] > n:
                    y = e[link[n]]
                    if x[0] == y[0]: p, k = ls[x[0]]; ls[x[0]] = [np.r_[p, p[:1]], k]; continue
                    kx, ky = ls[x[0]][1], ls[y[0]][1]
                    if kx != ky:
                        s_, t_ = (x, y) if kx else (y, x); p = ls[s_[0]][0]; w = ls[t_[0]][0][[t_[1]]]; par.setdefault('ext', []).append((s_, w))
                    else: par.setdefault('merge', []).append((x, y))
            for (i, s), w in par.get('ext', []): p, k = ls[i]; ls[i] = [np.r_[w, p] if s == 0 else np.r_[p, w], k]
            done = set()
            for (i, s), (j, t) in par.get('merge', []):
                if i in done or j in done: continue
                a, b = ls[i][0], ls[j][0]; ls[i][0] = np.r_[a if s else a[::-1], b if t == 0 else b[::-1]]; ls[j] = None; done |= {i, j}
            # an approximate end that reached a chart end is finished: mark by snapping, both ends now share a point
            ls = [x for x in ls if x is not None]
        if v >= 50:          # an end that stops just short of its own line at a sheet edge
            for n, (p, k) in enumerate(ls):
                for s_ in (0, -1):
                    pt = Point(k_(p[s_])); oth = [LineString(k_(o[0])) for m_, o in enumerate(ls) if m_ != n]; t = min(oth, key=lambda o: o.distance(pt)) if oth else None
                    if k or shut(p) or t is None or not .05 < t.distance(pt) < 1.2: continue
                    w = np.array(t.interpolate(t.project(pt)).coords[0]); hit = T.query(LineString([k_(p[s_]), w]), predicate='intersects')
                    if (gv[hit] == v).all(): p = np.r_[p, [w / K]] if s_ else np.r_[[w / K], p]; ls[n][0] = p; note['reached its own line'] += 1
        near_ = lambda p, i, n: any(m != n and min(np.hypot(*(k_(p[i]) - k_(o[0][j]))) for j in (0, -1)) < .05 for m, o in enumerate(ls))
        ls = [x for n, x in enumerate(ls) if not (x[1] and not shut(x[0]) and (v < 50 or size(x[0]) < 40) and inbox(x[0]).all() and near_(x[0], 0, n) + near_(x[0], -1, n) < (2 if v < 50 else 1))]
        out[v] = [[p, k] for p, k in ls if inbox(p).any() and size(p) > (.25 if not k else 3)]
    # thin so that depths sharing a line stay together
    key = lambda q: (round(q[0], 6), round(q[1], 6)); use = {}
    for v, ls in out.items():
        for p, k in ls:
            for q in p: use.setdefault(key(q), set()).add(v)
    def slim(p, tol):
        t = [frozenset(use[key(q)]) for q in p]; cut = [0] + [i for i in range(1, len(p) - 1) if t[i] != t[i - 1] and len(t[i]) >= len(t[i - 1]) or t[i] != t[i + 1] and len(t[i]) > len(t[i + 1])] + [len(p) - 1]; r = [p[:1]]
        for a, b in zip(cut, cut[1:]):
            q = p[a:b + 1]; back = key(q[0]) > key(q[-1]); q = thin(q[::-1] if back else q, tol); r.append((q[::-1] if back else q)[1:])
        return np.concatenate(r)
    flat = [(v, p, k) for v, ls in out.items() for p, k in ls]; tols = [.0012 if k else .00025 if v < 200 else .0004 for v, _, k in flat]; done = [slim(p, t) for (_, p, _), t in zip(flat, tols)]
    res = {v: [] for v in out}
    for (v, _, k), p in zip(flat, done): res[v].append([rnd(p), k])
    json.dump({str(v): ls for v, ls in res.items()}, open(HERE + '/lines.json', 'w'), separators=(',', ':'))
    # the Depth chart shows survey lines close in: there the chart lines stop at the survey and meet its lines
    f_ = HERE + '/survey.json'; sj = json.load(open(f_)); cut = {}; area = binary_opening(binary_closing(m > 0, iterations=6), iterations=3); tally = Counter()
    wet = lambda q: area[np.clip(((N - q[:, 1]) / .001).astype(int), 0, m.shape[0] - 1), np.clip(((q[:, 0] - W) / .001).astype(int), 0, m.shape[1] - 1)]
    for v, ls in res.items():
        sl = sj['lines'].get(str(v))
        if not sl: continue
        sp = np.concatenate([np.array(LineString(k_(l)).segmentize(.1).coords) for l in sl]); tr = cKDTree(sp)
        for n, (p, k) in enumerate(ls):
            q = np.array(LineString(k_(p)).segmentize(.1).coords) / K; o = wet(q)
            if not o.any(): continue
            runs = np.split(np.arange(len(q)), np.nonzero(np.diff(o.astype(int)))[0] + 1); keep = []; dq, iq = tr.query(k_(q))
            for r in runs:          # a surveyed stretch goes only where the survey has the same line, close by, at both ends and in between
                same = o[r[0]] and all(dq[x] < 1 for x, e_ in ((r[0], r[0] > 0), (r[-1], r[-1] < len(q) - 1)) if e_) and np.percentile(dq[r], 80) < .6 + (.6 if v >= 100 else 0)
                keep.append(not same); tally['survey line used' if same else 'chart line kept'] += bool(o[r[0]])
            parts = []; cur = None
            for r, kp in zip(runs, keep):
                if not kp: cur = None; continue
                if cur is None: cur = []; parts.append(cur)
                cur.extend(r)
            if all(keep): continue
            out_ = []
            for r in parts:
                if len(r) < 3: continue
                w = q[r]
                if r[-1] < len(q) - 1: w = np.r_[w, [sp[iq[r[-1]]] / K]]
                if r[0] > 0: w = np.r_[[sp[iq[r[0]]] / K], w]
                out_.append(rnd(thin(w, .0003)))
            cut.setdefault(str(v), {})[n] = out_
    for v, ls in res.items():          # where the chart line stays, a survey copy of it alongside would only double it
        sl = sj['lines'].get(str(v)); keep = [r for n, (p, k) in enumerate(ls) for r in cut.get(str(v), {}).get(n, [p]) if len(r) > 1]
        if not sl or not keep: continue
        tr = cKDTree(np.concatenate([np.array(LineString(k_(l)).segmentize(.1).coords) for l in keep])); z_ = [l for l in sl if np.percentile(tr.query(np.array(LineString(k_(l)).segmentize(.1).coords))[0], 80) > 1.3]; tally['survey copy dropped'] += len(sl) - len(z_); sj['lines'][str(v)] = z_
    sj['cut'] = cut; json.dump(sj, open(f_, 'w'), separators=(',', ':')); print('at surveys', dict(tally), os.path.getsize(f_) >> 10, 'kB')
    print(dict(note)); print({v: (sum(1 - k for _, k in ls), sum(k for _, k in ls)) for v, ls in out.items()}, os.path.getsize(HERE + '/lines.json') >> 10, 'kB')

if __name__ == '__main__': main()
