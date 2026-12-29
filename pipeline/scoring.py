"""Reference scorer for scoring_params.json. All inputs are 2-D arrays on one regular grid.

score_all(params, res_km, sst=, chl=, ssh=, depth=, break_km=, reef_km=, coast_km=, current=)
Missing layers may be None. Missing pixels are NaN. depth is metres, positive down, NaN on land.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter, uniform_filter, zoom

def curve(x, pts, log=False):
    p = np.array(pts, float)
    xs = np.log10(p[:, 0]) if log else p[:, 0]
    v = np.log10(np.maximum(x, 1e-3)) if log else x
    return np.where(np.isfinite(x), np.interp(v, xs, p[:, 1]), np.nan)

def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)

def smooth(a, s):
    m = np.isfinite(a)
    w = gaussian_filter(m.astype(float), s)
    r = gaussian_filter(np.where(m, a, 0.0), s) / np.maximum(w, 1e-6)
    return np.where(m, r, np.nan)

def gradient(a, res_km, sigma_km=0):
    b = smooth(a, sigma_km / res_km) if sigma_km else a
    gy, gx = np.gradient(b, res_km)
    return np.hypot(gx, gy)

def cold_anomaly(sst, res_km, window_km):
    step = max(1, int(round(4 / res_km)))
    c = sst[::step, ::step]
    fill = np.where(np.isfinite(c), c, np.nanmedian(c))
    med = median_filter(fill, size=max(3, int(window_km / (res_km * step)) | 1))
    med = np.kron(med, np.ones((step, step)))[:sst.shape[0], :sst.shape[1]]
    return med - sst

def signals(P, res_km, sst=None, chl=None, ssh=None, depth=None, break_km=None, reef_km=None, coast_km=None, current=None, persist=None, held=None):
    S, s = P["signals"], {}
    if sst is not None:
        q = S["sst_front"]; s["sst_front"] = ramp(gradient(sst, res_km, q["smooth_sigma_km"]), *q["ramp_c_per_km"])
        if persist is not None:
            s["sst_front"] = s["sst_front"] * persist
        cold = cold_anomaly(sst, res_km, S["warm_side"]["window_km"]); s["warm_side"] = ramp(-cold, *S["warm_side"]["ramp_c"])
        if held is not None:
            s["held_break"] = held
        u = S["upwelling"]; up = ramp(cold_anomaly(sst, res_km, u["window_km"]), *u["ramp_c"])
        s["upwelling"] = np.where(coast_km <= 60, up, 0) if coast_km is not None else up
    if chl is not None:
        q = S["chl_front"]; s["chl_front"] = ramp(gradient(np.log10(np.maximum(chl, 1e-3)), res_km, q["smooth_sigma_km"]), *q["ramp_log10_per_km"])
    if ssh is not None:
        s["ssh_edge"] = ramp(gradient(ssh, res_km), *S["ssh_edge"]["ramp_m_per_km"])
    if break_km is not None:
        s["structure"] = np.exp(-break_km / 6)
    if reef_km is not None:
        k = np.exp(-reef_km / 1.5)
        if current is not None:
            c = 0.6 + 0.4 * ramp(current, 0.1, 0.5)
            k = k * np.where(np.isfinite(c), c, 1)
        s["reef"] = k
    return s

def score_species(P, name, sig, sst=None, chl=None, depth=None):
    sp = P["species"][name]
    raw = {"sst": sst, "chl": chl, "depth": depth}
    gate = 1.0
    for k, g in sp["gate"].items():
        if raw[k] is None:
            continue
        v = curve(raw[k], g["points"], log=(k == "chl")) ** g["exponent"]
        gate = gate * np.where(np.isfinite(v), v, 1.0)      # a gap is neutral; confidence shows it
    num = den = 0.0
    for k, w in sp["features"].items():
        x = sig.get("reef" if (k == "structure" and name == "kingfish") else k)
        if x is None or w == 0:
            continue
        ok = np.isfinite(x)
        num = num + w * np.where(ok, x, 0); den = den + w * ok
    feat = np.where(den > 0, num / np.maximum(den, 1e-9), 0) if np.ndim(den) else 0.0
    f0 = sp.get("feature_floor", P["feature_floor"])
    out = 100 * gate * (f0 + (1 - f0) * feat)
    return np.where(np.isfinite(depth), out, np.nan) if depth is not None else out

def score_all(P, res_km, **L):
    sig = signals(P, res_km, **L)
    a = {k: L.get(k) for k in ("sst", "chl", "depth")}
    out = {"baitfish": score_species(P, "baitfish", sig, **a)}
    r = int(round(P["signals"]["bait"]["radius_km"] / res_km)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    sig["bait"] = maximum_filter(np.nan_to_num(out["baitfish"]), footprint=yy**2 + xx**2 <= r * r) / 100
    for n in P["species"]:
        if n != "baitfish":
            out[n] = score_species(P, n, sig, **a)
    return out, sig

def pick_spots(P, score, res_km):
    q = P["spots"]; n = 2 * int(round(q["average_radius_km"] / res_km)) + 1
    m = np.isfinite(score)
    a = uniform_filter(np.nan_to_num(score), n) / np.maximum(uniform_filter(m.astype(float), n), 1e-6)
    a = np.where(m, a, -1.0); spots = []
    yy, xx = np.indices(a.shape)
    while len(spots) < q["max_spots"]:
        i, j = np.unravel_index(np.argmax(a), a.shape)
        if a[i, j] < q["min_score"]:
            break
        spots.append((int(i), int(j), float(a[i, j])))
        a = np.where(np.hypot(yy - i, xx - j) * res_km < q["min_separation_km"], -1.0, a)
    return spots

def confidence(P, name, age_days, filled=None):
    """age_days: {"sst": 0.8, "chl": 1.5, "ssh": 2, "depth": 0}; leave a layer out if missing. filled: {"sst": bool array}."""
    C, sp, filled = P["confidence"], P["species"][name], filled or {}
    src = {"sst_front": "sst", "upwelling": "sst", "held_break": "sst", "warm_side": "sst", "chl_front": "chl", "ssh_edge": "ssh", "structure": "depth", "bait": "sst"}
    w = {}
    for k, v in sp["features"].items():
        w[src[k]] = w.get(src[k], 0) + v
    for k in sp["gate"]:
        w[k] = w.get(k, 0) + C["gate_weight"][k]
    tot = 0.0
    for k, v in w.items():
        if k in age_days and age_days[k] <= C["max_age_days"].get(k, np.inf):
            q = 0.5 ** (age_days[k] / C["half_life_days"][k])
            tot = tot + v * q * np.where(filled.get(k, False), 0.6, 1.0)
    return tot / sum(w.values())


def held(P, grads, seen, res_km, window, min_clear, r):
    """grads, seen: [day, y, x], oldest first, newest last. seen = pixel really observed (not cloud, not filled).
    Returns (signal 0-1, break_days, clear_days)."""
    q = P["persistence"]; k = int(round(q["same_place_km"] / res_km)); yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    fp = yy**2 + xx**2 <= k * k; size = 2 * k + 1
    sea = np.maximum(uniform_filter(np.any(np.isfinite(grads), 0).astype(float), size), 1e-6)
    b = c = 0
    for g, ok in zip(grads[-window:], seen[-window:]):
        ok = ok & np.isfinite(g)
        clear = uniform_filter(ok.astype(float), size) / sea >= 0.5
        near = maximum_filter(np.where(ok, g, 0) >= q["break_min_c_per_km"], footprint=fp)
        b = b + (near & clear); c = c + clear
    share = b / np.maximum(c, 1)
    return np.where(c >= min_clear, ramp(share, *r), q["unknown_value"]), b, c

def persistence(P, grads, seen, res_km):
    """Returns (multiplier for sst_front, label codes, held signal). Pass to score_all(persist=multiplier, held=held signal).
    Codes: 0 unknown, 1 new or moving, 2 holding, 3 locked in. Show a label only where the newest image has a break."""
    q = P["persistence"]
    s, b, c = held(P, grads, seen, res_km, q["short_window_days"], q["short_min_clear_days"], q["short_ramp"])
    l, _, _ = held(P, grads, seen, res_km, q["long_window_days"], q["long_min_clear_days"], q["long_ramp"])
    share = b / np.maximum(c, 1); L = q["labels"]
    lab = np.where(c >= q["short_min_clear_days"], 1, 0)
    for code, n in ((2, "holding"), (3, "locked_in")):
        lab = np.where((lab > 0) & (b >= L[n]["min_break_days"]) & (share >= L[n]["min_share"]), code, lab)
    return 0.7 + 0.15 * s + 0.15 * l, lab, s


def uplift(P, depth, u, v, res_km, row0_is_south=True):
    """Where current pushes water up the seabed. depth in m positive down, u east and v north in m/s, on one grid.
    Returns vertical speed w in m/s, 0 where too deep, too slow or too weak to matter."""
    q = P["uplift"]; dy, dx = np.gradient(depth, res_km * 1000.0)
    if not row0_is_south:
        dy = -dy
    w = -(u * dx + v * dy)
    ok = (depth <= q["depth_max_m"]) & (np.hypot(u, v) >= q["min_speed"]) & (w >= q["min_w"])
    return np.where(ok, w, 0.0)
