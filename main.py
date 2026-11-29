"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file (keys timestamps, values) from
MAKEFUN_INPUT_DIR, writes {"label", "onset_time"} per matching .out file
in MAKEFUN_OUTPUT_DIR. Stdlib only, fully deterministic.
Method (log10 space): detect inactive floor readings by log-gap
clustering, drop isolated glitches and brief restart transients, apply
rules A/B/C, then find a spike (elevation + recovery) or a single
changepoint (linear pre vs flat/rising post) on an upper-envelope
binned series.
"""
import json
import math
import os

GAP = 0.30          # log10 gap that splits value clusters
FLOOR_RATIO = 0.17  # lowest cluster is floor if < this x the rest
FLOOR_RATIO_UNBR = 0.08  # unbracketed floor needs a still lower ratio
GLITCH = 0.35       # log10 beyond every neighbour = glitch
ELEV = 0.18         # log10 elevation above baseline that counts


def med(a):
    b = sorted(a)
    n = len(b)
    if n == 0:
        return 0.0
    return b[n // 2] if n % 2 else (b[n // 2 - 1] + b[n // 2]) / 2


def q75(a):
    b = sorted(a)
    n = len(b)
    if n == 1:
        return b[0]
    i = 0.75 * (n - 1)
    lo = int(i)
    f = i - lo
    return b[lo] * (1 - f) + b[min(lo + 1, n - 1)] * f


def clusters_of(y):
    """Split sorted log values at gaps > GAP; return cluster id per index."""
    order = sorted(range(len(y)), key=lambda i: y[i])
    cid = [0] * len(y)
    c = 0
    for k in range(1, len(order)):
        if y[order[k]] - y[order[k - 1]] > GAP:
            c += 1
        cid[order[k]] = c
    return cid, c + 1


def active_indices(t, y):
    """Indices that are not low inactive floor readings."""
    n = len(y)
    cid, ncl = clusters_of(y)
    if ncl == 1:
        return list(range(n))
    alive = list(range(ncl))
    while len(alive) > 1:
        lo = alive[0]
        members = [i for i in range(n) if cid[i] == lo]
        rest = [i for i in range(n) if cid[i] in alive[1:]]
        if len(rest) < 5:
            break  # the "rest" must be a real population (a lone high
            # glitch must not make the whole main cluster look like floor)
        ratio = 10 ** (med([y[i] for i in members]) - med([y[i] for i in rest]))
        if ratio >= FLOOR_RATIO:
            break
        # a floor cluster is normally bracketed in time by higher
        # readings; an unbracketed low cluster may be a pre-step level
        lo_t = [t[i] for i in members]
        hi_t = [t[i] for i in rest]
        bracketed = min(hi_t) < min(lo_t) and max(hi_t) > max(lo_t)
        if not bracketed and ratio >= FLOOR_RATIO_UNBR:
            break
        alive = alive[1:]
    keep = set(alive)
    return [i for i in range(n) if cid[i] in keep]


def deglitch(t, y, act):
    """Drop a reading that lies beyond every neighbour by > GLITCH.
    A reading at either of two recurring operating levels is never a
    glitch, because a neighbour sits at the same level."""
    n = len(act)
    out = []
    for i in range(n):
        j = act[i]
        nbrs = [y[act[k]] for k in range(max(0, i - 3), min(n, i + 4))
                if k != i]
        if len(nbrs) >= 2 and (y[j] - max(nbrs) > GLITCH
                               or min(nbrs) - y[j] > GLITCH):
            continue
        out.append(j)
    return out


def drop_transients(t, y, clean):
    """Drop short elevated runs that return to the earlier level:
    restart transients, 2-5 readings, under 2.5 days, small peak."""
    n = len(clean)
    drop = set()
    i = 0
    while i < n:
        if i < 5:
            i += 1
            continue
        base = med([y[clean[k]] for k in range(i - 5, i)])
        if y[clean[i]] <= base + 0.12:
            i += 1
            continue
        j = i
        while j < n and y[clean[j]] > base + 0.12:
            j += 1
        run = clean[i:j]
        if 2 <= len(run) <= 4 and t[run[-1]] - t[run[0]] < 2.0 \
                and max(y[k] for k in run) - base < 0.22 \
                and j + 5 <= n \
                and abs(med([y[clean[k]] for k in range(j, j + 5)]) - base) < 0.10:
            drop.update(run)
        i = j if j > i else i + 1
    return [c for c in clean if c not in drop]


def noise_sigma(t, y, idx):
    """Robust log-noise from successive differences over short gaps."""
    d = []
    for a, b in zip(idx, idx[1:]):
        if t[b] - t[a] <= 5.0:
            d.append(abs(y[b] - y[a]))
    if not d:
        return 0.05
    return max(0.01, 1.4826 * med(d) / math.sqrt(2.0))


def top_level(y, idx):
    """Median of the highest value cluster among idx (log space).
    Only clusters with a real population count: a 1-2 reading glitch
    cluster must not masquerade as an operating level."""
    if not idx:
        return 0.0
    vals = [y[i] for i in idx]
    cid, ncl = clusters_of(vals)
    need = max(3, len(vals) // 10)
    cands = [c for c in range(ncl)
             if sum(1 for k in range(len(vals)) if cid[k] == c) >= need]
    if not cands:
        cands = list(range(ncl))
    top = max(cands, key=lambda c: med(
        [vals[k] for k in range(len(vals)) if cid[k] == c]))
    return med([vals[k] for k in range(len(vals)) if cid[k] == top])


def make_bins(t, y, idx, target=240):
    """Equal-count bins; value = 75th pct (upper envelope, so recurring
    operating levels do not hide a change in the high level)."""
    m = len(idx)
    if m == 0:
        return [], [], [], [], []
    # min bin size 3: with 1-reading bins the 75th percentile tracks
    # whichever operating level was drawn, so a two-level series looks
    # like a change; with 3+ readings the envelope is stable.
    nb = max(1, min(m, 80, -(-m // 3)))
    size = -(-m // nb)
    tb, yb, cb, tf, tl = [], [], [], [], []
    for s in range(0, m, size):
        grp = idx[s:s + size]
        tb.append(med([t[i] for i in grp]))
        yb.append(q75([y[i] for i in grp]))
        cb.append(len(grp))
        tf.append(t[grp[0]])
        tl.append(t[grp[-1]])
    return tb, yb, cb, tf, tl


def scan_change(tb, yb, cb, tf, tl, sigb):
    """Best single changepoint: linear pre vs flat/linear post.
    Returns (k, model, base, post_level, slope, intercept, imp) or None."""
    m = len(tb)
    if m < 4:
        return None
    sy = [0.0] * (m + 1)
    syy = [0.0] * (m + 1)
    st = [0.0] * (m + 1)
    stt = [0.0] * (m + 1)
    sty = [0.0] * (m + 1)
    sc = [0] * (m + 1)
    for i in range(m):
        sy[i + 1] = sy[i] + yb[i]
        syy[i + 1] = syy[i] + yb[i] * yb[i]
        st[i + 1] = st[i] + tb[i]
        stt[i + 1] = stt[i] + tb[i] * tb[i]
        sty[i + 1] = sty[i] + tb[i] * yb[i]
        sc[i + 1] = sc[i] + cb[i]

    def sums(a, b):
        n = b - a
        s = sy[b] - sy[a]
        return n, s, syy[b] - syy[a], st[b] - st[a], stt[b] - stt[a], \
            sty[b] - sty[a]

    def flat_loss(a, b):
        n, s, s2, _tt, _t2, _ty = sums(a, b)
        if n <= 0:
            return 0.0
        return max(0.0, s2 - s * s / n)

    def lin_loss(a, b):
        n, s, s2, tt, t2, ty = sums(a, b)
        if n < 3:
            return flat_loss(a, b)
        sxx = t2 - tt * tt / n
        if sxx <= 1e-12:
            return flat_loss(a, b)
        sxy = ty - tt * s / n
        return max(0.0, (s2 - s * s / n) - sxy * sxy / sxx)

    def lin_fit(a, b):
        n, s, _s2, tt, t2, ty = sums(a, b)
        if n < 2:
            return 0.0, s / max(n, 1)
        sxx = t2 - tt * tt / n
        if sxx <= 1e-12:
            return 0.0, s / n
        slope = (ty - tt * s / n) / sxx
        return slope, (s - slope * tt) / n

    def pre_rise(a, b):
        """Total rise of the pre segment's linear fit (dex); a real
        baseline is flat, so a climbing pre line is penalised. A
        falling pre line is just a cycle phase and is not penalised."""
        slope, _icept = lin_fit(a, b)
        r = slope * (tb[b - 1] - tb[a]) if b - a >= 2 else 0.0
        return max(0.0, r)

    all_flat = flat_loss(0, m)
    best = None
    pen = 2.0 * sigb * sigb
    rows = []
    for k in range(1, m):
        npre = sc[k]
        npost = sc[m] - sc[k]
        if npre < 6 or npost < 7:
            continue
        if tl[k - 1] - tf[0] < 10.0 or tl[m - 1] - tf[k] < 14.0:
            continue
        lp = min(flat_loss(0, k), lin_loss(0, k) + pen + pre_rise(0, k) ** 2)
        lf = flat_loss(k, m)
        ll = lin_loss(k, m)
        if ll + pen < lf:
            tot, model = lp + ll, "lin"
        else:
            tot, model = lp + lf, "flat"
        imp = all_flat - tot
        s1, _i1 = lin_fit(0, k)
        s2, _i2 = lin_fit(k, m)
        rows.append((k, tot, model, s1, s2))
        if best is None or imp > best[6]:
            slope, icept = lin_fit(k, m)
            base = sy[k] / k
            post_level = (sy[m] - sy[k]) / (m - k)
            best = (k, model, base, post_level, slope, icept, imp)
    if best is None:
        return None
    if best[6] <= max(40.0 * sigb * sigb, 0.02):
        return None
    # A gradual rise is pinned down by the slope change, not by the
    # near-flat loss landscape: among near-best breakpoints take the
    # one where the post slope most exceeds the pre slope.
    if best[1] == "lin" and best[4] * (tl[-1] - tf[best[0]]) > 0.15:
        blo = min(r[1] for r in rows)
        tol = max(0.05, 0.15 * blo)
        cand = [r for r in rows if r[1] <= blo + tol and r[4] - r[3] > 0.004]
        if cand:
            k = max(cand, key=lambda r: r[4] - r[3])[0]
            slope, icept = lin_fit(k, m)
            base = sy[k] / k
            post_level = (sy[m] - sy[k]) / (m - k)
            best = (k, "lin", base, post_level, slope, icept, best[6])
    return best


def hinge_onset(tb, yb, cb, tf, tl, k):
    """Onset of a rise: flat pre level + value-linear/convex/concave
    post, loss in log space, over the binned series. A rise is linear
    in amplitude, so a log-line fit misplaces its start; this does not.
    The post shape varies (linear, accelerating, slowing), so three
    hinges are fitted and a curved one is used only when it fits
    clearly better (loss < 0.75x the linear's) and its onset is near
    the linear one's: a far-early curved fit is just absorbing the
    pre-rise wander, not the rise."""
    m = len(tb)
    vb = [10.0 ** v for v in yb]
    results = {}
    for mode in ("lin", "convex", "concave"):
        best = None
        for c in range(1, m):
            if abs(tf[c] - tf[k]) > 35.0:
                continue
            if sum(cb[:c]) < 6 or sum(cb[c:]) < 7:
                continue
            if tl[c - 1] - tf[0] < 10.0 or tl[m - 1] - tf[c] < 14.0:
                continue
            b0 = med(vb[:c])
            if mode == "lin":
                num = den = 0.0
                for i in range(c, m):
                    dt = tb[i] - tf[c]
                    num += (vb[i] - b0) * dt
                    den += dt * dt
                if den <= 0:
                    continue
                s = num / den
                if s <= 0:
                    continue
                coef = (s, 0.0)
            else:
                saa = saq = sqq = sa = sq = 0.0
                for i in range(c, m):
                    dd = tb[i] - tf[c]
                    r = vb[i] - b0
                    saa += dd * dd
                    saq += dd ** 3
                    sqq += dd ** 4
                    sa += dd * r
                    sq += dd * dd * r
                det = saa * sqq - saq * saq
                if abs(det) < 1e-12:
                    continue
                a = (sa * sqq - sq * saq) / det
                q = (saa * sq - saq * sa) / det
                if mode == "convex" and (a < 0 or q < 0):
                    continue
                if mode == "concave" and (a < 0 or q > 0):
                    continue
                coef = (a, q)
            loss = 0.0
            for i in range(m):
                pred = b0 if i < c else max(
                    b0 + coef[0] * (tb[i] - tf[c])
                    + coef[1] * (tb[i] - tf[c]) ** 2, 1e-9)
                d = yb[i] - math.log10(pred)
                loss += d * d
            if best is None or loss < best[0]:
                best = (loss, tf[c])
        results[mode] = best
    lin = results["lin"]
    if lin is None:
        return tf[k]
    best_quad = None
    for mode in ("convex", "concave"):
        q = results[mode]
        if q is not None and (best_quad is None or q[0] < best_quad[0]):
            best_quad = q
    if best_quad is not None and best_quad[0] < 0.75 * lin[0] \
            and abs(best_quad[1] - lin[1]) <= 12.0:
        return best_quad[1]
    return lin[1]


def step_refine(t, y, clean, k_time):
    """Onset of a step: best flat/flat least-squares split of the raw
    readings in a window around the scan boundary. The departure
    estimator's pre median is contaminated when the scan lands late
    (the step's own readings enter the 'pre' set), which pushes the
    onset late; a joint two-level fit does not have that failure."""
    lo_t, hi_t = k_time - 25.0, k_time + 25.0
    idx = [j for j in clean if lo_t <= t[j] <= hi_t]
    if len(idx) < 8:
        return None
    sy = [0.0]
    syy = [0.0]
    for j in idx:
        sy.append(sy[-1] + y[j])
        syy.append(syy[-1] + y[j] * y[j])

    def flat_loss(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = sy[b] - sy[a]
        return max(0.0, (syy[b] - syy[a]) - s * s / n)

    best = None
    for c in range(3, len(idx) - 2):
        if t[idx[c]] - t[idx[0]] < 3.0 or t[idx[-1]] - t[idx[c]] < 3.0:
            continue
        loss = flat_loss(0, c) + flat_loss(c, len(idx))
        if best is None or loss < best[0]:
            best = (loss, c)
    if best is None:
        return None
    c = best[1]
    lo = med([y[j] for j in idx[:c]])
    hi = med([y[j] for j in idx[c:]])
    if hi - lo < 0.05:
        return None
    return t[idx[c]]


def departure_onset(t, y, clean, k_time, r0):
    """Onset = first reading after the last one still at the pre-change
    level. The pre level is the largest value cluster's median, not the
    overall median: when the scan lands late, the step's own readings
    enter the 'pre' set and a plain median is pulled up to the new
    level, which pushes the onset late. Returns None when the change
    lies outside the search window (last below-threshold reading at
    the window edge), so the caller can fall back to a wider search."""
    pre = [j for j in clean if t[j] < k_time]
    if len(pre) < 6:
        pre = clean[:6]
    vals = [y[j] for j in pre]
    cid, ncl = clusters_of(vals)
    big = max(range(ncl), key=lambda c: sum(
        1 for k in range(len(vals)) if cid[k] == c))
    thr = med([vals[k] for k in range(len(vals)) if cid[k] == big]) + 0.0607
    lo_t, hi_t = k_time - 25.0, k_time + 25.0
    # the departure is the last reading below the threshold that ends
    # a sustained low run and is followed by a sustained high run:
    # a lone noise dip after the step must not masquerade as one.
    pos = None
    for p in range(len(clean) - 1, -1, -1):
        j = clean[p]
        if not (lo_t <= t[j] <= hi_t) or y[j] >= thr:
            continue
        before = [clean[q] for q in range(max(0, p - 5), p)]
        if len(before) < 3 or sum(1 for b in before if y[b] < thr) < 4:
            continue
        after = [y[clean[q]] for q in range(p + 1, min(len(clean), p + 6))]
        if len(after) < 3 or med(after) <= thr:
            continue
        pos = p
        break
    if pos is None or pos + 1 >= len(clean):
        return None
    if t[clean[pos]] > hi_t - 2.0:
        return None
    return t[clean[pos + 1]]


def step_full(t, y, clean):
    """Onset of a step: best flat/flat least-squares split of the whole
    clean series. Used when the scan boundary is far from the step
    (e.g. a small step whose loss landscape is nearly flat), so a
    windowed search around it cannot see the change."""
    idx = clean
    if len(idx) < 12:
        return None
    sy = [0.0]
    syy = [0.0]
    for j in idx:
        sy.append(sy[-1] + y[j])
        syy.append(syy[-1] + y[j] * y[j])

    def flat_loss(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = sy[b] - sy[a]
        return max(0.0, (syy[b] - syy[a]) - s * s / n)

    best = None
    for c in range(6, len(idx) - 6):
        if t[idx[c]] - t[idx[0]] < 10.0 or t[idx[-1]] - t[idx[c]] < 14.0:
            continue
        loss = flat_loss(0, c) + flat_loss(c, len(idx))
        if best is None or loss < best[0]:
            best = (loss, c)
    if best is None:
        return None
    c = best[1]
    lo = med([y[j] for j in idx[:c]])
    hi = med([y[j] for j in idx[c:]])
    if hi - lo < 0.05:
        return None
    return t[idx[c]]


def find_spike(t, y, clean, tb, yb, cb, tf, tl):
    """Elevated run of bins followed by recovery to the pre level."""
    m = len(tb)
    if m < 8:
        return None
    for a in range(3, m):
        base = top_level(yb, list(range(max(0, a - 12), a)))
        if yb[a] <= base + ELEV:
            continue
        b = a
        while b + 1 < m and yb[b + 1] > base + ELEV:
            b += 1
        span = tl[b] - tf[a]
        peak = max(yb[a:b + 1]) - base
        nread = sum(cb[a:b + 1])
        if span < 2.0 or peak < 0.26 or nread < 3:
            continue
        # the elevated readings themselves must span real time: two
        # adjacent heavy-noise jumps are not a spike. The window
        # extends past the run's bins so the decay readings count.
        elev_t = [t[j] for j in clean
                  if tf[a] - 1.0 <= t[j] <= tl[b] + 3.0
                  and y[j] > base + 0.15]
        if len(elev_t) < 2 or elev_t[-1] - elev_t[0] < 2.0:
            continue
        rec = False
        for c in range(b + 1, m - 2):
            if tl[c + 2] - tf[c] >= 2.0 and \
                    abs(med(yb[c:c + 3]) - base) < 0.20:
                rec = True
                break
        if not rec:
            continue
        # A recurring elevated level is an operating regime, not a
        # spike: reject if a similar level appears elsewhere.
        lvl = med(yb[a:b + 1])
        recur = False
        i = 0
        while i < m:
            if yb[i] <= base + ELEV or a <= i <= b:
                i += 1
                continue
            j = i
            while j + 1 < m and yb[j + 1] > base + ELEV:
                j += 1
            if tl[j] - tf[i] >= 2.0 and sum(cb[i:j + 1]) >= 3 \
                    and abs(med(yb[i:j + 1]) - lvl) < 0.15:
                recur = True
                break
            i = j + 1
        if recur:
            continue
        if sum(cb[:a]) < 6 or sum(cb[a:]) < 7:
            continue
        if tf[a] - tf[0] < 10.0 or tl[m - 1] - tf[a] < 14.0:
            continue
        for j in clean:
            if t[j] >= tf[a] - 1.0 and y[j] > base + 0.15:
                return t[j]
        return tf[a]
    return None


def rule_c(t, y, act, clean, tb, yb, cb, tf, tl):
    """Tail departure of 2-5 elevated readings inside 7 days."""
    m = len(tb)
    if m < 5:
        return False
    base = top_level(y, clean[:max(1, len(clean) - 8)])
    if yb[m - 1] <= base + ELEV:
        return False
    a = m - 1
    while a > 0 and yb[a - 1] > base + ELEV:
        a -= 1
    ntail = sum(cb[a:])
    if ntail < 2 or ntail > 5:
        return False
    pre = yb[max(0, a - 4):a]
    if pre and abs(med(pre) - base) > 0.15:
        return False
    tail_raw = [j for j in clean if t[j] >= tf[a]]
    if len(tail_raw) >= 2 and med([y[j] for j in tail_raw[-2:]]) - base < 0.15:
        return False
    tail_med = med([y[j] for j in tail_raw])
    for s in range(0, max(0, len(clean) - 5)):
        w = clean[s:s + 5]
        if t[w[-1]] < tf[a] and abs(med([y[j] for j in w]) - tail_med) < 0.15 \
                and med([y[j] for j in w]) - base > ELEV:
            return False
    first_tail = min(t[j] for j in tail_raw)
    prev = [t[i] for i in act if t[i] < first_tail]
    if not prev:
        return False
    return (t[act[-1]] - (prev[-1] + first_tail) / 2.0) < 7.0


def solve(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    act = active_indices(t, y)
    if len(act) < 15:
        return "insufficient_data", None
    if t[act[-1]] - t[act[0]] < 14.0:
        return "insufficient_data", None
    clean = drop_transients(t, y, deglitch(t, y, act))
    if len(clean) < 15:
        return "insufficient_data", None
    sig = noise_sigma(t, y, clean)
    tb, yb, cb, tf, tl = make_bins(t, y, clean)
    sigb = noise_sigma(tb, yb, list(range(len(tb)))) if len(tb) > 3 else sig

    res = scan_change(tb, yb, cb, tf, tl, sigb)
    if res is not None:
        # A scan hit must be carried by the post as a whole: a 2-5
        # reading tail departure or a short spike cannot move the
        # post's median, but a real step/rise does. (A dense-run test
        # fails on gappy series, where real readings can sit 6+ days
        # apart; the median does not care about gaps.)
        k0 = res[0]
        base0 = top_level(y, clean[:max(1, sum(cb[:k0]))])
        r0 = sum(cb[:k0])
        post_med = med([y[j] for j in clean[r0:]])
        if post_med - base0 < 0.04:
            res = None
    if res is not None:
        k, model, base, post_level, slope, icept, _imp = res
        post = yb[k:]
        end_level = med(post[-max(1, len(post) // 4):])
        start_level = med(post[:max(1, len(post) // 4)])
        peak = max(post) if post else base
        base_raw = top_level(y, clean[:max(1, sum(cb[:k]))])
        r0 = sum(cb[:k])
        if end_level - base_raw < 0.20 and peak - base_raw > 0.30:
            onset = find_spike(t, y, clean, tb, yb, cb, tf, tl)
            if onset is None:
                onset = t[clean[r0]]
            return "spike_recovery", onset
        if model == "lin" and slope > 0 and slope * (tl[-1] - tf[k]) > 0.15:
            kind = "sustained_rise"
        elif model == "lin" and slope < 0 and end_level - base_raw < 0.5 * (
                start_level - base_raw):
            return "no_change", None
        elif end_level - start_level > 0.20:
            kind = "sustained_rise"
        elif post_level - base_raw > 0.06:
            kind = "step_stable"
        else:
            return "no_change", None
        if kind == "sustained_rise":
            onset = hinge_onset(tb, yb, cb, tf, tl, k)
        else:
            onset = step_refine(t, y, clean, tf[k])
            if onset is None:
                onset = departure_onset(t, y, clean, tf[k], r0)
            if onset is None:
                onset = step_full(t, y, clean)
            if onset is None:
                onset = t[clean[r0]] if r0 < len(clean) else t[clean[-1]]
        return kind, onset

    spike = find_spike(t, y, clean, tb, yb, cb, tf, tl)
    if spike is not None:
        return "spike_recovery", spike
    if rule_c(t, y, act, clean, tb, yb, cb, tf, tl):
        return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    try:
        names = sorted(fn for fn in os.listdir(ind) if fn.endswith(".in"))
    except OSError:
        names = []
    for fn in names:
        stem = fn[:-3]
        try:
            with open(os.path.join(ind, fn), "r", encoding="utf-8") as f:
                data = json.load(f)
            t = data["timestamps"]
            v = data["values"]
            label, onset = solve(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            try:
                onset = float(onset)
                onset = min(max(onset, t[0]), t[-1])
                onset = round(onset, 4)
            except Exception:
                label, onset = "no_change", None
        else:
            onset = None
        with open(os.path.join(outd, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
