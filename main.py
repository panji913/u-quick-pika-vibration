#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...], "values": [...]}
and writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output), using the same stem:
    {"label": ..., "onset_time": ...}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  onset_time is null unless the label is a change.

Method (standard library only, deterministic):
  1. Drop low inactive floor readings (Otsu split on log values, only
     when the low cluster is far below the active cluster).
  2. Drop isolated single-reading sensor glitches (a reading far from
     both of its neighbours, which agree with each other).
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data regardless of shape.
  4. Scan every split that could confirm a change (>= 6 readings
     spanning >= 10 days before, >= 7 spanning >= 14 days after) for
     the largest robust upward level shift.  If one is found, a return
     to baseline at the end means spike_recovery; a flat tail means
     step_stable; still rising at the end means sustained_rise.
     Onset is refined by a breakpoint search that fits the early
     rising limb (linear + quadratic in time since onset) and returns
     the breakpoint, falling back to the midpoint of the bracketing
     active readings for abrupt jumps.
  5. With no confirmed split, look for a multi-reading, multi-day
     elevation that recovers (spike_recovery).
  6. An unconfirmable upward departure only at the very end
     (rule C and the neighbouring ambiguous zone) is
     insufficient_data.
  7. Otherwise no_change.
"""

import json
import math
import os
import statistics
from pathlib import Path

LOG = math.log


def med(xs):
    return statistics.median(xs)


# ---------------------------------------------------------------- floor


def floor_mask(y):
    """Indices of low inactive floor readings, or an empty set.

    A two-class Otsu split on log values is accepted only when the low
    class sits far below the active class (median ratio <= 0.2).
    """
    n = len(y)
    if n < 8:
        return set()
    lo, hi = min(y), max(y)
    if hi - lo < 0.7:
        return set()
    nb = 64
    width = (hi - lo) / nb
    hist = [0] * nb
    for v in y:
        b = min(nb - 1, int((v - lo) / width))
        hist[b] += 1
    total = n
    sum_all = sum((i + 0.5) * c for i, c in enumerate(hist))
    best_var, best_t = -1.0, -1
    w0 = 0
    sum0 = 0.0
    for i, c in enumerate(hist):
        w0 += c
        sum0 += (i + 0.5) * c
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        m0 = sum0 / w0
        m1 = (sum_all - sum0) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_var, best_t = var, i
    if best_t < 0:
        return set()
    thr = lo + (best_t + 1) * width
    low = [v for v in y if v <= thr]
    high = [v for v in y if v > thr]
    if len(low) < 2 or len(high) < 2:
        return set()
    if math.exp(med(low)) > 0.15 * math.exp(med(high)):
        return set()
    # a genuine rising baseline is not a floor: if the low cluster
    # climbs strongly with time, it is a trend, not inactive readings
    low_idx = [i for i, v in enumerate(y) if v <= thr]
    t0, t1 = low_idx[0], low_idx[-1]
    if t1 > t0:
        slope = (med(low[-max(2, len(low) // 4):])
                 - med(low[:max(2, len(low) // 4)]))
        if slope > 0.35:
            return set()
    return set(low_idx)


# ---------------------------------------------------------------- glitches


def glitch_mask(y):
    """Indices of isolated single-reading glitches.

    A reading is a glitch when it sits far (over 2.5x) from the median
    of its neighbours while the neighbours on both sides agree with
    each other, so genuine steps, ramps and multi-reading elevations
    are never flagged.
    """
    n = len(y)
    out = set()
    for i in range(n):
        neigh = [y[j] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if len(neigh) < 2:
            continue
        m = med(neigh)
        left = [y[j] for j in range(max(0, i - 2), i)]
        right = [y[j] for j in range(i + 1, min(n, i + 3))]
        if left and right and abs(med(left) - med(right)) > 0.35:
            continue
        if abs(y[i] - m) > 0.916:  # ln(2.5)
            out.add(i)
    return out


# ---------------------------------------------------------------- helpers


def sigma_diff(y):
    """Robust noise scale from first differences of log values."""
    if len(y) < 4:
        return 0.05
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    md = med(d)
    mad = med([abs(v - md) for v in d])
    s = 1.4826 * mad / math.sqrt(2.0)
    return min(max(s, 0.02), 0.4)


def rolling_med(t, y, i, half_days, half=2):
    """Median of nearby readings, never straddling a large time gap."""
    n = len(y)
    if n < 3:
        return y[i]
    win = [y[j] for j in range(max(0, i - 4), min(n, i + 5))
           if abs(t[j] - t[i]) <= half_days]
    if len(win) < 3:
        win = y[max(0, i - half):min(n, i + half + 1)]
    return med(win)


def gap_half_days(t):
    """Half-width (days) of a local median window that never jumps a gap."""
    if len(t) < 3:
        return 5.0
    gaps = sorted(t[j + 1] - t[j] for j in range(len(t) - 1))
    return max(5.0, 3.0 * med(gaps))


def walk_back_onset(t, y, k, base, sig, half_days):
    """First departure from base, walking back from split k.

    Returns the index of the first reading whose local median is
    clearly above base.  The local level is trailing (readings up to
    j-1 only): a centred window would straddle a step and let the
    walk-back run past it into the earlier segment.
    """
    tau = max(0.08, 1.5 * sig)
    j = k
    while j > 0:
        lo = max(0, j - 4)
        seg = [y[i] for i in range(lo, j)
               if t[j - 1] - t[i] <= half_days]
        if len(seg) < 2:
            seg = y[max(0, j - 2):j]
        if med(seg) <= base + tau:
            break
        j -= 1
    return j


def _fit_quad(us, dys):
    """Least squares dys ~ b*u + c*u^2, constrained to not fall.

    Returns (b, c, sse).  If the unconstrained fit falls (b < 0 or a
    falling end), refit with the offending term dropped so the fitted
    curve is non-decreasing.
    """
    s11 = sum(u * u for u in us)
    s12 = sum(u ** 3 for u in us)
    s22 = sum(u ** 4 for u in us)
    t1 = sum(u * d for u, d in zip(us, dys))
    t2 = sum(u * u * d for u, d in zip(us, dys))
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-12 or s11 <= 0:
        b = t1 / s11 if s11 > 0 else 0.0
        c = 0.0
    else:
        b = (t1 * s22 - t2 * s12) / det
        c = (s11 * t2 - s12 * t1) / det
    umax = max(us) if us else 0.0
    if b < 0.0:
        b = 0.0
        c = t2 / s22 if s22 > 0 else 0.0
        if c < 0.0:
            c = 0.0
    elif b + 2.0 * c * umax < 0.0:
        c = 0.0
        b = t1 / s11 if s11 > 0 else 0.0
        if b < 0.0:
            b = 0.0
    sse = sum((d - b * u - c * u * u) ** 2 for u, d in zip(us, dys))
    return b, c, sse


def refine_onset(t, y, v, j0, base, sig, level_end, half_days):
    """Refine the onset of a gradual departure.

    j0 is the first clearly departed reading and base the (log)
    baseline.  An abrupt jump keeps the midpoint of the bracketing
    readings; otherwise a breakpoint search fits
    base_lin + b*u + c*u^2 (u = time since onset, in linear amplitude
    space, where rises are linear or quadratic) over the early rising
    limb and returns the breakpoint, which tracks the true start of
    linear, accelerating and two-stage rises far better than any
    fixed threshold crossing.  Candidates are scored by relative
    squared error so multiplicative noise counts evenly.
    """
    if j0 <= 0:
        return t[0]
    # a large time gap next to the departure means the change falls
    # inside the gap: its midpoint is the best estimate available
    spacing = sorted(t[i + 1] - t[i] for i in range(len(t) - 1))
    gap_thr = max(7.0, 4.0 * med(spacing)) if spacing else 7.0
    if j0 > 0 and t[j0] - t[j0 - 1] > gap_thr:
        return (t[j0 - 1] + t[j0]) / 2.0
    if j0 + 1 < len(t) and t[j0 + 1] - t[j0] > gap_thr:
        return (t[j0] + t[j0 + 1]) / 2.0
    if y[j0] - base >= max(0.35, 4.0 * sig):
        return (t[j0 - 1] + t[j0]) / 2.0
    target = base + 0.5 * (level_end - base)
    j1 = j0
    while j1 < len(y) and rolling_med(t, y, j1, half_days) < target:
        j1 += 1
    j1 = min(len(y) - 1, j1)
    a = max(0, j0 - 20)
    if j1 - a < 8:
        return (t[j0 - 1] + t[j0]) / 2.0
    # bin the window (median t / median value per bin)
    nb = min(50, j1 - a + 1)
    idx = list(range(a, j1 + 1))
    bins = []
    for s in range(nb):
        chunk = idx[s * len(idx) // nb:(s + 1) * len(idx) // nb]
        if chunk:
            bins.append((med([t[i] for i in chunk]),
                         med([v[i] for i in chunk])))
    if len(bins) < 8:
        return (t[j0 - 1] + t[j0]) / 2.0
    base_lin = math.exp(base)
    best = None
    for tau in [bt for bt, _ in bins if bt <= t[j0]]:
        us = [max(0.0, bt - tau) for bt, _ in bins]
        dys = [bv - base_lin for _, bv in bins]
        b, c, _sse = _fit_quad(us, dys)
        rel = 0.0
        for (_, bv), u in zip(bins, us):
            r = (bv - (base_lin + b * u + c * u * u)) / bv
            rel += r * r
        if best is None or rel < best[1]:
            best = (tau, rel)
    if best is None:
        return (t[j0 - 1] + t[j0]) / 2.0
    tau, rel = best
    if rel / len(bins) > max(0.01, (2.5 * sig) ** 2):
        return (t[j0 - 1] + t[j0]) / 2.0
    return tau


def best_split(t, y, sig):
    """Best upward split (score, k, med_pre, med_post, delta)."""
    n = len(y)
    pref = [0.0]
    for v in y:
        pref.append(pref[-1] + v)
    best = None
    for k in range(n):
        npre, npost = k, n - k
        if npre < 6 or npost < 7:
            continue
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        mpre = pref[k] / npre
        mpost = (pref[n] - pref[k]) / npost
        d = mpost - mpre
        if d <= 0:
            continue
        score = d / (sig * math.sqrt(1.0 / npre + 1.0 / npost))
        if best is None or score > best[0]:
            best = (score, k, mpre, mpost, d)
    return best


def detect_spike(t, y, v, sig, half_days):
    """A multi-reading, multi-day elevation that recovers.

    Returns the onset or None.
    """
    n = len(y)
    if n < 8:
        return None
    base = med(y)
    tau = max(0.30, 3.5 * sig)
    # maximal runs above base + tau, allowing one-reading dips
    runs = []
    i = 0
    while i < n:
        if y[i] > base + tau:
            j = i
            gap = 0
            while j + 1 < n:
                if y[j + 1] > base + tau:
                    j += 1
                    gap = 0
                elif gap == 0 and j + 2 < n and y[j + 2] > base + tau:
                    j += 2
                    gap = 1
                else:
                    break
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    for a, b in runs:
        if b - a + 1 < 3 or t[b] - t[a] < 2.0:
            continue
        # recovery: readings after the run back near baseline
        after = y[b + 1:]
        if len(after) < 3:
            continue
        tail = after[:max(3, len(after) // 2)]
        if med(tail) <= base + max(0.20, 2.5 * sig):
            peak = max(rolling_med(t, y, j, half_days) for j in range(a, b + 1))
            return refine_onset(t, y, v, a, base, sig, peak, half_days)
    return None


def tail_departure(t_act, y_clean_map, t, y, sig, half_days):
    """Unconfirmable upward departure only at the very end.

    y_clean_map maps clean positions back to active positions.
    Returns True when the tail cannot confirm a change.
    """
    n = len(y)
    if n < 5:
        return False
    base = med(y[:max(5, n - 8)]) if n > 10 else med(y)
    tau = max(0.25, 3.0 * sig)
    cnt = 0
    i = n - 1
    while i >= 0 and y[i] > base + tau:
        cnt += 1
        i -= 1
    if cnt < 2:
        return False
    first = i + 1
    if first == 0:
        return False
    # a return to an earlier high regime is not a new departure
    tail_med = med(y[first:])
    pre_max = max(rolling_med(t, y, j, half_days) for j in range(first))
    if pre_max >= tail_med - 0.25:
        return False
    # confirmation needs >= 7 post-onset readings spanning >= 14 days
    first_act = y_clean_map[first]
    last_act = y_clean_map[n - 1]
    post_span = t_act[last_act] - t_act[first_act]
    return cnt < 7 or post_span < 14.0


# ---------------------------------------------------------------- classify


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    y = [LOG(v) for v in vs]

    # active readings: drop the low inactive floor
    floor = floor_mask(y)
    act = [i for i in range(n) if i not in floor]
    if not act:
        return "insufficient_data", None
    ta = [ts[i] for i in act]
    ya = [y[i] for i in act]

    # rule A: fewer than 15 active readings (glitches count)
    if len(act) < 15:
        return "insufficient_data", None
    # rule B: active span under 14 days (glitches kept as timestamps)
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    gl = glitch_mask(ya)
    clean = [i for i in range(len(act)) if i not in gl]
    if len(clean) < 15:
        return "insufficient_data", None
    t = [ta[i] for i in clean]
    yy = [ya[i] for i in clean]
    vv = [vs[act[i]] for i in clean]
    sig = sigma_diff(yy)
    half_days = gap_half_days(t)

    # confirmed change: best upward split
    sp = best_split(t, yy, sig)
    if sp is not None:
        score, k, _mpre, _mpost, dmean = sp
        # robust baseline: lowest readings before the split (the split
        # itself may sit mid-rise, so the pre-split median is biased).
        # The lowest-30% median sits ~1 sigma below the true level,
        # so correct it back up by half a sigma.
        pre = sorted(yy[:k])
        base = med(pre[:max(3, (3 * len(pre)) // 10)]) + 0.5 * sig
        med_post = med(yy[k:])
        dmed = med_post - base
        need = max(0.25, 3.0 * sig)
        frac = sum(1 for v in yy[k:] if v > base + dmed / 2.0) / (len(yy) - k)
        if score >= 12.0 and dmed >= need and frac >= 0.6:
            npost = len(yy) - k
            j0 = walk_back_onset(t, yy, k, base, sig, half_days)
            level_end = med(yy[-max(3, npost // 4):])
            # spike: the end returns to the earlier baseline
            q = max(3, npost // 4)
            med_end = med(yy[-q:])
            peak = max(yy[k:])
            if (abs(med_end - base) <= max(0.18, 2.5 * sig)
                    and peak > base + max(0.35, 4.0 * sig)):
                onset = refine_onset(t, yy, vv, j0, base, sig, peak, half_days)
                return "spike_recovery", onset
            # step vs sustained: is it still rising at the end?
            # Compare the three thirds of the post segment: a
            # sustained rise is higher in the last third than in the
            # first, and still higher than in the middle third.  A
            # finite ramp fails both: after the ramp the level is flat.
            q1 = yy[k:k + npost // 3]
            q2 = yy[k + npost // 3:k + 2 * npost // 3]
            q3 = yy[k + 2 * npost // 3:]
            se13 = 3.76 * sig * math.sqrt(
                1.0 / max(1, len(q1)) + 1.0 / max(1, len(q3)))
            still = (q1 and q2 and q3
                     and med(q3) - med(q1) > max(0.20, se13)
                     and med(q3) - med(q2) > max(0.03, 0.5 * sig))
            onset = refine_onset(t, yy, vv, j0, base, sig, level_end, half_days)
            return ("sustained_rise" if still else "step_stable"), onset

    # no confirmed split: spike with recovery?
    onset = detect_spike(t, yy, vv, sig, half_days)
    if onset is not None:
        return "spike_recovery", onset

    # rule C / unconfirmable tail departure
    if tail_departure(ta, clean, t, yy, sig, half_days):
        return "insufficient_data", None

    return "no_change", None


# ---------------------------------------------------------------- io


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read().strip())
    ts = [float(v) for v in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label,
           "onset_time": (None if onset is None else round(float(onset), 6))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    for in_path in sorted(in_dir.glob("*.in")):
        process_file(in_path, out_dir / (in_path.stem + ".out"))


if __name__ == "__main__":
    main()
