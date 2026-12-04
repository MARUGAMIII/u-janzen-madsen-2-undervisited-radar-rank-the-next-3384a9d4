#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist
(at most 10 ids) of the eligible games (< 25,000 visits) most likely to
pass 100,000 visits within the 30 days after the snapshot.

How it works
------------
1.  Feature extraction.  For every eligible game we compute 41 features
    from its 14 daily visit counts plus its totals: log levels, the
    log-linear growth slope over the whole window and over the last
    week, a damped extrapolation of the next 30 days against the visits
    still needed, spike diagnostics (max vs. second max, last day vs.
    max, post-peak decay), smoothness of the log-linear fit, the
    favorites share and session length (the "staying power" signals),
    days since release, how many days have nonzero visits, and the
    platform drift measured on the established (>= 25k visits) games.
    Three features are within-snapshot percentiles, so the score adapts
    to the week type (quiet / normal / viral / dead).

2.  Scoring.  A gradient-boosted tree ensemble (400 depth-3 trees,
    trained offline on the 12 public practice snapshots, 2,325 eligible
    games, 68 breakouts) turns the features into a breakout probability.
    The trees ship as fitted weights in weights.json next to this file;
    the traversal below is plain Python, no third-party packages.

3.  List sizing.  The score is an NDCG-style sum, so the length of the
    list matters as much as its order: a long list dilutes a quiet week
    (2-4 breakouts) and a short list wastes a viral week (11-18).
    Let S be the sum of the games' probabilities (the expected number
    of breakouts).  When S is under 0.8 the week looks dead and we
    answer with an empty list (an empty list is the only way to pass a
    week where nothing broke out).  Otherwise we output
    clamp(round(S), 3, 10) picks, most likely first, so quiet weeks get
    a short, sharp list and viral weeks get the full ten.

4.  Guards learned from the practice data.  Games released more than
    60 days ago never broke out in 868 tries, so they are never picked.
    Very young games (5 or fewer days of history) are lottery tickets:
    their probability is capped at 0.25, because a single rising
    launch is far less reliable than the raw model thinks.

Input / output (per the competition rules)
------------------------------------------
The entry reads the snapshot from /input/<id>.in and writes its answer
to /output/<id>.out.  For local testing it also accepts an input path
(and an output path) on the command line, or reads stdin and writes
stdout when neither files nor arguments are present.
"""

import json
import math
import os
import statistics
import sys

# --------------------------------------------------------------------------
# Tunables (fitted / chosen on the 12 public practice snapshots).
# --------------------------------------------------------------------------
EMPTY_BELOW_S = 0.8      # sum of probabilities below this -> empty list
MIN_PICKS = 3            # never output 1-2 picks when we output any
MAX_PICKS = 10
NEW_LAUNCH_CAP = 0.25    # probability cap for games with <= 5 nonzero days
MAX_DAYS_SINCE_RELEASE = 60   # older games never broke out in practice
NEW_LAUNCH_DAYS = 5

WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "weights.json")


# --------------------------------------------------------------------------
# Small numeric helpers (pure stdlib).
# --------------------------------------------------------------------------
def _loglin(xs, ys):
    """Least-squares fit of log(y) ~ a*x + b over the positive y entries.

    Returns (slope, intercept, residual_std).  With fewer than three
    positive points there is no usable slope, so all three are 0.
    """
    pts = [(x, math.log(y)) for x, y in zip(xs, ys) if y > 0]
    n = len(pts)
    if n < 3:
        return 0.0, 0.0, 0.0
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, sy / n, 0.0
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    resid = math.sqrt(sum((p[1] - (b + a * p[0])) ** 2 for p in pts) / n)
    return a, b, resid


def _median(values):
    return statistics.median(values) if values else 0.0


def _pct(sorted_values, value):
    """Fraction of sorted_values <= value (within-snapshot percentile)."""
    if not sorted_values:
        return 0.0
    lo, hi = 0, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo / len(sorted_values)


# --------------------------------------------------------------------------
# Feature extraction.  Must match the features the model was trained on.
# --------------------------------------------------------------------------
def _week_features(games):
    """Platform drift from the established games (>= 25k visits).

    Returns (drift, level): drift is the median ratio of second-week to
    first-week daily visits, level the median last-day visits.  A viral
    week drifts up, a quiet week drifts down, a dead week is weakest.
    """
    established = [g for g in games if g.get("visits", 0) >= 25000]
    drifts = []
    lasts = []
    for g in established:
        d = [float(v) for v in g.get("daily_visits", [])]
        if len(d) >= 14 and sum(d[:7]) > 0:
            drifts.append(sum(d[7:]) / sum(d[:7]))
        if d:
            lasts.append(d[-1])
    return (_median(drifts) if drifts else 1.0,
            _median(lasts) if lasts else 0.0)


def _game_features(g, drift, level):
    """The 41 features, in the exact order the model was trained on."""
    d = [float(v) for v in g.get("daily_visits", [])]
    n = len(d)
    v = float(g.get("visits", 0))
    x = list(range(n))
    a14, b14, resid = _loglin(x, d)
    a7, _, resid7 = _loglin(list(range(7)), d[-7:])
    a1, _, _ = _loglin(list(range(7)), d[:7])
    a3, _, _ = _loglin(list(range(3)), d[-3:])

    def mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    m3 = mean(d[-3:])
    m7 = mean(d[-7:])
    m14 = mean(d)
    f7 = mean(d[:7])
    l7 = mean(d[7:])
    fav = float(g.get("favorites", 0)) / max(v, 1.0)
    sess = float(g.get("avg_session_min", 0))
    days = int(g.get("days_since_release", 1))
    need = 100000.0 - v
    nz = sum(1 for v_ in d if v_ > 0)
    first_nz = next((i for i, v_ in enumerate(d) if v_ > 0), n)
    age = n - first_nz

    mx = max(d) if d else 0.0
    argmax = d.index(mx) if d else 0
    others = [v_ for i, v_ in enumerate(d) if i != argmax]
    mx_vs_others = mx / max(_median(others), 1.0)
    prev = d[-7:-1] if n >= 2 else []
    last_vs_prev = d[-1] / max(_median(prev), 1.0) if d else 0.0
    srt = sorted(d)
    second = srt[-2] if len(srt) >= 2 else 0.0
    mx_vs_second = mx / max(second, 1.0)
    post = (mean(d[argmax + 1:]) / mx) if (argmax < n - 1 and mx > 0) else 1.0
    last_over_max = d[-1] / mx if mx > 0 else 0.0

    # Damped extrapolation of the next 30 days: steady growers keep
    # about two thirds of their slope, one-day spikes keep almost none.
    damp = 0.65
    if mx_vs_others > 4:
        damp = 0.15
    elif mx_vs_others > 2.5:
        damp = 0.35
    g_eff = max(a14, 0.0) * damp
    pred_fut = 0.0
    level0 = max(m3, 1.0)
    for t in range(1, 31):
        pred_fut += level0 * (1.0 + g_eff) ** t
    log_pred_need = math.log(max(pred_fut, 1.0) / max(need, 1.0))
    nz_mean = mean([v_ for v_ in d if v_ > 0])

    return [
        math.log1p(v), math.log1p(m3), math.log1p(m7),
        math.log1p(d[-1]) if d else 0.0,
        a14, a7, a1, a7 - a1, a3,
        fav, sess,
        math.log1p(days),
        math.log1p(need), log_pred_need,
        math.log1p(m14), math.log1p(l7 / max(f7, 1e-9)),
        mx_vs_others, (statistics.pstdev(d) / max(m14, 1e-9)) if d else 0.0,
        resid, resid7,
        mx_vs_second, last_vs_prev, post, float(argmax), last_over_max,
        float(nz), float(age), math.log1p(nz_mean),
        drift, math.log1p(level),
        math.log1p(m3) * max(a14, 0.0),
        fav * sess,
        1.0 if days <= 14 else 0.0,
        1.0 if days > 60 else 0.0,
        math.log1p(m3 * 30.0 / max(need, 1.0)),
        math.log1p((d[-1] if d else 0.0) * 30.0 / max(need, 1.0)),
        math.log1p(m3) * fav,
        math.log1p(m3) * sess / 20.0,
    ]


# --------------------------------------------------------------------------
# Tree ensemble inference (pure Python; weights live in weights.json).
# --------------------------------------------------------------------------
def _load_weights():
    with open(WEIGHTS_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _predict_proba(features, weights):
    """Sigmoid of baseline + sum of leaf values over all trees."""
    total = weights["baseline"]
    for feat, thr, left, right, val in weights["trees"]:
        i = 0
        while feat[i] != -1:
            if features[feat[i]] <= thr[i]:
                i = left[i]
            else:
                i = right[i]
        total += val[i]
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    exp_total = math.exp(total)
    return exp_total / (1.0 + exp_total)


# --------------------------------------------------------------------------
# Ranking.
# --------------------------------------------------------------------------
def rank_games(snapshot, weights):
    games = snapshot.get("games", [])
    drift, level = _week_features(games)

    eligible = []
    for g in games:
        try:
            visits = float(g.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        eligible.append(g)

    raw = [_game_features(g, drift, level) for g in eligible]
    # Within-snapshot percentiles of slope, level and favorites share.
    a14s = sorted(f[4] for f in raw)
    m3s = sorted(f[1] for f in raw)
    favs = sorted(f[9] for f in raw)
    for f in raw:
        f.append(_pct(a14s, f[4]))
        f.append(_pct(m3s, f[1]))
        f.append(_pct(favs, f[9]))

    scored = []
    for g, f in zip(eligible, raw):
        p = _predict_proba(f, weights)
        days = int(g.get("days_since_release", 1))
        if days > MAX_DAYS_SINCE_RELEASE:
            p = 0.0
        nz = sum(1 for v_ in g.get("daily_visits", []) if v_ > 0)
        if nz <= NEW_LAUNCH_DAYS and p > NEW_LAUNCH_CAP:
            p = NEW_LAUNCH_CAP
        scored.append((p, str(g.get("id"))))

    total = sum(p for p, _ in scored)
    if total < EMPTY_BELOW_S:
        return []
    k = int(round(total))
    k = max(MIN_PICKS, min(MAX_PICKS, k))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:k]]


# --------------------------------------------------------------------------
# Input / output plumbing.
# --------------------------------------------------------------------------
def _find_case(argv):
    """Return (input_path, output_path) or (None, None) for stdin/stdout."""
    if len(argv) >= 2:
        in_path = argv[1]
        if os.path.isdir(in_path):
            ins = sorted(f for f in os.listdir(in_path)
                         if f.endswith(".in"))
            if not ins:
                return None, None
            in_path = os.path.join(in_path, ins[0])
        out_path = None
        if len(argv) >= 3:
            out_path = argv[2]
        elif os.path.isdir("/output"):
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_path = os.path.join("/output", stem + ".out")
        return in_path, out_path
    if os.path.isdir("/input"):
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if ins:
            stem = os.path.splitext(ins[0])[0]
            out_dir = "/output"
            if os.path.isdir(out_dir):
                return os.path.join("/input", ins[0]), \
                    os.path.join(out_dir, stem + ".out")
            return os.path.join("/input", ins[0]), None
    return None, None


def main(argv):
    in_path, out_path = _find_case(argv)
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = sys.stdin.read()
    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        snapshot = json.loads(text)
    except json.JSONDecodeError:
        snapshot = {"games": []}
    if not isinstance(snapshot, dict):
        snapshot = {"games": []}

    weights = _load_weights()
    ranked = rank_games(snapshot, weights)
    answer = json.dumps({"ranked": ranked}, separators=(",", ":"))

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
    else:
        sys.stdout.write(answer + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
