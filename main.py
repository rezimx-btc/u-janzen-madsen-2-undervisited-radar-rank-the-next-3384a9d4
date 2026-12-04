#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} with at most 10 eligible game ids to
/output/<id>.out. If /input holds no .in file, reads the snapshot from
stdin and writes the answer to stdout instead.

How the forecaster works
------------------------
A game breaks out when it is eligible (visits < 25,000) and its visits plus
its next-30-days visits reach 100,000, so the forecaster projects each
eligible game's next 30 days from its daily visits history and ranks games
by their breakout probability:

* Sustained level and trend: a log-linear fit over the last up-to-7
  non-zero daily visits gives the current daily level and the log growth
  slope. One-day spikes (a single day jumping more than 3x the previous
  non-zero day) are cut out before the fit, because a spike fades within
  days and must not inflate the sustained level.
* Growth duration: the fitted growth is projected forward, but only for a
  limited duration -- fast growth burns out sooner, while long session
  length (staying power) stretches it. After the duration the daily level
  is held flat. The projected 30-day total is visits + the projected sum.
* Young games (4 or fewer non-zero days) carry little history, so their
  probability is discounted; a single-day launch gets a modest prior slope.
* The projected total is turned into a breakout probability with a
  logistic curve centred on the 100,000 bar, and picks are added greedily
  only while they raise the expected score, so quiet weeks get few picks
  and viral weeks get up to 10.
* Week-kind gate: the platform drift (aggregate daily visits, second half
  vs first half of the window) separates no-breakout weeks -- which are
  slower and weaker still -- from breakout weeks. When the drift is down
  and no candidate is very strong, the answer is the empty list, which is
  the only passing answer on a no-breakout week.

Everything is deterministic: no randomness, no network, no file reads
outside /input, standard library only.
"""

import json
import math
import os
import sys

# Rank weights 1 / log2(i + 1) for ranks 1..10 (the score formula).
WEIGHTS = [1.0 / math.log2(i + 1) for i in range(1, 11)]

# --- calibrated constants (grid-searched on the 12 public practice
# snapshots; variant A, "growth duration then flat", beat a saturating
# decaying-slope variant and a logit quality-term variant) ---
JUMP = 3.0        # a day-over-day jump above this is a fading spike: cut
SMAX = 0.35       # clamp on the fitted log growth slope
SMIN = -0.05      # clamp on the fitted log growth slope (fading games)
K_SHRINK = 1.0    # slope shrinkage for few fit points: s *= n / (n + K)
SLOPE_1DAY = 0.10  # prior slope for a game with a single non-zero day
D0 = 26.0         # base growth duration in days
KD = 60.0         # duration shortens this much per unit of slope
A_SESS = 1.0      # extra duration days per minute of session length over 13
A_FAV = 0.0       # extra duration per favorites-share point (kept at 0)
D_MIN = 4.0
D_MAX = 28.0
PA = 5.0          # logistic steepness on log(projected / 100_000)
PB = -1.0         # logistic offset
GATE = 0.55       # minimum top probability to pick anything
PMIN = 0.10       # minimum probability for a further pick
YOUNG = 0.30      # probability discount for games with <= 4 non-zero days
FAV_CAP = 0.12    # cap on favorites share used for duration
SESS_CAP = 20.0   # cap on session length used for duration
DRIFT_T = 1.075   # platform-drift threshold for the no-breakout gate
TOP_T = 0.95      # top-probability threshold for the no-breakout gate
BAR = 100000.0
ELIGIBLE_BELOW = 25000


def spike_cut(daily, jump=JUMP):
    """Index where a one-day spike jump starts, or None.

    A spike is a jump of more than `jump` times from one non-zero day to
    the next. The spike and its decaying tail are cut out of the fit, so
    only the sustained daily visits before it set the level and trend.
    """
    prev = None
    for i, d in enumerate(daily):
        if d <= 0:
            continue
        if prev is not None and d > jump * prev:
            return i
        prev = d
    return None


def fit_level_slope(daily):
    """Log-linear fit on the last up-to-7 non-zero daily visits.

    Returns (level, slope, n_nonzero): the level is the fitted daily
    visits at the last day of the window, the slope is the per-day log
    growth rate (shrunk toward 0 when few points support it, clamped),
    and n_nonzero counts the non-zero days used.
    """
    cut = spike_cut(daily)
    seg = daily if cut is None else daily[:cut]
    nz = [(i, d) for i, d in enumerate(seg) if d > 0]
    n = len(nz)
    if n == 0:
        return 0.0, 0.0, 0
    if n == 1:
        return float(nz[0][1]), SLOPE_1DAY, 1
    pts = nz[-7:]
    xs = [p[0] for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = 0.0
    if den:
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    slope *= len(pts) / (len(pts) + K_SHRINK)
    slope = max(SMIN, min(SMAX, slope))
    intercept = my - slope * mx
    level = math.exp(intercept + slope * (len(daily) - 1))
    return level, slope, n


def project(game):
    """Projected 30-day total and breakout probability for one game.

    The fitted daily level grows at the fitted slope for D days, where D
    is shorter for fast growers and longer for games with long sessions
    (staying power), then stays flat. The projected total is the game's
    visits plus the 30 projected days, turned into a probability by a
    logistic curve centred on the 100,000 breakout bar. Young games with
    little daily-visits history are discounted.
    """
    daily = game["daily_visits"]
    level, slope, n = fit_level_slope(daily)
    visits = game["visits"]
    fav = min(game["favorites"] / max(visits, 1), FAV_CAP)
    sess = min(game["avg_session_min"], SESS_CAP)
    duration = D0 - KD * slope + A_SESS * (sess - 13.0) + A_FAV * (fav - 0.05) * 100.0
    duration = max(D_MIN, min(D_MAX, duration))
    future = 0.0
    for t in range(1, 31):
        future += level * math.exp(slope * min(t, duration))
    projected = visits + future
    x = math.log(max(projected, 1.0) / BAR)
    prob = 1.0 / (1.0 + math.exp(-(PA * x + PB)))
    if n <= 4:
        prob *= YOUNG
    return prob, projected


def drift_ratio(games):
    """Platform drift: aggregate daily visits, second half vs first half.

    Viral weeks drift up platform-wide, normal weeks are flat, quiet
    weeks drift down, and no-breakout weeks are slower and weaker still.
    """
    if not games:
        return 1.0
    width = len(games[0]["daily_visits"])
    half = width // 2
    if half == 0:
        return 1.0
    agg = [0] * width
    for g in games:
        dv = g["daily_visits"]
        for i in range(min(width, len(dv))):
            agg[i] += dv[i]
    first = sum(agg[:half]) / half
    second = sum(agg[half:]) / max(width - half, 1)
    if first <= 0:
        return 1.0
    return second / first


def rank_snapshot(games):
    """Rank the eligible games likeliest to break out, at most 10 ids.

    Picks are added in probability order only while each new pick raises
    the expected score: a further pick earns its weight times its
    breakout probability but also stretches the score's denominator, so
    low-probability picks hurt on quiet weeks and help on viral weeks.
    The week-kind gate returns the empty list when the platform drift is
    down and no candidate is very strong -- the only passing answer when
    nothing breaks out.
    """
    cands = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        prob, _projected = project(g)
        cands.append((prob, g["id"]))
    cands.sort(key=lambda c: (-c[0], c[1]))
    if not cands or cands[0][0] < GATE:
        return []
    if drift_ratio(games) < DRIFT_T and cands[0][0] < TOP_T:
        return []
    est_breakouts = min(10, max(1, round(sum(c[0] for c in cands[:10]))))
    picks = []
    expected = 0.0
    denom = sum(WEIGHTS[:est_breakouts])
    for prob, gid in cands:
        if len(picks) >= 10 or prob < PMIN:
            break
        w = WEIGHTS[len(picks)]
        new_expected = expected + w * prob
        new_len = max(len(picks) + 1, est_breakouts)
        new_denom = sum(WEIGHTS[:new_len])
        current = expected / denom if denom > 0 else 0.0
        if picks and new_expected / new_denom <= current:
            break
        picks.append(gid)
        expected, denom = new_expected, new_denom
    return picks


def main():
    """Read the snapshot, rank the breakout candidates, write the answer.

    The grader mounts one case at /input/<id>.in; the answer goes to
    /output/<id>.out. With no .in file under /input, the snapshot is read
    from stdin and the answer is written to stdout (safety net only).
    The output is fully deterministic: same snapshot, same bytes.
    """
    in_dir = "/input"
    out_dir = "/output"
    case_id = None
    raw = None
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        case_id = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = sys.stdin.read()
    snapshot = json.loads(raw)
    ranked = rank_snapshot(snapshot["games"])
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    if case_id is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
