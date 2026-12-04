# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/MARUGAMIII/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/MARUGAMIII/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## What it does

`main.py` (Python 3, standard library only) reads one snapshot of Roblox
game records and writes a ranked shortlist of at most 10 game ids — the
eligible games (under 25,000 total visits) most likely to pass 100,000
visits within the 30 days after the snapshot.

## How it works

1. **Features (41 per game).** Log levels, log-linear growth slopes over
   14 days and the last week, a damped 30-day extrapolation against the
   visits still needed, spike diagnostics (max vs. second max, last day
   vs. max, post-peak decay), fit smoothness, favorites share and
   session length (staying-power signals), days since release, nonzero
   days, platform drift measured on the established games, and
   within-snapshot percentiles so the score adapts to the week type.
2. **Scoring.** A gradient-boosted tree ensemble (400 depth-3 trees)
   trained on the 12 public practice snapshots (2,325 eligible games,
   68 breakouts) outputs a breakout probability per game. The trees
   ship as fitted weights in `weights.json`; inference is plain Python.
3. **List sizing.** The score is NDCG-style, so list length matters:
   let S be the sum of the probabilities (expected breakouts). If
   S < 0.8 the week looks dead and the answer is an empty list (the
   only way to pass a week where nothing broke out). Otherwise the
   entry outputs clamp(round(S), 3, 10) picks, most likely first.
4. **Guards.** Games older than 60 days never broke out in 868
   practice tries, so they are never picked. Games with 5 or fewer
   days of history are lottery tickets — their probability is capped
   at 0.25.

## Local results (official kit checker, 13 public examples)

All 13 pass at bar 0.4 (in-sample — the model trained on these
snapshots; honest leave-one-snapshot-out estimate: 11/12 practice
snapshots pass at 0.4, mean score ≈ 0.69):

| case | score |
| ---- | ----- |
| ex1  | 1.00  |
| p01–p03 (quiet) | 0.77 / 0.77 / 1.00 |
| p04–p06 (normal) | 1.00 / 0.83 / 0.81 |
| p07–p09 (viral) | 1.00 / 1.00 / 1.00 |
| p10–p12 (nothing) | 1.00 / 1.00 / 1.00 (empty lists) |

Runtime ≈ 0.1–0.16 s per case (cap 2 s), deterministic across runs.

## Files

- `main.py` — the entry (reads `/input/<id>.in`, writes
  `/output/<id>.out`; also accepts input/output paths on the command
  line, or stdin/stdout).
- `weights.json` — fitted tree weights (single-line JSON data file).
- `LICENSE` — MIT.
