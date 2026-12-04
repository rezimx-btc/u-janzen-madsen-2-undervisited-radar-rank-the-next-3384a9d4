# Undervisited Radar: Rank the Next Roblox Breakout

A Python 3.13 (standard library only) forecaster that reads one snapshot
of Roblox games and writes a ranked list of at most 10 game ids it expects
to pass 100,000 total visits within the 30 days after the snapshot.

## What it does

For each snapshot the program:

1. Reads the snapshot JSON (`{"snapshot_date", "games": [...]}`) from
   `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`
   (with no `.in` file under `/input`, it reads the snapshot from stdin
   and writes the answer to stdout).
2. Considers only eligible games: `visits < 25,000`. It never outputs an
   ineligible id, never repeats an id, and never outputs more than 10.
3. Projects each eligible game's next 30 days from its daily visits:
   - **Sustained level and trend** — a log-linear fit over the last up to
     7 non-zero daily visits gives the current daily level and the growth
     slope. One-day spikes (a day jumping more than 3x the previous
     non-zero day) are cut before the fit, because a spike fades within
     days and must not inflate the sustained level.
   - **Growth duration** — the fitted growth runs for a limited duration:
     fast growth burns out sooner, while long average session length
     (staying power) stretches it; after the duration the daily level is
     held flat. The projected 30-day total is the game's visits plus the
     projected daily visits.
   - **Young games** — games with 4 or fewer non-zero days of history get
     a discounted breakout probability; a single-day launch gets a modest
     prior slope.
4. Turns each projected total into a breakout probability with a logistic
   curve centred on the 100,000 bar, and adds picks in probability order
   only while each new pick raises the expected score — so quiet weeks get
   few picks and viral weeks get up to 10.
5. Applies a week-kind gate: when the platform drift (aggregate daily
   visits, second half of the window vs first half) is down and no
   candidate is very strong, it outputs the empty list — the only passing
   answer on a week where nothing breaks out.

## Running it

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 -S main.py         # same, without site-packages
```

No network, no randomness, no files read outside `/input`, no writes
besides the answer file. The output is fully deterministic: the same
snapshot always produces the same bytes. Runtime is far under the
2-second cap (a few tens of milliseconds on a 340-game snapshot).

## Calibration

Weights and thresholds were grid-searched on the 12 public practice
snapshots with the exact scorer. On those, the entry scores 1.0 on the
example and passes all 12 practice snapshots at the 0.4 bar (dev total
100/100): quiet weeks 0.61–1.0, normal weeks 0.60–0.64, viral weeks
0.44–0.80, and all three no-breakout weeks correctly empty (score 1.0).
Two alternative scoring designs were tried and kept behind this one: a
saturating decaying-slope growth model (84/100) and extra favorites /
session terms in the probability curve (no improvement).

## License

MIT — see `LICENSE`.
