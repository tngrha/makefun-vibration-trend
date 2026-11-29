# make.fun vibration-trend-classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tngrha/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tngrha/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies an irregularly sampled vibration series and estimates when its
baseline changed: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data` (rules A/B/C), with the onset time for
changes.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Pure Python 3.13 standard library, no network. Reads one JSON line
(`timestamps`, `values`) per `.in` file, writes one JSON line (`label`,
`onset_time`) per `.out` file. Two runs are byte-identical (deterministic).
Slowest dev case: ~0.23 s (cap 1.2 s).

## Method

- Active vs inactive readings first (low floor cluster during inactive periods),
  isolated glitches removed via robust local median / MAD.
- Robust pre-change baseline (median of early active readings).
- Change-point scan with robust loss; post-onset behaviour decides the label:
  still rising at the end → sustained rise; flat at a new level → step;
  returns toward baseline → spike.
- Rules A/B/C applied exactly as written before any shape classification.
- Onset = first departure, refined to the bracketing interval midpoint when
  the change falls in a sampling gap.

## Validation

- Dev examples: **8/8** (all labels + onsets within the 4-day tolerance).
- Self-made synthetic stress suite (47 cases: gaps, glitches, cycles,
  heavy-tail noise, restart transients, recurring levels, rules A/B/C edges):
  **45/47**; the two misses are a 0.07-day onset overshoot on a noisy
  two-level rise and one generator artifact (spike window with zero readings).

## License

MIT. See LICENSE.
