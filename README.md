# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/panji913/u-quick-pika-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/panji913/u-quick-pika-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Read an irregularly sampled vibration series, identify its underlying
trend, and estimate the start of any lasting or temporary change.

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
"Vibration Trend Classification and Onset Estimation" ($20).

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) — one UTF-8 JSON line each, `{"timestamps": [...],
"values": [...]}` — and writes the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "step_stable", "onset_time": 123.5}
```

`onset_time` is `null` unless the label is a change. Times are elapsed
days in `[0, 3650]`; values are positive amplitudes.

## Labels

| Label | Meaning |
|---|---|
| `sustained_rise` | Baseline keeps rising through the end (linear, accelerating, two-stage, or slowing but still rising). |
| `step_stable` | Baseline moves to a persistent higher plateau — abruptly, across an inactive period, or along a finite ramp. |
| `spike_recovery` | A genuine multi-reading, multi-day elevation peaks, then recovers fully or mostly toward the earlier baseline. |
| `no_change` | Baseline stays essentially unchanged; temporary effects alone do not count as changes. |
| `insufficient_data` | Rules A/B/C: fewer than 15 active readings, active span under 14 days, or a clear upward departure only at the very end with too few readings / too short a span to confirm. |

## Method

Python 3.13 standard library only, deterministic, no model calls.

1. **Inactive floor removal** — low floor readings logged during
   inactive periods are dropped via an Otsu split on log values, only
   when the low cluster sits far below the active cluster.
2. **Glitch removal** — isolated single-reading sensor glitches are
   dropped (a reading far from both neighbours, which agree with each
   other); genuine steps, ramps and multi-reading elevations are never
   flagged. Glitches still count as active readings / timestamps for
   rules A and B.
3. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` regardless of shape.
4. **Change search** — every split that could confirm a change
   (≥ 6 readings spanning ≥ 10 days before, ≥ 7 spanning ≥ 14 days
   after onset) is scored for the largest robust upward level shift.
   A return to baseline at the end means `spike_recovery`; a flat
   tail means `step_stable`; still rising at the end means
   `sustained_rise`. Onset is walked back to where the series first
   departs from the baseline and reported as the midpoint of the
   bracketing active readings.
5. **Spike check** — with no confirmed split, a multi-reading,
   multi-day elevation that recovers is `spike_recovery`.
6. **Rule C** — an unconfirmable upward departure only at the very end
   is `insufficient_data`.
7. Otherwise `no_change`.

## License

MIT — see [LICENSE](LICENSE).
