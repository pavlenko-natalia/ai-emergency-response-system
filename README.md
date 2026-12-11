# Emergency Response AI Decision Support (Assignment 2)

Online dispatch for post-storm emergency response: responders are assigned to
incidents, routed through a city graph with uncertain roads, and — in the A2
extension — idle responders are repositioned using a learned demand forecast.

This repository builds on the A1 system and adds:

* **multi-skill incidents** — a responder must hold the full required skill
  superset (`required_capability` is semicolon-separated);
* **responder shifts** — half-open duty intervals `[shift_start, shift_end)`;
  assignments must *start* on duty and may overrun the shift end;
* **generated incident releases** — the supplied starter generator is polled
  online, so only released rows are visible to the planner;
* **one DL component** — a standard-library feed-forward MLP that forecasts
  next-30-minute demand per district and skill. A separate repositioning
  policy moves idle responders toward predicted hotspots. Moves are audited in
  `repositioning.json`; `plan.json` remains assignment-only.



## Requirements

* Python **3.10+** (the supplied generator uses `Path.write_text(..., newline=)`)
* Standard library only for the system
* `pytest` for the test suite

The supplied `Assignment_2_Emergency_Response/` package is treated as
read-only input.

## Quick start

### A1 static scenario (unchanged input/output contract)

```bash
python run.py --scenario tests/fixtures/tiny --out out/
```

A1 behaviour is preserved: 7 incidents, 100% deadlines, and `plan.json` keeps
exactly `responder_id`, `incident_id`, `route`, `start_time`.

### A2 generator, baseline (no moves)

```bash
python run.py --scenario Assignment_2_Emergency_Response/city --out out/generator \
  --feed generator --seed 42 --split training --day 0 --horizon 43200
```

### A2 generator, learned repositioning (trained model required)

```bash
python run.py --scenario Assignment_2_Emergency_Response/city --out out/generator_rl \
  --feed generator --seed 42 --split training --day 0 --horizon 43200 \
  --reposition --model models/demand_mlp.json
```

## Reproduce training, tuning, and frozen evaluation

Training and validation days use the generator seed **42**.  The frozen
evaluation uses the separate seed **73** and never influences training,
early stopping or threshold selection.

```bash
# 1. Train the DL demand model on 96 training days, early-stopped on 24
#    validation days.  Writes the self-contained model (weights, schema,
#    preprocessing, config, metrics) plus a manifest.
python train_demand_model.py \
  --training-days 96 --validation-days 24 \
  --epochs 100 --hidden 32 --learning-rate 0.006 \
  --sample-step 1800 --target-window 1800 \
  --output models/demand_mlp.json

# 2. Tune repositioning thresholds on the 24 validation days only.
python tune_repositioning.py --days 24 \
  --configs experiments/tuning_configs_round2.json --out-dir experiments

# 3. Frozen evaluation on the 8 held-out evaluation days (seed 73).
python evaluate.py --split evaluation --seed 73 --days 8 --allocator greedy \
  --out experiments/evaluation_baseline.json --no-reposition

python evaluate.py --split evaluation --seed 73 --days 8 --allocator greedy \
  --out experiments/evaluation_reposition.json \
  --model models/demand_mlp.json --move-cooldown 1800 \
  --min-expected 0.75 --min-gain 0.5 --min-total-expected 2.0 \
  --travel-cost-weight 0.002

# 4. Frozen forecast-quality check on the same held-out days.
python evaluate_forecast.py --split evaluation --seed 73 --days 8 \
  --out experiments/evaluation_forecast.json
```

The final command-line values in step 3 are the validation-selected
configuration (`conservative_low_gain`) reported in
`experiments/repositioning_validation.md`; they are also the defaults in
`src/learning/policy.py`.

Generated days do not need to be committed: the generator, seed, split and
day index reproduce the incidents exactly.  `evaluate.py` calls the generator
in-process; no scenario folders are required.

## Data and splits

| Split | Days | Use |
|---|---:|---|
| training | 96 | MLP weights |
| validation | 24 | early stopping + policy threshold tuning |
| evaluation | 8 | frozen comparison; never used for tuning |

Demand is generated with the supplied `incident_generator.py`
(`daily_storm_footprints_v1`): seed 42 for training and validation, seed 73
for the held-out evaluation days.  Whole days stay in one split.
The planner receives only released incidents and public files; seeds, hidden
demand state and future rows are never model inputs.

Features are leakage-checked: truncating the incident list at time `t`
produces exactly the same feature vector as filtering the full day at `t`.
Targets are the next-window counts used **offline** for supervision.

## Output files

Every `run.py` execution writes four files to `<out_dir>`:

* **`plan.json`** — assignment-only list with exactly `responder_id`,
  `incident_id`, `route`, `start_time`.
* **`statistics.txt`** — A1 summary plus A2 details (released/completed/
  unhandled, multi-skill coverage, shift overruns, move counts and time).
* **`timeline.txt`** — chronological audit of reveals, commits, assignments,
  policy ticks, moves, arrivals, and shift starts.
* **`repositioning.json`** — every committed move with `responder_id`,
  `target_node`, `district`, `route`, `start_time`, `arrival_time`, `reason`,
  `predicted_value`.

## CLI overview

| Flag | Default | Description |
|---|---|---|
| `--scenario <dir>` | required | Scenario directory |
| `--out <dir>` | required | Output directory |
| `--allocator {csp,greedy}` | `csp` | Allocation strategy |
| `--horizon <s>` | ∞ static / 43200 generator | Freeze time |
| `--feed {static,generator}` | `static` | Incident source |
| `--generator-dir <dir>` | scenario parent | Starter generator directory |
| `--seed`, `--day`, `--split` | `42`, `0`, `training` | Generator stream |
| `--poll-interval <s>` | `60` | Generator polling grid |
| `--reposition` | off | Enable learned idle moves |
| `--model <path>` | `models/demand_mlp.json` | Trained demand model |
| `--policy-tick <s>` | `300` | Policy evaluation interval |
| `--max-move-duration <s>` | `600` | Longest accepted idle move |
| `--move-cooldown <s>` | `1800` | Idle time after arrival before another move |
| `--verbose` | off | DEBUG logging |

`evaluate.py` additionally exposes the threshold knobs
`--min-expected`, `--min-gain`, `--min-total-expected`,
`--travel-cost-weight`, and `--no-inbound-cap`.

## Architecture

```
run.py                       CLI entry point (static + generator)
train_demand_model.py        MLP training CLI
tune_repositioning.py        validation-only threshold sweep
evaluate.py                  multi-day frozen policy evaluation
evaluate_forecast.py         frozen forecast-quality evaluation
src/
├── config.py                constants
├── domain/                  entities, graph, scenario
├── io/                      loaders (incl. shifts) + writers
├── inference/               Bayes road status + HMM traffic
├── planning/                cost model, routing, schedule, allocation,
│                            repositioning activities/policy protocol
├── simulation/              feed abstraction + event-driven engine
├── learning/                geography, features, dataset, MLP,
│                            trained model artifact, repositioning policy
└── validation/              independent plan/move validator
models/                      saved model + preprocessing/config + manifest
experiments/                 validation sweeps and frozen evaluation JSON
```

## Learned component in one paragraph

The model is a 205→32→66 ReLU MLP trained with minibatch SGD and early
stopping on validation days.  Features are time-of-day encodings, recent
released-demand counts per district/skill (30 min and 2 h windows), recent
priority counts, and on-duty supply per district/skill.  Outputs are expected
incident counts for the next 30 minutes in each of 6 districts × 11 skills.
At each policy tick, an idle on-duty responder evaluates staging nodes in all
districts; the utility is the forecast for the responder's skills minus a
travel-time penalty.  A move is proposed only if it beats staying by
`min_gain`, fits the shift and horizon, stays under the duration cap, and does
not exceed a per-district inbound capacity.  The engine independently
re-validates every move before committing it.

## Testing

```bash
.venv/bin/python -m pytest -q
```

The suite covers A1 regressions (including the untouched `tests/fixtures/tiny`),
A2 shifts/multi-skill rules, generator feeds, the activity-chain engine,
validator move checks, the learning pipeline, and evaluation aggregation.
