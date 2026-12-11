# Experiment log (Assignment 2)

All experiments were run with the supplied `daily_storm_footprints_v1`
generator and the fixed city/roster/road inputs.  Experiments are grouped by
the split they used: **training** for weights, **validation** for model and
threshold selection, **evaluation** only for the final frozen comparison.

Reproduce with:

```bash
# Training + validation sweep (seed 42)
.venv/bin/python train_demand_model.py \
  --training-days 96 --validation-days 24 \
  --epochs 100 --hidden 32 --learning-rate 0.006 \
  --sample-step 1800 --target-window 1800 \
  --output models/demand_mlp.json

# Validation-only repositioning thresholds (seed 42)
.venv/bin/python tune_repositioning.py --days 24 \
  --configs experiments/tuning_configs_round2.json --out-dir experiments

# Frozen evaluation (seed 73)
.venv/bin/python evaluate.py --split evaluation --seed 73 --days 8 \
  --allocator greedy --out experiments/evaluation_baseline.json --no-reposition
.venv/bin/python evaluate.py --split evaluation --seed 73 --days 8 \
  --allocator greedy --out experiments/evaluation_reposition.json \
  --model models/demand_mlp.json --move-cooldown 1800 \
  --min-expected 0.75 --min-gain 0.5 --min-total-expected 2.0 \
  --travel-cost-weight 0.002
.venv/bin/python evaluate_forecast.py --split evaluation --seed 73 --days 8 \
  --out experiments/evaluation_forecast.json
```

## 1. Forecast model selection (validation days)

The model is a standard-library ReLU MLP with one hidden layer, trained by
minibatch SGD on standardised features and targets.  Every candidate used the
same 96 training days (2,400 examples) and 24 validation days (600 examples),
seed 42, batch size 32 and L2 `1e-4`.  Low-capacity candidates A–D were run
first; candidate E was the final extension.  Early stopping retained the best
validation epoch (the validation loss was still decreasing at epoch 100, so
the budget was not extended further).

| Candidate | Hidden | LR | Epochs | Train MSE | Validation MSE | Validation MAE | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 24 | 0.010 | 15 | 1.1948 | 1.2438 | 0.5410 | 14 |
| B | 24 | 0.010 | 40 | 1.1041 | 1.1601 | 0.5240 | 39 |
| C | 32 | 0.008 | 40 | 1.0408 | 1.0879 | 0.5132 | 39 |
| D | 32 | 0.008 | 60 | 0.9700 | 1.0242 | 0.5025 | 59 |
| **E (selected)** | **32** | **0.006** | **100** | **0.9230** | **0.9828** | **0.4950** | **99** |

Validation baselines for the same 600 examples:

* constant training mean: MSE **1.2604**;
* persistence (previous 30-minute window): MSE **1.2318**.

Candidate E reduces validation MSE by 20.2% relative to persistence and by
22.0% relative to the constant mean.  Artifacts for A–D are retained as
`models/candidate_*.json`; these are tuning artifacts, not evaluation results.
The selected model is `models/demand_mlp.json` (identical to candidate E);
`models/demand_mlp_training.json` records its config, schema and metrics.

## 2. Repositioning threshold selection (validation days)

`tune_repositioning.py` ran each configuration on all 24 validation days with
the selected model.  The frozen evaluation split was not touched.  Selection
rule, fixed before inspecting the results: highest deadline-met percentage
among completed assignments, then lowest average response time, then least
total move time.

| Configuration | Deadline % (completed) | Deadline % (released) | Avg response (s) | Multi-skill % | Moves | Move time (s) |
|---|---:|---:|---:|---:|---:|---:|
| baseline (no moves) | 51.4 | 50.3 | 1699.2 | 97.8 | 0 | 0 |
| conservative | 52.1 | 51.1 | 1677.0 | 98.0 | 1,289 | 435,310 |
| conservative_light | 52.3 | 51.3 | 1662.3 | 97.9 | 1,726 | 610,274 |
| conservative_heavy | 51.7 | 50.8 | 1684.1 | 98.1 | 687 | 217,710 |
| conservative_fast | 52.2 | 51.1 | 1679.5 | 97.9 | 1,335 | 452,653 |
| very_conservative | 51.9 | 50.8 | 1681.9 | 97.9 | 590 | 208,963 |
| **conservative_low_gain (selected)** | **52.4** | **51.4** | **1668.6** | **98.0** | **1,598** | **534,889** |

Selected parameters: move cooldown 1,800 s, minimum destination forecast 0.75,
minimum utility gain 0.5, minimum total forecast 2.0, travel-cost weight
0.002 s⁻¹, inbound cap enabled, policy tick 300 s, maximum move 600 s.
The same values are now the defaults in `src/learning/policy.py`.

## 3. Frozen evaluation (8 held-out days, seed 73)

Both arms use identical days, horizon (43,200 s), shifts, cost model, greedy
allocator and simulation rules.  Greedy was chosen for the multi-day study
because the CSP allocator often hits its backtracking node cap on this dense
generator workload; both arms therefore share the same allocation policy.
Percentages aggregate raw counts, not daily percentages.

| Metric | Baseline | Learned repositioning | Difference |
|---|---:|---:|---:|
| Released incidents | 3,233 | 3,233 | — |
| Completed | 3,174 (98.2%) | 3,178 (98.3%) | +4 |
| On time (completed denominator) | 1,594 (50.2%) | 1,630 (51.3%) | **+1.1 pp** |
| On time (released denominator) | 1,594 (49.3%) | 1,630 (50.4%) | +1.1 pp |
| Average response time | 1,818.6 s | 1,776.3 s | **−42.3 s** |
| Multi-skill completion | 1,304 / 1,339 (97.4%) | 1,309 / 1,339 (97.8%) | +0.4 pp |
| Repositioning moves | 0 | 497 | — |
| Total move time | 0 s | 172,466 s | — |
| Off-duty assignment starts | 0 | 0 | 0 |
| Shift-completion overruns | 343 | 347 | +4 |
| Validator violations | 0 | 0 | 0 |

Per-day on-time counts:

| Day | Released | Baseline on time | Learned on time | Baseline avg resp (s) | Learned avg resp (s) | Moves |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 395 | 227 | 228 | 1,333.7 | 1,323.8 | 66 |
| 1 | 456 | 194 | 201 | 2,039.9 | 1,843.5 | 55 |
| 2 | 391 | 179 | 184 | 1,988.8 | 2,011.9 | 63 |
| 3 | 403 | 199 | 205 | 2,005.4 | 2,011.8 | 55 |
| 4 | 426 | 210 | 226 | 2,023.4 | 1,826.0 | 67 |
| 5 | 402 | 223 | 218 | 1,706.8 | 1,795.0 | 51 |
| 6 | 377 | 165 | 170 | 1,749.7 | 1,768.5 | 72 |
| 7 | 383 | 197 | 198 | 1,642.4 | 1,601.5 | 68 |

The on-time count improved on 7 of 8 days (mean +4.5 incidents/day, day-level
95% CI approximately −0.6 to +9.6, so the small sample does not establish a
reliable effect).  The aggregate response-time gain is concentrated on days 1
and 4; the median day-level response-time change is close to zero (−1.7 s).
A total of 497 moves were committed by 23–27 distinct responders per day, at
an average duration of 347 s.  The learned arm therefore buys a modest
dispatch improvement at a real travel cost and slightly more shift overruns.

## 4. Frozen forecast-quality check (same 8 held-out days)

The saved model and preprocessing were applied to 200 held-out examples
(25 per day, 30-minute step, 30-minute target window).  Targets were used only
for scoring.

| Predictor | MSE | MAE |
|---|---:|---:|
| MLP (selected) | **1.0079** | 0.4906 |
| Constant training mean | 1.3126 | 0.5374 |
| Persistence (previous window) | 1.2905 | **0.4081** |

The MLP reduces MSE by 21.9% relative to persistence and 23.2% relative to
the constant mean, but persistence has a lower MAE.  The MLP appears to smooth
extreme counts: it avoids large squared errors while making many small
absolute errors.  This is an honest limitation for calibration-style metrics,
but the repositioning policy consumes the forecast only as a relative ranking
of districts for a responder's skills, and it improved dispatch outcomes on
the same days.

## 5. Notes and limitations

* The generator is 12 hours per day, with 300–450+ incidents/day at scale 1.0;
  the roster has 30 responders and 11 skills.
* The 8-day evaluation is useful for a course project but small.  The effect
  is modest and not uniform across days; no significance claim is made.
* The CSP allocator was not used for the multi-day frozen study because its
  backtracking cap made full-day runs slow and left incidents unassigned in
  preliminary smoke tests.  This choice is shared by both arms and is not a
  property of the learning component.
* Model selection stopped at 100 epochs because validation loss was still
  improving only slightly; a longer schedule is a plausible improvement, but
  it was not tried after freezing the evaluation.
* Move time is pure opportunity cost: responders are unavailable while
  travelling and no return-to-base is modelled.  The policy also ignores
  coverage loss at the origin and demand uncertainty.
