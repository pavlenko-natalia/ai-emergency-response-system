# Emergency Response AI Decision Support

AI decision-support system for post-storm emergency dispatch: assign
responders to incidents and route them through a city graph with uncertain
road conditions. Course project for the Artificial Intelligence practicum.

## What it does

Given a scenario (city graph, responders, incidents, road reports, traffic
history, probability tables), the system produces a **feasible** plan that
assigns responders to incidents and routes them to the incident location
while respecting capability, availability, and deadline constraints.

Four AI techniques, all implemented from scratch (standard library only):

| Concept | Where | Method |
|---|---|---|
| Search | `src/planning/routing.py` | Uniform-Cost Search and A* (Euclidean/max-speed heuristic) |
| Bayesian reasoning | `src/inference/bayes.py` | P(RoadStatus \| Weather, Reports) in log-space |
| Hidden Markov Model | `src/inference/hmm.py` | Batch forward pass over traffic observations |
| Constraint-based allocation | `src/planning/allocation.py` | CSP/COP with MRV, LCV, branch-and-bound, soft deadlines |

Plus an independent plan validator (`src/validation/plan_validator.py`) and
a greedy baseline for comparison.

## Requirements

- Python **3.10+**
- Standard library only for the system
- `pytest` for tests

## Run

```bash
python run.py --scenario <scenario_dir> --out <out_dir>
```

Example:

```bash
python run.py --scenario scenarios/Scenario_nr --out out/
```

Flags:

| Flag | Default | Description |
|---|---|---|
| `--scenario <dir>` | required | Scenario directory (must contain the 7 input files) |
| `--out <dir>` | required | Output directory; created if missing |
| `--allocator {csp,greedy}` | `csp` | Allocation strategy |
| `--horizon <seconds>` | ∞ | Freeze the plan at this simulation time |
| `--verbose` | off | Enable DEBUG logging |

Exit codes: `0` success, `1` plan has hard violations (files still written),
`2` data error, `3` unexpected error.

## Output files

Every run writes three files to `<out_dir>`:

- **`plan.json`** — list of assignments, each with `responder_id`,
  `incident_id`, `route` (list of node ids), and `start_time` (seconds).
- **`statistics.txt`** — summary: incidents handled, responders used,
  average response time, deadline percentages. The details block documents
  the three deadline denominators (completed-only, revealed-within-horizon,
  all-incidents), the treatment of unhandled and never-revealed incidents,
  and the time unit (seconds).
- **`timeline.txt`** — chronological audit log: every `INCIDENT_REVEALED`,
  `ASSIGN`, `COMMIT`, `RESPONDER_FREE`, and `UNASSIGNED` event with
  timestamps. Useful for understanding why the planner made each decision.

## Project structure

```
run.py                       entry point
src/
├── config.py                constants (multipliers, thresholds, weights)
├── domain/                  typed entities, directed graph, scenario container
├── io/                      loaders (7 input files) + writers (3 output files)
├── inference/               Bayes (road status) + HMM (traffic)
├── planning/                cost model, routing, schedule, allocation
├── simulation/              event-driven online planning engine
└── validation/              independent plan validator
tests/
├── unit/                    per-module unit tests
└── integration/             end-to-end tests via run.py
scenarios/                   provided evaluation scenarios
```

## Testing

```bash
pytest -q                             # full suite (374 tests)
pytest tests/unit/ -q                 # unit tests only
pytest tests/integration/ -q          # end-to-end tests only
```
