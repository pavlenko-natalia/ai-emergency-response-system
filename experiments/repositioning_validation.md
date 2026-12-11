# Repositioning threshold tuning (validation days)

- Split: validation, days 0..23
- Seed: 42, horizon: 43200 s, allocator: greedy

| config | deadline % (completed) | deadline % (released) | avg response s | multi-skill % | moves | move time s |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 51.4 | 50.3 | 1699.2 | 97.8 | 0 | 0 |
| conservative | 52.1 | 51.1 | 1677.0 | 98.0 | 1289 | 435310 |
| conservative_light | 52.3 | 51.3 | 1662.3 | 97.9 | 1726 | 610274 |
| conservative_heavy | 51.7 | 50.8 | 1684.1 | 98.1 | 687 | 217710 |
| conservative_fast | 52.2 | 51.1 | 1679.5 | 97.9 | 1335 | 452653 |
| very_conservative | 51.9 | 50.8 | 1681.9 | 97.9 | 590 | 208963 |
| conservative_low_gain | 52.4 | 51.4 | 1668.6 | 98.0 | 1598 | 534889 |

**Best by deadline-% then response time:** `validation:conservative_low_gain` (52.4% completed).

All percentages aggregate raw counts over days; they are not averages of daily percentages.
