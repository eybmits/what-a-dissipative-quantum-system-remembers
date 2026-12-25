# Records

`results.tar.gz` holds the raw records behind the figures and the numerical results of the paper. Unpack it at the repository root:

```bash
tar -xzf data/results.tar.gz     # creates results/, 13 MB
```

Each folder in `results/` belongs to one script in `experiments/`, listed in the [main README](../README.md#code). A file with the
ending `.jsonl` holds one record per line, with the settings and the results of one reservoir:

```python
import json
records = [json.loads(line) for line in open("results/amplitude_map/map.jsonl")]
```

## Decay channels (`design`)

| Name in the records | Name in the paper |
|---|---|
| `separate` | independent decay |
| `shared` | collective decay with equal phases |
| `signed` | collective decay with opposite phases |
| `groups` | two groups |
| `pair` | two-body loss |
| `exchange` | incoherent hopping |
| `gainloss` | gain and loss |
| `dephasing` | dephasing |

## Frequent fields

| Field | Meaning |
|---|---|
| `seed` | the reservoir: it fixes the couplings and the input sequence |
| `gamma` | loss rate |
| `eta` | input amplitude |
| `rule` | `fixed` is the amplitude 1. `gentle`, `gentle_weak` and `gentle_strong` are the scaled amplitude |
| `memory`, `exact` | capacity with exact expectation values, as a sum or as a list over the delays 1, 2, ... |
| `shots_1000000` | capacity with this number of shots per measurement setting and step |
| `t_mem`, `s`, `mean_order` | memory lifetime, mixing fraction and mean number of combined inputs (Theorem 1) |
| `rates` | decay rates of the slow modes |

With the rewinding protocol (`replay_shots.jsonl`, `budget_replay.jsonl`), `memory` lists the capacities for the numbers of shots in
`shots`. The description at the top of each script explains its other fields.
