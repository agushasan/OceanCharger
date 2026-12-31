# Joint battery sizing and charger siting for electric SOVs

Code and data for

> A. Hasan, "Joint Battery Sizing and Charger Siting for Electric Service Operation Vessels in Offshore Wind Farms," *IEEE Transactions on Intelligent Transportation Systems*.

The code selects the battery capacity of an electric service operation vessel (SOV) and the turbines that host chargers, together with the daily technician drop-off and pick-up routes, under uncertain daily maintenance demand. Daily routes are solved exactly by dynamic programming. The case study is the Dogger Bank A layout.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py
```

The first run computes the path-length tables for every battery size, charger configuration and scenario day. That takes about 15-30 minutes on a laptop, and the tables are cached in `cache/`. Later runs take a few minutes. The last script compares every reproduced number with the value printed in the paper. It writes `results/paper_check.csv` and reports any mismatch.

Tested with Python 3.13, NumPy 2, SciPy 1.16, pandas 2.3, Matplotlib 3.10 and Numba 0.62.

## What reproduces what

| Paper | Script | Output in `results/` (and `figures/`) |
|---|---|---|
| Scenario pools (Sec. III-B) | `00_scenarios.py` | `scenarios_clustered.csv`, `scenarios_dispersed.csv` |
| Exact DP against enumeration (Sec. II-G) | `01_validate_dp.py` | `dp_vs_bruteforce.csv` |
| Exact solver against the earlier heuristic (Sec. II-G) | `02_heuristic_comparison.py` | `heuristic_vs_exact.csv` |
| Table II, Fig. 3a, refined grid, bound (6), full-day electricity and work-interval checks, threshold (8) (Sec. IV-A, IV-C) | `03_joint_design.py` | `table_II_joint_design.csv`, `refined_grid.csv`, `bound_6.csv`, `joint_design_checks.json` |
| Fig. 3b price map (Sec. IV-C) | `04_price_map.py` | `design_map.csv` |
| Fig. 4, daily energy (3), diesel fuel (Sec. IV-B) | `05_operations.py` | `operations_windows.csv`, `energy_20MWh.csv` |
| Fig. 5, site tests, all 95 turbines (Sec. IV-D) | `06_siting.py` | `sites_10MWh.csv`, `all95_10MWh.csv` |
| Fig. 6, single-day planning, SAA convergence (Sec. IV-E) | `07_stochastic_planning.py` | `single_day_planning.csv`, `saa_convergence.csv` |
| Table III, battery ageing, waiting in place (Sec. IV-F) | `08_robustness.py` | `table_III_sensitivity.csv`, `ageing_checks.csv`, `wait_share.csv` |
| Table IV, comparison with a diesel SOV (Sec. IV-G) | `09_diesel_comparison.py` | `table_IV_diesel.csv` |
| Fig. 1 and the example after Lemma 2 | `10_route_example.py` | `route_example.json` |
| Figs. 1-6 | `11_figures.py` | `figures/Figure1_route.png` ... `Figure6_vss.png` |
| Check against the printed values | `12_check_paper_numbers.py` | `paper_check.csv` |

The `results/` and `figures/` folders in this repository hold the output of a complete run.

## Verification

A clean run (fresh environment, empty cache) took 12 minutes. `12_check_paper_numbers.py` compares 175 printed values with the reproduced ones. 167 agree at the paper's printed precision. The other 8 are rounding differences in the paper, and the code gives the exact values:

| Item | Exact value | Printed in the paper |
|---|---|---|
| 21 minus 20 MWh, in sample (Sec. IV-A) | -0.011 MEUR/yr | 0.010 less |
| Daily discharge of the 20 MWh design (Sec. IV-A) | 12.6 MWh | 12.7 MWh (the losses, 0.019 MEUR/yr, are unchanged) |
| 20 MWh at 90% health (Sec. IV-F) | 1.944 MEUR/yr | 1.95 (sum of rounded terms) |
| 20 MWh at 75% health (Sec. IV-F) | 2.238 MEUR/yr | 2.23 |
| Bound (6) at 80% health (Sec. IV-F) | 0.739 MEUR/yr | about 0.73 |
| Table IV, 20 MWh, base case, net | -0.275 MEUR/yr | -0.28 |
| Table IV, pro-electric in-field charger | 0.425 MEUR/yr | 0.43 |
| Cost of sizing for 80% health (Sec. IV-G) | 0.165 MEUR/yr | 0.17 |

None of these changes a conclusion. The path-length tables are identical to those used for the paper. The three Table III cases whose selected battery is 25 MWh, the largest size of the primary grid (hotel 750 kW, propulsion 110 kWh/km, dispersed demand), still select 25 MWh when the grid is extended to 30 MWh (`table_III_sensitivity.csv`, rows marked "grid to 30 MWh").

## Code

```
sovdesign/
  routing.py           exact daily routing: Held-Karp segments and the subset DP (7), with empty transits
  model.py             parameters (Table I), energy model, scenario generator, daily planning cost (2)
  design.py            annual planning cost (1), design search, bound (6), diesel comparison
  layout.py            layout and the two layout variants of Table III
  study.py             shared set-up: pools, design grid, sample split, cached path lengths
  plotting.py          figure style
  legacy_heuristic.py  the earlier routing heuristic, used only for the comparison in Sec. II-G
scripts/               one script per part of the paper (table above)
data/                  turbine and substation coordinates, candidate sites, the 12-turbine day
```

Node convention: node 0 is the offshore substation and node k is turbine Tk (row k-1 of `data/turbines.csv`), as labelled in Fig. 2.

Example: evaluate one design on the evaluation days.

```python
from sovdesign import study as st, design as dz

days, Lo, n = st.pool("clustered")            # 2000 days: open-tour lengths and team counts
m = st.param(B_tot=20000.0)                   # 20 MWh, other parameters as in Table I
L = st.base_lengths(20000)                    # path lengths for all 232 configurations (cached)
total, op, feasible, dc, battery = dz.evaluate(m, L, Lo, n, st.OUT, st.KOF)
print(total[0] / 1e6)                         # substation only: 1.66 MEUR/yr
```

## Data

- `data/turbines.csv`, `data/substation.csv`: coordinates (km) of the 95 turbines and the offshore substation of the published Dogger Bank A layout, as in the [OceanCharger](https://github.com/agushasan/OceanCharger) repository.
- `data/candidates.csv`: the 21 candidate charger sites (0-based turbine rows).
- `data/tasks_single.csv`: the 12-turbine day of the earlier single-tour study (0-based turbine rows).

The scenario days are generated deterministically from fixed seeds (`sovdesign/study.py`). `00_scenarios.py` writes them to `results/` so that they can be used without running the code.

## Licence

Apache License 2.0, as for the OceanCharger repository. See `LICENSE`.
