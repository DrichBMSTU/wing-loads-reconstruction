# Reconstructing wing bending moment from flight-test data

**How much does gradient boosting improve load reconstruction, and does it capture the peaks?** This study estimates bending moment at one left-wing section of a medium-haul, single-aisle passenger aircraft. Each estimate uses the aircraft state, control positions and their history up to that sample.

**The evidence comes from real flight tests.** About 1.27 million measured samples span 28 recording groups. We use 24 groups for development and hold out four for testing. The recordings remain private.

[Case study](case_study.ipynb) · [Evaluation method](docs/methods.md) · [Scaling and data](docs/data.md) · [Python implementation](wingloads/)

![Boosted trees roughly halve mean group RMSE relative to Ridge. CatBoost errors at the measured peaks in groups A–D are −0.90%, −5.49%, −0.45% and −3.37% of each group's measured maximum.](study/holdout.png)

## Where boosting helps

In leave-one-group-out validation, **CatBoost, XGBoost and LightGBM reduced mean group RMSE by 52.7–53.8% relative to Ridge** with the same 47 predictors. The three boosted models scored within 0.05 percentage points of each other. The evidence for using boosted trees is stronger than the evidence for choosing a particular library.

| Model | 26 direct inputs | 47 predictors including interactions and history | Reduction vs Ridge on 47 predictors |
| --- | ---: | ---: | ---: |
| Ridge | 5.74% | 4.46% | — |
| CatBoost | 2.31% | **2.06%** | 53.8% |
| XGBoost | 2.47% | 2.10% | 52.9% |
| LightGBM | 2.43% | 2.11% | 52.7% |

The engineered inputs include weight × normal load, pressure × control deflection, backward differences and trailing statistics. Switching feature sets lowered CatBoost's validation RMSE by 10.8%. In a separate grouped check, increasing training weights in maneuver windows reduced mean absolute relative error at the measured peak by 1.5% but increased maneuver RMSE by 28.7%. The final model kept uniform weights.

## Where peak loads need separate checks

On the four held-out groups, CatBoost reduced mean full-record RMSE by **54.1%** versus Ridge on the same inputs. At the instant of the measured peak, CatBoost underestimated the moment in every group. The shortfall averaged **2.55%** of each group's measured maximum and reached **5.49%** in group B.

Timing matters. In group A, CatBoost's highest prediction exceeded the measured maximum by 0.39%. At the instant the measured moment peaked, the prediction was 0.90% too low.

| Equal-group mean | Ridge | CatBoost | Eligible groups |
| --- | ---: | ---: | ---: |
| Full-record RMSE | 3.62% | 1.66% | 4 |
| Maneuver-window RMSE | 5.56% | 2.29% | 2 |
| Absolute error at the measured peak | 4.33% | 2.55% | 4 |
| Absolute difference between maxima | 3.22% | 2.00% | 4 |

These results support gradient boosting for **retrospective reconstruction within the conditions studied**. Only two groups contained qualifying maneuvers. Independent high-load events, timing checks and uncertainty estimates are needed before relying on predicted extremes. No operational or certification use is established.

## What the percentages mean

- **Peak errors** use each group's own measured maximum. At the first sample where the measured moment reaches that maximum, we compute `100 × (prediction − measured maximum) / measured maximum`. To compare the two maxima, we substitute the highest prediction. The table averages the absolute percentages across groups.
- **RMSE** uses one common reference, the 95th percentile of the absolute measured moment across development samples. A 1.66% RMSE means 0.0166 times that reference. Neither measure indicates proximity to a structural limit.

The headline results express the original-unit fits in dimensionless form. The selected CatBoost run was reproduced from its recorded settings. A separate experiment scaled the actual channels **before retraining**. Its mean CatBoost RMSE was 1.64%. [Methods and paired runs](docs/methods.md) explain the distinction and the separate portable implementation.

## Reproduce the analysis

From the repository root in a Python 3.10 or 3.11 virtual environment, run

```bash
python -m pip install -e .
python study/report.py
python -m unittest discover -s tests -v
python -m wingloads demo
```

The report regenerates the figure and tables from [normalized group summaries](study/results.json). The demo trains two small models on **synthetic signals** so readers can exercise the pipeline without private data. No demo score enters the flight-test results.

```bash
python -m pip install -e ".[notebook]"
python -m jupyter lab case_study.ipynb
```

The repository excludes recordings, source identifiers, dimensional scales, measured traces and trained models. Independent retraining on the measured dataset requires authorized access. The [input guide](docs/data.md) describes the local interface.
