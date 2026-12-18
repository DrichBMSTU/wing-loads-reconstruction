# Reconstructing wing bending moment from flight-test data

[Case study](case_study.ipynb) · [Evaluation protocol](docs/methods.md) · [Data and scaling](docs/data.md) · [Python package](wingloads/) · [Group results](study/results.json)

**CatBoost cut mean recording-level RMSE by 54.1% compared with Ridge.** At the instant of the measured peak, CatBoost underestimated the moment in all four held-out groups. The shortfall averaged **2.55%** of each group's measured maximum and reached **5.49%** in group B.

The study estimates bending moment at one left-wing section of a medium-haul, single-aisle passenger aircraft. Each estimate uses the aircraft state, control positions and their history up to that sample. About 1.27 million measured samples span 28 recording groups. Keeping each group intact prevents neighboring samples from appearing on both sides of a split.

![Boosted trees roughly halve mean group RMSE relative to Ridge. CatBoost errors at the measured peaks in groups A–D are −0.90%, −5.49%, −0.45% and −3.37% of each group's measured maximum.](study/holdout.png)

## What happens at the peak?

Timing matters. In group A, CatBoost's highest prediction exceeded the measured maximum by 0.39%. At the instant the measured moment peaked, the prediction was 0.90% too low.

| Held-out metric, mean across eligible groups | Ridge | CatBoost | Groups |
| --- | ---: | ---: | ---: |
| Full-record RMSE | 3.62% | 1.66% | 4 |
| Maneuver-window RMSE | 5.56% | 2.29% | 2 |
| Absolute error at the measured peak | 4.33% | 2.55% | 4 |
| Absolute difference between maxima | 3.22% | 2.00% | 4 |

- **Peak errors** use each group's own measured maximum. At the first sample where the measured moment reaches that maximum, we compute `100 × (prediction − measured maximum) / measured maximum`. To compare the two maxima, we substitute the highest prediction. The table averages the absolute percentages across groups.
- **RMSE** uses one common reference, the 95th percentile of the absolute measured moment across development samples. A 1.66% RMSE means 0.0166 times that reference. Neither measure indicates proximity to a structural limit.

Only two held-out groups contained qualifying maneuvers. The evidence supports retrospective analysis under the conditions studied. Operational or certification use would require independent high-load events, timing checks and uncertainty estimates.

## How the model was selected

Leave-one-group-out validation compared four models on 24 development groups. The engineered set retained 19 direct channels and added 28 interactions, backward differences, lags and trailing statistics. Examples include weight × normal load and pressure × control deflection.

| Model | RMSE with 26 direct inputs | RMSE with 47 predictors | Reduction vs. Ridge on 47 predictors |
| --- | ---: | ---: | ---: |
| Ridge | 5.74% | 4.46% | — |
| CatBoost | 2.31% | **2.06%** | 53.8% |
| XGBoost | 2.47% | 2.10% | 52.9% |
| LightGBM | 2.43% | 2.11% | 52.7% |

The three boosted models finished within 0.05 percentage points of one another. A separate grouped check gave maneuver windows 30 times the training weight. Mean absolute relative error at the measured peak fell by 1.5%, but maneuver RMSE rose by 28.7%, so the selected model kept uniform weights.

The holdout table reports fits trained in original units. We calculated the percentages after prediction. Retraining CatBoost on scaled signals gave a mean RMSE of 1.64%. The [paired experiments](docs/methods.md) document how refitting affected individual peaks.

## Reproduce the public analysis

Use Python 3.10 or 3.11 in a virtual environment at the repository root.

```bash
python -m pip install -e ".[notebook]"
python study/report.py
python -m unittest discover -s tests -v
python -m wingloads demo
python -m jupyter lab case_study.ipynb
```

- [The report script](study/report.py) regenerates the tables and figure from the published group summaries.
- The demo trains Ridge and CatBoost on synthetic signals. Its scores are independent of the aircraft results.
- The notebook walks through model selection, peak errors, scaling and the synthetic example.

The flight recordings, source identifiers, physical reference scales, measured traces and fitted models remain private. Retraining on the measured dataset requires authorized access. The [input guide](docs/data.md) describes the local data layout.
