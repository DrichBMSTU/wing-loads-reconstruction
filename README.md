# Reconstructing wing bending moment from flight-test data

[Case study](case_study.ipynb) · [Evaluation protocol](docs/methods.md) · [Data and scaling](docs/data.md) · [Python package](wingloads/) · [Group results](study/results.json)

**CatBoost cut mean recording-level RMSE by 54.1% compared with Ridge. It also underestimated the bending moment at every measured peak in the four held-out groups.** These two results answer different questions about the same reconstruction.

The study estimates bending moment at one left-wing section of a medium-haul, single-aisle passenger aircraft. Each estimate uses the aircraft state, control positions and their history up to that sample. About 1.27 million measured samples span 28 recording groups. Keeping each group intact prevents neighboring samples from appearing on both sides of a split.

![Mean RMSE on 24 development groups and signed CatBoost peak errors in four held-out groups. All four estimates at the measured peaks fall below the observations.](study/holdout.png)

## What happens at the peak?

In group A, CatBoost's maximum exceeded the measured maximum by 0.44% of the reference moment. At the instant of the measured peak, its estimate was 1.01% too low on that same scale. Looking only at the two maxima would reverse the sign of the error.

| Held-out metric, mean across eligible groups | Ridge | CatBoost | Groups |
| --- | ---: | ---: | ---: |
| Full-record RMSE | 3.62% | 1.66% | 4 |
| Maneuver-window RMSE | 5.56% | 2.29% | 2 |
| Absolute error at the measured peak | 6.04% | 3.69% | 4 |
| Absolute difference between maxima | 4.47% | 2.93% | 4 |

All percentages use one reference moment, the 95th percentile of the absolute measured moment across the 24 development groups. For example, 1.66% means an RMSE of 0.0166 times that reference. This scale carries no information about proximity to a structural limit.

The largest peak underestimate was 8.28% of the reference moment. Only two held-out groups contained qualifying maneuvers. The evidence supports retrospective analysis under the conditions studied. Operational or certification use would require independent high-load events, timing checks and uncertainty estimates.

## How the model was selected

Leave-one-group-out validation compared four models on 24 development groups. The engineered set retained 19 direct channels and added 28 interactions, backward differences, lags and trailing statistics. Examples include weight × normal load and pressure × control deflection.

| Model | RMSE with 26 direct inputs | RMSE with 47 predictors | Reduction vs. Ridge on 47 predictors |
| --- | ---: | ---: | ---: |
| Ridge | 5.74% | 4.46% | — |
| CatBoost | 2.31% | **2.06%** | 53.8% |
| XGBoost | 2.47% | 2.10% | 52.9% |
| LightGBM | 2.43% | 2.11% | 52.7% |

The three boosted models finished within 0.05 percentage points of one another. A separate grouped check gave maneuver windows 30 times the training weight. Peak MAE fell by 3.9%, but maneuver RMSE rose by 28.7%, so the selected model kept uniform weights.

The holdout table reports fits trained in original units and converted to the common scale. Retraining CatBoost on scaled signals gave a mean RMSE of 1.64%. The [paired experiments](docs/methods.md) document how refitting affected individual peaks.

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
