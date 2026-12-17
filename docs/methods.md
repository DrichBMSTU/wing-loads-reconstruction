# How the errors were measured

[Overview](../README.md) · [Case study](../case_study.ipynb) · [Data contract](data.md)

## Engineering question

A load survey may include far more aircraft-state channels than structural measurements. This study asks how accurately a regressor can reconstruct the bending moment at one section of the left wing from those other channels. It estimates the response at sample $t$. Forecasting, fatigue-life prediction and extrapolation to limit loads are outside the study.

An entire recording group stays on one side of each split. A group can contain more than one recording, so the count of groups should not be read as a count of independent aircraft or even individual sorties.

## Which results come from measurements?

All reported aircraft errors come from real synchronized flight-test data. We publish only dimensionless summaries. The generated examples exercise the software and are excluded from the experiment tables.

| Evidence | Source and calculation |
| --- | --- |
| Four-model validation | Previously computed out-of-fold summaries across the 24 development groups, divided by the common moment reference |
| Primary holdout | Selected CatBoost configuration refitted in original units and checked against archived group scores, plus a new Ridge fit on the same features |
| Normalization check | Refit both models on scaled channels using the same ordered observations, feature definitions and settings |
| Portable refit | Run the public pipeline on private, pseudonymized dimensionless arrays |

The four reserved groups were excluded from fitting and hyperparameter search. The original analysis included descriptive checks across all groups, and the same holdout has been examined several times. A prospective evaluation requires independent flights.

### Which archived output was used?

Two archived notebooks contained the same visible training code but different saved holdout outputs. The run with **1.660%** mean RMSE is used for the primary comparison. The development criterion had selected refined split borders, and a fresh fit with that specification reproduced the four group scores and peak errors to the precision of the saved table.

A separate recorded result of **1.641%** could not be reproduced with either the selected or the standard border setting. The standard setting gave 1.719%. The alternate run's configuration remains unresolved. Both figures are listed under `archive_check` in [results.json](../study/results.json) for traceability. The holdout was not used to select the model.

## Common reference and averaging

For the development set $D$, define

$$
M_\mathrm{ref}=P_{95}\left(\{|M_i|: i\in D\}\right), \qquad
m_t=M_t/M_\mathrm{ref}, \qquad e_t=\hat m_t-m_t.
$$

One fixed, positive scale preserves the sign of the moment and the relative magnitudes across records. It avoids dividing by a local value near zero. The CLI reports fractions of this reference. The tables and figure report $100 e$ or the corresponding absolute or RMS statistic. A value of 1% means 0.01 times the reference moment. The reference is a descriptive scale with no structural-limit interpretation.

- **Record RMSE** is $\sqrt{\operatorname{mean}_t e_t^2}$ within a group.
- **Maneuver RMSE** uses the same formula on samples within eight ticks of any $|n-1|>0.5$, where $n$ denotes normal load factor. Intersecting windows are merged. A group without qualifying samples has a missing maneuver score.
- **Error at the measured peak** is $\hat m_{t^*}-m_{t^*}$, where $t^*$ is the first occurrence of the largest signed measured moment.
- **Difference between maxima** is $\max_t\hat m_t-\max_t m_t$. It can be small even if the two peaks occur at different times.

For the holdout, RMSE is computed separately for each eligible group and then averaged. The two peak errors are made absolute before averaging. The sign is retained in the group-level figure. Negative minima, cycle counts and event timing errors would require additional metrics.

## What changes when the data are scaled?

For a fixed prediction, $\mathrm{RMSE}(M/M_\mathrm{ref}, \hat M/M_\mathrm{ref}) = \mathrm{RMSE}(M,\hat M)/M_\mathrm{ref}$. This identity also holds for the absolute peak metrics. It changes the unit while preserving all relative reductions and the sign of each error.

We separately tested **training again** after dividing the real signals by channel-specific references. See [the conversion procedure](data.md#dimensionless-data-derived-from-real-recordings). All entries in this table are percentages of the same reference moment. Scores are equally weighted over eligible recording groups.

| CatBoost evaluation | Record RMSE | Maneuver RMSE | MAE at peak | MAE of maxima |
| --- | ---: | ---: | ---: | ---: |
| Original-unit fit, errors converted afterward | 1.660 | 2.288 | 3.694 | 2.932 |
| Same settings, scaled inputs and target before fitting | 1.644 | 2.206 | 3.568 | 2.192 |
| Portable refit on the private export | 1.584 | 2.491 | 3.670 | 2.256 |

The first two runs used the same ordering of groups and predictors, the same sample intervals, the original zero replacement for one invalid incidence interval and double precision during feature generation. Both used the same seed and full-precision hyperparameters. Normal load retained its unity reference. The other signals and the target used a single development scale per channel. Absolute temperature was used for the scaled input.

Refitting after scaling changed mean CatBoost RMSE by **−0.96% relative** and mean absolute error at measured peaks by **−3.4% relative**. Ridge gave the same reported scores before and after the paired transformation. Scaling a fixed prediction cannot cause these changes. A fresh tree fit can change numerical split decisions. The paired test does not identify a particular split as the cause.

The portable implementation reads single-precision arrays sorted by pseudonym, moves several lag and rolling columns, uses per-sample differences, masks the invalid interval for training-mean imputation and rounds three CatBoost parameters. These changes were made together. Their individual effects cannot be separated from that run. It is included to document what `python -m wingloads evaluate` measures. Its lower record RMSE coincides with a higher maneuver RMSE. The example code and the measured scores serve different purposes.

## Inputs and leakage controls

The direct benchmark uses 26 synchronized channels. The engineered specification retains 19 of these directly and adds 28 derived predictors. Both additions and removals are part of the comparison.

| Family | Count | Examples |
| --- | ---: | --- |
| High-load flag and interactions | 10 | Current load threshold, weight × normal load, pressure × angle of attack, pressure × control deflection |
| Backward rates | 3 | Incidence, normal load and left aileron change per sample over two ticks |
| Lagged values | 7 | Normal load four samples earlier, elevator position one sample earlier |
| Four-tick changes | 2 | Incidence and normal load |
| Trailing statistics | 6 | Mean and standard deviation of past normal load, mean spoiler position |

The products are proxies for loading mechanisms. Their coefficients are learned from data. This model does not solve spanwise load equilibrium.

Histories stop at the record boundary and reset at gaps. A trailing statistic excludes the current sample. The instantaneous high-load flag may enter the model. The **centered** maneuver mask looks ahead and is reserved for retrospective scoring and optional loss weighting. Target, sample index, group name and centered mask never enter the design matrix.

Feature histories are computed independently for each group. Imputation and the Ridge standardizer are fitted on each training fold. Common unit conversions are frozen before fitting. [Tests](../tests/) perturb future observations, duplicate groups, introduce gaps and exercise delayed peaks.

## Development evidence

### Leave-one-group-out comparison

Cells give mean group RMSE in percent of the common moment reference. The last column changes only the training weight inside maneuver windows. The [summary file](../study/results.json) also contains the population standard deviation across folds.

| Model | 26 direct inputs | 47 engineered inputs | 47 inputs and 30× weights |
| --- | ---: | ---: | ---: |
| Ridge | 5.739 | 4.462 | 4.567 |
| CatBoost | 2.310 | **2.060** | 2.244 |
| LightGBM | 2.430 | 2.109 | 2.186 |
| XGBoost | 2.475 | 2.100 | 2.572 |

Across the three tree ensembles, the reduction versus Ridge on the same 47 features was 52.7–53.8%. CatBoost improved by 10.8% relative to its own direct-input baseline. Its lead over the other boosted models was small compared with the fold-to-fold spread. No statistical superiority is claimed.

### Training weights

In a paired three-fold group comparison, 16 of 24 development groups contained maneuvers. Switching from uniform to 30× weights changed mean group RMSE from 2.28% to 2.47% and maneuver RMSE from 7.45% to 9.59%. Peak MAE improved from 10.51% to 10.10%. The broader deterioration favored uniform weights.

### Split resolution

The original Optuna search used twelve grouped folds and minimized the mean of two **pooled** out-of-fold RMSE values, one for all samples and one for maneuver samples. Longer groups therefore contributed more to that objective. The selected candidate was also compared with the same model using standard feature borders.

| Metric | Standard borders | Refined borders |
| --- | ---: | ---: |
| Pooled full-record RMSE | 1.87% | 1.85% |
| Pooled maneuver RMSE | 4.73% | 4.19% |
| Mean absolute error at measured peaks | 7.54% | 6.60% |

The refined model allocates 512 candidate borders to each of two inputs, normal load and weight × normal load, using `UniformAndQuantiles`. Other channels keep CatBoost defaults. The paired runs used 1,100 iterations, depth 6, seed 42, learning rate 0.14390351695792195, L2 regularization 5.117785049296641 and random strength 1.187453451099675. The portable comparison in [models.py](../wingloads/models.py) uses six decimal places for these three continuous parameters and does not repeat the search.

## Limits of the evidence

Gradient boosting is a strong candidate for reconstructing the full time history within the tested conditions. The selected CatBoost configuration reached a mean holdout RMSE of 1.66% of the reference moment, yet its largest shortfall at a measured peak reached 8.28%. Only two of four groups contributed to maneuver RMSE. Correlated observations within these groups cannot substitute for independent test flights.

Useful follow-up work would include checking timing alignment and transducer uncertainty, stratifying by flight condition, collecting independent high-load events, testing negative extrema and measuring event-local time offsets. The results do not establish conservative predictions or suitability for aircraft operation or certification.
