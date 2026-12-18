# Running the pipeline on local data

[Overview](../README.md) · [Methods](methods.md) · [Reader](../wingloads/data.py) · [Feature definitions](../wingloads/features.py)

The [notebook](../case_study.ipynb) and `python -m wingloads demo` require no flight files. The following interface is for authorized local analysis. Keep all measurements, lookup tables, unit conversions, model files and sample-level outputs outside the checkout. Even dimensionless signals may reveal a recognizable sequence of events.

## Organization

Place one NumPy archive per independent recording group in a separate directory. The two partitions must use disjoint group names. The labels here are arbitrary.

```text
local-dataset/
  development/
    alpha.npz
    bravo.npz
    ...
  holdout/
    charlie.npz
    ...
```

An archive contains equally long, one-dimensional numeric arrays in sample order. Its filename stem supplies a group ID that is excluded from training. `np.load` runs with `allow_pickle=False`. Do not combine independent groups in one file or split one recording across folds.

Use a uniform sampling grid and align channels before building features. The optional integer `sample` array must increase strictly and mark skipped ticks with gaps. Without it, consecutive rows are treated as adjacent ticks. A gap resets lagged features, rolling windows and maneuver masks. Ensure consistent cadence across records because all window lengths are specified in samples.

## Channel schema

| Arrays | Interpretation |
| --- | --- |
| `moment` | Measured bending moment at a single left-wing section, divided by the development reference |
| `normal_load` | Normal load factor with unity as the nominal reference |
| `axial_load`, `side_load` | Longitudinal and lateral load channels |
| `weight`, `fuel` | Gross weight and fuel quantity indices |
| `altitude`, `airspeed`, `mach`, `temperature` | Air data and ambient temperature indices |
| `dynamic_pressure` | Dynamic pressure proxy derived before normalization |
| `alpha`, `sideslip`, `bank` | Angle of attack, sideslip and bank indices |
| `roll_rate`, `pitch_rate`, `yaw_rate` | Body angular rates |
| `slat`, `flap`, `stabilizer` | High-lift configuration and stabilizer setting |
| `aileron_l`, `aileron_r`, `spoiler_r` | Left and right aileron and right spoiler deflections |
| `elevator_l`, `elevator_r`, `rudder`, `roll_command` | Elevator, rudder and pilot roll inputs |

The target and normal load must be finite. Each group needs a positive measured maximum for relative peak scoring. Mark isolated missing values of other predictors with `NaN`. The pipeline fits a mean imputer on the training groups. Infinite values are rejected.

## Dimensionless data derived from real recordings

The private dataset consists of the actual measured signals expressed on a common scale. There is no per-flight fitting, synthetic replacement of the recordings, centering or clipping. The public [conversion functions](../wingloads/scaling.py) accept aligned frames with the generic names above. Compute all references once using the development partition only. Keep them private.

```python
from wingloads.scaling import fit_scales, nondimensionalize

# Inputs already use absolute temperature and a unity-based normal load factor.
refs = fit_scales(development_frames)
development_scaled = [nondimensionalize(frame, refs) for frame in development_frames]
holdout_scaled = [nondimensionalize(frame, refs) for frame in holdout_frames]
```

An independent check against the private export matched all 27 channel references and every stored value after conversion to the export precision. These operations apply to the portable dataset. For the primary analysis we fit in original units and calculate the percentages after prediction.

## Private preparation for the portable implementation

1. Check for duplicate or unordered timestamps, join synchronous signal sources on common timestamps and remove the initial stationary segment.
2. Form a gross-weight proxy from the assigned zero-fuel value and fuel channel. Estimate dynamic pressure from Mach number and an altitude-based standard-atmosphere pressure approximation. Treat it as a proxy for the study conditions. Use absolute temperature before scaling.
3. Mask a documented invalid interval in the incidence signal. Keep one group together even where the recording contains more than one segment.
4. Freeze the group split. For each channel except normal load, divide by the development-set 95th percentile of its absolute values. Use the maximum absolute development value if that percentile is zero. Keep the existing dimensionless normal load factor for event detection. No per-flight rescaling or clipping is applied. Values above one are expected.
5. Assign unrelated group codes, remove absolute time and write dimensionless arrays locally. The private preparation step is specific to the source files and is excluded from this repository.

One development reference preserves the relative magnitudes of different recordings during training. Each group's measured maximum enters **only after prediction**, as the denominator of its two peak errors. Dividing measurements and predictions by the same positive constant leaves these ratios unchanged.

## Commands

From the checkout, replace the example path with a compatible local directory.

```bash
python -m wingloads evaluate ../local-dataset
```

This fits Ridge and CatBoost using the portable implementation. Its output corresponds to the **portable refit** row in the [comparison of runs](methods.md#what-changes-when-the-data-are-scaled). Multiply error fractions by 100 for percentages. RMSE uses the development reference. Both `peak_mae` and `max_mae` average absolute errors after division by each group's measured maximum. The optional experiments below use only the development directory.

```bash
python -m pip install -e ".[benchmark]"
python -m wingloads compare ../local-dataset --folds 3
python -m wingloads compare ../local-dataset
python -m wingloads borders ../local-dataset
```

The first comparison uses three grouped folds. Omitting `--folds` requests leave-one-group-out validation, which can take hours on a large dataset. The border check needs at least twelve development groups. Each command prints summary metrics and saves no fitted model or sample-level output.

The local evaluations used Python 3.10, NumPy 1.23.5, pandas 2.3.3, scikit-learn 1.6.1 and CatBoost 1.2.10 on CPU. Differences in package versions, ordering and numerical precision can affect fitted trees.
