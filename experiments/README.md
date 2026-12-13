# Model-ceiling experiments

Our Challenge Advisor suggested that an AUC of 0.80 to 0.85 should be reachable, while every team model scored about 0.77.
These experiments test whether more features, tuning, a different model family or separate models per applicant group
can close that gap, and whether the validation setup explains it.

**Short answer:** no model or feature set moved validation AUC by more than 0.001. The ceiling comes from the data and the
chronological split, not from the choice of model. Every higher number we found came from a random split or from leaking
time information into the features.

## Results

### Time split (train weeks 0–73, validate weeks 74–91): the team's protocol

| Experiment | Overall AUC | Established | Thin-file |
| --- | ---: | ---: | ---: |
| M0 XGBoost, team parameters, 92 base features (deployed setup) | 0.7690 | 0.7954 | 0.7111 |
| M1 XGBoost, team parameters, all 188 features | 0.7694 | 0.7955 | 0.7114 |
| M2 XGBoost, tuned, all features | 0.7694 | 0.7955 | 0.7113 |
| M3 LightGBM, tuned, all features | 0.7694 | 0.7957 | 0.7110 |
| M4 Ensemble of M2 and M3 (rank average) | 0.7695 | 0.7957 | 0.7113 |
| M5 Separate models for thin-file and established applicants | **0.7696** | 0.7957 | 0.7103 |

The best result is 0.0006 above the deployed setup. Doubling the feature count (188 vs 92) and slower, regularized
tuning made no practical difference.

### Random 80/20 split: why higher scores can be misleading

| Experiment | Overall AUC | Established | Thin-file |
| --- | ---: | ---: | ---: |
| R0 XGBoost, team parameters, 92 base features | 0.7779 | 0.7954 | 0.7154 |
| R2 XGBoost, tuned, all features | 0.7783 | 0.7954 | 0.7170 |
| R3 LightGBM, tuned, all features | 0.7784 | 0.7957 | 0.7167 |

The same model scores about 0.009 higher on a random split. Established AUC is unchanged (0.7954 on both splits): all of
the difference comes from thin-file applicants, whose default rate drifts from about 32% to 19% across the weeks. A random
split lets the model see the same weeks it is tested on, so it never has to predict that drift. This is why the team
validates on later weeks.

### Leakage probe: adding time columns as features (random split)

| Features | Overall AUC | Established | Thin-file |
| --- | ---: | ---: | ---: |
| All features + `WEEK_NUM`, `MONTH`, decision date | 0.7800 | 0.7954 | 0.7236 |
| All features, no time columns | 0.7784 | 0.7955 | 0.7171 |

Time columns raise the score again, and again only for thin-file applicants. They describe *when* someone applied, not who
they are, and a new applicant always arrives in a week the model has never seen. So this gain would not hold up in use.
It confirms that the deployed model correctly excludes them.

## Feature sets

| Set | Columns | Built by |
| --- | ---: | --- |
| Base | 92 | Team feature-engineering notebooks (`data/train_features.parquet`) |
| Extended | +69 after dropping constants | `build_extended.py`: every numeric column from every table; depth tables aggregated with mean, std, min, max, sum, last and a row count |
| Categorical | +27 after dropping constants | `build_cat.py`: full one-hot education, marital status and housing type; prior-application status counts and shares; days since last prior approval; tax-registry employer counts |

92 + 69 + 27 = 188 features in the "all features" runs.

## How to run

Requires the challenge CSVs in `data/csv_files/` and the 92-feature table at `data/train_features.parquet`
(see the team notebooks). From this folder:

```bash
pip install pandas pyarrow scikit-learn scipy xgboost lightgbm
python build_extended.py      # writes data/train_features_ext.parquet
python build_cat.py           # writes data/train_features_cat.parquet
python time_split_models.py   # about 3 minutes on a 14-core laptop
python random_split.py
python leak_probe.py
```

Set `FEATURES_DIR` to read and write the parquet files somewhere other than `data/`.
Outputs from the runs above are saved in [`results/`](results/).

## Files

| File | Purpose |
| --- | --- |
| `common.py` | Paths, data loading, the team's time split, segment AUC and model parameters |
| `build_extended.py` | Builds the extended feature set |
| `build_cat.py` | Builds the categorical and recency feature set |
| `time_split_models.py` | M0 to M5 on the chronological split |
| `random_split.py` | R0 to R3 on a random split |
| `leak_probe.py` | Effect of adding time columns as features |
| `results/` | Logged output of each script |

See also [`notebooks/shap_explainability.ipynb`](../notebooks/shap_explainability.ipynb), which explains the deployed model's
predictions with SHAP.
