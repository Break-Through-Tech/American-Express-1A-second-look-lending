"""Shared paths, data loading and metrics for the model-ceiling experiments.

Paths default to the repository layout used by the team notebooks:
  data/csv_files/{train,test}/   raw challenge tables
  data/train_features.parquet    92-feature table from the feature-engineering notebooks
Set FEATURES_DIR to read and write the feature parquet files somewhere else.
"""
import os
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
CSV_DIR = REPO / "data" / "csv_files"
FEATURES_DIR = Path(os.environ.get("FEATURES_DIR", REPO / "data"))

NON_FEATURES = ("case_id", "WEEK_NUM", "target")

# Parameters used by the team's deployed XGBoost model
TEAM_XGB = dict(n_estimators=2000, learning_rate=0.05, max_depth=5, eval_metric="logloss",
                early_stopping_rounds=50, n_jobs=-1, random_state=42)

# Slower, more regularized settings used to test whether tuning raises the ceiling
TUNED_XGB = dict(n_estimators=4000, learning_rate=0.02, max_depth=6, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
                 eval_metric="logloss", early_stopping_rounds=100, n_jobs=-1, random_state=42)

TUNED_LGBM = dict(n_estimators=4000, learning_rate=0.02, num_leaves=63, max_depth=-1,
                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_alpha=1.0, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1)


def read_table(name, split="train"):
    return pd.read_csv(CSV_DIR / split / f"{split}_{name}.csv")


def load_features():
    """Join the base, extended and categorical feature tables on case_id.

    Returns the merged frame and the lists of base and all feature columns.
    """
    base = pd.read_parquet(FEATURES_DIR / "train_features.parquet")
    ext = pd.read_parquet(FEATURES_DIR / "train_features_ext.parquet").drop(columns=["WEEK_NUM", "target"])
    cat = pd.read_parquet(FEATURES_DIR / "train_features_cat.parquet").drop(columns=["WEEK_NUM", "target"])
    df = base.merge(ext, on="case_id", how="left").merge(cat, on="case_id", how="left")

    base_feats = [c for c in base.columns if c not in NON_FEATURES]
    ext_feats = [c for c in ext.columns if c != "case_id"]
    cat_feats = [c for c in cat.columns if c != "case_id"]
    return df, base_feats, base_feats + ext_feats + cat_feats


def time_split(df, quantile=0.80):
    """Train on the earliest 80% of weeks and validate on the rest (the team's protocol)."""
    cutoff = df["WEEK_NUM"].quantile(quantile)
    return df[df["WEEK_NUM"] <= cutoff], df[df["WEEK_NUM"] > cutoff]


def segment_auc(y, p, thin):
    """Overall, established-applicant and thin-file ROC-AUC."""
    return (roc_auc_score(y, p),
            roc_auc_score(y[~thin], p[~thin]),
            roc_auc_score(y[thin], p[thin]))


def drop_constant(feat):
    """Drop feature columns with at most one distinct non-missing value."""
    cols = [c for c in feat.columns if c not in NON_FEATURES]
    nunique = feat[cols].nunique(dropna=True)
    drop = [c for c in cols if nunique[c] <= 1]
    return feat.drop(columns=drop), drop
