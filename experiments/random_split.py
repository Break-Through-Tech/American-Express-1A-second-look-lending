"""Same models on a random 80/20 split instead of the chronological one.

A random split mixes all 92 labelled weeks into both train and validation, so
the model never has to predict a later period. Comparing this with
time_split_models.py shows how much of a higher score comes from the split alone.
"""
import time
import warnings

import xgboost as xgb
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.model_selection import train_test_split

from common import TEAM_XGB, TUNED_LGBM, TUNED_XGB, load_features, segment_auc

warnings.filterwarnings("ignore")

df, BASE_FEATS, ALL_FEATS = load_features()

tr, va = train_test_split(df, test_size=0.20, random_state=42, stratify=df["target"])
thin_va = (va["thin_file"] == 1).values
y_va = va["target"].values
print(f"RANDOM split | train {len(tr)}  val {len(va)}  thin-share(val) {thin_va.mean():.3f}")
print(f"val weeks span: {va['WEEK_NUM'].min()}-{va['WEEK_NUM'].max()} (same weeks as train)\n")


def record(name, p, note=""):
    o, e, t = segment_auc(y_va, p, thin_va)
    print(f"{name:36s} overall={o:.4f}  established={e:.4f}  thin={t:.4f}  {note}", flush=True)


def run_xgb(feats, params, label):
    t0 = time.time()
    m = xgb.XGBClassifier(**params)
    m.fit(tr[feats], tr["target"], eval_set=[(va[feats], va["target"])], verbose=False)
    record(label, m.predict_proba(va[feats])[:, 1], f"({m.best_iteration} trees, {time.time() - t0:.0f}s)")


print("=== RANDOM split results ===")
run_xgb(BASE_FEATS, TEAM_XGB, "R0 XGB team params / base (92)")
run_xgb(ALL_FEATS, TUNED_XGB, "R2 XGB tuned / all features")

t0 = time.time()
lgb = LGBMClassifier(**TUNED_LGBM)
lgb.fit(tr[ALL_FEATS], tr["target"], eval_set=[(va[ALL_FEATS], va["target"])], eval_metric="auc",
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
record("R3 LightGBM tuned / all features", lgb.predict_proba(va[ALL_FEATS])[:, 1],
       f"({lgb.best_iteration_} trees, {time.time() - t0:.0f}s)")
