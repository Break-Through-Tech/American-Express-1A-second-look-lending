"""Can a different model, more features or tuning beat the deployed XGBoost?

Uses the team's chronological split (train on weeks 0-73, validate on 74-91) and
reports overall, established and thin-file ROC-AUC for:
  M0  XGBoost, team parameters, 92 base features (the deployed setup)
  M1  XGBoost, team parameters, all features (base + extended + categorical)
  M2  XGBoost, tuned, all features
  M3  LightGBM, tuned, all features
  M4  rank-average ensemble of M2 and M3
  M5  separate models for thin-file and established applicants
"""
import time
import warnings

import numpy as np
import xgboost as xgb
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import TEAM_XGB, TUNED_LGBM, TUNED_XGB, load_features, segment_auc, time_split

warnings.filterwarnings("ignore")

df, BASE_FEATS, ALL_FEATS = load_features()
print(f"merged: {df.shape} | base features {len(BASE_FEATS)} | all features {len(ALL_FEATS)}")

tr, va = time_split(df)
thin_va = (va["thin_file"] == 1).values
y_va = va["target"].values
print(f"train weeks {tr['WEEK_NUM'].min()}-{tr['WEEK_NUM'].max()} ({len(tr)} rows) | "
      f"val weeks {va['WEEK_NUM'].min()}-{va['WEEK_NUM'].max()} ({len(va)} rows)\n")

results = []


def record(name, p, note=""):
    o, e, t = segment_auc(y_va, p, thin_va)
    results.append((name, o, e, t))
    print(f"{name:36s} overall={o:.4f}  established={e:.4f}  thin={t:.4f}  {note}", flush=True)
    return p


def run_xgb(feats, params, label):
    t0 = time.time()
    m = xgb.XGBClassifier(**params)
    m.fit(tr[feats], tr["target"], eval_set=[(va[feats], va["target"])], verbose=False)
    p = m.predict_proba(va[feats])[:, 1]
    return record(label, p, f"({m.best_iteration} trees, {time.time() - t0:.0f}s)")


print("=== single models (time split) ===")
run_xgb(BASE_FEATS, TEAM_XGB, "M0 XGB team params / base (92)")
run_xgb(ALL_FEATS, TEAM_XGB, "M1 XGB team params / all features")
p_xgb = run_xgb(ALL_FEATS, TUNED_XGB, "M2 XGB tuned / all features")

t0 = time.time()
lgb = LGBMClassifier(**TUNED_LGBM)
lgb.fit(tr[ALL_FEATS], tr["target"], eval_set=[(va[ALL_FEATS], va["target"])], eval_metric="auc",
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
p_lgb = lgb.predict_proba(va[ALL_FEATS])[:, 1]
record("M3 LightGBM tuned / all features", p_lgb, f"({lgb.best_iteration_} trees, {time.time() - t0:.0f}s)")

record("M4 Ensemble M2 + M3 (rank average)", (rankdata(p_xgb) + rankdata(p_lgb)) / (2 * len(p_xgb)))

print("\n=== segment models (one model per applicant group) ===")
thin_tr = (tr["thin_file"] == 1).values
p_seg = np.zeros(len(va))
for seg, mask_tr, mask_va in [("established", ~thin_tr, ~thin_va), ("thin", thin_tr, thin_va)]:
    sub_tr, sub_va = tr[mask_tr], va[mask_va]
    m = xgb.XGBClassifier(**TUNED_XGB)
    m.fit(sub_tr[ALL_FEATS], sub_tr["target"], eval_set=[(sub_va[ALL_FEATS], sub_va["target"])], verbose=False)
    p_seg[mask_va] = m.predict_proba(sub_va[ALL_FEATS])[:, 1]
    print(f"   {seg:12s} AUC={roc_auc_score(sub_va['target'], p_seg[mask_va]):.4f} "
          f"(n_train={mask_tr.sum()}, trees={m.best_iteration})")
record("M5 Segment models (thin + established)", p_seg)

print("\n==================== SUMMARY (time split) ====================")
print(f"{'model':36s} {'overall':>8s} {'establ.':>8s} {'thin':>7s}")
for name, o, e, t in results:
    print(f"{name:36s} {o:8.4f} {e:8.4f} {t:7.4f}")
best = max(results, key=lambda r: r[1])
print(f"\nBest overall AUC: {best[0]} = {best[1]:.4f} "
      f"(deployed setup M0 = {results[0][1]:.4f}, gain {best[1] - results[0][1]:+.4f})")
