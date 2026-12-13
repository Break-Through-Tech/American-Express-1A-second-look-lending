"""Leakage check: what happens if time columns are used as features?

Default rates drift over the weeks, so WEEK_NUM, MONTH and the decision date
carry information about the label. On a random split they raise the score,
but none of them describe the applicant, and new applicants always arrive in
weeks the model has never seen. This shows how much a higher score could come
from leakage instead of real signal.
"""
import warnings

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from common import TEAM_XGB, load_features, read_table, segment_auc

warnings.filterwarnings("ignore")

df, _, _ = load_features()

raw = read_table("base")[["case_id", "MONTH", "date_decision"]]
raw["decision_ord"] = pd.to_datetime(raw["date_decision"], errors="coerce").map(pd.Timestamp.toordinal)
df = df.merge(raw[["case_id", "MONTH", "decision_ord"]], on="case_id", how="left")

TIME_FEATS = ["WEEK_NUM", "MONTH", "decision_ord"]
FEATS = [c for c in df.columns if c not in ("case_id", "target")]  # includes the time columns
print("time columns added as predictors:", TIME_FEATS)

tr, va = train_test_split(df, test_size=0.20, random_state=42, stratify=df["target"])
thin = (va["thin_file"] == 1).values
y = va["target"].values


def fit(feats, label):
    m = xgb.XGBClassifier(**TEAM_XGB)
    m.fit(tr[feats], tr["target"], eval_set=[(va[feats], va["target"])], verbose=False)
    o, e, t = segment_auc(y, m.predict_proba(va[feats])[:, 1], thin)
    print(f"{label:44s} overall={o:.4f}  established={e:.4f}  thin={t:.4f}", flush=True)


print("\n=== RANDOM split, all features ===")
fit(FEATS, "WITH WEEK_NUM + MONTH + decision date (leaky)")
fit([c for c in FEATS if c not in TIME_FEATS], "WITHOUT time columns (clean)")
