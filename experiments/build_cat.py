"""Categorical and recency features not used by the 92-feature table.

Full one-hot encodings of education, marital status and housing type, prior
application status counts and shares, days since the last prior approval, and
tax-registry employer counts. Writes FEATURES_DIR/train_features_cat.parquet.
"""
import numpy as np
import pandas as pd

from common import FEATURES_DIR, drop_constant, read_table

base = read_table("base")[["case_id", "WEEK_NUM", "target", "date_decision"]].copy()
base["date_decision"] = pd.to_datetime(base["date_decision"], errors="coerce")
feat = base[["case_id", "WEEK_NUM", "target"]].copy()


def onehot_case(series_by_case, prefix):
    """One-hot encode a Series with one value per applicant, keeping a NaN column."""
    return pd.get_dummies(series_by_case, prefix=prefix, dummy_na=True).astype("int8")


static0 = (pd.concat([read_table("static_0_0"), read_table("static_0_1")], ignore_index=True)
           .drop_duplicates("case_id").set_index("case_id"))
person = read_table("person_1").sort_values(["case_id", "num_group1"])
person_first = person.groupby("case_id").first()

# Education and marital status
for col, pref in [("education_927M", "edu"), ("maritalstatus_703M", "marital")]:
    oh = onehot_case(base["case_id"].map(static0[col]), pref)
    oh.index = base["case_id"]
    feat = feat.merge(oh.reset_index(), on="case_id", how="left")

# Housing type and person index
oh = onehot_case(base["case_id"].map(person_first["housingtype_772M"]), "housing")
oh.index = base["case_id"]
feat = feat.merge(oh.reset_index(), on="case_id", how="left")
pidx = person.groupby("case_id")["personindex_1023L"].agg(["max", "mean"])
pidx.columns = ["personindex_max", "personindex_mean"]
feat = feat.merge(pidx, on="case_id", how="left")

# Prior applications: status counts, shares and recency
appl = read_table("applprev_1")
appl["approvaldate_319D"] = pd.to_datetime(appl["approvaldate_319D"], errors="coerce")
stat = appl.pivot_table(index="case_id", columns="status_219L", aggfunc="size", fill_value=0)
stat.columns = [f"applstatus_{c}" for c in stat.columns]
stat["applstatus_total"] = stat.sum(axis=1)
for c in [c for c in stat.columns if c != "applstatus_total"]:
    stat[c + "_share"] = stat[c] / stat["applstatus_total"].replace(0, np.nan)
feat = feat.merge(stat, on="case_id", how="left")

recent = appl.groupby("case_id")["approvaldate_319D"].max().rename("last_appl_date")
tmp = base[["case_id", "date_decision"]].merge(recent, on="case_id", how="left")
feat["days_since_last_appl"] = (tmp["date_decision"] - tmp["last_appl_date"]).dt.days.values
feat["n_prior_apps"] = feat["case_id"].map(appl.groupby("case_id").size())

# Tax registry: number of distinct employers and records
tax = read_table("tax_registry_a_1")
feat["tax_employer_nunique"] = feat["case_id"].map(tax.groupby("case_id")["name_4527232M"].nunique())
feat["tax_rows"] = feat["case_id"].map(tax.groupby("case_id").size())

feat, dropped = drop_constant(feat)
feat.to_parquet(FEATURES_DIR / "train_features_cat.parquet")
print("CAT shape:", feat.shape, "| feature cols:", feat.shape[1] - 3)
