"""Extended feature set: every numeric column from every table.

Static tables are joined directly. Depth tables (many rows per applicant) are
aggregated with mean, std, min, max, sum and last, plus a row count.
Writes FEATURES_DIR/train_features_ext.parquet.
"""
import pandas as pd

from common import FEATURES_DIR, drop_constant, read_table

ID_LIKE = {"case_id", "num_group1", "num_group2", "WEEK_NUM", "target", "MONTH"}
AGGS = ["mean", "std", "min", "max", "sum", "last"]


def numeric_cols(df):
    return [c for c in df.columns if c not in ID_LIKE and pd.api.types.is_numeric_dtype(df[c])]


feat = read_table("base")[["case_id", "WEEK_NUM", "target"]].copy()

# Static tables: one row per applicant
static0 = pd.concat([read_table("static_0_0"), read_table("static_0_1")], ignore_index=True)
for tag, sdf in [("s0", static0), ("scb", read_table("static_cb_0"))]:
    nc = numeric_cols(sdf)
    sdf2 = sdf.groupby("case_id")[nc].first()
    sdf2.columns = [f"{tag}__{c}" for c in nc]
    feat = feat.merge(sdf2, on="case_id", how="left")
    print(f"static {tag}: +{len(nc)} cols")

# Depth tables: aggregate all numeric columns per applicant
depth = {
    "cba1": pd.concat([read_table("credit_bureau_a_1_0"), read_table("credit_bureau_a_1_1")], ignore_index=True),
    "cba2": read_table("credit_bureau_a_2"),
    "person": read_table("person_1"),
    "applprev": read_table("applprev_1"),
    "tax": read_table("tax_registry_a_1"),
}
for tag, tdf in depth.items():
    order = ["case_id", "num_group1"] if "num_group1" in tdf.columns else ["case_id"]
    tdf = tdf.sort_values(order)
    nc = numeric_cols(tdf)
    g = tdf.groupby("case_id")
    agg = g[nc].agg(AGGS)
    agg.columns = [f"{tag}__{c}__{a}" for c, a in agg.columns]
    agg[f"{tag}__rowcount"] = g.size()
    feat = feat.merge(agg, on="case_id", how="left")
    print(f"depth {tag}: {len(nc)} numeric x {len(AGGS)} aggs -> +{agg.shape[1]} cols")

feat, dropped = drop_constant(feat)
print(f"dropped {len(dropped)} constant/all-NaN cols")

feat.to_parquet(FEATURES_DIR / "train_features_ext.parquet")
print("EXTENDED shape:", feat.shape, "| feature cols:", feat.shape[1] - 3)
