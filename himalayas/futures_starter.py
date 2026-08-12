#!/usr/bin/env python3
"""
Everesteer Futures Tournament — Starter Example

Train a LightGBM model on the Himalayas (Futures) dataset, evaluate on an
embargoed holdout, and produce a submittable predictions file. Works with a
hackathon-scoped key and with a full tournament key: it predicts on whichever
blank-target split the platform is currently scoring.

This produces:
  - baseline_model.pkl          — serialized model (hackathon uploads require it)
  - baseline_predictions.parquet — predictions file (id + prediction)
  - baseline_predictions.csv     — the same, human-readable

Usage:
    pip install "everestapi>=0.3.16" lightgbm pandas pyarrow scikit-learn scipy
    export EIQ_API_KEY="..."               # from onboarding
    export EIQ_BASE_URL="https://app.everesteer.ai"
    python himalayas/futures_starter.py
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from everestapi import EverestAPI
from scipy.stats import spearmanr

# =====================================================================
# 1. Download the dataset (the version resolves automatically)
# =====================================================================
client = EverestAPI(
    api_key=os.environ["EIQ_API_KEY"],
    base_url=os.environ.get("EIQ_BASE_URL", "https://app.everesteer.ai"),
    tournament="futures",
)

print("Downloading dataset...")
train = pd.read_parquet(client.download_dataset("futures", "train"))

# Predict on the split the platform is CURRENTLY scoring. In a multi-round
# cadence event the open round is served as `live` (get_started's cadence object
# names it); before round 1 -- and in a single-window event -- the scored split
# is `validation`. Never hardcode one: predicting on `validation` while a round
# is open scores nothing, because each round is a disjoint id namespace.
cadence = (client.get_started() or {}).get("cadence") or {}
scored_split = "live" if cadence.get("open_window") else "validation"
print(f"  scored split: {scored_split}")
val = pd.read_parquet(client.download_dataset("futures", scored_split))

# Exped column (each trading day = one expedition)
EXPED_COL = "exped"

# Feature and target columns. The scored target is target_everest_20 — a
# 20-day forward return. The other target_* columns are auxiliary.
feat_cols = sorted(c for c in train.columns if c.startswith("feature_"))
target_col = "target_everest_20"


def exped_num(e):
    # Expeds are ordered strings; pull the trailing integer to order them in time.
    return int(str(e).split("_")[-1])


print(f"  Train:      {len(train):>8,} rows  |  {train[EXPED_COL].nunique()} expeds")
print(f"  Validation: {len(val):>8,} rows  |  {val[EXPED_COL].nunique()} expeds")
print(f"  Features:   {len(feat_cols)}")

# =====================================================================
# 2. Split train into fit + embargoed holdout
# =====================================================================
# The scored split ships with its targets blanked, so it cannot measure
# anything -- we evaluate on a holdout carved from the END of train instead. target_everest_20 looks 20 trading days ahead, so we also
# drop a 20-exped embargo between fit and holdout to avoid leakage.
EMBARGO = 20
expeds = sorted(train[EXPED_COL].unique(), key=exped_num)
holdout_expeds = set(expeds[-100:])  # last ~100 expeds
fit_expeds = set(expeds[: -100 - EMBARGO])  # everything before the embargo

fit_df = train[train[EXPED_COL].isin(fit_expeds)]
holdout_df = train[train[EXPED_COL].isin(holdout_expeds)]
print(
    f"\nFit: {len(fit_df):,} rows | Holdout: {len(holdout_df):,} rows | Embargo: {EMBARGO} expeds"
)


def features_matrix(df):
    # Features are quintile bins 0..4; -1 is the missing sentinel. Cast to float
    # and map -1 to NaN so LightGBM treats it as missing, not as a real bin.
    #
    # NOTE this DIVERGES from hosted training on purpose. The hosted trainer
    # applies no missing-value transform and feeds -1 through as its own bin
    # (see futures_starter_hosted.py). Letting LightGBM handle missingness
    # natively is usually the better local choice, but it means a model fit
    # here and one fit hosted on "the same" recipe see different encodings and
    # are not directly comparable. Drop this .where() if you want to match the
    # hosted encoding exactly.
    x = df[feat_cols].astype("float32")
    return x.where(x >= 0)


# =====================================================================
# 3. Train a LightGBM model
# =====================================================================
print("\nTraining LightGBM...")

# Exclude rows where the target is uncomputable (never imputed by the platform).
fit_df = fit_df[fit_df[target_col].notna()]

model = lgb.LGBMRegressor(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=6,
    num_leaves=64,
    colsample_bytree=0.10,
    subsample=0.80,
    min_child_samples=500,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)
model.fit(features_matrix(fit_df), fit_df[target_col])

# =====================================================================
# 4. Evaluate on the embargoed holdout
# =====================================================================
print("\nEvaluating on the embargoed holdout...")

holdout_df = holdout_df[holdout_df[target_col].notna()].copy()
holdout_df["prediction"] = model.predict(features_matrix(holdout_df))

# Per-exped Spearman correlation (the tournament's core metric)
corrs = []
for _, grp in holdout_df.groupby(EXPED_COL):
    if len(grp) >= 5:
        rho, _ = spearmanr(grp["prediction"], grp[target_col])
        if np.isfinite(rho):
            corrs.append(rho)

corr_arr = np.array(corrs)
print(f"  Mean CORR:     {corr_arr.mean():.4f}")
print(f"  Std CORR:      {corr_arr.std():.4f}")
print(f"  % Positive:    {(corr_arr > 0).mean() * 100:.1f}%")
print(f"  Sharpe (CORR): {corr_arr.mean() / corr_arr.std():.2f}")

# =====================================================================
# 5. Predict the scored split and save
# =====================================================================
print("\nGenerating predictions for the scored split...")

val_preds = model.predict(features_matrix(val))

# Format for submission: id + prediction. Instrument ids live in the `id`
# column if present, otherwise in the index.
val_ids = val["id"] if "id" in val.columns else val.index
submission = pd.DataFrame({"prediction": val_preds}, index=pd.Index(val_ids, name="id"))

OUTPUT_DIR = Path(__file__).resolve().parent

model_path = OUTPUT_DIR / "baseline_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump({"model": model, "feature_cols": feat_cols}, f)
print(f"\n  Model saved: {model_path} ({model_path.stat().st_size / 1024:.0f} KB)")

pred_path = OUTPUT_DIR / "baseline_predictions.parquet"
submission.to_parquet(pred_path)
submission.to_csv(pred_path.with_suffix(".csv"))
print(f"  Predictions saved: {pred_path} ({len(submission)} rows)")

print("\nDone! Submit your run to the PRACTICE board:")
print("  client.create_model('my-model')  # idempotent slot registration")
print("  client.submit_validation_diagnostics(")
print(f"      model_id='my-model', predictions='{pred_path.name}',")
print(f"      model_pkl='{model_path.name}',  # required for hackathon keys")
print("  )")
print("  client.get_diagnostics_leaderboard()   # see where you rank")
print()
print("During an event ROUND, submit to the round lane instead - the practice")
print("lane matches none of a round's ids and a round sent there scores $0:")
print("  client.submit_event_predictions(model_id=..., predictions=<live-split preds>, model_pkl=...)")
print("  # several models ready: client.submit_event_predictions_batch([...])")
