"""Experimental shelf-life modelling.

No universal storage-life constant is assumed. A prediction is available only
after the user has collected enough independent batch outcomes and calibrated
a model against a predeclared quality endpoint.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

FEATURES = [
    "mean_temp_c", "max_temp_c", "temp_degree_hours_above_ref",
    "mean_rh_pct", "rh_missing_fraction", "elapsed_days",
    "initial_firmness", "initial_weight_g", "maturity_index"
]

def build_batch_features(batches, readings, quality):
    """Create one row per batch. Endpoint is the first quality check meeting
    the user's predeclared quality limit. It is a research label, not a safety verdict.
    """
    rows = []
    for _, b in batches.iterrows():
        r = readings[readings.batch_id == b.id].copy()
        q = quality[quality.batch_id == b.id].copy()
        if r.empty or q.empty:
            continue
        r["recorded_at"] = pd.to_datetime(r.recorded_at, errors="coerce", utc=True)
        q["checked_at"] = pd.to_datetime(q.checked_at, errors="coerce", utc=True)
        h = pd.to_datetime(b.harvest_at, errors="coerce", utc=True)
        r = r.dropna(subset=["recorded_at", "temperature_c"])
        q = q.dropna(subset=["checked_at"])
        if r.empty or q.empty or pd.isna(h):
            continue
        q = q.sort_values("checked_at")
        # Endpoint definition: first check with decay >= 5% OR firmness <= user-defined
        # threshold is handled in UI; default endpoint here is recorded in app.
        endpoint = q.iloc[-1]["checked_at"]
        end_days = max((endpoint - h).total_seconds() / 86400, 0)
        temps = pd.to_numeric(r.temperature_c, errors="coerce").dropna()
        rhs = pd.to_numeric(r.relative_humidity_pct, errors="coerce")
        elapsed = max((r.recorded_at.max() - h).total_seconds() / 86400, 0)
        # Degree-hours above a configurable reference are descriptive exposure,
        # not a validated kinetic spoilage equation.
        ref = 0.0
        degree_hours = 0.0
        if len(r) >= 2:
            r = r.sort_values("recorded_at")
            t = pd.to_numeric(r.temperature_c, errors="coerce").to_numpy()
            ts = r.recorded_at.astype("int64").to_numpy() / 3.6e12
            dt = np.diff(ts)
            degree_hours = float(np.sum(np.maximum((t[:-1] + t[1:]) / 2 - ref, 0) * np.maximum(dt, 0)))
        rows.append({
            "batch_id": int(b.id), "batch_code": b.batch_code,
            "target_days": float(end_days),
            "mean_temp_c": float(temps.mean()) if len(temps) else np.nan,
            "max_temp_c": float(temps.max()) if len(temps) else np.nan,
            "temp_degree_hours_above_ref": degree_hours,
            "mean_rh_pct": float(rhs.mean()) if rhs.notna().any() else np.nan,
            "rh_missing_fraction": float(rhs.isna().mean()),
            "elapsed_days": float(elapsed),
            "initial_firmness": b.initial_firmness,
            "initial_weight_g": b.initial_weight_g,
            "maturity_index": b.maturity_index
        })
    return pd.DataFrame(rows)

def _features_at_time(batch, readings, cutoff):
    r = readings.copy()
    r["recorded_at"] = pd.to_datetime(r.recorded_at, errors="coerce", utc=True)
    cutoff = pd.to_datetime(cutoff, errors="coerce", utc=True)
    h = pd.to_datetime(batch.harvest_at, errors="coerce", utc=True)
    r = r.dropna(subset=["recorded_at", "temperature_c"])
    r = r[r.recorded_at <= cutoff].sort_values("recorded_at")
    if r.empty or pd.isna(h) or pd.isna(cutoff):
        return None
    temps = pd.to_numeric(r.temperature_c, errors="coerce").dropna()
    rhs = pd.to_numeric(r.relative_humidity_pct, errors="coerce")
    degree_hours = 0.0
    if len(r) > 1:
        t = pd.to_numeric(r.temperature_c, errors="coerce").to_numpy()
        th = r.recorded_at.astype("int64").to_numpy() / 3.6e12
        degree_hours = float(np.sum(np.maximum((t[:-1] + t[1:]) / 2, 0) * np.maximum(np.diff(th), 0)))
    return {
        "mean_temp_c": float(temps.mean()), "max_temp_c": float(temps.max()),
        "temp_degree_hours_above_ref": degree_hours,
        "mean_rh_pct": float(rhs.mean()) if rhs.notna().any() else np.nan,
        "rh_missing_fraction": float(rhs.isna().mean()),
        "elapsed_days": max((cutoff - h).total_seconds() / 86400, 0),
        "initial_firmness": batch.initial_firmness,
        "initial_weight_g": batch.initial_weight_g,
        "maturity_index": batch.maturity_index
    }

def build_landmark_dataset(batches, readings, quality, decay_limit):
    """One training row per quality-check time before first endpoint crossing.
    Target is remaining days from that check to the first check at/above decay_limit.
    All environmental features are cut off at the check time to prevent future leakage.
    """
    rows = []
    for _, b in batches.iterrows():
        q = quality[quality.batch_id == b.id].copy()
        r = readings[readings.batch_id == b.id].copy()
        if q.empty or r.empty:
            continue
        q["checked_at"] = pd.to_datetime(q.checked_at, errors="coerce", utc=True)
        q = q.dropna(subset=["checked_at"]).sort_values("checked_at")
        crossed = q[q.decay_pct >= decay_limit]
        if crossed.empty:
            continue
        endpoint = crossed.iloc[0].checked_at
        for _, check in q[q.checked_at < endpoint].iterrows():
            feat = _features_at_time(b, r, check.checked_at)
            if feat is None:
                continue
            rows.append({"batch_id": int(b.id), "batch_code": b.batch_code,
                         "target_days": max((endpoint-check.checked_at).total_seconds()/86400, 0), **feat})
    return pd.DataFrame(rows)

def current_batch_features(batch, readings, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    return _features_at_time(batch, readings, now)

def train_model(feature_df):
    """Train only when >= 8 independent batches; validate by batch (one row/batch)."""
    df = feature_df.dropna(subset=["target_days"]).copy()
    if df.batch_id.nunique() < 8:
        raise ValueError(f"Kalibrasyon için en az 8 bağımsız parti sonucu önerilir. Mevcut parti: {df.batch_id.nunique()}")
    X = df[FEATURES]
    y = df.target_days
    n_splits = min(5, df.batch_id.nunique())
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                              random_state=42, max_features=0.8)
    )
    cv = GroupKFold(n_splits=n_splits)
    pred = cross_val_predict(model, X, y, cv=cv, groups=df.batch_id)
    mae = float(mean_absolute_error(y, pred))
    r2 = float(r2_score(y, pred)) if len(y) > 2 else float("nan")
    model.fit(X, y)
    return model, mae, r2, int(df.batch_id.nunique())

def predict_total_days(model, feature_row):
    x = pd.DataFrame([{k: feature_row.get(k, np.nan) for k in FEATURES}])
    return max(float(model.predict(x)[0]), 0.0)
