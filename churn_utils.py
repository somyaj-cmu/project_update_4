"""Validation and inference utilities for the saved Telco churn model."""
from __future__ import annotations

import numpy as np
import pandas as pd

NONNEGATIVE_FIELDS = {"Tenure Months", "Monthly Charges", "Total Charges", "CLTV"}
INTEGER_FIELDS = {"Tenure Months"}


def validate_and_prepare(original: pd.DataFrame, artifact: dict):
    """Return (cleaned predictors, issue table, row flags, blocking errors).

    Invalid individual values become NaN for the fitted model imputer.
    Unrecognized categorical values are NOT silently one-hot ignored.
    Missing entire columns block scoring.
    """
    expected = list(artifact["feature_columns"])
    numeric = list(artifact["numeric_features"])
    categoricals = list(artifact["categorical_features"])
    absent = [c for c in expected if c not in original.columns]
    problems = []
    blocking = []
    if original.empty:
        blocking.append("The CSV contains no customer records.")
    if absent:
        blocking.append("Required predictor columns missing: " + ", ".join(absent))
    if original.columns.duplicated().any():
        blocking.append("Duplicate column names detected. Rename them before uploading.")
    if blocking:
        return None, pd.DataFrame(columns=["Column", "Problem", "Rows", "Handling"]), None, blocking

    x = original[expected].copy()
    flags = pd.DataFrame(index=original.index)
    flags["Missing Inputs"] = 0
    flags["Invalid Inputs"] = 0
    flags["Affected Fields"] = ""

    onehot = artifact["preprocessor"].named_transformers_["categorical"].named_steps["onehot"]
    known = dict(zip(categoricals, onehot.categories_))

    def register(column: str, mask: pd.Series, kind: str, action: str):
        mask = mask.fillna(False).astype(bool)
        count = int(mask.sum())
        if count == 0:
            return
        problems.append({"Column": column, "Problem": kind, "Rows": count, "Handling": action})
        flag_col = "Missing Inputs" if kind == "Missing" else "Invalid Inputs"
        flags.loc[mask, flag_col] += 1
        flags.loc[mask, "Affected Fields"] = flags.loc[mask, "Affected Fields"].apply(
            lambda old: f"{old}, {column}" if old else column
        )

    for col in numeric:
        raw = x[col]
        # Empty strings and whitespace are treated as missing, rather than invalid.
        blanks = raw.isna() | raw.astype("string").str.strip().eq("").fillna(False)
        converted = pd.to_numeric(raw.where(~blanks), errors="coerce")
        invalid = (~blanks) & converted.isna()
        if col in NONNEGATIVE_FIELDS:
            invalid |= converted.lt(0).fillna(False)
        if col in INTEGER_FIELDS:
            invalid |= (converted.notna() & (converted % 1 != 0))
        register(col, blanks, "Missing", "Median from training data")
        register(col, invalid, "Invalid", "Set to missing; training median")
        converted.loc[invalid | blanks] = np.nan
        x[col] = converted.astype(float)

    for col in categoricals:
        raw = x[col]
        blank = raw.isna() | raw.astype("string").str.strip().eq("").fillna(False)
        # Model trained on string categories; clean only surrounding whitespace.
        normalized = raw.astype("string").str.strip()
        unknown = (~blank) & (~normalized.isin(known[col]))
        register(col, blank, "Missing", "Training mode (most frequent)")
        register(col, unknown, "Invalid", "Set to missing; training mode")
        normalized.loc[blank | unknown] = pd.NA
        x[col] = normalized.astype(object).where(normalized.notna(), np.nan)

    flags["Data Quality Flag"] = np.select(
        [(flags["Missing Inputs"] > 0) & (flags["Invalid Inputs"] > 0),
         flags["Invalid Inputs"] > 0, flags["Missing Inputs"] > 0],
        ["Missing and invalid", "Invalid inputs imputed", "Missing inputs imputed"],
        default="Complete",
    )
    return x, pd.DataFrame(problems, columns=["Column", "Problem", "Rows", "Handling"]), flags, []


def predict_customers(original, x, flags, artifact, reference=None):
    transformed = artifact["preprocessor"].transform(x)
    clusters = artifact["kmeans"].predict(transformed)
    matrix = np.column_stack([transformed, np.eye(artifact["cluster_count"])[clusters]])
    probs = artifact["classifier"].predict_proba(matrix)[:, 1]
    result = original.copy().reset_index(drop=True)
    result["Customer Segment"] = pd.Series(clusters + 1).map(lambda k: f"Cluster {k}")
    result["Churn Probability"] = probs
    result["Top Risk Drivers"] = explain_drivers(x.reset_index(drop=True), transformed, artifact, reference).to_numpy()
    for col in flags.columns:
        result[col] = flags[col].reset_index(drop=True)
    return result


def apply_threshold(results, threshold: float, low_cutoff: float = 0.30):
    out = results.copy()
    high = out["Churn Probability"] >= threshold
    out["Predicted Churn Value"] = high.astype(int)
    out["Predicted Churn"] = np.where(high, "Yes", "No")
    # Three tier categories: High >= threshold, Low < 0.3 (or adjusted if threshold lower).
    low = min(low_cutoff, threshold / 2)
    out["Risk Category"] = np.select(
        [high, out["Churn Probability"] < low], ["High", "Low"], default="Medium"
    )
    if "CLTV" in out.columns:
        cltv = pd.to_numeric(out["CLTV"], errors="coerce").clip(lower=0)
        out["Expected Value at Risk (proxy)"] = out["Churn Probability"] * cltv
    return out


def segment_summary(results: pd.DataFrame):
    return (results.groupby("Customer Segment", dropna=False)
            .agg(Customers=("Churn Probability", "size"),
                 **{"Average Churn Probability": ("Churn Probability", "mean"),
                    "Predicted High Risk": ("Predicted Churn Value", "sum")})
            .reset_index().sort_values("Customer Segment"))


def make_outreach_shortlist(filtered: pd.DataFrame, capacity: int, sort_column: str) -> pd.DataFrame:
    """Return up to capacity prefiltered customers for human review.

    Sorting is stable; tied scores retain input order. No claim of treatment uplift.
    """
    if not isinstance(capacity, (int, np.integer)) or capacity < 1:
        raise ValueError("Outreach capacity must be a positive integer")
    if sort_column not in filtered.columns:
        raise KeyError(f"Unknown ranking column: {sort_column}")
    shortlist = filtered.sort_values(sort_column, ascending=False, kind="mergesort").head(capacity).copy()
    shortlist.insert(0, "Review Priority", np.arange(1, len(shortlist) + 1))
    if "CustomerID" not in shortlist.columns:
        shortlist.insert(1, "Source Row Number", shortlist.index.to_numpy() + 2)
    shortlist["Outreach Status"] = "Not reviewed"
    shortlist["Agent Notes"] = ""
    return shortlist


# ---------------------------------------------------------------------------
# Per-customer risk drivers
# ---------------------------------------------------------------------------
# Plain-English labels for common categorical values. Anything not listed
# falls back to "<Column>: <value>".
_CATEGORY_LABELS = {
    ("Contract", "Month-to-month"): "Month-to-month contract",
    ("Contract", "One year"): "One-year contract",
    ("Internet Service", "Fiber optic"): "Fiber optic internet",
    ("Internet Service", "DSL"): "DSL internet",
    ("Online Security", "No"): "No online security",
    ("Online Backup", "No"): "No online backup",
    ("Device Protection", "No"): "No device protection",
    ("Tech Support", "No"): "No tech support",
    ("Streaming TV", "Yes"): "Streams TV",
    ("Streaming Movies", "Yes"): "Streams movies",
    ("Payment Method", "Electronic check"): "Pays by electronic check",
    ("Payment Method", "Mailed check"): "Pays by mailed check",
    ("Paperless Billing", "Yes"): "Paperless billing",
    ("Senior Citizen", "Yes"): "Senior citizen",
    ("Dependents", "No"): "No dependents",
    ("Partner", "No"): "No partner",
    ("Multiple Lines", "Yes"): "Multiple phone lines",
}

_NUMERIC_LABELS = {
    # column: (label when value is LOW, label when value is HIGH, value format)
    "Tenure Months": ("Short tenure", "Long tenure", "{:.0f} mo"),
    "Monthly Charges": ("Low monthly charges", "High monthly charges", "${:,.0f}/mo"),
    "Total Charges": ("Low total charges", "High total charges", "${:,.0f}"),
    "CLTV": ("Low lifetime value", "High lifetime value", "{:,.0f}"),
}


def reference_profile(artifact: dict, reference_df: pd.DataFrame) -> np.ndarray:
    """Average encoded customer from a reference sample (e.g. the bundled test_data.csv).

    test_data.csv is a stratified hold-out sample from the same population as the
    training data, so its average is a good stand-in for "the typical customer".
    """
    x_ref, _, _, errors = validate_and_prepare(reference_df, artifact)
    if errors:
        raise ValueError("Reference data does not match the model schema")
    return artifact["preprocessor"].transform(x_ref).mean(axis=0)


def explain_drivers(x: pd.DataFrame, transformed: np.ndarray, artifact: dict,
                    reference: np.ndarray | None = None, top_n: int = 3,
                    min_effect: float = 0.15) -> pd.Series:
    """Return the top factors pushing each customer's churn risk UP, as plain text.

    For every encoded input, contribution = coefficient x (customer value - typical value),
    on the model's log-odds scale; one-hot columns are summed back to their original
    feature. "Typical value" comes from `reference` (average customer); if none is
    given, numeric features use the training mean (z = 0) and categories use an
    equal-weight average. Cluster indicators are excluded (no plain-language meaning).
    Only factors that raise risk by at least `min_effect` log-odds are listed.
    These are associations learned by the model, not proven causes.
    """
    coefs = artifact["classifier"].coef_.ravel()
    numeric = list(artifact["numeric_features"])
    categoricals = list(artifact["categorical_features"])
    onehot = artifact["preprocessor"].named_transformers_["categorical"].named_steps["onehot"]
    n_rows, n_enc = transformed.shape
    coefs = coefs[:n_enc]  # drop cluster-indicator coefficients
    if reference is None:
        reference = np.zeros(n_enc)
        pos = len(numeric)
        for cats in onehot.categories_:
            reference[pos:pos + len(cats)] = 1.0 / len(cats)
            pos += len(cats)
    effect = coefs * (transformed - reference)

    contribs, labels = [], []
    for j, col in enumerate(numeric):
        contribs.append(effect[:, j])
        low_lbl, high_lbl, fmt = _NUMERIC_LABELS.get(col, (f"Low {col}", f"High {col}", "{:,.1f}"))
        raw = pd.to_numeric(x[col], errors="coerce").to_numpy()
        above = transformed[:, j] > reference[j]
        labels.append([
            (high_lbl if above[i] else low_lbl) + (f" ({fmt.format(raw[i])})" if not np.isnan(raw[i]) else "")
            for i in range(n_rows)
        ])

    start = len(numeric)
    for col, cats in zip(categoricals, onehot.categories_):
        k = len(cats)
        contribs.append(effect[:, start:start + k].sum(axis=1))
        active = transformed[:, start:start + k].argmax(axis=1)
        labels.append([_CATEGORY_LABELS.get((col, cats[a]), f"{col}: {cats[a]}") for a in active])
        start += k

    contribs = np.column_stack(contribs)
    labels = np.array(labels, dtype=object).T
    drivers = []
    for i in range(n_rows):
        order = np.argsort(-contribs[i])
        top = [labels[i, j] for j in order[:top_n] if contribs[i, j] >= min_effect]
        drivers.append("; ".join(top) if top else "No strong risk factors")
    return pd.Series(drivers)
