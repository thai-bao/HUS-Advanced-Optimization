"""Data loading and preprocessing for CVSS optimization tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# CVSS v3.1 metric weights.
CVSS_MAPPINGS = {
    "attack_vector": {
        "NETWORK": 0.85,
        "ADJACENT_NETWORK": 0.62,
        "ADJACENT": 0.62,
        "LOCAL": 0.55,
        "PHYSICAL": 0.20,
    },
    "attack_complexity": {
        "LOW": 0.77,
        "HIGH": 0.44,
    },
    "privileges_required": {
        "NONE": 0.85,
        "LOW": 0.62,
        "HIGH": 0.27,
    },
    "user_interaction": {
        "NONE": 0.85,
        "REQUIRED": 0.62,
    },
    "scope": {
        "UNCHANGED": 0.0,
        "CHANGED": 1.0,
    },
    "confidentiality_impact": {
        "NONE": 0.0,
        "LOW": 0.22,
        "HIGH": 0.56,
    },
    "integrity_impact": {
        "NONE": 0.0,
        "LOW": 0.22,
        "HIGH": 0.56,
    },
    "availability_impact": {
        "NONE": 0.0,
        "LOW": 0.22,
        "HIGH": 0.56,
    },
}

COLUMN_ALIASES = {
    "attack_vector": ["attack_vector", "cvss_v31_attack_vector", "cvssV3_1attackVector"],
    "attack_complexity": ["attack_complexity", "cvss_v31_attack_complexity", "cvssV3_1attackComplexity"],
    "privileges_required": ["privileges_required", "cvss_v31_privileges_required", "cvssV3_1privilegesRequired"],
    "user_interaction": ["user_interaction", "cvss_v31_user_interaction", "cvssV3_1userInteraction"],
    "scope": ["scope", "cvss_v31_scope", "cvssV3_1scope"],
    "confidentiality_impact": ["confidentiality_impact", "cvss_v31_confidentiality_impact", "cvssV3_1confidentialityImpact"],
    "integrity_impact": ["integrity_impact", "cvss_v31_integrity_impact", "cvssV3_1integrityImpact"],
    "availability_impact": ["availability_impact", "cvss_v31_availability_impact", "cvssV3_1availabilityImpact"],
    "base_score": ["base_score", "cvss_v31_base_score", "cvssV3_1baseScore"],
    "severity": ["base_severity", "cvss_v31_base_severity", "cvssV3_1baseSeverity", "severity"],
    "version": ["cvss_version", "cvss_v31_version", "cvssV3_1version"],
}

EXTRA_FEATURE_ALIASES = {
    "description_length": ["description_length"],
    "cve_tag_count": ["cve_tag_count"],
    "reference_count": ["reference_count"],
    "weakness_count": ["weakness_count"],
    "cpe_match_count": ["cpe_match_count"],
    "epss_score": ["epss_score"],
    "epss_percentile": ["epss_percentile"],
    "kev_is_known_exploited": ["kev_is_known_exploited"],
}


@dataclass
class DatasetBundle:
    """Container for train/validation/test data."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_reg_train: np.ndarray
    y_reg_val: np.ndarray
    y_reg_test: np.ndarray
    y_cls_train: np.ndarray
    y_cls_val: np.ndarray
    y_cls_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]


def _pick_column(df: pd.DataFrame, aliases: list[str]) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for alias in aliases:
        col = lowered.get(alias.lower())
        if col is not None:
            return col
    raise KeyError(f"Cannot find any column among aliases: {aliases}")


def _normalize_token(value: object) -> str:
    token = str(value).strip().upper().replace(" ", "_").replace("-", "_")
    return token


def _score_to_severity(score: float) -> str:
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


def _to_binary(value: object) -> float:
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.number)):
        return float(value > 0)

    token = _normalize_token(value)
    if token in {"1", "TRUE", "YES", "Y", "T"}:
        return 1.0
    if token in {"0", "FALSE", "NO", "N", "F"}:
        return 0.0
    return np.nan


def _numeric_with_median_fill(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    median = numeric.median(skipna=True)
    if pd.isna(median):
        median = 0.0
    return numeric.fillna(median)


def _binary_with_zero_fill(series: pd.Series) -> pd.Series:
    return series.map(_to_binary).fillna(0.0)


def _build_extra_feature(df: pd.DataFrame, feature_name: str) -> pd.Series:
    aliases = EXTRA_FEATURE_ALIASES.get(feature_name)
    if aliases is None:
        raise KeyError(
            f"Unknown extra feature '{feature_name}'. Supported: {list(EXTRA_FEATURE_ALIASES.keys())}"
        )

    col = _pick_column(df, aliases)
    if feature_name == "kev_is_known_exploited":
        return _binary_with_zero_fill(df[col])
    return _numeric_with_median_fill(df[col])


def load_and_prepare_dataset(
    csv_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    cvss_version: str = "3.1",
    seed: int = 42,
    extra_features: list[str] | None = None,
) -> DatasetBundle:
    """Load CSV and build numerical features for both tasks."""
    df = pd.read_csv(csv_path)

    try:
        version_col = _pick_column(df, COLUMN_ALIASES["version"])
        df = df[df[version_col].astype(str).str.contains(cvss_version, regex=False, na=False)]
    except KeyError:
        # Some exports are already CVSS v3.1-only.
        pass

    base_feature_names = [
        "attack_vector",
        "attack_complexity",
        "privileges_required",
        "user_interaction",
        "scope",
        "confidentiality_impact",
        "integrity_impact",
        "availability_impact",
    ]
    extra_feature_names = list(extra_features or [])
    feature_names = [*base_feature_names, *extra_feature_names]

    selected: Dict[str, pd.Series] = {}
    for feat in base_feature_names:
        raw_col = _pick_column(df, COLUMN_ALIASES[feat])
        mapping = CVSS_MAPPINGS[feat]
        selected[feat] = df[raw_col].map(lambda v: mapping.get(_normalize_token(v), np.nan))

    for feat in extra_feature_names:
        if feat in selected:
            continue
        selected[feat] = _build_extra_feature(df, feat)

    score_col = _pick_column(df, COLUMN_ALIASES["base_score"])
    score = pd.to_numeric(df[score_col], errors="coerce")

    try:
        severity_col = _pick_column(df, COLUMN_ALIASES["severity"])
        severity = df[severity_col].map(lambda s: _normalize_token(s))
    except KeyError:
        severity = score.map(_score_to_severity)

    usable = pd.DataFrame(selected)
    usable["base_score"] = score
    usable["severity"] = severity
    usable = usable.dropna(subset=[*feature_names, "base_score", "severity"]).reset_index(drop=True)

    severity_vocab = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    sev_to_idx = {label: i for i, label in enumerate(severity_vocab)}
    usable = usable[usable["severity"].isin(severity_vocab)].reset_index(drop=True)

    X = usable[feature_names].to_numpy(dtype=float)
    y_reg = usable["base_score"].to_numpy(dtype=float)
    y_cls = usable["severity"].map(sev_to_idx).to_numpy(dtype=int)

    X_train, X_temp, y_reg_train, y_reg_temp, y_cls_train, y_cls_temp = train_test_split(
        X,
        y_reg,
        y_cls,
        test_size=(test_size + val_size),
        random_state=seed,
        stratify=y_cls,
    )

    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_reg_val, y_reg_test, y_cls_val, y_cls_test = train_test_split(
        X_temp,
        y_reg_temp,
        y_cls_temp,
        test_size=(1.0 - relative_val),
        random_state=seed,
        stratify=y_cls_temp,
    )

    return DatasetBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_reg_train=y_reg_train,
        y_reg_val=y_reg_val,
        y_reg_test=y_reg_test,
        y_cls_train=y_cls_train,
        y_cls_val=y_cls_val,
        y_cls_test=y_cls_test,
        feature_names=feature_names,
        class_names=severity_vocab,
    )
