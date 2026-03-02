from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


@dataclass(frozen=True)
class ModelBundle:
    name: str
    pipeline: Pipeline


def _make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c])]
    categorical_cols = [c for c in x.columns if c not in numeric_cols]

    num = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num, numeric_cols),
            ("cat", cat, categorical_cols),
        ]
    )


def create_model(name: str, x_example: pd.DataFrame, random_state: int = 42) -> ModelBundle:
    key = name.lower().strip()
    pre = _make_preprocessor(x_example)

    if key in {"lr", "logreg", "logistic"}:
        clf = LogisticRegression(max_iter=3000, n_jobs=None)
        return ModelBundle(name="logreg", pipeline=Pipeline([("pre", pre), ("clf", clf)]))

    if key in {"rf", "random_forest", "randomforest"}:
        clf = RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)
        return ModelBundle(name="random_forest", pipeline=Pipeline([("pre", pre), ("clf", clf)]))

    raise ValueError(f"Unknown model name: {name} (use: lr | rf)")

