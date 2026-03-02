from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass(frozen=True)
class Split:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    label_encoder: LabelEncoder


def split_xy(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found. Available: {list(df.columns)[:20]} ...")
    x = df.drop(columns=[target_col])
    y = df[target_col]
    return x, y


def drop_nan_rows(x: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    nan_mask = ~(x.isna().any(axis=1) | y.isna())
    return x.loc[nan_mask].reset_index(drop=True), y.loc[nan_mask].reset_index(drop=True)


def encode_labels(y: pd.Series) -> tuple[pd.Series, LabelEncoder]:
    enc = LabelEncoder()
    y_enc = pd.Series(enc.fit_transform(y.astype(str)), name=y.name)
    return y_enc, enc


def train_val_split(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    strat = y if stratify else None
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=strat)

