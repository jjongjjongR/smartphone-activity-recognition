from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


STATIC_ACTIVITIES = {"LAYING", "STANDING", "SITTING"}


@dataclass(frozen=True)
class EvalResult:
    accuracy: float
    report: str
    confusion: list[list[int]]


def read_notebook_csvs(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(raw_dir / "data01_train.csv")
    test = pd.read_csv(raw_dir / "data01_test.csv")
    features = pd.read_csv(raw_dir / "features.csv")
    for df in (train, test):
        if "subject" in df.columns:
            df.drop(columns=["subject"], inplace=True)
    return train, test, features


def drop_nan_xy(x: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    mask = ~(x.isna().any(axis=1) | y.isna())
    return x.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


def make_is_dynamic(y: pd.Series) -> pd.Series:
    return y.map(lambda v: 0 if v in STATIC_ACTIVITIES else 1)


def evaluate_predictions(y_true, y_pred, labels: list[str] | None = None) -> EvalResult:
    return EvalResult(
        accuracy=float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        report=classification_report(y_true, y_pred, target_names=labels, zero_division=0),
        confusion=confusion_matrix(y_true, y_pred).tolist(),
    )


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_tf():
    import tensorflow as tf  # type: ignore
    from tensorflow.keras.callbacks import EarlyStopping  # type: ignore
    from tensorflow.keras.layers import Dense, Dropout, Input  # type: ignore
    from tensorflow.keras.models import Sequential  # type: ignore
    from tensorflow.keras.optimizers import Adam  # type: ignore

    return tf, EarlyStopping, Dense, Dropout, Input, Sequential, Adam


def build_dense_model(
    input_dim: int,
    output_dim: int,
    hidden_layers: list[int],
    *,
    dropout: float | None = None,
    learning_rate: float = 0.001,
):
    _, _, Dense, Dropout, Input, Sequential, Adam = _load_tf()

    layers: list[object] = [Input(shape=(input_dim,))]
    for units in hidden_layers:
        layers.append(Dense(units, activation="relu"))
        if dropout:
            layers.append(Dropout(dropout))
    layers.append(Dense(output_dim, activation="softmax"))
    model = Sequential(layers)
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run_baseline_workflow(raw_dir: Path, out_dir: Path, *, epochs: int = 100, batch_size: int = 32) -> dict:
    _, EarlyStopping, _, _, _, _, _ = _load_tf()
    train, test, _ = read_notebook_csvs(raw_dir)

    x = train.drop(columns=["Activity"])
    y = train["Activity"].astype(str)
    x, y = drop_nan_xy(x, y)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    x_train, x_val, y_train, y_val = train_test_split(
        x, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    x_test, y_test = drop_nan_xy(test.drop(columns=["Activity"]), test["Activity"].astype(str))
    y_test_encoded = label_encoder.transform(y_test)

    scaler_minmax = MinMaxScaler()
    scaler_standard = StandardScaler()
    x_train_minmax = scaler_minmax.fit_transform(x_train)
    x_val_minmax = scaler_minmax.transform(x_val)
    x_test_minmax = scaler_minmax.transform(x_test)
    x_train_standard = scaler_standard.fit_transform(x_train)
    x_val_standard = scaler_standard.transform(x_val)
    x_test_standard = scaler_standard.transform(x_test)

    input_dim = x_train.shape[1]
    output_dim = len(label_encoder.classes_)
    es = EarlyStopping(monitor="val_loss", min_delta=0.005, patience=10, verbose=1, restore_best_weights=True)

    model_specs = [
        ("Model1_Baseline", [("MinMax", x_train_minmax, x_val_minmax, x_test_minmax), ("Standard", x_train_standard, x_val_standard, x_test_standard)], [], 0.01, None),
        ("Model2_Deep", [("best", None, None, None)], [512, 256, 128, 64, 32], 0.001, None),
        ("Model3_Dropout", [("best", None, None, None)], [512, 256, 128, 64], 0.001, 0.3),
        ("Model4_Optimized", [("best", None, None, None)], [256, 128, 64], 0.001, 0.4),
    ]
    results: list[dict] = []
    best_scaler_name = "MinMax"
    best_bundle = (x_train_minmax, x_val_minmax, x_test_minmax)

    for name, scaler_variants, hidden_layers, lr, dropout in model_specs:
        if name == "Model1_Baseline":
            for scaler_name, xtr, xvl, xte in scaler_variants:
                model = build_dense_model(input_dim, output_dim, hidden_layers=[], learning_rate=lr)
                history = model.fit(
                    xtr,
                    y_train,
                    validation_data=(xvl, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                    callbacks=[es],
                )
                train_loss, train_acc = model.evaluate(xtr, y_train, verbose=0)
                val_loss, val_acc = model.evaluate(xvl, y_val, verbose=0)
                test_loss, test_acc = model.evaluate(xte, y_test_encoded, verbose=0)
                results.append(
                    {
                        "model": name,
                        "scaler": scaler_name,
                        "train_acc": float(train_acc),
                        "val_acc": float(val_acc),
                        "test_acc": float(test_acc),
                        "epochs_ran": len(history.history.get("loss", [])),
                    }
                )
            best_row = max((r for r in results if r["model"] == "Model1_Baseline"), key=lambda item: item["val_acc"])
            best_scaler_name = best_row["scaler"]
            best_bundle = (
                x_train_minmax if best_scaler_name == "MinMax" else x_train_standard,
                x_val_minmax if best_scaler_name == "MinMax" else x_val_standard,
                x_test_minmax if best_scaler_name == "MinMax" else x_test_standard,
            )
            continue

        xtr, xvl, xte = best_bundle
        model = build_dense_model(input_dim, output_dim, hidden_layers, learning_rate=lr, dropout=dropout)
        history = model.fit(
            xtr,
            y_train,
            validation_data=(xvl, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[es],
        )
        train_loss, train_acc = model.evaluate(xtr, y_train, verbose=0)
        val_loss, val_acc = model.evaluate(xvl, y_val, verbose=0)
        test_loss, test_acc = model.evaluate(xte, y_test_encoded, verbose=0)
        results.append(
            {
                "model": name,
                "scaler": best_scaler_name,
                "train_acc": float(train_acc),
                "val_acc": float(val_acc),
                "test_acc": float(test_acc),
                "epochs_ran": len(history.history.get("loss", [])),
            }
        )

    best_model_row = max(results, key=lambda item: item["val_acc"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "baseline_results.json", {"results": results, "best": best_model_row, "classes": label_encoder.classes_.tolist()})
    return {"results": results, "best": best_model_row}


def _fit_stage_model(x_train, y_train, x_val, y_val, input_dim: int, output_dim: int, hidden_layers: list[int], lr: float):
    _, EarlyStopping, _, _, _, _, _ = _load_tf()
    es = EarlyStopping(monitor="val_loss", min_delta=0.005, patience=10, verbose=1, restore_best_weights=True)
    model = build_dense_model(input_dim, output_dim, hidden_layers, learning_rate=lr)
    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        verbose=0,
        callbacks=[es],
    )
    preds = np.argmax(model.predict(x_val, verbose=0), axis=1)
    return model, evaluate_predictions(y_val, preds)


def run_staged_workflow(raw_dir: Path, out_dir: Path) -> dict:
    train, test, _ = read_notebook_csvs(raw_dir)
    train["is_dynamic"] = make_is_dynamic(train["Activity"])
    test["is_dynamic"] = make_is_dynamic(test["Activity"])

    scaler = MinMaxScaler()

    x_stage1 = train.drop(columns=["Activity", "is_dynamic"])
    y_stage1 = train["is_dynamic"].astype(int)
    x1_train, x1_val, y1_train, y1_val = train_test_split(x_stage1, y_stage1, test_size=0.2, random_state=42)
    x1_train = scaler.fit_transform(x1_train)
    x1_val = scaler.transform(x1_val)

    stage1_model, stage1_eval = _fit_stage_model(x1_train, y1_train, x1_val, y1_val, x_stage1.shape[1], 2, [64, 32, 16], 0.01)

    stop_x = x_stage1.loc[y_stage1.values == 0, :]
    stop_y_raw = train.loc[y_stage1.values == 0, "Activity"].astype(str)
    stop_encoder = LabelEncoder()
    stop_y = stop_encoder.fit_transform(stop_y_raw)
    stop_train_x, stop_val_x, stop_train_y, stop_val_y = train_test_split(stop_x, stop_y, test_size=0.2, random_state=42)
    stop_train_x = scaler.fit_transform(stop_train_x)
    stop_val_x = scaler.transform(stop_val_x)
    stop_model, stop_eval = _fit_stage_model(stop_train_x, stop_train_y, stop_val_x, stop_val_y, stop_x.shape[1], 3, [64, 32, 16, 8, 8], 0.01)

    dyn_x = x_stage1.loc[y_stage1.values == 1, :]
    dyn_y_raw = train.loc[y_stage1.values == 1, "Activity"].astype(str)
    dyn_encoder = LabelEncoder()
    dyn_y = dyn_encoder.fit_transform(dyn_y_raw)
    dyn_train_x, dyn_val_x, dyn_train_y, dyn_val_y = train_test_split(dyn_x, dyn_y, test_size=0.2, random_state=42)
    dyn_train_x = scaler.fit_transform(dyn_train_x)
    dyn_val_x = scaler.transform(dyn_val_x)
    dyn_model, dyn_eval = _fit_stage_model(dyn_train_x, dyn_train_y, dyn_val_x, dyn_val_y, dyn_x.shape[1], 3, [64, 64, 16, 8, 8], 0.001)

    x_test = test.drop(columns=["Activity", "is_dynamic"])
    y_test = test["Activity"].astype(str)
    x_test = scaler.fit_transform(x_test)
    stage1_pred = np.argmax(stage1_model.predict(x_test, verbose=0), axis=1)
    final_pred: list[str] = []
    for idx, stage_pred in enumerate(stage1_pred):
        row = x_test[idx : idx + 1]
        if stage_pred == 0:
            pred = int(np.argmax(stop_model.predict(row, verbose=0), axis=1)[0])
            final_pred.append(str(stop_encoder.inverse_transform([pred])[0]))
        else:
            pred = int(np.argmax(dyn_model.predict(row, verbose=0), axis=1)[0])
            final_pred.append(str(dyn_encoder.inverse_transform([pred])[0]))
    pipeline_eval = evaluate_predictions(y_test.tolist(), final_pred, labels=sorted(y_test.unique().tolist()))

    payload = {
        "stage1": asdict(stage1_eval),
        "static_stage": asdict(stop_eval),
        "dynamic_stage": asdict(dyn_eval),
        "pipeline": asdict(pipeline_eval),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "staged_results.json", payload)
    return payload
