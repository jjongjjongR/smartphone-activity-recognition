from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

try:
    from scripts._bootstrap import ensure_src_on_path
except ImportError:  # running as a script
    from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from activity_recognition.io import default_raw_paths, read_csv  # noqa: E402
from activity_recognition.metrics import evaluate  # noqa: E402
from activity_recognition.modeling import create_model  # noqa: E402
from activity_recognition.preprocess import drop_nan_rows, encode_labels, split_xy  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a baseline activity recognition classifier.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory containing raw CSVs.")
    p.add_argument("--model", default="rf", help="Model: rf | lr")
    p.add_argument("--target-col", default="Activity", help="Target column name (default: Activity).")
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"), help="Output directory.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = default_raw_paths(args.raw_dir)

    train_df = read_csv(paths.train)
    test_df = read_csv(paths.test)

    x_train, y_train = split_xy(train_df, args.target_col)
    x_test, y_test = split_xy(test_df, args.target_col)

    x_train, y_train = drop_nan_rows(x_train, y_train)
    x_test, y_test = drop_nan_rows(x_test, y_test)

    y_train_enc, le = encode_labels(y_train)
    y_test_enc = le.transform(y_test.astype(str))

    bundle = create_model(args.model, x_train)
    bundle.pipeline.fit(x_train, y_train_enc)

    y_pred = bundle.pipeline.predict(x_test)
    m = evaluate(y_test_enc, y_pred)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": bundle.pipeline, "label_encoder": le}, args.out_dir / "model.joblib")
    (args.out_dir / "metrics.json").write_text(
        json.dumps({"accuracy": m.accuracy, "confusion": m.confusion, "model": bundle.name}, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "classification_report.txt").write_text(m.report, encoding="utf-8")

    print(f"Model: {bundle.name}")
    print(f"Accuracy: {m.accuracy:.4f}")
    print(f"Saved: {args.out_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()

