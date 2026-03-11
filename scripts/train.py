from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts._bootstrap import ensure_src_on_path
except ImportError:  # running as a script
    from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from activity_recognition.notebook_workflows import run_baseline_workflow, run_staged_workflow  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run notebook-aligned smartphone activity workflows.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory containing raw CSVs.")
    p.add_argument("--mode", choices=["baseline", "staged", "all"], default="all")
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"), help="Output directory.")
    p.add_argument("--epochs", type=int, default=100, help="Epochs for baseline deep models.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size for baseline deep models.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode in {"baseline", "all"}:
        baseline = run_baseline_workflow(
            args.raw_dir,
            args.out_dir / "baseline",
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(f"Baseline best model: {baseline['best']['model']} ({baseline['best']['scaler']})")
        print(f"Baseline val acc: {baseline['best']['val_acc']:.4f}")

    if args.mode in {"staged", "all"}:
        staged = run_staged_workflow(args.raw_dir, args.out_dir / "staged")
        print(f"Staged pipeline accuracy: {staged['pipeline']['accuracy']:.4f}")


if __name__ == "__main__":
    main()

