from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import ensure_dir, save_classification_report, save_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved prediction CSV.")
    parser.add_argument("--predictions", required=True, help="CSV with y_true and y_pred columns.")
    parser.add_argument("--classes", required=True, help="Text file with one class name per line.")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    data = pd.read_csv(args.predictions)
    class_names = [line.strip() for line in Path(args.classes).read_text(encoding="utf-8").splitlines() if line.strip()]

    if "y_true" not in data.columns or "y_pred" not in data.columns:
        raise ValueError("Prediction CSV must contain y_true and y_pred columns.")

    save_classification_report(data["y_true"], data["y_pred"], class_names, output_dir)
    save_confusion_matrix(data["y_true"], data["y_pred"], class_names, output_dir)


if __name__ == "__main__":
    main()
