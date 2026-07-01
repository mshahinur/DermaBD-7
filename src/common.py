from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


DEFAULT_CLASSES = [
    "Athlete's Foot",
    "Chickenpox",
    "Healthy Skin",
    "Melanoma",
    "Nail Fungus",
    "Other Diseases",
    "Ringworm",
]


def ensure_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_classification_report(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    class_names: list[str],
    output_dir: str | Path,
) -> dict:
    output_dir = ensure_dir(output_dir)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    text_report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(text_report, encoding="utf-8")
    save_json(report, output_dir / "classification_report.json")
    return report


def save_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    class_names: list[str],
    output_dir: str | Path,
    filename: str = "confusion_matrix.png",
) -> None:
    output_dir = ensure_dir(output_dir)
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


def save_training_curves(
    history: dict[str, list[float]],
    output_dir: str | Path,
    filename: str = "training_curves.png",
) -> None:
    output_dir = ensure_dir(output_dir)
    plt.figure(figsize=(12, 5))

    if "train_accuracy" in history and "test_accuracy" in history:
        plt.subplot(1, 2, 1)
        plt.plot(history["train_accuracy"], label="Train Accuracy")
        plt.plot(history["test_accuracy"], label="Test Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy")
        plt.legend()

    if "train_loss" in history and "test_loss" in history:
        plt.subplot(1, 2, 2)
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["test_loss"], label="Test Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Loss")
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


def class_names_from_directory(path: str | Path) -> list[str]:
    return sorted([p.name for p in Path(path).iterdir() if p.is_dir()])


def normalize_predictions(predictions: np.ndarray) -> np.ndarray:
    if predictions.ndim == 2:
        return np.argmax(predictions, axis=1)
    return predictions.astype(int)
