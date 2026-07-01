from __future__ import annotations

import argparse

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from common import ensure_dir, save_classification_report, save_confusion_matrix, save_json


def extract_features(directory: str, batch_size: int) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    datagen = ImageDataGenerator(rescale=1.0 / 255)
    generator = datagen.flow_from_directory(
        directory,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=False,
    )
    model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    features = model.predict(generator, verbose=1)
    labels = generator.classes
    class_names = list(generator.class_indices.keys())
    return features, labels, class_names, generator.class_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hybrid MobileNetV2 feature extractor + XGBoost classifier.")
    parser.add_argument("--train-dir", required=True, help="Training directory arranged by class.")
    parser.add_argument("--test-dir", required=True, help="Testing directory arranged by class.")
    parser.add_argument("--output-dir", default="outputs/hybrid_mobilenet_xgboost", help="Output directory.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)

    train_features, train_labels, class_names, class_indices = extract_features(args.train_dir, args.batch_size)
    test_features, test_labels, _, _ = extract_features(args.test_dir, args.batch_size)

    classifier = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_names),
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="mlogloss",
        random_state=42,
    )
    classifier.fit(train_features, train_labels)

    predictions = classifier.predict(test_features)
    accuracy = accuracy_score(test_labels, predictions)
    print(f"Test accuracy: {accuracy:.4f}")

    save_classification_report(test_labels, predictions, class_names, output_dir)
    save_confusion_matrix(test_labels, predictions, class_names, output_dir)
    save_json(
        {
            "accuracy": accuracy,
            "class_names": class_names,
            "class_indices": class_indices,
            "model": "MobileNetV2 feature extractor + XGBoost",
        },
        output_dir / "metrics.json",
    )
    classifier.save_model(output_dir / "xgboost_classifier.json")


if __name__ == "__main__":
    main()
