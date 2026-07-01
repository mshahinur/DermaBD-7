from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from common import ensure_dir, save_confusion_matrix, save_json, save_training_curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 transfer learning baseline.")
    parser.add_argument("--train-dir", required=True, help="Training directory arranged by class.")
    parser.add_argument("--test-dir", required=True, help="Testing directory arranged by class.")
    parser.add_argument("--output-dir", default="outputs/mobilenetv2", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--fine-tune-layers", type=int, default=100)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    image_size = (224, 224)

    datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = datagen.flow_from_directory(
        args.train_dir,
        target_size=image_size,
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="training",
    )
    val_data = datagen.flow_from_directory(
        args.train_dir,
        target_size=image_size,
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="validation",
    )
    test_data = test_datagen.flow_from_directory(
        args.test_dir,
        target_size=image_size,
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    class_names = list(train_data.class_indices.keys())
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation="relu")(x)
    predictions = Dense(len(class_names), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(learning_rate=args.learning_rate), loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(output_dir / "mobilenetv2_best.keras", monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(train_data, validation_data=val_data, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune_layers > 0:
        base_model.trainable = True
        for layer in base_model.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        model.compile(optimizer=Adam(learning_rate=args.learning_rate / 10), loss="categorical_crossentropy", metrics=["accuracy"])
        fine_history = model.fit(train_data, validation_data=val_data, epochs=max(5, args.epochs // 2), callbacks=callbacks)
        for key, values in fine_history.history.items():
            history.history.setdefault(key, []).extend(values)

    predictions = model.predict(test_data)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_data.classes

    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    save_confusion_matrix(y_true, y_pred, class_names, output_dir)
    save_training_curves(
        {
            "train_accuracy": history.history.get("accuracy", []),
            "test_accuracy": history.history.get("val_accuracy", []),
            "train_loss": history.history.get("loss", []),
            "test_loss": history.history.get("val_loss", []),
        },
        output_dir,
    )
    save_json({"class_names": class_names, "class_indices": train_data.class_indices}, output_dir / "metadata.json")
    model.save(output_dir / "mobilenetv2_final.keras")


if __name__ == "__main__":
    main()
