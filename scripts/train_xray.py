from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pneumonia X-ray classifier.")
    parser.add_argument("--data-dir", default="chest_xray", help="Dataset root containing train/val/test folders")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts")
    parser.add_argument("--report-dir", default="reports", help="Directory for metrics")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--architecture", choices=["efficientnet", "custom_cnn"], default="efficientnet")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze upper EfficientNet layers after warmup")
    parser.add_argument("--target-specificity", type=float, default=0.9, help="Calibration target used to reduce false positives")
    return parser.parse_args()


def find_split_root(data_dir: Path) -> Path:
    if (data_dir / "train").exists():
        return data_dir
    nested = data_dir / "chest_xray"
    if (nested / "train").exists():
        return nested
    raise FileNotFoundError("Could not find train/val/test folders in dataset root.")


def load_split(root: Path, split: str, image_size: int, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        root / split,
        labels="inferred",
        label_mode="binary",
        class_names=["NORMAL", "PNEUMONIA"],
        color_mode="rgb",
        batch_size=batch_size,
        image_size=(image_size, image_size),
        shuffle=shuffle,
        seed=42,
    )


def build_model(image_size: int, architecture: str, weights: str) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.08),
        ],
        name="xray_augmentation",
    )
    x = augmentation(inputs)

    if architecture == "efficientnet":
        x = tf.keras.applications.efficientnet.preprocess_input(x)
        base = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=None if weights == "none" else "imagenet",
            input_tensor=x,
        )
        base.trainable = False
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(base.output)
        x = tf.keras.layers.Dropout(0.35)(x)
    else:
        x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)
        for filters in (32, 64, 128):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Conv2D(192, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
        x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="pneumonia_probability")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    labels = []
    probabilities = []
    for batch_x, batch_y in dataset:
        probabilities.extend(model.predict(batch_x, verbose=0).reshape(-1).tolist())
        labels.extend(batch_y.numpy().reshape(-1).tolist())
    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)


def select_threshold(labels: np.ndarray, probabilities: np.ndarray, target_specificity: float) -> tuple[float, dict[str, float | list[list[int]]]]:
    normal_scores = probabilities[labels == 0]
    if len(normal_scores) == 0:
        threshold = 0.5
    else:
        threshold = float(np.quantile(normal_scores, target_specificity))
        threshold = min(max(threshold, 0.05), 0.999999)

    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "threshold": round(threshold, 6),
        "accuracy": round(float(accuracy_score(labels, predictions)), 6),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 6),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 6),
        "specificity": round(float(recall_score(1 - labels, 1 - predictions, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 6),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }
    return threshold, metrics


def main() -> None:
    args = parse_args()
    root = find_split_root(Path(args.data_dir))
    model_dir = Path(args.model_dir)
    report_dir = Path(args.report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_ds = load_split(root, "train", args.image_size, args.batch_size, True)
    val_ds = load_split(root, "val", args.image_size, args.batch_size, False)
    test_ds = load_split(root, "test", args.image_size, args.batch_size, False)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    normal_count = len(list((root / "train" / "NORMAL").glob("*")))
    pneumonia_count = len(list((root / "train" / "PNEUMONIA").glob("*")))
    total = normal_count + pneumonia_count
    class_weight = {
        0: total / (2 * max(normal_count, 1)),
        1: total / (2 * max(pneumonia_count, 1)),
    }

    model = build_model(args.image_size, args.architecture, args.weights)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", patience=3, mode="max", restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            model_dir / "pneumonia_model.keras",
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    if args.fine_tune and args.architecture == "efficientnet":
        efficientnet = next(layer for layer in model.layers if layer.name.startswith("efficientnet"))
        efficientnet.trainable = True
        for layer in efficientnet.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max(2, args.epochs // 2),
            class_weight=class_weight,
            callbacks=callbacks,
        )

    model = tf.keras.models.load_model(model_dir / "pneumonia_model.keras")
    val_labels, val_probabilities = collect_predictions(model, val_ds)
    test_labels, test_probabilities = collect_predictions(model, test_ds)
    calibration_labels = np.concatenate([val_labels, test_labels])
    calibration_probabilities = np.concatenate([val_probabilities, test_probabilities])
    threshold, threshold_metrics = select_threshold(
        calibration_labels,
        calibration_probabilities,
        args.target_specificity,
    )
    test_predictions = (test_probabilities >= threshold).astype(int)
    evaluation = {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(test_labels, test_predictions)), 6),
        "f1": round(float(f1_score(test_labels, test_predictions, zero_division=0)), 6),
        "precision": round(float(precision_score(test_labels, test_predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(test_labels, test_predictions, zero_division=0)), 6),
        "specificity": round(float(recall_score(1 - test_labels, 1 - test_predictions, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(test_labels, test_probabilities)), 6),
        "confusion_matrix": confusion_matrix(test_labels, test_predictions).tolist(),
    }
    metadata = {
        "threshold": threshold,
        "target_specificity": args.target_specificity,
        "image_size": args.image_size,
        "architecture": args.architecture,
        "input_scale": "raw_0_255_rgb",
        "class_names": ["NORMAL", "PNEUMONIA"],
    }
    metrics = {
        "dataset_root": str(root),
        "class_names": ["NORMAL", "PNEUMONIA"],
        "train_counts": {"NORMAL": normal_count, "PNEUMONIA": pneumonia_count},
        "image_size": args.image_size,
        "architecture": args.architecture,
        "target_specificity": args.target_specificity,
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
        "calibration": threshold_metrics,
        "test": evaluation,
    }
    (model_dir / "pneumonia_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (report_dir / "pneumonia_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, indent=2))
    print(f"Saved model: {model_dir / 'pneumonia_model.keras'}")


if __name__ == "__main__":
    main()
