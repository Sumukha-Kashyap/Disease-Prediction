from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train heart ECG multi-class classifier.")
    parser.add_argument("--data-dir", default="datasets/ecg_images", help="Dataset root containing train/val/test folders")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts")
    parser.add_argument("--report-dir", default="reports", help="Directory for metrics")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--architecture", choices=["efficientnet", "custom_cnn"], default="efficientnet")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze upper EfficientNet layers after warmup")
    return parser.parse_args()


def discover_classes(train_dir: Path) -> list[str]:
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    return sorted([d.name for d in class_dirs])


def load_split(root: Path, split: str, class_names: list[str], image_size: int, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        root / split,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=(image_size, image_size),
        shuffle=shuffle,
        seed=42,
    )


def build_model(image_size: int, num_classes: int, architecture: str, weights: str) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.08),
        ],
        name="ecg_augmentation",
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

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    true_labels = []
    pred_probabilities = []
    for batch_x, batch_y in dataset:
        preds = model.predict(batch_x, verbose=0)
        pred_probabilities.append(preds)
        true_labels.append(batch_y.numpy())
    y_true = np.concatenate(true_labels, axis=0)
    y_pred_prob = np.concatenate(pred_probabilities, axis=0)
    return y_true, y_pred_prob


def main() -> None:
    args = parse_args()
    root = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    report_dir = Path(args.report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    class_names = discover_classes(root / "train")
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes from {root / 'train'}: {class_names}")

    train_ds = load_split(root, "train", class_names, args.image_size, args.batch_size, True)
    val_ds = load_split(root, "val", class_names, args.image_size, args.batch_size, False)
    test_ds = load_split(root, "test", class_names, args.image_size, args.batch_size, False)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    # Class counts and balanced class weights
    train_counts = {}
    for idx, c in enumerate(class_names):
        count = len(list((root / "train" / c).glob("*")))
        train_counts[c] = count

    total_samples = sum(train_counts.values())
    class_weight = {
        i: total_samples / (num_classes * max(train_counts[c], 1))
        for i, c in enumerate(class_names)
    }
    print(f"Train counts: {train_counts}")
    print(f"Class weights: {class_weight}")

    model = build_model(args.image_size, num_classes, args.architecture, args.weights)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, mode="max", restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            model_dir / "heart_ecg_model.keras",
            monitor="val_accuracy",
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
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max(2, args.epochs // 2),
            class_weight=class_weight,
            callbacks=callbacks,
        )

    # Load best saved model for evaluation
    model = tf.keras.models.load_model(model_dir / "heart_ecg_model.keras")
    y_true_cat, y_prob = collect_predictions(model, test_ds)
    y_true = np.argmax(y_true_cat, axis=1)
    y_pred = np.argmax(y_prob, axis=1)

    overall_acc = float(accuracy_score(y_true, y_pred))
    prec_per_class = precision_score(y_true, y_pred, average=None, zero_division=0).tolist()
    rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
    cm = confusion_matrix(y_true, y_pred).tolist()

    per_class_metrics = {}
    for idx, c in enumerate(class_names):
        per_class_metrics[c] = {
            "precision": round(float(prec_per_class[idx]), 4),
            "recall": round(float(rec_per_class[idx]), 4),
            "f1_score": round(float(f1_per_class[idx]), 4),
        }

    evaluation = {
        "accuracy": round(overall_acc, 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class_metrics,
        "confusion_matrix": cm,
    }

    metadata = {
        "image_size": args.image_size,
        "architecture": args.architecture,
        "class_names": class_names,
        "num_classes": num_classes,
        "input_scale": "raw_0_255_rgb",
        "approach": "multiclass_softmax",
    }

    metrics = {
        "dataset_root": str(root),
        "class_names": class_names,
        "train_counts": train_counts,
        "image_size": args.image_size,
        "architecture": args.architecture,
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
        "test": evaluation,
    }

    (model_dir / "heart_ecg_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (report_dir / "heart_ecg_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, indent=2))
    print(f"Saved heart ECG model: {model_dir / 'heart_ecg_model.keras'}")
    print(f"Saved heart ECG metadata: {model_dir / 'heart_ecg_metadata.json'}")
    print(f"Saved heart ECG metrics: {report_dir / 'heart_ecg_metrics.json'}")


if __name__ == "__main__":
    main()
