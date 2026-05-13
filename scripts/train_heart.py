from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train heart disease prediction model.")
    parser.add_argument("--data", default="heart.csv", help="Path to heart.csv")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts")
    parser.add_argument("--report-dir", default="reports", help="Directory for metrics")
    return parser.parse_args()


def build_candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def get_feature_importance(pipeline: Pipeline) -> list[dict[str, float | str]]:
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = abs(model.coef_[0])
    else:
        values = [0.0] * len(FEATURES)
    ranked = sorted(zip(FEATURES, values), key=lambda item: float(item[1]), reverse=True)
    return [{"feature": name, "importance": round(float(value), 6)} for name, value in ranked]


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    report_dir = Path(args.report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    missing = sorted(set(FEATURES + ["target"]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = data.drop_duplicates().dropna()
    x = data[FEATURES]
    y = data["target"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    candidates = build_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    leaderboard = {}
    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="roc_auc")
        leaderboard[name] = {
            "mean_roc_auc": round(float(scores.mean()), 4),
            "std_roc_auc": round(float(scores.std()), 4),
        }

    best_name = max(leaderboard, key=lambda key: leaderboard[key]["mean_roc_auc"])
    best_pipeline = candidates[best_name]
    best_pipeline.fit(x_train, y_train)

    probabilities = best_pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "selected_model": best_name,
        "rows_after_cleaning": int(len(data)),
        "class_balance": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        "cross_validation": leaderboard,
        "test": {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1": round(float(f1_score(y_test, predictions)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "classification_report": classification_report(y_test, predictions, output_dict=True),
        },
        "feature_importance": get_feature_importance(best_pipeline),
    }

    artifact = {
        "pipeline": best_pipeline,
        "features": FEATURES,
        "threshold": 0.5,
        "selected_model": best_name,
        "top_features": metrics["feature_importance"],
    }
    joblib.dump(artifact, model_dir / "heart_model.joblib")
    (report_dir / "heart_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics["test"], indent=2))
    print(f"Saved model: {model_dir / 'heart_model.joblib'}")


if __name__ == "__main__":
    main()
