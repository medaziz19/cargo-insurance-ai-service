import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features.supply_chain_features import CATEGORICAL_COLUMNS, TRAIN_FEATURE_COLUMNS, build_training_features


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _make_calibrator(estimator: Pipeline) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)
    except TypeError:  # pragma: no cover
        return CalibratedClassifierCV(base_estimator=estimator, method="sigmoid", cv=3)


def _chronological_split(frame: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(frame) * (1.0 - test_fraction))
    split_index = max(1, min(split_index, len(frame) - 1))
    train_df = frame.iloc[:split_index].copy()
    test_df = frame.iloc[split_index:].copy()
    return train_df, test_df


def _safe_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_f1 = -1.0
    best_threshold = 0.5
    for threshold in thresholds:
        pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_f1


def _feature_importance_report(classifier: Pipeline) -> list[dict[str, float | str]]:
    preprocessor: ColumnTransformer = classifier.named_steps["preprocessor"]
    model: XGBClassifier = classifier.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        return []

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    rows: list[dict[str, float | str]] = []
    for name, importance in zip(feature_names, importances):
        rows.append(
            {
                "feature": str(name),
                "importance": float(importance),
            }
        )
    rows.sort(key=lambda row: float(row["importance"]), reverse=True)
    return rows


def _to_jsonable(params: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in params.items():
        if isinstance(value, (np.integer, np.int64, np.int32)):
            result[key] = int(value)
        elif isinstance(value, (np.floating,)):
            result[key] = float(value)
        else:
            result[key] = value
    return result


def _build_pipeline(scale_pos_weight: float) -> Pipeline:
    numeric_columns = [col for col in TRAIN_FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", _make_one_hot_encoder(), CATEGORICAL_COLUMNS),
            ("num", StandardScaler(), numeric_columns),
        ]
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=2.0,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "global_supply_chain_risk_2026.csv"
    model_path = root / "app" / "models" / "risk_model.pkl"
    report_path = root / "app" / "models" / "risk_model_report.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    required_columns = {
        "Date",
        "Origin_Port",
        "Destination_Port",
        "Transport_Mode",
        "Product_Category",
        "Distance_km",
        "Weight_MT",
        "Fuel_Price_Index",
        "Geopolitical_Risk_Score",
        "Weather_Condition",
        "Carrier_Reliability_Score",
        "Lead_Time_Days",
        "Disruption_Occurred",
    }
    missing_columns = sorted(required_columns - set(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    sorted_raw = raw_df.sort_values("Date").reset_index(drop=True)

    frame = build_training_features(sorted_raw)
    frame["Disruption_Occurred"] = sorted_raw["Disruption_Occurred"].astype(int)

    train_full_df, test_df = _chronological_split(frame, test_fraction=0.2)
    train_df, val_df = _chronological_split(train_full_df, test_fraction=0.2)

    train_x = train_df[TRAIN_FEATURE_COLUMNS]
    train_y = train_df["Disruption_Occurred"].to_numpy()
    val_x = val_df[TRAIN_FEATURE_COLUMNS]
    val_y = val_df["Disruption_Occurred"].to_numpy()
    test_x = test_df[TRAIN_FEATURE_COLUMNS]
    test_y = test_df["Disruption_Occurred"].to_numpy()

    pos_count = max(1, int(np.sum(train_y == 1)))
    neg_count = max(1, int(np.sum(train_y == 0)))
    scale_pos_weight = float(neg_count / pos_count)

    base_pipeline = _build_pipeline(scale_pos_weight=scale_pos_weight)
    param_grid = {
        "model__n_estimators": [250, 400],
        "model__max_depth": [4, 6],
        "model__learning_rate": [0.03, 0.08],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__min_child_weight": [1, 3],
        "model__reg_lambda": [1.0, 4.0],
    }

    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=TimeSeriesSplit(n_splits=4),
        n_jobs=-1,
        refit=True,
    )
    search.fit(train_x, train_y)

    tuned_pipeline: Pipeline = search.best_estimator_

    calibrator = _make_calibrator(tuned_pipeline)
    calibrator.fit(train_x, train_y)

    val_probabilities = calibrator.predict_proba(val_x)[:, 1]
    decision_threshold, val_best_f1 = _best_threshold(val_y, val_probabilities)

    test_probabilities = calibrator.predict_proba(test_x)[:, 1]
    test_predictions = (test_probabilities >= decision_threshold).astype(int)
    metrics = _safe_metrics(test_y, test_probabilities, test_predictions)
    metrics["decision_threshold"] = float(decision_threshold)
    metrics["validation_best_f1"] = float(val_best_f1)
    metrics["cv_best_roc_auc"] = float(search.best_score_)

    full_x = frame[TRAIN_FEATURE_COLUMNS]
    full_y = frame["Disruption_Occurred"].to_numpy()
    full_pos_count = max(1, int(np.sum(full_y == 1)))
    full_neg_count = max(1, int(np.sum(full_y == 0)))

    final_pipeline = _build_pipeline(scale_pos_weight=float(full_neg_count / full_pos_count))
    final_pipeline.set_params(**search.best_params_)
    final_calibrated = _make_calibrator(final_pipeline)
    final_calibrated.fit(full_x, full_y)

    numeric_columns = [col for col in TRAIN_FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]
    artifact = {
        "model_type": "supply_chain_disruption_xgboost",
        "classifier": final_calibrated,
        "feature_columns": TRAIN_FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": numeric_columns,
        "label_column": "Disruption_Occurred",
        "decision_threshold": float(decision_threshold),
        "best_params": _to_jsonable(search.best_params_),
        "metrics": metrics,
        "training_rows": int(len(frame)),
        "split_strategy": "chronological_80_20_with_train_validation_80_20",
    }

    with open(model_path, "wb") as file:
        pickle.dump(artifact, file)

    report_payload = {
        "metrics": metrics,
        "best_params": artifact["best_params"],
        "decision_threshold": artifact["decision_threshold"],
        "split_strategy": artifact["split_strategy"],
        "top_feature_importance": _feature_importance_report(tuned_pipeline)[:40],
    }
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report_payload, file, indent=2)

    print(f"Model saved to {model_path}")
    print(f"Model report saved to {report_path}")
    print(f"Test metrics: {metrics}")


if __name__ == "__main__":
    main()
