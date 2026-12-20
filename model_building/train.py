import os
import json
import joblib
import pandas as pd
from datetime import datetime, timezone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
)
from xgboost import XGBClassifier

DATA_DIR = "data"
MODEL_OUTPUT_PATH = "deployment/best_tourism_model.joblib"
EXPERIMENT_LOG_PATH = "experiments/experiment_log.json"

def train_and_evaluate():
    # 1. Load train/test splits from data directory
    X_train = pd.read_csv(os.path.join(DATA_DIR, "Xtrain.csv"))
    X_test = pd.read_csv(os.path.join(DATA_DIR, "Xtest.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "ytrain.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(DATA_DIR, "ytest.csv")).squeeze()

    # 2. Identify numeric and categorical features
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

    # 3. Compute class weight for imbalanced target
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 2)

    # 4. Build preprocessing + XGBoost pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    xgb_model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_model)
    ])

    # 5. Define hyperparameter grid
    param_grid = {
        "classifier__n_estimators": [100, 150],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__subsample": [0.8, 1.0]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    print("Starting GridSearchCV hyperparameter tuning...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    # 6. Evaluate best model on Train and Test sets
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)[:, 1]

    train_metrics = {
        "accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
        "precision": round(float(precision_score(y_train, y_train_pred)), 4),
        "recall": round(float(recall_score(y_train, y_train_pred)), 4),
        "f1_score": round(float(f1_score(y_train, y_train_pred)), 4)
    }

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "precision": round(float(precision_score(y_test, y_test_pred)), 4),
        "recall": round(float(recall_score(y_test, y_test_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_test_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_test_proba)), 4)
    }

    print("\n=== BEST MODEL PARAMETERS ===")
    print(json.dumps(best_params, indent=2))
    print("\n=== TRAIN METRICS ===")
    print(json.dumps(train_metrics, indent=2))
    print("\n=== TEST METRICS ===")
    print(json.dumps(test_metrics, indent=2))
    print("\n=== CLASSIFICATION REPORT (TEST) ===")
    print(classification_report(y_test, y_test_pred))

    # 7. Log all tuned parameter runs for experimentation tracking
    all_runs = []
    cv_results = grid_search.cv_results_
    for i in range(len(cv_results["params"])):
        all_runs.append({
            "run_id": i + 1,
            "params": cv_results["params"][i],
            "mean_cv_f1": round(float(cv_results["mean_test_score"][i]), 4),
            "std_cv_f1": round(float(cv_results["std_test_score"][i]), 4),
            "mean_train_f1": round(float(cv_results["mean_train_score"][i]), 4)
        })

    experiment_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "XGBClassifier",
        "scale_pos_weight": scale_pos_weight,
        "best_params": best_params,
        "best_cv_f1": round(float(grid_search.best_score_), 4),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "all_tuned_runs": all_runs
    }

    os.makedirs(os.path.dirname(EXPERIMENT_LOG_PATH), exist_ok=True)
    with open(EXPERIMENT_LOG_PATH, "w") as f:
        json.dump(experiment_record, f, indent=2)
    print(f"Experiment tracking log saved to {EXPERIMENT_LOG_PATH}")

    # 8. Save best model for deployment
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(best_model, MODEL_OUTPUT_PATH)
    print(f"Best model saved to {MODEL_OUTPUT_PATH}")

if __name__ == "__main__":
    train_and_evaluate()
