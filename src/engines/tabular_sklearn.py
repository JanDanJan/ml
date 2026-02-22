from __future__ import annotations

import os
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
)

def _load_data(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.Series]:
    data_cfg = cfg["data"]
    if data_cfg["source"] == "sklearn_breast_cancer":
        ds = load_breast_cancer(as_frame=True)
        X = ds.data
        y = ds.target
        return X, y

    if data_cfg["source"] == "csv":
        path = data_cfg["path"]
        target = data_cfg["target_col"]
        df = pd.read_csv(path)
        y = df[target]
        X = df.drop(columns=[target])
        return X, y

    raise ValueError(f"Unknown data.source={data_cfg['source']}")

def _infer_cols(X: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    # Auto-detect: object/category => categorical, else numeric
    cat = [c for c in X.columns if str(X[c].dtype) in ("object", "category", "bool")]
    num = [c for c in X.columns if c not in cat]
    return num, cat

def _build_pipeline(X: pd.DataFrame, cfg: Dict[str, Any]) -> Pipeline:
    num_cols, cat_cols = _infer_cols(X, cfg)

    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
    )

    model_cfg = cfg["model"]
    mtype = model_cfg["type"]
    params = model_cfg.get("params", {})

    if mtype == "logreg":
        model = LogisticRegression(**params)
    elif mtype == "rf":
        model = RandomForestClassifier(**params)
    else:
        raise ValueError(f"Unknown model.type={mtype}")

    return Pipeline(steps=[("prep", preprocess), ("model", model)])

def _metrics(y_true, y_pred, y_proba: Optional[np.ndarray]) -> Dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out

def _save_plots(y_true, y_pred, y_proba, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    if y_proba is not None:
        RocCurveDisplay.from_predictions(y_true, y_proba)
        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig(out_dir / "roc_curve.png", dpi=150)
        plt.close()

        PrecisionRecallDisplay.from_predictions(y_true, y_proba)
        plt.title("Precision-Recall Curve")
        plt.tight_layout()
        plt.savefig(out_dir / "pr_curve.png", dpi=150)
        plt.close()

def _artifact_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    base = Path(cfg["artifacts"]["dir"])
    return {
        "base": base,
        "model": base / "model.joblib",
        "meta": base / "meta.json",
        "last_run": base / "last_run_id.txt",
    }

def train(cfg: Dict[str, Any], run_name: str = "run") -> str:
    X, y = _load_data(cfg)
    split = cfg["split"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=split.get("test_size", 0.2),
        random_state=split.get("random_state", 42),
        stratify=y if split.get("stratify", True) else None,
    )

    pipe = _build_pipeline(X_train, cfg)

    with mlflow.start_run(run_name=run_name) as run:
        # Log config-ish params
        mlflow.log_param("engine", "tabular_sklearn")
        mlflow.log_param("data_source", cfg["data"]["source"])
        mlflow.log_param("model_type", cfg["model"]["type"])
        for k, v in cfg["model"].get("params", {}).items():
            mlflow.log_param(f"model__{k}", v)

        # Train
        pipe.fit(X_train, y_train)

        # Evaluate on val (during train run)
        y_pred = pipe.predict(X_val)
        y_proba = None
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_val)[:, 1]

        mets = _metrics(y_val, y_pred, y_proba)
        mlflow.log_metrics({f"val_{k}": v for k, v in mets.items()})

        # Save artifacts locally
        paths = _artifact_paths(cfg)
        paths["base"].mkdir(parents=True, exist_ok=True)

        joblib.dump(pipe, paths["model"])
        meta = {
            "columns": list(X.columns),
            "target": str(getattr(y, "name", "target")),
        }
        paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        paths["last_run"].write_text(run.info.run_id, encoding="utf-8")

        # Plots + log artifacts
        plots_dir = Path("reports/tabular/plots")
        _save_plots(y_val, y_pred, y_proba, plots_dir)

        mlflow.log_artifacts("reports/tabular", artifact_path="reports")

        # Log model to MLflow (so you can load/serve from MLflow too)
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        return run.info.run_id

def evaluate(cfg: Dict[str, Any], run_id: Optional[str] = None):
    X, y = _load_data(cfg)
    split = cfg["split"]

    # Recreate same split logic (for real projects: persist split indices)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=split.get("test_size", 0.2),
        random_state=split.get("random_state", 42),
        stratify=y if split.get("stratify", True) else None,
    )

    paths = _artifact_paths(cfg)
    pipe = joblib.load(paths["model"])

    y_pred = pipe.predict(X_val)
    y_proba = pipe.predict_proba(X_val)[:, 1] if hasattr(pipe, "predict_proba") else None
    mets = _metrics(y_val, y_pred, y_proba)

    out_dir = Path("reports/tabular")
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_plots(y_val, y_pred, y_proba, plots_dir)

    (out_dir / "metrics.json").write_text(json.dumps(mets, indent=2), encoding="utf-8")

    # Log to MLflow
    if run_id is None and paths["last_run"].exists():
        run_id = paths["last_run"].read_text(encoding="utf-8").strip()

    if run_id:
        mlflow.start_run(run_id=run_id)
        mlflow.log_metrics({f"eval_{k}": v for k, v in mets.items()})
        mlflow.log_artifacts(str(out_dir), artifact_path="reports_eval")
        mlflow.end_run()
    else:
        with mlflow.start_run(run_name="eval_only"):
            mlflow.log_metrics({f"eval_{k}": v for k, v in mets.items()})
            mlflow.log_artifacts(str(out_dir), artifact_path="reports_eval")

def serve(cfg: Dict[str, Any], port: int = 8000):
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    paths = _artifact_paths(cfg)
    pipe = joblib.load(paths["model"])

    app = FastAPI(title="Tabular Model API")

    class PredictRequest(BaseModel):
        records: list[dict]

    @app.post("/predict")
    def predict(req: PredictRequest):
        df = pd.DataFrame(req.records)
        preds = pipe.predict(df).tolist()
        out = {"predictions": preds}
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(df)[:, 1].tolist()
            out["probabilities"] = probs
        return out

    uvicorn.run(app, host="0.0.0.0", port=port)