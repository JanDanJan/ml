from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score

def _paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    out_dir = Path(cfg["train"]["output_dir"])
    return {
        "model_dir": out_dir,
        "last_run": out_dir.parent / "last_run_id.txt",
        "reports_dir": Path("reports/nlp"),
    }

def _load_splits(cfg: Dict[str, Any]):
    dcfg = cfg["data"]
    ds = load_dataset(dcfg["dataset_name"])

    train = ds[dcfg["train_split"]]
    eval_ = ds[dcfg["eval_split"]]

    if dcfg.get("max_train_samples"):
        train = train.select(range(min(len(train), dcfg["max_train_samples"])))
    if dcfg.get("max_eval_samples"):
        eval_ = eval_.select(range(min(len(eval_), dcfg["max_eval_samples"])))

    return train, eval_

def _tokenize_dataset(dataset, tokenizer, text_col: str, max_length: int):
    def tok(batch):
        return tokenizer(
            batch[text_col],
            truncation=True,
            max_length=max_length,
        )
    return dataset.map(tok, batched=True)

def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
    }

def train(cfg: Dict[str, Any], run_name: str = "run") -> str:
    paths = _paths(cfg)
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)

    train_ds, eval_ds = _load_splits(cfg)

    model_name = cfg["model"]["pretrained_name"]
    num_labels = cfg["model"]["num_labels"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    tcfg = cfg["train"]
    text_col = cfg["data"]["text_col"]

    train_tok = _tokenize_dataset(train_ds, tokenizer, text_col, tcfg["max_length"])
    eval_tok = _tokenize_dataset(eval_ds, tokenizer, text_col, tcfg["max_length"])

    # Trainer expects a "labels" column
    label_col = cfg["data"]["label_col"]
    train_tok = train_tok.rename_column(label_col, "labels")
    eval_tok = eval_tok.rename_column(label_col, "labels")

    # Keep only needed columns to avoid warnings
    cols_to_keep = ["input_ids", "attention_mask", "labels"]
    train_tok = train_tok.remove_columns([c for c in train_tok.column_names if c not in cols_to_keep])
    eval_tok = eval_tok.remove_columns([c for c in eval_tok.column_names if c not in cols_to_keep])

    args = TrainingArguments(
        output_dir=str(paths["model_dir"]),
        num_train_epochs=tcfg["epochs"],
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["batch_size"],
        learning_rate=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        seed=int(tcfg["seed"]),
        report_to=[],  # we log to MLflow manually below
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("engine", "nlp_hf")
        mlflow.log_param("dataset", cfg["data"]["dataset_name"])
        mlflow.log_param("pretrained_model", model_name)
        mlflow.log_param("epochs", tcfg["epochs"])
        mlflow.log_param("batch_size", tcfg["batch_size"])
        mlflow.log_param("lr", float(tcfg["lr"]))
        mlflow.log_param("max_length", tcfg["max_length"])

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=eval_tok,
            tokenizer=tokenizer,
            data_collator=collator,
            compute_metrics=_compute_metrics,
        )

        trainer.train()

        eval_metrics = trainer.evaluate()
        # Trainer returns keys like "eval_loss", "eval_accuracy"
        # Log them cleanly
        cleaned = {k.replace("eval_", ""): float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}
        mlflow.log_metrics({f"val_{k}": v for k, v in cleaned.items()})

        # Save model/tokenizer as artifacts for serving
        trainer.save_model(str(paths["model_dir"]))
        tokenizer.save_pretrained(str(paths["model_dir"]))

        paths["last_run"].write_text(run.info.run_id, encoding="utf-8")

        # Also write a small report file
        report_path = paths["reports_dir"] / "metrics.json"
        report_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(paths["reports_dir"]), artifact_path="reports")

        # Log the whole model folder as artifacts (simple + robust)
        mlflow.log_artifacts(str(paths["model_dir"]), artifact_path="model_files")

        return run.info.run_id

def evaluate(cfg: Dict[str, Any], run_id: Optional[str] = None):
    paths = _paths(cfg)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)

    train_ds, eval_ds = _load_splits(cfg)
    tcfg = cfg["train"]

    model_dir = paths["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    eval_tok = _tokenize_dataset(eval_ds, tokenizer, cfg["data"]["text_col"], tcfg["max_length"])
    label_col = cfg["data"]["label_col"]
    eval_tok = eval_tok.rename_column(label_col, "labels")
    cols_to_keep = ["input_ids", "attention_mask", "labels"]
    eval_tok = eval_tok.remove_columns([c for c in eval_tok.column_names if c not in cols_to_keep])

    args = TrainingArguments(
        output_dir=str(model_dir),
        per_device_eval_batch_size=tcfg["batch_size"],
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=eval_tok,
        tokenizer=tokenizer,
        compute_metrics=_compute_metrics,
    )

    eval_metrics = trainer.evaluate()
    cleaned = {k.replace("eval_", ""): float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}

    out_path = paths["reports_dir"] / "eval_metrics.json"
    out_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    if run_id is None and paths["last_run"].exists():
        run_id = paths["last_run"].read_text(encoding="utf-8").strip()

    if run_id:
        mlflow.start_run(run_id=run_id)
        mlflow.log_metrics({f"eval_{k}": v for k, v in cleaned.items()})
        mlflow.log_artifact(str(out_path), artifact_path="reports_eval")
        mlflow.end_run()
    else:
        with mlflow.start_run(run_name="eval_only"):
            mlflow.log_metrics({f"eval_{k}": v for k, v in cleaned.items()})
            mlflow.log_artifact(str(out_path), artifact_path="reports_eval")

def serve(cfg: Dict[str, Any], port: int = 8000):
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn
    import torch

    paths = _paths(cfg)
    model_dir = paths["model_dir"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    label_map = cfg.get("serve", {}).get("labels", {})

    app = FastAPI(title="NLP Model API")

    class PredictRequest(BaseModel):
        texts: list[str]

    @app.post("/predict")
    def predict(req: PredictRequest):
        enc = tokenizer(req.texts, return_tensors="pt", padding=True, truncation=True, max_length=cfg["train"]["max_length"])
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

        labels = [label_map.get(int(i), str(int(i))) for i in preds]
        return {
            "labels": labels,
            "predictions": preds.tolist(),
            "probabilities": probs.tolist(),
        }

    uvicorn.run(app, host="0.0.0.0", port=port)