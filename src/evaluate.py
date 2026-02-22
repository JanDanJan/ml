import argparse
import mlflow

from common.config import load_config
from common.paths import ensure_dirs
from engines import tabular_sklearn, nlp_hf

ENGINE_REGISTRY = {
    "tabular_sklearn": tabular_sklearn,
    "nlp_hf": nlp_hf,
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None, help="Optional: log eval results into an existing MLflow run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs()

    mlflow.set_experiment(cfg.experiment_name)
    engine = ENGINE_REGISTRY[cfg.engine]

    engine.evaluate(cfg.raw, run_id=args.run_id)
    print("✅ Eval complete. Check reports/ and MLflow UI.")

if __name__ == "__main__":
    main()