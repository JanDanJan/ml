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
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs()

    mlflow.set_experiment(cfg.experiment_name)
    engine = ENGINE_REGISTRY[cfg.engine]

    run_id = engine.train(cfg.raw, run_name=cfg.run_name)
    print(f"✅ Train complete. MLflow run_id={run_id}")

if __name__ == "__main__":
    main()