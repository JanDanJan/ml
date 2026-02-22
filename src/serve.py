import argparse
from common.config import load_config
from engines import tabular_sklearn, nlp_hf

ENGINE_REGISTRY = {
    "tabular_sklearn": tabular_sklearn,
    "nlp_hf": nlp_hf,
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    engine = ENGINE_REGISTRY[cfg.engine]
    engine.serve(cfg.raw, port=args.port)

if __name__ == "__main__":
    main()