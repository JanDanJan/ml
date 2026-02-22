PY=python
CONFIG ?= configs/tabular.yaml

train:
	$(PY) src/train.py --config $(CONFIG)

eval:
	$(PY) src/evaluate.py --config $(CONFIG)

serve:
	$(PY) src/serve.py --config $(CONFIG)

ui:
	mlflow ui