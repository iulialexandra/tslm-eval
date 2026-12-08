# Shortcuts. Every target is a few plain commands; the README explains them.
BIN := .venv/bin
LOCATIONS := src tests noxfile.py

.PHONY: setup fmt lint check test cluster cluster-down demo-local

# The environment is created with uv if it is installed, which also fetches
# Python 3.10, the version the SkyPilot pods run. Without uv, python3 has to be
# 3.10 or newer.
setup:            ## environment with the package, SkyPilot and the development tools
	@if command -v uv >/dev/null; then \
		test -e .venv || uv venv --python 3.10 .venv; \
		uv pip install --python $(BIN)/python -e ".[sky,dev]"; \
	else \
		test -e .venv || python3 -m venv .venv; \
		$(BIN)/pip install -e ".[sky,dev]"; \
	fi

fmt:              ## format the code and sort the imports
	$(BIN)/ruff format $(LOCATIONS)
	$(BIN)/ruff check --fix-only $(LOCATIONS)

lint:             ## format, style and programming errors
	$(BIN)/ruff format --check $(LOCATIONS)
	$(BIN)/ruff check $(LOCATIONS)

check:            ## static type check
	$(BIN)/pyright --pythonpath $(BIN)/python $(LOCATIONS)

test:             ## the test suite, no cluster needed
	$(BIN)/python -m pytest

cluster:          ## local Kubernetes cluster for SkyPilot, with the store mounted
	scripts/cluster.sh up

cluster-down:
	scripts/cluster.sh down

# Everything once with local processes instead of SkyPilot. Training runs in
# the background and takes a second per epoch, so the evaluations can be seen
# to happen while it trains. The watcher stops after eight idle seconds.
demo-local:
	$(BIN)/tslm-eval prepare --config configs/data/synthetic.yaml
	$(BIN)/tslm-eval register --config configs/models/baseline.yaml
	FAULT_FROM=7 EPOCH_SECONDS=1 $(BIN)/tslm-eval train --config configs/training/toy.yaml & \
	SIM_MS=5 $(BIN)/tslm-eval watch --config configs/watch/local.yaml --workers 4 \
		--until_idle 8 --prune true; wait
	$(BIN)/tslm-eval scores --run demo
