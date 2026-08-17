.PHONY: help install data test mutate smoke train train-sba report readme serve docker mlflow-ui clean

# Where artifacts land. `smoke` writes somewhere separate on purpose: a synthetic
# run must never overwrite the artifacts of a real one, because everything
# downstream (report, README check, the model bundle the API serves) trusts the
# directory it is pointed at. Override either on the command line:
#   make report ARTIFACTS=artifacts/sba
ARTIFACTS ?= artifacts
FIXTURE_ARTIFACTS ?= artifacts/fixture

help:
	@echo "make install   install dependencies"
	@echo "make data      download UCI German Credit into ./data"
	@echo "make test      run the test suite (works without pytest too)"
	@echo "make mutate    prove the leakage tests fail when leakage is introduced"
	@echo "make smoke     train on the synthetic fixture (proves the code runs)"
	@echo "make readme    check every number in README.md against a fixture run"
	@echo "make train     train on German Credit"
	@echo "make train-sba train on SBA national (needs data/SBAnational.csv)"
	@echo "make report    describe a real run   [ARTIFACTS=$(ARTIFACTS)]"
	@echo "make serve     run the scoring API on :8000"
	@echo "make docker    build and run the container"

install:
	pip install -r requirements.txt

data:
	python scripts/get_data.py german

test:
	python scripts/selftest.py

# Corrupts the point-in-time window frame in a temporary copy of the SQL and
# requires the leakage tests to fail. Run it after touching sql/ or the tests
# that guard it: a green `make test` says the tests agree with the code, and only
# this says they would notice if the code were wrong.
mutate:
	python scripts/mutate.py

smoke:
	python -m src.train --dataset fixture --no-mlflow --out $(FIXTURE_ARTIFACTS)

# Regenerates every number quoted in README.md from a fixture run and fails if the
# file disagrees. `smoke` first, since this reads what that run wrote.
readme: smoke
	python scripts/readme_claims.py --artifacts $(FIXTURE_ARTIFACTS) --check

train:
	python -m src.train --dataset german --data data/german.data --out $(ARTIFACTS)

train-sba:
	python -m src.train --dataset sba --data data/SBAnational.csv --nrows 200000 --out $(ARTIFACTS)

# Refuses to describe a fixture run, so `make smoke report` is expected to stop
# here with exit 2. Point it at a real run: `make train report`.
report:
	python scripts/report_metrics.py --artifacts $(ARTIFACTS)

serve:
	uvicorn src.serve:app --reload --port 8000

docker:
	docker build -t credit-scorecard .
	docker run --rm -p 8000:8000 credit-scorecard

mlflow-ui:
	mlflow ui --port 5000

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete
