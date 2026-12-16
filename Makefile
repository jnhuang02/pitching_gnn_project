# Requires: Python env from requirements.txt, Java 17+ for Spark (JAVA_HOME).
PY ?= python
export PYTHONPATH := src
SEASONS := 2021 2022 2023 2024 2025 2026

.PHONY: data etl baselines train ablation export bench test all classify-etl classify

data:        ## download raw Statcast CSVs (~2.6 GB)
	$(PY) scripts/download_statcast.py $(SEASONS)

etl:         ## Spark ETL -> data/processed/pitches (parquet)
	$(PY) -m pitchgnn.etl_spark --input $(foreach y,$(SEASONS),data/raw/statcast_$(y).csv) --output data/processed/pitches

baselines:
	$(PY) -m pitchgnn.baselines

train:
	$(PY) -m pitchgnn.train

ablation:
	$(PY) -m pitchgnn.train --no-graph

export:      ## ONNX + id maps -> serving/model/
	$(PY) -m pitchgnn.export

bench:       ## local warm-handler latency
	$(PY) serving/bench.py

classify-etl:  ## Part 2: tracking features + rolling pitcher scaling -> data/processed/classify
	$(PY) -m pitchgnn.classify.etl --input $(foreach y,$(SEASONS),data/raw/statcast_$(y).csv) --output data/processed/classify

classify:      ## Part 2: league GBM, PitchNet, kNN init, PitchNet-GNN -> artifacts/classify_results.json
	$(PY) -m pitchgnn.classify.run

test:
	$(PY) -m pytest -q tests

all: data etl baselines train ablation export bench test
