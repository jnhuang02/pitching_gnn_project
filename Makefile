# Requires: Python env from requirements.txt, Java 17+ for Spark (JAVA_HOME).
PY ?= python
export PYTHONPATH := src
SEASONS := 2021 2022 2023

.PHONY: data etl baselines train ablation export bench test all

data:        ## download raw Statcast CSVs (~1.3 GB)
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

test:
	$(PY) -m pytest -q tests

all: data etl baselines train ablation export bench test
