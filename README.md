# Next-pitch prediction with a GNN-Transformer

Predict the type of the next MLB pitch **before it is thrown**, from the game state, the pitcher's previous pitches in the game, the pitcher's season-to-date mix, and a pitcher↔batter matchup graph built from the prior season.

- **Data:** 2,133,679 regular-season Statcast pitches (2021–2023), via `pybaseball`
- **ETL:** PySpark (runs locally or on EMR unchanged)
- **Model:** PyTorch Geometric `TransformerConv` graph encoder + Transformer sequence encoder
- **Serving:** ONNX Runtime in an AWS Lambda container behind API Gateway (SAM template, **not deployed**)

## Results

Test set = 2023-07-01 → end of 2023 regular season (354,161 pitches), never used for model selection. 7 classes: FF, SI, FC, SL (incl. sweeper/slurve), CU (incl. knuckle-curve), CH, FS.

| Model | Test acc | Top-2 acc | Macro-F1 | Log loss | 3-group acc* | Acc, new pitchers** |
|---|---|---|---|---|---|---|
| Majority class (four-seam) | 32.1% | 48.1% | 0.069 | — | 56.0% | 37.4% |
| Pitcher's prior-season mix | 40.1% | 66.4% | 0.258 | 1.509 | 56.0% | 37.4% |
| Pitcher's prior-season mix by count | 40.9% | 67.0% | 0.306 | 1.488 | 56.6% | 37.4% |
| Gradient boosting (tabular, same features) | 46.9% | 75.7% | 0.404 | 1.336 | 59.0% | 48.2% |
| **GNN-Transformer** | **48.1%** | **76.8%** | **0.427** | **1.187** | **60.2%** | **49.0%** |
| Same model, graph removed (ablation) | 48.1% | 76.7% | 0.430 | 1.187 | 60.1% | 49.1% |

\* fastball / breaking / offspeed. \*\* pitchers with no prior-season history (19.7% of test pitches).

**What the numbers say**
- The neural model beats a tuned tabular baseline by about 1.2 points of accuracy and is much better calibrated (log loss 1.19 vs 1.34). The gain comes from the **Transformer over the pitcher's recent pitches**.
- **The matchup graph adds nothing measurable** once season-to-date pitcher mixes are features: the ablation ties the full model. In an earlier version without season-to-date features (`artifacts/v1_no_season_to_date/`), the graph was worth +0.9 points (45.6% vs 44.7%). Most of what it contributed was pitcher-identity information that the season-to-date mix now supplies more directly.
- Next-pitch type is genuinely hard to predict: pitchers deliberately randomize. 48% across 7 classes is about 1.5× the majority-class rate.
- Single seed; differences under about 0.3 points should be treated as noise.

**Serving latency** (`serving/bench.py`, 2,000 real 2023 pitches replayed as API requests): P50 0.38 ms, **P95 0.43 ms**, P99 0.53 ms. This is the warm handler in-process on an M-series Mac. It **excludes** network, API Gateway and Lambda cold starts, so it is a lower bound, not an end-to-end SLA.

## Design

### Leakage controls
- **No current-pitch measurements as features.** Velocity, movement, location, spin and contact on the pitch being predicted are dropped in the ETL. `tests/test_etl.py` enforces this.
- **Previous pitches only.** Sequence features are lags over the pitcher's pitches in the same game. Pitchouts and intentional balls are dropped as *targets* but kept as history.
- **Season-to-date mixes** come from games strictly before the current one (tested).
- **Prior-season graph.** Node and edge features are built from the season *before* the rows they are used with: train 2022 rows use a 2021 graph, and val/test 2023 rows use a 2022 graph. An earlier draft built the graph from the training rows themselves. That leaks each pitch's own label into its matchup features, and training never saw an unknown pitcher while 20% of test pitches are rookies or call-ups.
- **Time-based splits.** Train: 2022 season (707,566 pitches). Val: 2023 through June 30 (362,716). Test: 2023 from July 1 (354,161). Epochs are selected on validation log loss; test is evaluated once.

### Model (`src/pitchgnn/model.py`, ~265K params)
- **Graph encoder:** a heterogeneous graph with pitcher and batter nodes (index 0 = unknown player) and an edge for every matchup in the prior season (~146K). Two `HeteroConv(TransformerConv)` layers with edge features, plus residual and LayerNorm.
  - Pitcher node features: pitch mix overall, when ahead, when behind, with 2 strikes, and vs same/opposite-hand batters; handedness; volume.
  - Batter node features: mix faced overall and with 2 strikes; handedness; volume.
  - Edge features: matchup volume and matchup pitch mix.
- **Sequence encoder:** the pitcher's last 8 pitches in the game, each with class, outcome (ball / called strike / whiff / foul / in play), velocity, location and a same-at-bat flag. A CLS token and a 2-layer Transformer encoder.
- **Head:** an MLP over [pitcher emb, batter emb, CLS, context, pitcher emb ⊙ context].
- **Serving:** message passing is run once on the latest season's graph (2023), and the embeddings are frozen into the ONNX file as lookup tables, so serving needs no torch or graph library.

## Reproduce

Requires Python 3.11+, Java 17+ (`JAVA_HOME`) for Spark, and ~2 GB of disk.

```bash
pip install -r requirements.txt
make data       # download 2021-2023 Statcast (~1.3 GB CSV)
make etl        # Spark -> data/processed/pitches (parquet, 2.13M rows)
make baselines  # artifacts/baselines.json
make train      # artifacts/gnn_transformer.{pt,json}   (~5 min on Apple MPS)
make ablation   # artifacts/no_graph.{pt,json}
make export     # serving/model/pitch_model.onnx + meta.json
make bench      # artifacts/latency.json
make test
```

**ETL on EMR:** `BUCKET=... CLUSTER_ID=... ./scripts/emr_submit.sh` uploads the CSVs and code and adds a Spark step. The published numbers come from a local Spark run of the same script.

## Serving API (not deployed)

`serving/` contains the Lambda handler, its Dockerfile (numpy + onnxruntime only) and a SAM template:

```bash
sam build -t serving/template.yaml
sam deploy --guided --parameter-overrides AlertEmail=you@example.com
```

`POST /predict` takes the following request (the full schema is in `serving/lambda_handler.py`):

```json
{"pitcher_id": 543037, "batter_id": 660271,
 "state": {"balls": 1, "strikes": 2, "outs": 1, "inning": 6, "on_1b": true, "on_2b": false, "on_3b": false,
           "score_diff": -1, "is_top": true, "stand": "L", "p_throws": "R",
           "pitch_number": 4, "pitcher_game_pitch_count": 67},
 "pitcher_season_counts": {"FF": 812, "SL": 540, "CH": 130},
 "recent_pitches": [{"pitch_type": "SL", "speed": 85.1, "plate_x": 0.3, "plate_z": 1.9,
                     "description": "swinging_strike", "same_at_bat": true}]}
```

and returns `{"prediction": "SL", "probabilities": {...}, "known_pitcher": true, ...}`.

**Cost guards in the template:**
- API throttling: 10 req/s, burst 20.
- Lambda reserved concurrency: 5.
- AWS Budgets email alert at $2/month, actual and forecasted. This budget is account-wide and only notifies.

At hobby traffic, expected cost is near $0 within the free tier, or about $1.65 per 1M requests beyond it.

## Part 2: Pitch classification (MLB's PitchNet + a graph extension)

A separate, much easier task: **label a pitch's type after it is thrown**, from its own tracking data. This is the job MLB's real-time classifier does. The method follows [MLB Pitch Classification](https://technology.mlblogs.com/mlb-pitch-classification-64a1e32ee079) (Schwartz & Sharpe, MLB Technology Blog, 2020). The numbers here are **not comparable** to the next-pitch prediction results above.

- **Features** (`src/pitchgnn/classify/etl.py`, PySpark):
  - velocity, spin rate, spin axis, horizontal/vertical break, release point, extension;
  - **lefties mirrored** to right-handed;
  - **pitcher-relative scaling** from rolling min/max/mean/std over the pitcher's previous 300 pitches. This is the article's "scaled velocity", and it uses no labels and only earlier pitches.
- **Models:**
  - **League GBM:** gradient boosting with no pitcher identity, the article's league-wide classifier (it used XGBoost).
  - **PitchNet:** a shared single-hidden-layer network plus a learned pitcher embedding. Pitcher IDs are randomly masked to a generic ID during training; debuting pitchers use the generic embedding.
  - **PitchNet + kNN average:** debuting pitchers get the mean embedding of their 10 most similar known pitchers. This automates the article's manual "average similar pitchers" initialization.
  - **PitchNet-GNN:** the pitcher embedding comes from GraphSAGE over a kNN pitcher-similarity graph. Similarity is measured on label-free arsenal fingerprints: a velocity × break histogram plus quantiles and release point.
- **Splits:** train on 2021–22 (1.41M pitches), validate on the first half of 2023, test on the second half (353K pitches; 17% from pitchers with no 2021–22 history, the "debut" group). The configuration was chosen on validation.
- **Fingerprints:** debuting pitchers' fingerprints use that window's *unlabeled* tracking data, as MLB's daily arsenal-detection job does. Known pitchers keep their training-window fingerprint.

| Test set | Accuracy | Known | Debut | In-arsenal % | Log loss |
|---|---|---|---|---|---|
| League GBM (no identity) | 91.1% | 91.2% | **90.4%** | 94.6% | 0.256 |
| **PitchNet** | **93.8%** | **94.6%** | 89.5% | **97.3%** | **0.216** |
| PitchNet + kNN-average debut init | 93.5% | 94.6% | 88.1% | 97.2% | 0.240 |
| PitchNet-GNN (similarity graph) | 93.3% | 94.5% | 87.3% | 97.3% | 0.274 |

"Ground truth" is Statcast's own published classification, which is itself the output of MLB's model plus manual review. These numbers measure agreement with MLB's labels. In-arsenal % is how often the prediction is a pitch that makes up at least 2% of that pitcher's pitches in the window.

**Findings**
- Reproducing PitchNet works: pitcher embeddings add +2.7 points over the identity-free league model, almost all on known pitchers (94.6% vs 91.2%).
- **The graph does not help.** The GNN ties PitchNet on known pitchers and is worse on debuts, as is the kNN-average initialization. Arsenals that look similar in tracking data don't reliably share pitch names: the article notes that labels follow what *the pitcher* calls the pitch, so one pitcher's cutter is another's slider. Borrowing neighbours' embeddings imports their naming conventions.
- Also tried, and rejected on validation: during training, giving masked pitchers a noisy fingerprint from their first 150 pitches (`--debut-fp`) to mimic real debuts. Debut validation accuracy fell from about 87% to 85.5%.
- For debuting pitchers, the identity-free GBM is best (90.4%). A practical system would route debut pitches to it until a pitcher has history.
- Single seed; MPS training is not bit-deterministic, and reruns move debut numbers by about ±0.3 points.

Reproduce: `make classify-etl classify` (after `make data`).

## Limitations / next steps
- The graph is static per season. A rolling graph (matchups up to yesterday) would be the fair way to test whether graph structure adds anything beyond season-to-date mixes.
- Pitch classes come from Statcast's own classification, which changed over time (e.g. the 2023 sweeper code). Merging SL/ST/SV avoids artificial label shift but hides the distinction.
- No catcher, umpire or pitch-sequencing-strategy features. Results are from a single seed.

## Layout
```
src/pitchgnn/   config, etl_spark, features (numpy-only, shared with serving), graph, data,
                model, baselines, train, metrics, export
src/pitchgnn/classify/  Part 2: etl (tracking + rolling scaling), features (fingerprints, kNN graph),
                models (PitchNet, PitchNet-GNN), run
serving/        lambda_handler.py, Dockerfile, template.yaml (SAM), bench.py, model/ (ONNX + id maps)
scripts/        download_statcast.py, emr_submit.sh
tests/          ETL leakage/lag tests, feature/graph/model tests, serving parity tests
notebooks/      01_initial_sketch.ipynb (original exploration; superseded by src/)
artifacts/      metrics JSON + checkpoints (incl. v1 run without season-to-date features)
```
