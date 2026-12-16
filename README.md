# Next-pitch prediction with a GNN-Transformer

Predict the type of the next MLB pitch **before it is thrown**, from the game state, the pitcher's previous pitches in the game, the pitcher's season-to-date mix, and a pitcher↔batter matchup graph built from the prior season.

- **Data:** 4,262,620 regular-season Statcast pitches (2021–2026), via `pybaseball`
- **ETL:** PySpark, run on **AWS EMR Serverless** (EMR 7.9 / Spark 3.5) and locally; the two outputs are identical row for row
- **Model:** PyTorch Geometric `TransformerConv` graph encoder + Transformer sequence encoder
- **Serving:** ONNX Runtime in an AWS Lambda container behind API Gateway (SAM; deployed in us-east-1, end-to-end **P95 125 ms** from California)

## Results

Test set = 2026-07-01 → end of the 2026 regular season (337,159 pitches), never used for model selection. Train on 2025 (graph from 2024), validate on 2026 through June 30 (graph from 2025). 7 classes: FF, SI, FC, SL (incl. sweeper/slurve), CU (incl. knuckle-curve), CH, FS.

| Model | Test acc | Top-2 acc | Macro-F1 | Log loss | 3-group acc* | Acc, new pitchers** |
|---|---|---|---|---|---|---|
| Majority class (four-seam) | 31.2% | 47.8% | 0.068 | — | 56.0% | 34.7% |
| Pitcher's prior-season mix | 37.2% | 62.7% | 0.235 | 1.567 | 56.2% | 34.7% |
| Pitcher's prior-season mix by count | 37.9% | 63.3% | 0.281 | 1.543 | 56.6% | 34.7% |
| Gradient boosting (tabular, same features) | 44.2% | 72.0% | 0.390 | 1.298 | 58.9% | 45.4% |
| **GNN-Transformer** | **45.2%** | **72.8%** | **0.406** | 1.268 | **59.7%** | **46.3%** |
| Same model, graph removed (ablation) | 45.0% | 72.7% | 0.397 | **1.265** | 59.5% | 46.2% |

\* fastball / breaking / offspeed. \*\* pitchers with no prior-season history (18.9% of test pitches).

**Earlier evaluation (train 2022, test 2023 H2; archived in `artifacts/eval_2023/`):** GNN-Transformer 48.1% (top-2 76.8%, log loss 1.187), graph removed 48.1%, gradient boosting 46.9% (log loss 1.336), majority 32.1%.

**What the numbers say**
- The neural model beats a tuned tabular baseline by about 1 point of accuracy and has lower log loss (1.27 vs 1.30 on 2026; 1.19 vs 1.34 on 2023). The gain comes from the **Transformer over the pitcher's recent pitches**.
- **The matchup graph adds nothing measurable** once season-to-date pitcher mixes are features: +0.2 points on 2026 (with slightly worse log loss) and 0.0 on 2023. In an earlier version without season-to-date features (`artifacts/eval_2023/v1_no_season_to_date/`), the graph was worth +0.9 points (45.6% vs 44.7%). Most of what it contributed was pitcher-identity information that the season-to-date mix now supplies more directly.
- 2026 is harder to call than 2023 for every model, baselines included (about 3 points lower across the board), so the drop is a season effect rather than a model regression.
- Next-pitch type is genuinely hard to predict: pitchers deliberately randomize.
- Single seed; differences under about 0.3 points should be treated as noise.

**Serving latency** (`serving/bench.py`, 2,000 real 2026 pitches replayed as API requests): P50 0.37 ms, **P95 0.40 ms**, P99 0.42 ms. This is the warm handler in-process on an M-series Mac. It **excludes** network, API Gateway and Lambda cold starts, so it is a lower bound.

**Deployed latency** (`artifacts/deployed_latency.json`, 60 requests from a laptop in California to us-east-1 over one kept-alive HTTPS connection, like a browser): P50 107 ms, **P95 125 ms**. Inside Lambda the handler takes P95 4.9 ms; the rest is network and API Gateway. Opening a new connection per call raises P95 to 313 ms, and a cold start takes about 3 s.

## Design

### Leakage controls
- **No current-pitch measurements as features.** Velocity, movement, location, spin and contact on the pitch being predicted are dropped in the ETL. `tests/test_etl.py` enforces this.
- **Previous pitches only.** Sequence features are lags over the pitcher's pitches in the same game. Pitchouts and intentional balls are dropped as *targets* but kept as history.
- **Season-to-date mixes** come from games strictly before the current one (tested).
- **Prior-season graph.** Node and edge features are built from the season *before* the rows they are used with: train 2025 rows use a 2024 graph, and val/test 2026 rows use a 2025 graph. An earlier draft built the graph from the training rows themselves. That leaks each pitch's own label into its matchup features, and training never saw an unknown pitcher while about 19% of test pitches are rookies or call-ups.
- **Time-based splits.** Train: 2025 season (708,769 pitches). Val: 2026 through June 30 (375,473). Test: 2026 from July 1 (337,159). Epochs are selected on validation log loss; test is evaluated once.

### Model (`src/pitchgnn/model.py`, ~265K params)
- **Graph encoder:** a heterogeneous graph with pitcher and batter nodes (index 0 = unknown player) and an edge for every matchup in the prior season (~146K per season). Two `HeteroConv(TransformerConv)` layers with edge features, plus residual and LayerNorm.
  - Pitcher node features: pitch mix overall, when ahead, when behind, with 2 strikes, and vs same/opposite-hand batters; handedness; volume.
  - Batter node features: mix faced overall and with 2 strikes; handedness; volume.
  - Edge features: matchup volume and matchup pitch mix.
- **Sequence encoder:** the pitcher's last 8 pitches in the game, each with class, outcome (ball / called strike / whiff / foul / in play), velocity, location and a same-at-bat flag. A CLS token and a 2-layer Transformer encoder.
- **Head:** an MLP over [pitcher emb, batter emb, CLS, context, pitcher emb ⊙ context].
- **Serving:** message passing is run once on the latest season's graph (2026), and the embeddings are frozen into the ONNX file as lookup tables, so serving needs no torch or graph library.

## Reproduce

Requires Python 3.11+, Java 17+ (`JAVA_HOME`) for Spark, and ~5 GB of disk.

```bash
pip install -r requirements.txt
make data       # download 2021-2026 Statcast (~2.6 GB CSV)
make etl        # Spark -> data/processed/pitches (parquet, 4.26M rows)
make baselines  # artifacts/baselines.json
make train      # artifacts/gnn_transformer.{pt,json}   (~5 min on Apple MPS)
make ablation   # artifacts/no_graph.{pt,json}
make export     # serving/model/pitch_model.onnx + meta.json
make bench      # artifacts/latency.json
make test
```

**ETL on AWS EMR Serverless:** `BUCKET=... APP_ID=... ROLE_ARN=... ./scripts/emr_serverless_submit.sh` uploads the six season CSVs and both ETL scripts to S3 and runs them as EMR Serverless Spark jobs (EMR 7.9.0, Spark 3.5). Both ETLs were run this way on all 2021–2026 data (`artifacts/emr_serverless_runs.json`):

| Job | Runtime | vCPU-hours | Output rows |
|---|---|---|---|
| Next-pitch ETL | 2.0 min | 0.36 | 4,262,620 |
| Classification ETL | 4.6 min | 0.89 | 4,246,564 |

Total cost was about $0.10. Each EMR output was compared with the local Spark 4 output row by row (82 and 33 columns, numeric tolerance 1e-9): **0 mismatching values**, so the models can be trained from either. The application is capped at 16 vCPU / 64 GB and auto-stops after 5 idle minutes; the job role can only access its one bucket. `scripts/emr_submit.sh` is the equivalent for a classic EMR cluster.

## Serving API (deployed)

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
- API throttling: 1 req/s, burst 2. A full month at that rate is about 2.6M requests, roughly $4.30, so the worst case stays under $5/month.
- Lambda concurrency: not reserved (new AWS accounts allow only 10 concurrent Lambda runs and refuse reservations); the 1 req/s throttle bounds it instead.
- AWS Budgets (account-wide, $5/month): email at $2 actual and at 100% forecasted; at $4 actual, an SNS-triggered function throttles the API to 0 and sets Lambda concurrency to 0. Budgets refresh a few times a day, so the shut-off lags spend; `serving/restore_api.sh` turns the API back on (a plain `sam deploy` does not, since the template is unchanged).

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
- **Splits:** train on 2021–25 (3.54M pitches), validate on the first half of 2026, test on the second half (337K pitches; 12% from pitchers with no 2021–25 history, the "debut" group). The configuration was chosen on validation in the earlier 2023 run and kept unchanged.
- **Fingerprints:** debuting pitchers' fingerprints use that window's *unlabeled* tracking data, as MLB's daily arsenal-detection job does. Known pitchers keep their training-window fingerprint.

| Test set (2026 H2) | Accuracy | Known | Debut | In-arsenal % | Log loss |
|---|---|---|---|---|---|
| League GBM (no identity) | 90.9% | 90.9% | 90.5% | 94.3% | 0.252 |
| **PitchNet** | 94.3% | 94.8% | **90.6%** | 98.0% | **0.198** |
| PitchNet + kNN-average debut init | 94.1% | 94.8% | 89.4% | 97.9% | 0.208 |
| PitchNet-GNN (similarity graph) | **94.3%** | **95.1%** | 88.5% | 98.0% | 0.201 |

"Ground truth" is Statcast's own published classification, which is itself the output of MLB's model plus manual review. These numbers measure agreement with MLB's labels. In-arsenal % is how often the prediction is a pitch that makes up at least 2% of that pitcher's pitches in the window.

**Earlier evaluation (train 2021–22, test 2023 H2; `artifacts/eval_2023/classify_results.json`):** League GBM 91.1% (debut 90.4%), PitchNet 93.8% (known 94.6%, debut 89.5%), kNN init 93.5% (debut 88.1%), PitchNet-GNN 93.3% (known 94.5%, debut 87.3%).

**Findings**
- Reproducing PitchNet works: pitcher embeddings add +3.9 points over the identity-free league model on known pitchers (94.8% vs 90.9%).
- **The graph helps known pitchers a little and hurts debuts.** With five training seasons the GNN is now best on known pitchers (95.1% vs 94.8%) and ties PitchNet overall, but it is 2 points worse on debuts, as is the kNN-average initialization. That debut result held in both evaluations. Arsenals that look similar in tracking data don't reliably share pitch names: the article notes that labels follow what *the pitcher* calls the pitch, so one pitcher's cutter is another's slider. Borrowing neighbours' embeddings imports their naming conventions.
- Also tried, and rejected on validation: during training, giving masked pitchers a noisy fingerprint from their first 150 pitches (`--debut-fp`) to mimic real debuts. Debut validation accuracy fell from about 87% to 85.5%.
- For debuting pitchers, the identity-free GBM is as good as PitchNet (90.5% vs 90.6%) and needs no pitcher history. A practical system would route debut pitches to it until a pitcher has history.
- Single seed; MPS training is not bit-deterministic. On individual rookies the GNN swings widely between seeds (e.g. 70%–98% on one 2025 debut across three seeds), so per-pitcher results need several seeds.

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
scripts/        download_statcast.py, emr_serverless_submit.sh (recorded EMR run), emr_submit.sh (classic EMR)
tests/          ETL leakage/lag tests, feature/graph/model tests, serving parity tests
notebooks/      01_initial_sketch.ipynb (original exploration; superseded by src/)
artifacts/      metrics JSON + checkpoints for the 2026 evaluation; eval_2023/ = earlier 2022→2023 run
                (incl. v1 without season-to-date features)
```
