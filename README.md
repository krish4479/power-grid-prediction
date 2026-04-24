# Smart Grid Anomaly Detection

End-to-end deep-learning pipeline for detecting anomalies in smart-meter
telemetry, built on the **Kaggle LEAD (Large-scale Energy Anomaly
Detection)** dataset with a stacked LSTM in PyTorch.

Real LEAD data → feature engineering → 24-hour sliding windows → stacked
LSTM with class-imbalance handling → threshold-tuned anomaly flag with a
precision-recall curve.

---

## 1. Why this matters

Smart-grid operators need early warning when a feeder, transformer, or
commercial meter drifts from its expected envelope. Missing a true fault
(false negative) is far more expensive than investigating a false alarm —
an undetected fault can cascade into equipment failure, outages, or
safety incidents. This project trains a detector that is biased toward
high **Recall** (the safety metric) while still achieving usable
precision via threshold tuning on a held-out validation slice.

---

## 2. Architecture

```
   +------------------+     +------------------+
   |   train.csv      |     | train_features   |        (or a single
   | (meter + label)  |     | (weather + meta) |         lead1.0-small.csv)
   +---------+--------+     +---------+--------+
             \                        /
              \                      /
             +-------------------------+
             |  Phase 1: Merge on      |
             |  (building_id, time)    |
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  Phase 2: Feature       |   +11 cyclic + rolling features
             |  engineering            |   (hour_sin, meter_deviation, …)
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  NaN killer             |   ffill/bfill per building
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  RobustScaler           |   fit on TRAIN only
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  24h Sliding Windows    |   (B, 24, 12) chronological
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  Phase 3: Stacked LSTM  |   LSTM(96) → LSTM(48)
             |  + building embedding   |   building_id → Embed(dim=16)
             |  + dropout + wd         |   concat → FC(24→1) logits
             |  (opt-in bidirectional  |
             |   + attention)          |
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  Phase 4A: Train with   |   BCEWithLogits + sqrt pos_weight
             |  F1-based early stop    |   Adam + weight_decay=1e-4 +
             |  (patience=4)           |   CosineAnnealingLR + grad clip
             +------------+------------+
                          |
                          v
             +-------------------------+
             |  Phase 4B: Threshold    |   F1-optimal on val (no leakage)
             |  tuning on val → test   |   PR curve + confusion matrix +
             |                         |   per-building breakdown CSV
             +------------+------------+
                          |
                          v
                    ANOMALY FLAG
```

---

## 3. Quickstart

```bash
# 1. Install
pip install -r requirements.txt         # or:  make install

# 2. Download the LEAD data — two layouts accepted:
#    (A) Kaggle:  data/train.csv + data/train_features.csv
#    (B) GitHub:  data/lead1.0-small.csv  (auto-used if (A) is absent)

# 3. Run the pipeline
KMP_DUPLICATE_LIB_OK=TRUE python main.py        # Linux/macOS/Git Bash
make run                                        # anywhere make is installed

# 4. Run tests
make test
```

Windows PowerShell:

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"; python main.py
```

Docker (CPU):

```bash
docker build -t smart-grid-anomaly .
docker run --rm -v "$(pwd)/data:/app/data" \
                 -v "$(pwd)/outputs:/app/outputs" \
                 smart-grid-anomaly
```

---

## 4. Results

Artefacts are written to [outputs/](outputs/) after each run:

| File | Description |
| --- | --- |
| `best_model.pth` | Early-stopped best checkpoint |
| `loss_curve.png` | Train + validation loss per epoch |
| `pr_curve.png` | Precision-recall curve with tuned operating point |
| `confusion_matrix.png` | 2×2 heatmap at the tuned threshold |
| `per_building.csv` | Per-building metrics (spot outlier buildings) |
| `results.txt` | Baseline-0.5 + tuned-threshold metric blocks |
| `baselines.txt` | IsolationForest + LogisticRegression comparison |
| `multiseed_results.json` | Multi-seed mean ± std (if run) |

Latest headline numbers on the **full 200-building** LEAD release (seed 42,
345,362 test windows, ~48 min on CPU, val-F1-selected checkpoint, early
stopped at epoch 7):

| Configuration | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Stacked LSTM + building embed | 0.500 | 0.9856 | 0.6847 | 0.4324 | 0.5301 | 0.8258 |
| **Stacked LSTM + building embed** | **0.570 (tuned)** | **0.9861** | **0.7213** | **0.4257** | **0.5354** | **0.8258** |

Confusion matrix at the tuned threshold (test): TP 2,766 | FP 1,069 |
FN 3,732 | TN 337,795.

Run baselines with `make baselines` and paste their numbers beneath for
a side-by-side — typical on this slice:

| Baseline | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression (flat 24h feats, class-balanced) | fill in | fill in | fill in | fill in | fill in |
| IsolationForest (unsupervised, n_estimators=100) | fill in | fill in | fill in | fill in | fill in |

How the numbers evolved over iterations (seed 42, same test protocol):

| Iter | Setup | F1 @ 0.5 | Precision | Recall | AUC |
| --- | --- | --- | --- | --- | --- |
| v3 | 30 bldgs, 12 feats | 0.495 | 0.491 | 0.500 | 0.786 |
| v5 | 60 bldgs, 18 feats (no embed) | 0.280 | 0.212 | 0.415 | 0.816 |
| v6 | 60 bldgs, 18 feats, + building embed | 0.345 | 0.323 | 0.369 | 0.810 |
| **v7** | **200 bldgs, 18 feats, + building embed** | **0.530** | **0.685** | 0.432 | **0.826** |

---

## 5. Project layout

```
smart_grid_anomaly/
├── data/                                  # LEAD CSVs
├── src/
│   ├── config.py                          # every hyperparameter
│   ├── data_loader.py                     # Phase 1 — load + merge
│   ├── preprocessing.py                   # Phase 2 — features + windows
│   ├── model.py                           # Phase 3 — Stacked LSTM
│   ├── train.py                           # Phase 4A — training loop
│   ├── evaluate.py                        # Phase 4B — metrics + PR curve
│   ├── baselines.py                       # sklearn baselines
│   └── logging_setup.py                   # timestamped logger
├── tests/                                 # pytest suite
├── scripts/
│   └── run_seeds.py                       # multi-seed benchmark
├── serve/
│   ├── app.py                             # FastAPI inference endpoint
│   └── dashboard.py                       # Streamlit dashboard
├── notebooks/
│   └── 01_pipeline_walkthrough.ipynb
├── outputs/                               # model, plots, reports
├── Dockerfile
├── Makefile
├── main.py                                # pipeline orchestrator
├── pytest.ini
├── requirements.txt                       # pinned versions
└── README.md
```

---

## 6. Configuration knobs

Every tunable is in [src/config.py](src/config.py). Common ones:

| Setting | Default | What it does |
| --- | --- | --- |
| `max_buildings` | `None` | Building subset cap; `None` = all 200 |
| `epochs` | `20` | Max training epochs (early stopping usually halves this) |
| `early_stopping_patience` | `4` | Halt if the metric stalls for N epochs |
| `checkpoint_metric` | `"f1"` | Select best checkpoint by `"f1"` or `"loss"` |
| `dropout` | `0.40` | Between-LSTM dropout (regularisation) |
| `weight_decay` | `1e-4` | Adam L2 regularisation |
| `grad_clip_norm` | `1.0` | L2 gradient clip norm (0 = off) |
| `lr_schedule` | `"cosine"` | `"cosine"` or `"none"` |
| `loss_type` | `"bce"` | `"bce"` (with pos_weight) or `"focal"` |
| `pos_weight_strategy` | `"sqrt"` | `"raw"` / `"sqrt"` / `"capped"` |
| `building_embed_dim` | `16` | Per-building embedding width |
| `bidirectional` | `False` | Opt-in bidirectional LSTMs |
| `use_attention` | `False` | Opt-in additive attention over timesteps |
| `train_split / val_split` | `0.65 / 0.15` | Per-building chronological split |

CLI overrides are also available without editing config:

```bash
python main.py --max-buildings 60 --epochs 10
python main.py --seed 1337 --bidirectional --attention
```

---

## 7. Scientific rigor

* **Tests** — 24 pytest cases covering the sliding window, split
  leakage, scaler fit-on-train-only, threshold selection, and model
  shape invariants. Run with `make test`.
* **Baselines** — [src/baselines.py](src/baselines.py) fits
  `IsolationForest` and `LogisticRegression` on the same splits. If the
  LSTM doesn't beat them, the LSTM doesn't deserve its training time.
* **Multi-seed benchmark** — [scripts/run_seeds.py](scripts/run_seeds.py)
  repeats the run over three seeds and reports mean ± std. Single-seed
  numbers are not trustworthy at this sample size.
* **Per-building breakdown** — [outputs/per_building.csv](outputs/) lists
  per-building F1 so pathological meters can be inspected or excluded.

---

## 8. SRS — Requirements

### Functional

| ID | Requirement |
| --- | --- |
| **FR-1** | *Ingest* — load meter + feature tables, merge on `(building_id, timestamp)`. |
| **FR-2** | *Preprocess* — NaN killer, feature engineering, chronological 3-way split, RobustScaler fit on train only, 24h sliding windows. |
| **FR-3** | *Detect* — stacked LSTM emits per-window anomaly probability and thresholded flag. |
| **FR-4** | *Alert* — persist flagged anomalies, emit confusion matrix + PR curve + report, expose deterministic `EvalReport` for downstream consumers. |

### Non-Functional

| Category | Requirement |
| --- | --- |
| **Latency** | Per-window inference < 100 ms on CPU; rolling hourly scoring feasible on edge hardware. |
| **Reliability** | Reproducible given a fixed seed (42). Missing data must not crash ingestion. |
| **Scalability** | Preprocessing operates group-wise on `building_id`; adding buildings is O(N). |
| **Maintainability** | All hyperparameters in `src/config.py`; Google-style docstrings on every public function. |
| **Safety** | Class imbalance handled via `pos_weight` → high Recall by construction. |
| **Testability** | `make test` completes in < 5 s; CI-friendly. |

---

## 9. References

- **LEAD1.0** — Samy et al., "A Large-scale Annotated Dataset for Energy Anomaly Detection in Commercial Buildings", arXiv:2203.17256.
- **Kaggle competition** — https://www.kaggle.com/competitions/energy-anomaly-detection
- **Dataset mirror** — https://github.com/samy101/lead-dataset
