# 🔍 Fraud Detection System (IEEE-CIS)

An end-to-end fraud detection pipeline built on the IEEE-CIS dataset with reproducible preprocessing, graph-based feature engineering, model training, cost-sensitive thresholding, evaluation, and explainability (SHAP).

---

## ✅ Current Status

- Full data used for training: **590,540 rows**
- Split strategy: **time-based train / valid / test (70 / 10 / 20)**
  - all preprocessing statistics (velocity aggregates, graph, encoders, dropped columns) are fit on the **train** period only
  - model, `scale_pos_weight`, boosting rounds (early stopping) and threshold are selected on **valid**; final models are then refit on **train+valid**; **test** is used only for the final report
- Missing values are kept as NaN for LightGBM/XGBoost (missingness is a fraud signal); raw `TransactionDT` is not used as a feature
- Models trained: **Logistic Regression, Random Forest, LightGBM, XGBoost**
- Feature engineering includes:
  - time features
  - amount/velocity features
  - missingness indicators
  - **graph-based fraud ring features (NetworkX centrality)**
- Model ranking metric: **PR-AUC**
- Serving threshold policy: **cost-sensitive** (`FN_cost`, `FP_cost` configurable)
- Explainability: **SHAP top features export**

---

## 🧠 Why Accuracy Is Not the Main Metric

Fraud detection is highly imbalanced (~3.5% fraud).  
A naive model that always predicts “not fraud” can still get high accuracy, so accuracy is misleading.

This project prioritizes:
- **PR-AUC** (primary ranking metric)
- **ROC-AUC**
- **Class-1 Recall / Precision / F1**
- **Cost-sensitive thresholding** for realistic fraud operations

---

## 📊 Results (FN=25, FP=1 — held-out test split, 118,108 rows)

Preprocessing fit on train (413,378 rows) · model, settings + threshold chosen on valid (59,054 rows) · final models refit on train+valid · reported on test (last 20% by time, never used for any fitting or selection).

| Model | Test PR-AUC | Test ROC-AUC | Precision | Recall | Test cost (25·FN + FP) |
|---|---|---|---|---|---|
| Logistic Regression | 0.1784 | 0.8314 | 0.1427 | 0.6366 | 52,463 |
| Random Forest | 0.4574 | 0.8780 | 0.1728 | 0.7151 | 42,865 |
| LightGBM | 0.6089 | 0.9172 | 0.2034 | 0.7817 | 34,616 |
| **XGBoost (selected)** | **0.6137** | **0.9212** | **0.2509** | **0.7598** | **33,620** |

Selected model: **xgb** (`scale_pos_weight=√ratio`, 4,571 rounds), threshold **0.010** (tuned on valid) → test confusion matrix `[[104824, 9220], [976, 3088]]`.

What moved XGBoost from 0.514 to 0.614 test PR-AUC:

| Step | XGBoost test PR-AUC |
|---|---|
| Previous setup (350 rounds, full `scale_pos_weight`, median-imputed, `TransactionDT` as a feature) | 0.5137 |
| + early stopping on valid PR-AUC, `scale_pos_weight` chosen on valid, NaNs kept, no `TransactionDT` | 0.5590 |
| + refit on train+valid | **0.6137** |

> Earlier versions of this README reported PR-AUC 0.545 / ROC-AUC 0.915. Those numbers were optimistic: preprocessing statistics were computed on the full dataset (including the test period) and the threshold was tuned on the same split it was scored on. The numbers above are an honest out-of-time estimate.

---

## 🏗️ Project Structure

```text
Fraud-Detection/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── train_transaction.csv
│   ├── train_identity.csv
│   └── clean_train.csv
├── models/
│   ├── best_model.joblib
│   ├── model_{lr,rf,lgbm,xgb}.joblib
│   ├── best_model_info.json
│   ├── metrics.json
│   ├── preprocess_artifacts.joblib
│   ├── preprocess_summary.json
│   ├── shap_top_features.csv
│   └── shap_top_features.png
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_Modelling.ipynb
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── features.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── train.py
│   └── utils.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
git clone https://github.com/NischayKumar04/Fraud-Detection.git
cd Fraud-Detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🧹 Preprocessing

Build clean training data from raw files:

```bash
python -m src.preprocess
```

Outputs:
- `data/clean_train.csv` (includes a `split` column: `train` / `valid` / `test`)
- `models/preprocess_artifacts.joblib` (fitted `FraudPreprocessor`, reused at inference time)
- `models/preprocess_summary.json`

---

## 🏋️ Training

Train models and choose threshold policy:

```bash
python -m src.train --model all --max_rows 0 --threshold_mode cost --fn_cost 25 --fp_cost 1
```

Key args:
- `--model`: `all | lr | rf | lgbm | xgb`
- `--threshold_mode`: `f1 | cost`
- `--fn_cost`, `--fp_cost`: relative penalty for missed fraud vs false alert
- `--spw`: `search | none | sqrt | full` — `scale_pos_weight` for LightGBM/XGBoost; `search` (default) picks the best on valid PR-AUC
- `--refit` / `--no-refit`: refit each model on train+valid after selection (default on)

How it works:
1. Every model is fit on **train**. LightGBM/XGBoost use learning rate 0.03 with up to 4,000 rounds and early-stop on **valid** PR-AUC.
2. On **valid**: `scale_pos_weight` (boosted models), the round count, the decision threshold, and the best model are chosen.
3. Each model is refit on **train+valid** with those settings (round counts scaled to the larger data), since the most recent period is the most useful for later fraud.
4. **Test** is scored once, for the report. `metrics.json` also keeps `test_metrics_train_only` (the model before refitting) for comparison.

Missing values stay as NaN: LightGBM/XGBoost handle them natively, while the LR/RF pipelines impute train-split medians.

Saved:
- `models/best_model.joblib` (highest valid PR-AUC)
- `models/model_<name>.joblib` (every trained model, for the app's model picker)
- `models/best_model_info.json`
- `models/metrics.json`

---

## 📈 Evaluation

```bash
python -m src.evaluate
```

Loads best model + saved threshold and prints, on the held-out **test** split:
- confusion matrix
- classification report

---

## 🔮 Batch Prediction

Score **raw** transactions (same columns as the Kaggle CSVs) — the saved preprocessor is applied automatically:

```bash
python -m src.predict --tx_path data/test_transaction.csv --id_path data/test_identity.csv --out_path predictions.csv
```

```python
from src.predict import predict_batch
from src.preprocess import load_raw_merged

raw = load_raw_merged("data/test_transaction.csv", "data/test_identity.csv")
pred_df = predict_batch(raw)  # uses saved threshold from best_model_info.json
print(pred_df[["TransactionID", "fraud_probability", "fraud_prediction"]].head())

# rows already in clean_train.csv format:
# predict_batch(clean_df, preprocessed=True)
```

Missing columns are left as NaN (handled by the model, as in training) and unseen categories are encoded as `-1`.

---

## 🔎 Model Explainability (SHAP)

This repo includes `src/explain.py` for interpretability.

Run:

```bash
python -m src.explain
```

It:
- loads `models/best_model.joblib`
- computes SHAP values on sampled data
- exports top features to:
  - `models/shap_top_features.csv`
  - `models/shap_top_features.png`

---

## 🖥️ Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Supports:
- model picker (sidebar): switch between every model saved by `src.train`; the best one is starred
- decision-threshold slider (sidebar): starts at each model's tuned threshold, with a reset button; recall, precision, gauge, cost curve and confusion matrix follow it live
- load legitimate / fraud samples from the held-out test split, edit key fields, and score them
- score distribution, amount distribution, threshold-vs-cost and confusion-matrix views on the test split

The first load takes ~40 s (reading `clean_train.csv` and scoring the test split); after that each interaction is well under a second.

---


---

## 🚀 Next Improvements

- [ ] Raise the boosting round cap — LightGBM and XGBoost both hit 4,000 rounds at learning rate 0.03 while valid PR-AUC was still rising
- [ ] Feature work: client UID (`card1 + addr1 + (day − D1)`) aggregates, D-column normalisation, frequency encoding, rolling (causal) velocity windows
- [ ] Add time-based cross-validation (mean ± std across folds)
- [ ] Add cost-based **model selection** (not only threshold selection)
- [ ] Add FastAPI endpoint for real-time inference
- [ ] Dockerize training + serving
- [ ] Add schema checks and unit tests

---

## 👤 Author

**Nischay Kumar**  
GitHub: [@NischayKumar04](https://github.com/NischayKumar04)