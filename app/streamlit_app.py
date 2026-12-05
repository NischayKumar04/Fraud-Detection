import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, roc_auc_score

# ---- Make repo root importable ----
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_joblib, MODELS_DIR
from src.data_loader import load_clean_train
from src.features import get_split


# =========================================================
# Page config
# =========================================================
st.set_page_config(page_title="Fraud Detection Demo", layout="wide")
st.title("💳 Fraud Detection Demo")


# =========================================================
# Paths / constants
# =========================================================
INFO_PATH       = MODELS_DIR / "best_model_info.json"
METRICS_PATH    = MODELS_DIR / "metrics.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

MODEL_LABELS = {
    "lr":   "Logistic Regression",
    "rf":   "Random Forest",
    "lgbm": "LightGBM",
    "xgb":  "XGBoost",
}

KEY_FIELDS_CANDIDATES = [
    "TransactionAmt", "hour", "is_high_amt", "card4_freq", "P_emaildomain_freq"
]


# =========================================================
# Utility: one input field as a float, falling back to the median
# =========================================================
def field_value(row: dict, k: str) -> float:
    try:
        v = float(row.get(k, np.nan))
    except (TypeError, ValueError):
        v = np.nan
    return float(feature_medians.get(k, 0.0)) if np.isnan(v) else v


# =========================================================
# Cached helpers
# =========================================================
def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def find_models(best: str, trained: list) -> dict:
    """Model name -> joblib path for every model saved by src.train, best first."""
    found = {}
    for name in [best] + [n for n in trained if n != best]:
        p = MODELS_DIR / f"model_{name}.joblib"
        if not p.exists() and name == best:
            p = BEST_MODEL_PATH  # artifacts from before per-model files were saved
        if p.exists():
            found[name] = p
    return found


# mtime is part of the cache key so a retrained model file is picked up without a restart
@st.cache_resource(show_spinner="Loading model…")
def get_model(path: str, mtime: float):
    return load_joblib(Path(path))


def predict_proba_df(model, X_df: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X_df)
        return p[:, 1] if (p.ndim == 2 and p.shape[1] >= 2) else p.ravel()
    s = np.asarray(model.decision_function(X_df))
    return 1.0 / (1.0 + np.exp(-s))


@st.cache_resource(show_spinner="Loading the held-out test split (first run only)…")
def load_holdout():
    """Load the test split once per server process.

    cache_resource hands every rerun the same objects instead of a pickled
    copy (cache_data would copy ~350 MB on each call), so treat them as
    read-only. load_clean_train already reads every feature as float32, so
    no per-cell parsing is needed.
    Returns: X_te, labels, medians
    """
    X_te, y_te = get_split(load_clean_train("data/clean_train.csv"), "test", target_col="isFraud")
    return X_te, y_te.to_numpy(), X_te.median().fillna(0.0).astype("float32")


@st.cache_resource(show_spinner="Scoring the test split with this model…")
def score_holdout(path: str, mtime: float) -> dict:
    """Test-split probabilities, ranking metrics and sample order for one model file."""
    X_te, labels, _ = load_holdout()
    probs = predict_proba_df(get_model(path, mtime), X_te)
    fraud_idx = np.flatnonzero(labels == 1)
    legit_idx = np.flatnonzero(labels == 0)
    return {
        "probs":   probs,
        "pr_auc":  float(average_precision_score(labels, probs)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        # Row positions for the sample buttons, most confidently classified first
        "fraud_order": fraud_idx[np.argsort(-probs[fraud_idx], kind="stable")],
        "legit_order": legit_idx[np.argsort(probs[legit_idx], kind="stable")],
    }


def render_gauge(prob: float, threshold: float):
    pred = int(prob >= threshold)
    fig  = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%"},
        title={"text": "Fraud Risk Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "crimson" if pred == 1 else "seagreen"},
            "steps": [
                {"range": [0, threshold * 100],  "color": "lightgreen"},
                {"range": [threshold * 100, 100], "color": "lightsalmon"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "value": threshold * 100,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(t=40, b=0, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# Load model / artifacts
# =========================================================
info    = read_json(INFO_PATH)
metrics = read_json(METRICS_PATH)
best_model_name = info.get("best_model", "best")
threshold_mode  = info.get("threshold_mode", "cost")
FN_COST = float(info.get("fn_cost", 25))
FP_COST = float(info.get("fp_cost", 1))

st.caption(f"Cost-sensitive operating point: FN={FN_COST:g}, FP={FP_COST:g}")

model_paths = find_models(best_model_name, list(metrics.get("models", {})))
if not model_paths:
    st.error("No trained model found in models/ — run `python -m src.train` first.")
    st.stop()


def tuned_threshold(name: str) -> float:
    """Threshold src.train picked for this model on the validation split."""
    m = metrics.get("models", {}).get(name, {})
    if "selected_threshold" in m:
        return float(m["selected_threshold"])
    if name == best_model_name and "best_threshold" in info:
        return float(info["best_threshold"])
    return 0.5


def _set_threshold(key: str, value: float):
    st.session_state[key] = value


# =========================================================
# Sidebar: model + threshold
# =========================================================
with st.sidebar:
    st.header("Model")
    model_name = st.selectbox(
        "Model",
        list(model_paths),
        format_func=lambda n: MODEL_LABELS.get(n, n) + ("  ★ best" if n == best_model_name else ""),
        help="★ = highest PR-AUC on the validation split. Run `python -m src.train` to add missing models.",
    )
    tuned = tuned_threshold(model_name)

    # One slider state per model, starting at that model's tuned threshold
    thr_key = f"threshold_{model_name}"
    if thr_key not in st.session_state:
        st.session_state[thr_key] = tuned
    threshold = st.slider(
        "Decision threshold", 0.0, 1.0, step=0.001, format="%.3f", key=thr_key,
        help="Transactions scoring at or above this are flagged as fraud.",
    )
    st.button(
        f"Reset to tuned ({tuned:.3f})", on_click=_set_threshold, args=(thr_key, tuned),
        disabled=abs(threshold - tuned) < 1e-9, use_container_width=True,
    )
    st.caption(f"Tuned on validation · {threshold_mode} mode · FN={FN_COST:g}, FP={FP_COST:g}")


# =========================================================
# Load data / score with the selected model
# =========================================================
model_path  = model_paths[model_name]
model_mtime = model_path.stat().st_mtime
model       = get_model(str(model_path), model_mtime)
scores      = score_holdout(str(model_path), model_mtime)

X_te, all_labels, feature_medians = load_holdout()
all_probs   = scores["probs"]
fraud_order = scores["fraud_order"]
legit_order = scores["legit_order"]
feature_order = X_te.columns.tolist()

key_fields = [k for k in KEY_FIELDS_CANDIDATES if k in feature_order]

flagged = all_probs >= threshold
tp = int((flagged & (all_labels == 1)).sum())
fp = int((flagged & (all_labels == 0)).sum())
fn = int((~flagged & (all_labels == 1)).sum())

with st.sidebar:
    st.divider()
    st.caption("Held-out test split · recall and precision at the threshold above")
    st.metric("PR-AUC",              f"{scores['pr_auc']:.3f}")
    st.metric("ROC-AUC",             f"{scores['roc_auc']:.3f}")
    st.metric("Recall (Class 1)",    f"{tp / max(tp + fn, 1):.3f}")
    st.metric("Precision (Class 1)", f"{tp / max(tp + fp, 1):.3f}")

st.caption(
    f"Scoring with **{MODEL_LABELS.get(model_name, model_name)}** at threshold "
    f"**{threshold:.3f}** — change either in the sidebar."
)


# =========================================================
# Session state init
# =========================================================
if "input_row"    not in st.session_state:
    st.session_state.input_row = X_te.iloc[legit_order[0]].to_dict()
if "fraud_click_i"  not in st.session_state:
    st.session_state.fraud_click_i = 0
if "legit_click_i"  not in st.session_state:
    st.session_state.legit_click_i = 0
if "last_input_df"  not in st.session_state:
    st.session_state.last_input_df = None
if "sample_label"   not in st.session_state:
    st.session_state.sample_label = None   # "fraud" | "legit" | None


# =========================================================
# Helper: inject row into session state AND widget keys
# =========================================================
def _load_row(new_row: dict, label: str):
    st.session_state.input_row    = new_row
    st.session_state.sample_label = label
    # Write directly into each widget's session_state key.
    # st.number_input owns its value via key= in session_state; without this
    # injection the widget ignores input_row and keeps showing the old value.
    for k in key_fields:
        st.session_state[f"inp_{k}"] = field_value(new_row, k)
    st.session_state.last_input_df = None


# =========================================================
# Sample buttons
# =========================================================
b1, b2 = st.columns(2)

if b1.button("✅ Load Legitimate Sample", use_container_width=True):
    i = legit_order[st.session_state.legit_click_i % len(legit_order)]
    _load_row(X_te.iloc[i].to_dict(), "legit")
    st.session_state.legit_click_i += 1

if b2.button("🚨 Load Fraud Sample", use_container_width=True):
    i = fraud_order[st.session_state.fraud_click_i % len(fraud_order)]
    _load_row(X_te.iloc[i].to_dict(), "fraud")
    st.session_state.fraud_click_i += 1

st.caption(
    f"Legit samples loaded: {st.session_state.legit_click_i} | "
    f"Fraud samples loaded: {st.session_state.fraud_click_i}"
)

if st.session_state.sample_label == "fraud":
    st.info("🚨 Currently showing a **fraud** sample from the holdout set.")
elif st.session_state.sample_label == "legit":
    st.info("✅ Currently showing a **legitimate** sample from the holdout set.")


# =========================================================
# Input editor
# =========================================================
st.subheader("Transaction Input")

if key_fields:
    cols_ui = st.columns(min(3, len(key_fields)))
    for idx, k in enumerate(key_fields):
        with cols_ui[idx % len(cols_ui)]:
            # Seed the widget through session state only (passing value= as well
            # makes Streamlit warn once a sample button has written the key)
            if f"inp_{k}" not in st.session_state:
                st.session_state[f"inp_{k}"] = field_value(st.session_state.input_row, k)
            st.session_state.input_row[k] = st.number_input(k, key=f"inp_{k}")
else:
    st.info("Key engineered fields not found in feature set.")

# NaNs stay NaN, exactly as in training: boosted models route them natively and
# the LR/RF pipelines impute train medians themselves
model_input_df = (
    pd.DataFrame([st.session_state.input_row])
    .reindex(columns=feature_order)
    .astype("float32")
)


# =========================================================
# Predict
# =========================================================
if st.button("🔍 Predict Fraud Risk", type="primary", use_container_width=True):
    st.session_state.last_input_df = model_input_df.copy()


# =========================================================
# Result (re-scored on every rerun, so it follows the model/threshold in the sidebar)
# =========================================================
if st.session_state.last_input_df is not None:
    prob = float(predict_proba_df(model, st.session_state.last_input_df)[0])
    pred = int(prob >= threshold)

    render_gauge(prob, threshold)

    r1, r2, r3 = st.columns(3)
    r1.metric("Fraud Probability", f"{prob:.4f}")
    r2.metric("Decision Threshold", f"{threshold:.3f}")
    r3.metric("Prediction", "🚨 Fraud" if pred == 1 else "✅ Legitimate")
else:
    st.info("Load a sample or edit inputs above, then click **Predict Fraud Risk**.")


# =========================================================
# Analytics
# =========================================================
st.divider()
st.header("📊 Model Analytics")

tab1, tab2, tab3, tab4 = st.tabs([
    "Score Distribution",
    "Transaction Amount",
    "Threshold vs Cost",
    "Confusion Matrix",
])

# ----------------------------------------------------------
# Tab 1 — Score Distribution
# ----------------------------------------------------------
with tab1:
    st.subheader("Fraud Probability Score Distribution")
    st.caption("How confidently the model separates fraud from legitimate on the holdout set.")

    fraud_scores = all_probs[all_labels == 1]
    legit_scores = all_probs[all_labels == 0]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=legit_scores, name="Legitimate",
        nbinsx=60, opacity=0.65,
        marker_color="seagreen",
        histnorm="probability density",
    ))
    fig.add_trace(go.Histogram(
        x=fraud_scores, name="Fraud",
        nbinsx=60, opacity=0.75,
        marker_color="crimson",
        histnorm="probability density",
    ))
    fig.add_vline(
        x=threshold, line_dash="dash", line_color="black", line_width=2,
        annotation_text=f"Threshold {threshold:.3f}",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Fraud Probability",
        yaxis_title="Density",
        legend=dict(orientation="h", y=1.1),
        height=380,
        margin=dict(t=30, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    ca, cb = st.columns(2)
    ca.metric("Median score — Fraud",      f"{np.median(fraud_scores):.3f}")
    cb.metric("Median score — Legitimate", f"{np.median(legit_scores):.3f}")


# ----------------------------------------------------------
# Tab 2 — Transaction Amount
# ----------------------------------------------------------
with tab2:
    st.subheader("Transaction Amount: Fraud vs Legitimate")
    st.caption("Distribution of amounts (capped at 99th percentile to reduce skew).")

    if "TransactionAmt" in X_te.columns:
        amt_fraud = X_te.loc[all_labels == 1, "TransactionAmt"].values
        amt_legit = X_te.loc[all_labels == 0, "TransactionAmt"].values
        cap       = float(np.percentile(np.concatenate([amt_fraud, amt_legit]), 99))

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=amt_legit[amt_legit <= cap], name="Legitimate",
            nbinsx=60, opacity=0.65,
            marker_color="seagreen",
            histnorm="probability density",
        ))
        fig.add_trace(go.Histogram(
            x=amt_fraud[amt_fraud <= cap], name="Fraud",
            nbinsx=60, opacity=0.75,
            marker_color="crimson",
            histnorm="probability density",
        ))
        fig.update_layout(
            barmode="overlay",
            xaxis_title="Transaction Amount",
            yaxis_title="Density",
            legend=dict(orientation="h", y=1.1),
            height=380,
            margin=dict(t=30, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        ca, cb, cc, cd = st.columns(4)
        ca.metric("Median — Fraud", f"${np.median(amt_fraud):.0f}")
        cb.metric("Median — Legit", f"${np.median(amt_legit):.0f}")
        cc.metric("Mean — Fraud",   f"${np.mean(amt_fraud):.0f}")
        cd.metric("Mean — Legit",   f"${np.mean(amt_legit):.0f}")
    else:
        st.info("TransactionAmt column not found in features.")


# ----------------------------------------------------------
# Tab 3 — Threshold vs Cost
# ----------------------------------------------------------
with tab3:
    st.subheader("Threshold vs Business Cost")
    st.caption(
        f"Total cost = FN × {FN_COST:g} + FP × {FP_COST:g}. Lower is better. "
        "The orange line is the cheapest threshold on this test split — for reference only; "
        "the tuned threshold is chosen on the validation split."
    )

    # Same 0.001 grid as src.train, on a log axis: tuned thresholds range from ~0.01
    # (boosted models without full class reweighting) to ~0.6 (logistic regression)
    thresholds = np.round(np.arange(0.001, 1.0, 0.001), 3)
    pos_scores = np.sort(all_probs[all_labels == 1])
    neg_scores = np.sort(all_probs[all_labels == 0])
    fn_arr = np.searchsorted(pos_scores, thresholds, side="left")                     # fraud below t
    fp_arr = len(neg_scores) - np.searchsorted(neg_scores, thresholds, side="left")   # legit at/above t
    tp_arr = len(pos_scores) - fn_arr
    costs      = fn_arr * FN_COST + fp_arr * FP_COST
    precisions = tp_arr / np.maximum(tp_arr + fp_arr, 1)
    recalls    = tp_arr / max(len(pos_scores), 1)

    optimal_t = float(thresholds[int(np.argmin(costs))])
    min_cost  = float(costs.min())

    def vline(x, y_max, name, color, dash):
        # A plain line trace: add_vline annotations land in the wrong place on log axes
        return go.Scatter(x=[x, x], y=[0, y_max], mode="lines", name=name,
                          line=dict(color=color, dash=dash, width=2), hoverinfo="skip")

    fig_cost = go.Figure()
    fig_cost.add_trace(go.Scatter(
        x=thresholds, y=costs, mode="lines", name="Total cost",
        line=dict(color="royalblue", width=2),
    ))
    fig_cost.add_trace(vline(threshold, costs.max(), f"Current {threshold:.3f}", "gray", "dash"))
    fig_cost.add_trace(vline(optimal_t, costs.max(), f"Optimal {optimal_t:.3f}", "orange", "dot"))
    fig_cost.update_layout(
        xaxis=dict(title="Decision Threshold (log scale)", type="log"),
        yaxis_title="Total Cost",
        legend=dict(orientation="h", y=1.1),
        height=360, margin=dict(t=30, b=40),
    )
    st.plotly_chart(fig_cost, use_container_width=True)

    ca, cb = st.columns(2)
    ca.metric("Cost-optimal threshold (test)", f"{optimal_t:.3f}")
    cb.metric("Minimum total cost (test)",     f"{min_cost:,.0f}")

    # Precision / Recall tradeoff
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(
        x=thresholds, y=precisions, mode="lines", name="Precision",
        line=dict(color="seagreen", width=2),
    ))
    fig_pr.add_trace(go.Scatter(
        x=thresholds, y=recalls, mode="lines", name="Recall",
        line=dict(color="crimson", width=2),
    ))
    fig_pr.add_trace(vline(threshold, 1.0, f"Current {threshold:.3f}", "gray", "dash"))
    fig_pr.update_layout(
        title="Precision & Recall vs Threshold",
        xaxis=dict(title="Decision Threshold (log scale)", type="log"),
        yaxis_title="Score",
        legend=dict(orientation="h", y=1.1),
        height=320, margin=dict(t=40, b=40),
    )
    st.plotly_chart(fig_pr, use_container_width=True)


# ----------------------------------------------------------
# Tab 4 — Confusion Matrix
# ----------------------------------------------------------
with tab4:
    st.subheader("Confusion Matrix at Current Threshold")
    st.caption(f"Threshold = {threshold:.3f} | holdout set")

    preds_bin = (all_probs >= threshold).astype(int)
    tp = int(((all_labels == 1) & (preds_bin == 1)).sum())
    tn = int(((all_labels == 0) & (preds_bin == 0)).sum())
    fp = int(((all_labels == 0) & (preds_bin == 1)).sum())
    fn = int(((all_labels == 1) & (preds_bin == 0)).sum())

    fig_cm = go.Figure(go.Heatmap(
        z=[[tn, fp], [fn, tp]],
        x=["Predicted Legit", "Predicted Fraud"],
        y=["Actual Legit",    "Actual Fraud"],
        text=[[f"TN\n{tn:,}", f"FP\n{fp:,}"], [f"FN\n{fn:,}", f"TP\n{tp:,}"]],
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=False,
        textfont={"size": 16},
    ))
    fig_cm.update_layout(height=360, margin=dict(t=20, b=40))
    st.plotly_chart(fig_cm, use_container_width=True)

    total = tp + tn + fp + fn
    ca, cb, cc, cd = st.columns(4)
    ca.metric("Accuracy",  f"{(tp+tn)/total:.3f}")
    cb.metric("Precision", f"{tp/(tp+fp+1e-9):.3f}")
    cc.metric("Recall",    f"{tp/(tp+fn+1e-9):.3f}")
    cd.metric("F1",        f"{2*tp/(2*tp+fp+fn+1e-9):.3f}")