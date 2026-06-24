"""
IoT Health Monitor — Flask Inference API
=========================================
GET  /health   → service health check
POST /predict  → classify a vital-signs reading

POST body (JSON):
{
    "HR":       <float>,   # Heart Rate (bpm)
    "Temp":     <float>,   # Temperature (°C)
    "SpO2":     <float>,   # Oxygen saturation (%)
    "RespRate": <float>,   # Respiratory rate (breaths/min)
    "history":  [          # optional: list of previous readings (dicts with same keys)
        {"HR": ..., "Temp": ..., "SpO2": ..., "RespRate": ...},
        ...
    ]
}
"""

import os
import json
import time
import logging
import traceback

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import xgboost as xgb

from flask import Flask, request, jsonify

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants  (must match training script)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR       = os.environ.get("MODEL_DIR", "models/")
SEQUENCE_LEN    = 12
LSTM_HIDDEN     = 64
LSTM_LAYERS     = 2
LABEL_ORDER     = ["normal", "critical", "device_error"]
VITAL_COLS      = ["HR", "Temp", "SpO2", "RespRate"]
DELTA_COLS      = [f"{v}_delta" for v in VITAL_COLS]
STUCK_COLS      = [f"{v}_stuck" for v in VITAL_COLS]
FEATURE_COLS    = VITAL_COLS + DELTA_COLS + STUCK_COLS
SEQ_FEATURE_COLS = VITAL_COLS + DELTA_COLS
SOFT_VOTE_XGB_WEIGHT = 0.6

# ─────────────────────────────────────────────────────────────────────────────
# LSTM model definition  (must match training script)
# ─────────────────────────────────────────────────────────────────────────────
class VitalsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=LSTM_HIDDEN,
                 num_layers=LSTM_LAYERS, num_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm    = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.norm(out[:, -1, :])
        out    = self.dropout(out)
        return self.fc(out)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────
def load_models(model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading models from '%s'  (device: %s)", model_dir, device)

    iso       = joblib.load(os.path.join(model_dir, "isolation_forest.pkl"))
    scaler_if = joblib.load(os.path.join(model_dir, "scaler_if.pkl"))

    booster = xgb.Booster()
    booster.load_model(os.path.join(model_dir, "xgboost_model.json"))

    scaler_lstm = joblib.load(os.path.join(model_dir, "scaler_lstm.pkl"))

    ckpt = torch.load(
        os.path.join(model_dir, "lstm_best.pt"),
        map_location=device,
    )
    lstm_model = VitalsLSTM(
        input_size=len(SEQ_FEATURE_COLS),
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        num_classes=len(LABEL_ORDER),
    ).to(device)
    lstm_model.load_state_dict(ckpt["model_state"])
    lstm_model.eval()

    log.info("All models loaded successfully.")
    return {
        "iso":         iso,
        "scaler_if":   scaler_if,
        "booster":     booster,
        "lstm":        lstm_model,
        "scaler_lstm": scaler_lstm,
        "device":      device,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_df(history: list, new_reading: dict) -> pd.DataFrame:
    """
    Combine history + new reading into a DataFrame and derive
    delta and stuck features exactly as done during training.
    """
    all_rows = history + [new_reading]
    df = pd.DataFrame(all_rows)

    for col in VITAL_COLS:
        if col not in df.columns:
            df[col] = 0.0

    # Delta features
    for col in DELTA_COLS:
        vital = col.replace("_delta", "")
        df[col] = df[vital].diff().fillna(0)

    # Stuck features (std over rolling-3 window == 0)
    for col in STUCK_COLS:
        vital = col.replace("_stuck", "")
        rolled_std = df[vital].rolling(3, min_periods=3).std()
        df[col] = (rolled_std == 0).astype(float)

    # Ensure every feature column exists
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────
def _if_gate(models: dict, X_if: np.ndarray) -> bool:
    X_scaled = models["scaler_if"].transform(X_if)
    return bool(models["iso"].predict(X_scaled)[0] == -1)


def _predict_tabular(models: dict, X_tab: np.ndarray) -> np.ndarray:
    dm = xgb.DMatrix(X_tab, feature_names=FEATURE_COLS)
    return models["booster"].predict(dm).reshape(-1, len(LABEL_ORDER))[0]


def _predict_sequence(models: dict, seq: np.ndarray) -> np.ndarray:
    seq_scaled = models["scaler_lstm"].transform(seq)
    t = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(models["device"])
    with torch.no_grad():
        logits = models["lstm"](t)
        proba  = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return proba


def _clinical_risk(combined: np.ndarray) -> tuple:
    p_normal   = float(combined[LABEL_ORDER.index("normal")])
    p_critical = float(combined[LABEL_ORDER.index("critical")])
    total      = p_normal + p_critical

    clinical_proba = (
        {"normal": 0.5, "critical": 0.5}
        if total == 0
        else {"normal": p_normal / total, "critical": p_critical / total}
    )
    risk_label = "critical" if clinical_proba["critical"] >= 0.5 else "normal"
    return risk_label, clinical_proba


def run_inference(models: dict, history: list, new_reading: dict) -> dict:
    feature_df = build_feature_df(history, new_reading)
    last_row   = feature_df.iloc[[-1]]

    # Stage 1 — Isolation Forest gate
    X_if       = last_row[VITAL_COLS + DELTA_COLS].fillna(0).values
    is_anomaly = _if_gate(models, X_if)

    # Stage 2a — XGBoost (always runs)
    X_tab = last_row[FEATURE_COLS].fillna(0).values
    p_xgb = _predict_tabular(models, X_tab)

    # Stage 2b — LSTM (runs when enough history is available)
    all_seq = feature_df[SEQ_FEATURE_COLS].fillna(0).values
    lstm_used = len(all_seq) >= SEQUENCE_LEN
    p_lstm    = (
        _predict_sequence(models, all_seq[-SEQUENCE_LEN:])
        if lstm_used
        else None
    )

    # Stage 3 — Soft vote
    combined = (
        SOFT_VOTE_XGB_WEIGHT * p_xgb + (1 - SOFT_VOTE_XGB_WEIGHT) * p_lstm
        if p_lstm is not None
        else p_xgb
    )

    # Clinical risk (always computed from soft-vote probabilities)
    clinical_risk, clinical_proba = _clinical_risk(combined)

    # Final label decision
    label, confidence = (
        ("device_error", 1.0)
        if is_anomaly
        else (LABEL_ORDER[combined.argmax()], float(combined.max()))
    )

    proba = {LABEL_ORDER[i]: round(float(combined[i]), 4) for i in range(3)}

    alert = label in ("critical", "device_error")
    alert_message = (
        "⚠️  CRITICAL: Vitals outside safe range. Clinical review required."
        if label == "critical"
        else (
            f"🔧 DEVICE ERROR: Sensor anomaly detected. Check device. "
            f"Last valid readings suggest {clinical_risk.upper()} risk "
            f"(normal={clinical_proba['normal']:.2f}, "
            f"critical={clinical_proba['critical']:.2f})."
        )
        if label == "device_error"
        else None
    )

    return {
        "label":              label,
        "confidence":         round(confidence, 4),
        "proba":              proba,
        "device_error_flag":  is_anomaly,
        "clinical_risk":      clinical_risk,
        "clinical_proba":     {k: round(v, 4) for k, v in clinical_proba.items()},
        "models_used": {
            "isolation_forest": True,
            "xgboost":          True,
            "lstm":             lstm_used,
            "soft_voting":      lstm_used,
        },
        "alert":              alert,
        "alert_message":      alert_message,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Flask app
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
_models      = None
_load_error  = None
_loaded_at   = None


def get_models():
    global _models, _load_error, _loaded_at
    if _models is None and _load_error is None:
        try:
            _models    = load_models(MODEL_DIR)
            _loaded_at = time.time()
        except Exception as exc:
            _load_error = str(exc)
            log.error("Model load failed: %s", exc)
    return _models, _load_error


# Eagerly load on import (will silently defer if models dir is missing)
get_models()


# ── GET /health ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    models, err = get_models()
    status = "ok" if models else "degraded"
    return jsonify({
        "status":       status,
        "service":      "iot-health-monitor",
        "models_ready": models is not None,
        "model_dir":    MODEL_DIR,
        "load_error":   err,
        "loaded_at":    _loaded_at,
        "label_classes": LABEL_ORDER,
        "features": {
            "tabular":  FEATURE_COLS,
            "sequence": SEQ_FEATURE_COLS,
            "sequence_len": SEQUENCE_LEN,
        },
    }), (200 if models else 503)


# ── POST /predict ─────────────────────────────────────────────────────────────
@app.post("/predict")
def predict():
    models, err = get_models()
    if models is None:
        return jsonify({
            "error":   "Models not loaded",
            "detail":  err,
        }), 503

    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    # Validate required vital fields
    missing = [v for v in VITAL_COLS if v not in body]
    if missing:
        return jsonify({
            "error":   "Missing required vital fields",
            "missing": missing,
            "required": VITAL_COLS,
        }), 422

    # Parse new reading
    new_reading = {v: float(body[v]) for v in VITAL_COLS}

    # Parse optional history
    raw_history = body.get("history", [])
    history = [
        {v: float(row[v]) for v in VITAL_COLS if v in row}
        for row in raw_history
        if isinstance(row, dict)
    ]

    t0 = time.perf_counter()
    result = run_inference(models, history, new_reading)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return jsonify({
        "input": {
            "reading": new_reading,
            "history_steps_provided": len(history),
        },
        "prediction":  result,
        "latency_ms":  latency_ms,
    }), 200


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting IoT Health Monitor API on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=False)