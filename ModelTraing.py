# """
# IoT Health Monitor - Model Training Pipeline
# =============================================
# 3-stage ensemble for 3-class classification:
#   normal | critical | device_error

# Stage 1 : Isolation Forest   → catches device_error (unsupervised gate)
# Stage 2 : XGBoost + LSTM     → classifies normal vs critical (and fallback device_error)
# Stage 3 : Soft voting        → combines XGBoost + LSTM probabilities → final label

# Input : data/cleaned/cleaned_vitals.csv  (output of data_cleaning.py)
# Output: models/  directory with saved model artifacts
# """

# import os
# import json
# import joblib
# import warnings
# import numpy as np
# import pandas as pd
# from pathlib import Path
# from collections import Counter

# # ── ML / DL ──────────────────────────────────────────────────────────────────
# import xgboost as xgb
# from sklearn.ensemble import IsolationForest
# from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.metrics import (
#     classification_report, confusion_matrix, f1_score, roc_auc_score
# )
# from sklearn.utils.class_weight import compute_class_weight

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# warnings.filterwarnings("ignore")

# # ─────────────────────────────────────────────────────────────────────────────
# # CONFIGURATION
# # ─────────────────────────────────────────────────────────────────────────────
# CLEANED_CSV   = "data/cleaned/cleaned_vitals.csv"
# MODEL_DIR     = "models"
# SEQUENCE_LEN  = 12          # LSTM: look-back window in time-steps
# BATCH_SIZE    = 256
# LSTM_EPOCHS   = 30
# LSTM_LR       = 1e-3
# LSTM_HIDDEN   = 64
# LSTM_LAYERS   = 2
# XGB_ROUNDS    = 500
# XGB_EARLY_STOP= 30
# IF_CONTAMINATION = 0.05     # expected fraction of device_error in data
# SOFT_VOTE_XGB_WEIGHT = 0.6  # XGBoost weight in soft voting (LSTM = 1 - this)
# RANDOM_SEED   = 42

# os.makedirs(MODEL_DIR, exist_ok=True)

# # ─────────────────────────────────────────────────────────────────────────────
# # FEATURE DEFINITIONS
# # ─────────────────────────────────────────────────────────────────────────────
# VITAL_COLS  = ["HR", "Temp", "SpO2", "RespRate"]
# DELTA_COLS  = [f"{v}_delta" for v in VITAL_COLS]
# STUCK_COLS  = [f"{v}_stuck" for v in VITAL_COLS]
# FEATURE_COLS = VITAL_COLS + DELTA_COLS + STUCK_COLS   # used by XGBoost
# SEQ_FEATURE_COLS = VITAL_COLS + DELTA_COLS            # used by LSTM (no stuck in sequence)

# LABEL_ORDER = ["normal", "critical", "device_error"]   # class index mapping


# # ─────────────────────────────────────────────────────────────────────────────
# # 1. DATA LOADING & SPLITTING
# # ─────────────────────────────────────────────────────────────────────────────

# def load_data(path: str):
#     print(f"\nLoading cleaned data from {path} ...")
#     df = pd.read_csv(path, low_memory=False)
#     print(f"  Rows: {len(df):,}  |  Patients: {df['patient_id'].nunique():,}")
#     print(f"  Label distribution:\n{df['label'].value_counts()}")

#     # Ensure required columns exist; fill missing deltas/stuck with 0
#     for col in DELTA_COLS + STUCK_COLS:
#         if col not in df.columns:
#             df[col] = 0.0

#     # Encode labels
#     le = LabelEncoder()
#     le.classes_ = np.array(LABEL_ORDER)
#     df["label_enc"] = le.transform(df["label"])

#     return df, le


# def patient_aware_split(df, test_frac=0.15, val_frac=0.15, seed=RANDOM_SEED):
#     """
#     Split by patient_id to prevent data leakage.
#     Returns train / val / test DataFrames.
#     """
#     patients = df["patient_id"].unique()
#     rng = np.random.default_rng(seed)
#     rng.shuffle(patients)

#     n = len(patients)
#     n_test = int(n * test_frac)
#     n_val  = int(n * val_frac)

#     test_pids  = set(patients[:n_test])
#     val_pids   = set(patients[n_test:n_test + n_val])
#     train_pids = set(patients[n_test + n_val:])

#     train = df[df["patient_id"].isin(train_pids)].copy()
#     val   = df[df["patient_id"].isin(val_pids)].copy()
#     test  = df[df["patient_id"].isin(test_pids)].copy()

#     print(f"\n  Train: {len(train):,} rows ({len(train_pids)} patients)")
#     print(f"  Val  : {len(val):,} rows ({len(val_pids)} patients)")
#     print(f"  Test : {len(test):,} rows ({len(test_pids)} patients)")
#     return train, val, test


# # ─────────────────────────────────────────────────────────────────────────────
# # 2. STAGE 1 — ISOLATION FOREST  (device_error gate)
# # ─────────────────────────────────────────────────────────────────────────────

# def train_isolation_forest(train_df: pd.DataFrame):
#     """
#     Train Isolation Forest only on rows labelled 'normal' + 'critical'
#     (i.e., exclude device_error from training — it should be unseen anomalies).
#     At inference: rows flagged as anomaly → device_error, others continue to Stage 2.
#     """
#     print("\n" + "="*60)
#     print("STAGE 1: Training Isolation Forest")
#     print("="*60)

#     # Train on clean data only
#     clean = train_df[train_df["label"].isin(["normal", "critical"])]
#     X_if = clean[VITAL_COLS + DELTA_COLS].fillna(0).values

#     scaler_if = StandardScaler()
#     X_if_scaled = scaler_if.fit_transform(X_if)

#     iso = IsolationForest(
#         n_estimators=200,
#         contamination=IF_CONTAMINATION,
#         max_features=len(VITAL_COLS + DELTA_COLS),
#         random_state=RANDOM_SEED,
#         n_jobs=-1,
#     )
#     iso.fit(X_if_scaled)

#     # Evaluate on train set (including known device_errors)
#     X_all  = train_df[VITAL_COLS + DELTA_COLS].fillna(0).values
#     X_all_scaled = scaler_if.transform(X_all)
#     preds_if = iso.predict(X_all_scaled)   # -1 = anomaly, +1 = normal
#     flagged  = (preds_if == -1)

#     true_de = (train_df["label"] == "device_error").values
#     recall_de = (flagged & true_de).sum() / true_de.sum() if true_de.sum() else 0
#     precision_de = (flagged & true_de).sum() / flagged.sum() if flagged.sum() else 0
#     print(f"  IF device_error recall   : {recall_de:.3f}")
#     print(f"  IF device_error precision: {precision_de:.3f}")
#     print(f"  Total rows flagged       : {flagged.sum():,}")

#     joblib.dump(iso,       os.path.join(MODEL_DIR, "isolation_forest.pkl"))
#     joblib.dump(scaler_if, os.path.join(MODEL_DIR, "scaler_if.pkl"))
#     print("  ✅ Saved: isolation_forest.pkl, scaler_if.pkl")

#     return iso, scaler_if


# # ─────────────────────────────────────────────────────────────────────────────
# # 3. STAGE 2a — XGBoost  (tabular classification)
# # ─────────────────────────────────────────────────────────────────────────────

# def train_xgboost(train_df: pd.DataFrame, val_df: pd.DataFrame):
#     print("\n" + "="*60)
#     print("STAGE 2a: Training XGBoost")
#     print("="*60)

#     X_train = train_df[FEATURE_COLS].fillna(0).values
#     y_train = train_df["label_enc"].values
#     X_val   = val_df[FEATURE_COLS].fillna(0).values
#     y_val   = val_df["label_enc"].values

#     # Class weights to handle imbalance
#     classes     = np.unique(y_train)
#     weights     = compute_class_weight("balanced", classes=classes, y=y_train)
#     sample_w    = np.array([weights[y] for y in y_train])

#     dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_w,
#                          feature_names=FEATURE_COLS)
#     dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=FEATURE_COLS)

#     params = {
#         "objective":        "multi:softprob",
#         "num_class":        len(LABEL_ORDER),
#         "eval_metric":      ["mlogloss", "merror"],
#         "max_depth":        6,
#         "learning_rate":    0.05,
#         "n_estimators":     XGB_ROUNDS,
#         "subsample":        0.8,
#         "colsample_bytree": 0.8,
#         "min_child_weight": 5,
#         "gamma":            1,
#         "reg_alpha":        0.1,
#         "reg_lambda":       1.0,
#         "tree_method":      "hist",
#         "seed":             RANDOM_SEED,
#     }

#     evals_result = {}
#     booster = xgb.train(
#         params,
#         dtrain,
#         num_boost_round=XGB_ROUNDS,
#         evals=[(dtrain, "train"), (dval, "val")],
#         early_stopping_rounds=XGB_EARLY_STOP,
#         evals_result=evals_result,
#         verbose_eval=50,
#     )

#     # Validation metrics
#     proba_val = booster.predict(dval).reshape(-1, len(LABEL_ORDER))
#     pred_val  = proba_val.argmax(axis=1)
#     f1_macro  = f1_score(y_val, pred_val, average="macro")
#     print(f"\n  XGBoost Val F1-macro: {f1_macro:.4f}")
#     print(classification_report(y_val, pred_val, target_names=LABEL_ORDER))

#     # Feature importances
#     imp = booster.get_score(importance_type="gain")
#     imp_sorted = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10]
#     print("\n  Top 10 feature importances (gain):")
#     for feat, score in imp_sorted:
#         print(f"    {feat:<20} {score:.2f}")

#     booster.save_model(os.path.join(MODEL_DIR, "xgboost_model.json"))
#     print("\n  ✅ Saved: xgboost_model.json")
#     return booster


# # ─────────────────────────────────────────────────────────────────────────────
# # 4. STAGE 2b — LSTM  (sequence classification)
# # ─────────────────────────────────────────────────────────────────────────────

# class VitalsDataset(Dataset):
#     """
#     Sliding window dataset over sorted patient time series.
#     Each sample = last SEQUENCE_LEN readings → label of the last row.
#     """
#     def __init__(self, df, seq_len=SEQUENCE_LEN, feature_cols=SEQ_FEATURE_COLS):
#         self.sequences = []
#         self.labels    = []

#         for pid, grp in df.groupby("patient_id", sort=False):
#             grp = grp.sort_values("timestamp") if "timestamp" in grp.columns else grp
#             X = grp[feature_cols].fillna(0).values.astype(np.float32)
#             y = grp["label_enc"].values

#             if len(X) < seq_len:
#                 # Pad short sequences
#                 pad    = np.zeros((seq_len - len(X), X.shape[1]), dtype=np.float32)
#                 X_padded = np.vstack([pad, X])
#                 self.sequences.append(X_padded)
#                 self.labels.append(int(y[-1]))
#             else:
#                 for i in range(seq_len - 1, len(X)):
#                     self.sequences.append(X[i - seq_len + 1 : i + 1])
#                     self.labels.append(int(y[i]))

#     def __len__(self):
#         return len(self.sequences)

#     def __getitem__(self, idx):
#         return (
#             torch.tensor(self.sequences[idx], dtype=torch.float32),
#             torch.tensor(self.labels[idx],    dtype=torch.long),
#         )


# class VitalsLSTM(nn.Module):
#     def __init__(self, input_size, hidden_size=LSTM_HIDDEN,
#                  num_layers=LSTM_LAYERS, num_classes=3, dropout=0.3):
#         super().__init__()
#         self.lstm = nn.LSTM(
#             input_size, hidden_size, num_layers,
#             batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
#         )
#         self.norm    = nn.LayerNorm(hidden_size)
#         self.dropout = nn.Dropout(dropout)
#         self.fc      = nn.Linear(hidden_size, num_classes)

#     def forward(self, x):
#         out, _ = self.lstm(x)
#         out    = self.norm(out[:, -1, :])       # last time-step
#         out    = self.dropout(out)
#         return self.fc(out)                      # logits


# def make_weighted_sampler(dataset):
#     """Over-sample minority classes."""
#     counts  = Counter(dataset.labels)
#     weights = [1.0 / counts[l] for l in dataset.labels]
#     return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# def train_lstm(train_df: pd.DataFrame, val_df: pd.DataFrame):
#     print("\n" + "="*60)
#     print("STAGE 2b: Training LSTM")
#     print("="*60)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"  Device: {device}")

#     scaler_lstm = StandardScaler()
#     # Fit scaler on train features
#     train_feats = train_df[SEQ_FEATURE_COLS].fillna(0).values
#     scaler_lstm.fit(train_feats)

#     # Scale in-place (make copies to avoid modifying originals)
#     train_sc = train_df.copy()
#     val_sc   = val_df.copy()
#     train_sc[SEQ_FEATURE_COLS] = scaler_lstm.transform(train_df[SEQ_FEATURE_COLS].fillna(0))
#     val_sc[SEQ_FEATURE_COLS]   = scaler_lstm.transform(val_df[SEQ_FEATURE_COLS].fillna(0))

#     train_ds  = VitalsDataset(train_sc)
#     val_ds    = VitalsDataset(val_sc)
#     sampler   = make_weighted_sampler(train_ds)

#     train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
#                               num_workers=0, pin_memory=(device.type == "cuda"))
#     val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
#                               num_workers=0)

#     model = VitalsLSTM(
#         input_size=len(SEQ_FEATURE_COLS),
#         hidden_size=LSTM_HIDDEN,
#         num_layers=LSTM_LAYERS,
#         num_classes=len(LABEL_ORDER),
#     ).to(device)

#     # Class weights for loss
#     class_counts = Counter(train_ds.labels)
#     cw = torch.tensor(
#         [1.0 / class_counts.get(i, 1) for i in range(len(LABEL_ORDER))],
#         dtype=torch.float32,
#     ).to(device)
#     criterion = nn.CrossEntropyLoss(weight=cw)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LR, weight_decay=1e-4)
#     scheduler = torch.optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=LSTM_LR,
#         steps_per_epoch=len(train_loader), epochs=LSTM_EPOCHS,
#     )

#     best_f1   = 0.0
#     best_path = os.path.join(MODEL_DIR, "lstm_best.pt")

#     for epoch in range(1, LSTM_EPOCHS + 1):
#         # ── Train ──────────────────────────────────────────────────────────
#         model.train()
#         total_loss = 0.0
#         for X_batch, y_batch in train_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             optimizer.zero_grad()
#             logits = model(X_batch)
#             loss   = criterion(logits, y_batch)
#             loss.backward()
#             nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#             scheduler.step()
#             total_loss += loss.item()

#         # ── Validate ───────────────────────────────────────────────────────
#         model.eval()
#         all_preds, all_labels, all_probs = [], [], []
#         with torch.no_grad():
#             for X_batch, y_batch in val_loader:
#                 X_batch = X_batch.to(device)
#                 logits  = model(X_batch)
#                 probs   = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds   = probs.argmax(axis=1)
#                 all_probs.extend(probs)
#                 all_preds.extend(preds)
#                 all_labels.extend(y_batch.numpy())

#         f1 = f1_score(all_labels, all_preds, average="macro")
#         if epoch % 5 == 0 or epoch == 1:
#             print(f"  Epoch {epoch:3d}/{LSTM_EPOCHS}  "
#                   f"loss={total_loss/len(train_loader):.4f}  val_f1={f1:.4f}")

#         if f1 > best_f1:
#             best_f1 = f1
#             torch.save({
#                 "epoch":       epoch,
#                 "model_state": model.state_dict(),
#                 "f1":          best_f1,
#             }, best_path)

#     # Load best weights and report
#     ckpt = torch.load(best_path, map_location=device)
#     model.load_state_dict(ckpt["model_state"])
#     print(f"\n  Best val F1-macro (LSTM): {best_f1:.4f}  (epoch {ckpt['epoch']})")
#     print(classification_report(all_labels, all_preds, target_names=LABEL_ORDER))

#     joblib.dump(scaler_lstm, os.path.join(MODEL_DIR, "scaler_lstm.pkl"))
#     print("  ✅ Saved: lstm_best.pt, scaler_lstm.pkl")

#     return model, scaler_lstm, device


# # ─────────────────────────────────────────────────────────────────────────────
# # 5. STAGE 3 — SOFT VOTING ENSEMBLE
# # ─────────────────────────────────────────────────────────────────────────────

# class EnsemblePredictor:
#     """
#     Full 3-stage inference pipeline.
#     Usage:
#         predictor = EnsemblePredictor.load(MODEL_DIR)
#         label, probs = predictor.predict_row(row_dict)
#     """
#     CLASS_NAMES = LABEL_ORDER

#     def __init__(self, iso, scaler_if, booster, lstm_model, scaler_lstm,
#                  device, xgb_weight=SOFT_VOTE_XGB_WEIGHT):
#         self.iso         = iso
#         self.scaler_if   = scaler_if
#         self.booster     = booster
#         self.lstm_model  = lstm_model
#         self.scaler_lstm = scaler_lstm
#         self.device      = device
#         self.xgb_weight  = xgb_weight
#         self.lstm_weight = 1 - xgb_weight

#     # ── Single-row tabular prediction ─────────────────────────────────────
#     def predict_tabular(self, X: np.ndarray) -> np.ndarray:
#         """X: (n_samples, n_features)  →  proba (n_samples, 3)"""
#         dm    = xgb.DMatrix(X, feature_names=FEATURE_COLS)
#         proba = self.booster.predict(dm).reshape(-1, len(LABEL_ORDER))
#         return proba

#     # ── Sequence prediction ───────────────────────────────────────────────
#     def predict_sequence(self, seq: np.ndarray) -> np.ndarray:
#         """seq: (seq_len, n_seq_features)  →  proba (1, 3)"""
#         seq_scaled = self.scaler_lstm.transform(seq)
#         t = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(self.device)
#         self.lstm_model.eval()
#         with torch.no_grad():
#             logits = self.lstm_model(t)
#             proba  = torch.softmax(logits, dim=1).cpu().numpy()
#         return proba

#     # ── Gate: Isolation Forest ─────────────────────────────────────────────
#     def if_gate(self, X_if: np.ndarray) -> np.ndarray:
#         """Returns True where Isolation Forest flags as anomaly."""
#         X_scaled = self.scaler_if.transform(X_if)
#         return self.iso.predict(X_scaled) == -1   # -1 = anomaly

#     # ── Full ensemble inference on a DataFrame ────────────────────────────
#     def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Returns df with columns: pred_label, pred_proba_normal,
#         pred_proba_critical, pred_proba_device_error
#         """
#         results = df.copy()
#         # Ensure required columns
#         for col in DELTA_COLS + STUCK_COLS:
#             if col not in results.columns:
#                 results[col] = 0.0

#         X_tab = results[FEATURE_COLS].fillna(0).values
#         X_if  = results[VITAL_COLS + DELTA_COLS].fillna(0).values

#         # Stage 1: Isolation Forest gate
#         is_anomaly = self.if_gate(X_if)

#         # Stage 2: XGBoost on all rows
#         proba_xgb = self.predict_tabular(X_tab)

#         # Stage 3: Soft vote (LSTM not called per-row here for efficiency;
#         # use predict_sequence() for real-time single-reading inference)
#         final_proba = proba_xgb.copy()

#         # Override anomaly rows → device_error
#         de_idx = LABEL_ORDER.index("device_error")
#         for i in np.where(is_anomaly)[0]:
#             final_proba[i] = 0.0
#             final_proba[i, de_idx] = 1.0

#         pred_idx   = final_proba.argmax(axis=1)
#         pred_label = [LABEL_ORDER[i] for i in pred_idx]

#         results["pred_label"]              = pred_label
#         results["pred_proba_normal"]       = final_proba[:, 0]
#         results["pred_proba_critical"]     = final_proba[:, 1]
#         results["pred_proba_device_error"] = final_proba[:, 2]

#         return results

#     # ── Save / Load ───────────────────────────────────────────────────────
#     def save_config(self, path: str):
#         cfg = {
#             "xgb_weight":   self.xgb_weight,
#             "label_order":  LABEL_ORDER,
#             "feature_cols": FEATURE_COLS,
#             "seq_features": SEQ_FEATURE_COLS,
#             "seq_len":      SEQUENCE_LEN,
#         }
#         with open(path, "w") as f:
#             json.dump(cfg, f, indent=2)

#     @classmethod
#     def load(cls, model_dir: str, device=None):
#         if device is None:
#             device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         iso       = joblib.load(os.path.join(model_dir, "isolation_forest.pkl"))
#         scaler_if = joblib.load(os.path.join(model_dir, "scaler_if.pkl"))

#         booster = xgb.Booster()
#         booster.load_model(os.path.join(model_dir, "xgboost_model.json"))

#         scaler_lstm = joblib.load(os.path.join(model_dir, "scaler_lstm.pkl"))
#         ckpt        = torch.load(os.path.join(model_dir, "lstm_best.pt"),
#                                  map_location=device)
#         lstm_model = VitalsLSTM(
#             input_size=len(SEQ_FEATURE_COLS),
#             hidden_size=LSTM_HIDDEN,
#             num_layers=LSTM_LAYERS,
#             num_classes=len(LABEL_ORDER),
#         ).to(device)
#         lstm_model.load_state_dict(ckpt["model_state"])
#         lstm_model.eval()

#         return cls(iso, scaler_if, booster, lstm_model, scaler_lstm, device)


# # ─────────────────────────────────────────────────────────────────────────────
# # 6. EVALUATION
# # ─────────────────────────────────────────────────────────────────────────────

# def evaluate_ensemble(predictor: EnsemblePredictor, test_df: pd.DataFrame, le: LabelEncoder):
#     print("\n" + "="*60)
#     print("FINAL EVALUATION ON TEST SET")
#     print("="*60)

#     result_df = predictor.predict_df(test_df)
#     y_true    = test_df["label"].values
#     y_pred    = result_df["pred_label"].values

#     print("\n  Classification Report:")
#     print(classification_report(y_true, y_pred, target_names=LABEL_ORDER))

#     print("\n  Confusion Matrix:")
#     cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
#     cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)
#     print(cm_df.to_string())

#     # Per-class metrics
#     f1_macro = f1_score(y_true, y_pred, average="macro")
#     f1_per   = f1_score(y_true, y_pred, average=None, labels=LABEL_ORDER)

#     print(f"\n  F1-macro (overall) : {f1_macro:.4f}")
#     for cls, f1 in zip(LABEL_ORDER, f1_per):
#         print(f"  F1 [{cls:<15}]: {f1:.4f}")

#     # AUC (one-vs-rest)
#     proba_cols = ["pred_proba_normal", "pred_proba_critical", "pred_proba_device_error"]
#     proba_mat  = result_df[proba_cols].values
#     try:
#         auc = roc_auc_score(
#             pd.get_dummies(y_true).values, proba_mat,
#             multi_class="ovr", average="macro"
#         )
#         print(f"\n  ROC-AUC (macro OvR)  : {auc:.4f}")
#     except Exception:
#         pass

#     return result_df


# # ─────────────────────────────────────────────────────────────────────────────
# # 7. REAL-TIME INFERENCE  (example for server-side use)
# # ─────────────────────────────────────────────────────────────────────────────

# def realtime_predict(predictor: EnsemblePredictor,
#                      patient_history: list[dict],
#                      new_reading: dict) -> dict:
#     """
#     Call this from your IoT server whenever a new reading arrives.

#     patient_history : list of last SEQUENCE_LEN-1 dicts (or fewer if new patient)
#                       each dict has keys: HR, Temp, SpO2, RespRate, HR_delta, ...
#     new_reading     : dict with current HR, Temp, SpO2, RespRate

#     Returns:
#         {
#           "label"          : "normal" | "critical" | "device_error",
#           "confidence"     : float,
#           "proba"          : {"normal": ..., "critical": ..., "device_error": ...},
#           "alert"          : bool,
#           "alert_message"  : str or None,
#         }
#     """
#     # Build tabular row for XGBoost
#     history_df = pd.DataFrame(patient_history + [new_reading])
#     for col in DELTA_COLS:
#         vital = col.replace("_delta", "")
#         if vital in history_df.columns:
#             history_df[col] = history_df[vital].diff().fillna(0)
#     for col in STUCK_COLS:
#         vital = col.replace("_stuck", "")
#         if vital in history_df.columns:
#             rolled_std = history_df[vital].rolling(3, min_periods=3).std()
#             history_df[col] = (rolled_std == 0).astype(int)
#     for col in FEATURE_COLS:
#         if col not in history_df.columns:
#             history_df[col] = 0.0

#     row = history_df.iloc[[-1]]  # last row = new reading

#     # Stage 1: IF gate
#     X_if = row[VITAL_COLS + DELTA_COLS].fillna(0).values
#     is_anomaly = predictor.if_gate(X_if)[0]

#     if is_anomaly:
#         label = "device_error"
#         proba = {"normal": 0.0, "critical": 0.0, "device_error": 1.0}
#         conf  = 1.0
#     else:
#         # Stage 2: XGBoost on snapshot
#         X_tab   = row[FEATURE_COLS].fillna(0).values
#         p_xgb   = predictor.predict_tabular(X_tab)[0]

#         # Stage 2: LSTM on sequence (if we have enough history)
#         all_rows = history_df[SEQ_FEATURE_COLS].fillna(0).values
#         if len(all_rows) >= SEQUENCE_LEN:
#             seq     = all_rows[-SEQUENCE_LEN:]
#             p_lstm  = predictor.predict_sequence(seq)[0]
#             # Stage 3: Soft vote
#             combined = (predictor.xgb_weight * p_xgb +
#                         predictor.lstm_weight * p_lstm)
#         else:
#             combined = p_xgb   # fallback to XGBoost only

#         pred_idx = combined.argmax()
#         label    = LABEL_ORDER[pred_idx]
#         conf     = float(combined[pred_idx])
#         proba    = {LABEL_ORDER[i]: float(combined[i]) for i in range(3)}

#     alert = label in ("critical", "device_error")
#     alert_message = None
#     if label == "critical":
#         alert_message = "⚠️  CRITICAL: Vitals outside safe range. Clinical review required."
#     elif label == "device_error":
#         alert_message = "🔧 DEVICE ERROR: Sensor reading anomaly detected. Check device."

#     return {
#         "label":         label,
#         "confidence":    conf,
#         "proba":         proba,
#         "alert":         alert,
#         "alert_message": alert_message,
#     }


# # ─────────────────────────────────────────────────────────────────────────────
# # MAIN
# # ─────────────────────────────────────────────────────────────────────────────

# if __name__ == "__main__":

#     # ── 1. Load & split data ──────────────────────────────────────────────
#     df, le = load_data(CLEANED_CSV)
#     train_df, val_df, test_df = patient_aware_split(df)

#     # ── 2. Stage 1: Isolation Forest ──────────────────────────────────────
#     iso, scaler_if = train_isolation_forest(train_df)

#     # ── 3. Stage 2a: XGBoost ──────────────────────────────────────────────
#     booster = train_xgboost(train_df, val_df)

#     # ── 4. Stage 2b: LSTM ─────────────────────────────────────────────────
#     lstm_model, scaler_lstm, device = train_lstm(train_df, val_df)

#     # ── 5. Build ensemble & save config ───────────────────────────────────
#     predictor = EnsemblePredictor(
#         iso, scaler_if, booster, lstm_model, scaler_lstm, device
#     )
#     predictor.save_config(os.path.join(MODEL_DIR, "ensemble_config.json"))
#     print(f"\n✅  All models saved to: {MODEL_DIR}/")

#     # ── 6. Final evaluation ───────────────────────────────────────────────
#     evaluate_ensemble(predictor, test_df, le)

#     # ── 7. Example real-time prediction ───────────────────────────────────
#     print("\n" + "="*60)
#     print("EXAMPLE: Real-time prediction")
#     print("="*60)
#     example_history = [
#         {"HR": 72, "Temp": 36.8, "SpO2": 98, "RespRate": 16},
#         {"HR": 74, "Temp": 36.9, "SpO2": 97, "RespRate": 17},
#     ]
#     new_reading = {"HR": 155, "Temp": 39.8, "SpO2": 88, "RespRate": 32}  # critical
#     result = realtime_predict(predictor, example_history, new_reading)
#     print(f"  Input  : {new_reading}")
#     print(f"  Result : {json.dumps(result, indent=4)}")

#     # ── 8. Loading example (for server deployment) ────────────────────────
#     print("\n  To load the trained models later:")
#     print("    predictor = EnsemblePredictor.load('models/')")
#     print("    result = realtime_predict(predictor, history, reading)")

#     print("\n✅  Training complete.")



"""
IoT Health Monitor - Model Training Pipeline
=============================================
3-stage ensemble for 3-class classification:
  normal | critical | device_error

Stage 1 : Isolation Forest   → catches device_error (unsupervised gate)
Stage 2 : XGBoost + LSTM     → classifies normal vs critical (and fallback device_error)
Stage 3 : Soft voting        → combines XGBoost + LSTM probabilities → final label

Input : data/cleaned/cleaned_vitals.csv  (output of data_cleaning.py)
Output: models/  directory with saved model artifacts
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

# ── ML / DL ──────────────────────────────────────────────────────────────────
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CLEANED_CSV   = "data/cleaned/cleaned_vitals.csv"
MODEL_DIR     = "models"
SEQUENCE_LEN  = 12          # LSTM: look-back window in time-steps
BATCH_SIZE    = 256
LSTM_EPOCHS   = 30
LSTM_LR       = 1e-3
LSTM_HIDDEN   = 64
LSTM_LAYERS   = 2
XGB_ROUNDS    = 500
XGB_EARLY_STOP= 30
IF_CONTAMINATION = 0.05     # expected fraction of device_error in data
SOFT_VOTE_XGB_WEIGHT = 0.6  # XGBoost weight in soft voting (LSTM = 1 - this)
RANDOM_SEED   = 42

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
VITAL_COLS  = ["HR", "Temp", "SpO2", "RespRate"]
DELTA_COLS  = [f"{v}_delta" for v in VITAL_COLS]
STUCK_COLS  = [f"{v}_stuck" for v in VITAL_COLS]
FEATURE_COLS = VITAL_COLS + DELTA_COLS + STUCK_COLS   # used by XGBoost
SEQ_FEATURE_COLS = VITAL_COLS + DELTA_COLS            # used by LSTM (no stuck in sequence)

LABEL_ORDER = ["normal", "critical", "device_error"]   # class index mapping


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & SPLITTING
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str):
    print(f"\nLoading cleaned data from {path} ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Rows: {len(df):,}  |  Patients: {df['patient_id'].nunique():,}")
    print(f"  Label distribution:\n{df['label'].value_counts()}")

    # Ensure required columns exist; fill missing deltas/stuck with 0
    for col in DELTA_COLS + STUCK_COLS:
        if col not in df.columns:
            df[col] = 0.0

    # Encode labels
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_ORDER)
    df["label_enc"] = le.transform(df["label"])

    return df, le


def patient_aware_split(df, test_frac=0.15, val_frac=0.15, seed=RANDOM_SEED):
    """
    Split by patient_id to prevent data leakage.
    Returns train / val / test DataFrames.
    """
    patients = df["patient_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    n = len(patients)
    n_test = int(n * test_frac)
    n_val  = int(n * val_frac)

    test_pids  = set(patients[:n_test])
    val_pids   = set(patients[n_test:n_test + n_val])
    train_pids = set(patients[n_test + n_val:])

    train = df[df["patient_id"].isin(train_pids)].copy()
    val   = df[df["patient_id"].isin(val_pids)].copy()
    test  = df[df["patient_id"].isin(test_pids)].copy()

    print(f"\n  Train: {len(train):,} rows ({len(train_pids)} patients)")
    print(f"  Val  : {len(val):,} rows ({len(val_pids)} patients)")
    print(f"  Test : {len(test):,} rows ({len(test_pids)} patients)")
    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# 2. STAGE 1 — ISOLATION FOREST  (device_error gate)
# ─────────────────────────────────────────────────────────────────────────────

def train_isolation_forest(train_df: pd.DataFrame):
    """
    Train Isolation Forest only on rows labelled 'normal' + 'critical'
    (i.e., exclude device_error from training — it should be unseen anomalies).
    At inference: rows flagged as anomaly → device_error flag set, but pipeline
    continues to Stage 2 for clinical probability estimation.
    """
    print("\n" + "="*60)
    print("STAGE 1: Training Isolation Forest")
    print("="*60)

    # Train on clean data only
    clean = train_df[train_df["label"].isin(["normal", "critical"])]
    X_if = clean[VITAL_COLS + DELTA_COLS].fillna(0).values

    scaler_if = StandardScaler()
    X_if_scaled = scaler_if.fit_transform(X_if)

    iso = IsolationForest(
        n_estimators=200,
        contamination=IF_CONTAMINATION,
        max_features=len(VITAL_COLS + DELTA_COLS),
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_if_scaled)

    # Evaluate on train set (including known device_errors)
    X_all  = train_df[VITAL_COLS + DELTA_COLS].fillna(0).values
    X_all_scaled = scaler_if.transform(X_all)
    preds_if = iso.predict(X_all_scaled)   # -1 = anomaly, +1 = normal
    flagged  = (preds_if == -1)

    true_de = (train_df["label"] == "device_error").values
    recall_de = (flagged & true_de).sum() / true_de.sum() if true_de.sum() else 0
    precision_de = (flagged & true_de).sum() / flagged.sum() if flagged.sum() else 0
    print(f"  IF device_error recall   : {recall_de:.3f}")
    print(f"  IF device_error precision: {precision_de:.3f}")
    print(f"  Total rows flagged       : {flagged.sum():,}")

    joblib.dump(iso,       os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(scaler_if, os.path.join(MODEL_DIR, "scaler_if.pkl"))
    print("  ✅ Saved: isolation_forest.pkl, scaler_if.pkl")

    return iso, scaler_if


# ─────────────────────────────────────────────────────────────────────────────
# 3. STAGE 2a — XGBoost  (tabular classification)
# ─────────────────────────────────────────────────────────────────────────────

def train_xgboost(train_df: pd.DataFrame, val_df: pd.DataFrame):
    print("\n" + "="*60)
    print("STAGE 2a: Training XGBoost")
    print("="*60)

    X_train = train_df[FEATURE_COLS].fillna(0).values
    y_train = train_df["label_enc"].values
    X_val   = val_df[FEATURE_COLS].fillna(0).values
    y_val   = val_df["label_enc"].values

    # Class weights to handle imbalance
    classes     = np.unique(y_train)
    weights     = compute_class_weight("balanced", classes=classes, y=y_train)
    sample_w    = np.array([weights[y] for y in y_train])

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_w,
                         feature_names=FEATURE_COLS)
    dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=FEATURE_COLS)

    params = {
        "objective":        "multi:softprob",
        "num_class":        len(LABEL_ORDER),
        "eval_metric":      ["mlogloss", "merror"],
        "max_depth":        6,
        "learning_rate":    0.05,
        "n_estimators":     XGB_ROUNDS,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "gamma":            1,
        "reg_alpha":        0.1,
        "reg_lambda":       1.0,
        "tree_method":      "hist",
        "seed":             RANDOM_SEED,
    }

    evals_result = {}
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=XGB_ROUNDS,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=XGB_EARLY_STOP,
        evals_result=evals_result,
        verbose_eval=50,
    )

    # Validation metrics
    proba_val = booster.predict(dval).reshape(-1, len(LABEL_ORDER))
    pred_val  = proba_val.argmax(axis=1)
    f1_macro  = f1_score(y_val, pred_val, average="macro")
    print(f"\n  XGBoost Val F1-macro: {f1_macro:.4f}")
    print(classification_report(y_val, pred_val, target_names=LABEL_ORDER))

    # Feature importances
    imp = booster.get_score(importance_type="gain")
    imp_sorted = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\n  Top 10 feature importances (gain):")
    for feat, score in imp_sorted:
        print(f"    {feat:<20} {score:.2f}")

    booster.save_model(os.path.join(MODEL_DIR, "xgboost_model.json"))
    print("\n  ✅ Saved: xgboost_model.json")
    return booster


# ─────────────────────────────────────────────────────────────────────────────
# 4. STAGE 2b — LSTM  (sequence classification)
# ─────────────────────────────────────────────────────────────────────────────

class VitalsDataset(Dataset):
    """
    Sliding window dataset over sorted patient time series.
    Each sample = last SEQUENCE_LEN readings → label of the last row.
    """
    def __init__(self, df, seq_len=SEQUENCE_LEN, feature_cols=SEQ_FEATURE_COLS):
        self.sequences = []
        self.labels    = []

        for pid, grp in df.groupby("patient_id", sort=False):
            grp = grp.sort_values("timestamp") if "timestamp" in grp.columns else grp
            X = grp[feature_cols].fillna(0).values.astype(np.float32)
            y = grp["label_enc"].values

            if len(X) < seq_len:
                # Pad short sequences
                pad    = np.zeros((seq_len - len(X), X.shape[1]), dtype=np.float32)
                X_padded = np.vstack([pad, X])
                self.sequences.append(X_padded)
                self.labels.append(int(y[-1]))
            else:
                for i in range(seq_len - 1, len(X)):
                    self.sequences.append(X[i - seq_len + 1 : i + 1])
                    self.labels.append(int(y[i]))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],    dtype=torch.long),
        )


class VitalsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=LSTM_HIDDEN,
                 num_layers=LSTM_LAYERS, num_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm    = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.norm(out[:, -1, :])       # last time-step
        out    = self.dropout(out)
        return self.fc(out)                      # logits


def make_weighted_sampler(dataset):
    """Over-sample minority classes."""
    counts  = Counter(dataset.labels)
    weights = [1.0 / counts[l] for l in dataset.labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def train_lstm(train_df: pd.DataFrame, val_df: pd.DataFrame):
    print("\n" + "="*60)
    print("STAGE 2b: Training LSTM")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    scaler_lstm = StandardScaler()
    # Fit scaler on train features
    train_feats = train_df[SEQ_FEATURE_COLS].fillna(0).values
    scaler_lstm.fit(train_feats)

    # Scale in-place (make copies to avoid modifying originals)
    train_sc = train_df.copy()
    val_sc   = val_df.copy()
    train_sc[SEQ_FEATURE_COLS] = scaler_lstm.transform(train_df[SEQ_FEATURE_COLS].fillna(0))
    val_sc[SEQ_FEATURE_COLS]   = scaler_lstm.transform(val_df[SEQ_FEATURE_COLS].fillna(0))

    train_ds  = VitalsDataset(train_sc)
    val_ds    = VitalsDataset(val_sc)
    sampler   = make_weighted_sampler(train_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    model = VitalsLSTM(
        input_size=len(SEQ_FEATURE_COLS),
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        num_classes=len(LABEL_ORDER),
    ).to(device)

    # Class weights for loss
    class_counts = Counter(train_ds.labels)
    cw = torch.tensor(
        [1.0 / class_counts.get(i, 1) for i in range(len(LABEL_ORDER))],
        dtype=torch.float32,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LSTM_LR,
        steps_per_epoch=len(train_loader), epochs=LSTM_EPOCHS,
    )

    best_f1   = 0.0
    best_path = os.path.join(MODEL_DIR, "lstm_best.pt")

    for epoch in range(1, LSTM_EPOCHS + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                logits  = model(X_batch)
                probs   = torch.softmax(logits, dim=1).cpu().numpy()
                preds   = probs.argmax(axis=1)
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(y_batch.numpy())

        f1 = f1_score(all_labels, all_preds, average="macro")
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{LSTM_EPOCHS}  "
                  f"loss={total_loss/len(train_loader):.4f}  val_f1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "f1":          best_f1,
            }, best_path)

    # Load best weights and report
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"\n  Best val F1-macro (LSTM): {best_f1:.4f}  (epoch {ckpt['epoch']})")
    print(classification_report(all_labels, all_preds, target_names=LABEL_ORDER))

    joblib.dump(scaler_lstm, os.path.join(MODEL_DIR, "scaler_lstm.pkl"))
    print("  ✅ Saved: lstm_best.pt, scaler_lstm.pkl")

    return model, scaler_lstm, device


# ─────────────────────────────────────────────────────────────────────────────
# 5. STAGE 3 — SOFT VOTING ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────

class EnsemblePredictor:
    """
    Full 3-stage inference pipeline.

    Even when Isolation Forest flags a reading as device_error, the pipeline
    continues through XGBoost and LSTM to produce clinical probabilities for
    normal and critical. This allows downstream systems to assess underlying
    patient risk even when the sensor is malfunctioning.

    Output always contains:
      - device_error_flag    : bool  — True if IF flagged this reading
      - label                : final predicted label
      - confidence           : probability of the winning class
      - proba                : per-class probabilities from soft vote
      - clinical_risk        : "normal" | "critical" based on XGBoost+LSTM only
                               (ignores device_error class; useful when flag=True)
      - clinical_proba       : {"normal": ..., "critical": ...} renormalised
                               to sum to 1.0, excluding device_error probability

    Usage:
        predictor = EnsemblePredictor.load(MODEL_DIR)
        result = realtime_predict(predictor, history, reading)
    """
    CLASS_NAMES = LABEL_ORDER

    def __init__(self, iso, scaler_if, booster, lstm_model, scaler_lstm,
                 device, xgb_weight=SOFT_VOTE_XGB_WEIGHT):
        self.iso         = iso
        self.scaler_if   = scaler_if
        self.booster     = booster
        self.lstm_model  = lstm_model
        self.scaler_lstm = scaler_lstm
        self.device      = device
        self.xgb_weight  = xgb_weight
        self.lstm_weight = 1 - xgb_weight

    # ── Single-row tabular prediction ─────────────────────────────────────
    def predict_tabular(self, X: np.ndarray) -> np.ndarray:
        """X: (n_samples, n_features)  →  proba (n_samples, 3)"""
        dm    = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        proba = self.booster.predict(dm).reshape(-1, len(LABEL_ORDER))
        return proba

    # ── Sequence prediction ───────────────────────────────────────────────
    def predict_sequence(self, seq: np.ndarray) -> np.ndarray:
        """seq: (seq_len, n_seq_features)  →  proba (1, 3)"""
        seq_scaled = self.scaler_lstm.transform(seq)
        t = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(self.device)
        self.lstm_model.eval()
        with torch.no_grad():
            logits = self.lstm_model(t)
            proba  = torch.softmax(logits, dim=1).cpu().numpy()
        return proba

    # ── Gate: Isolation Forest ─────────────────────────────────────────────
    def if_gate(self, X_if: np.ndarray) -> np.ndarray:
        """Returns True where Isolation Forest flags as anomaly."""
        X_scaled = self.scaler_if.transform(X_if)
        return self.iso.predict(X_scaled) == -1   # -1 = anomaly

    # ── Clinical risk from soft-vote probabilities ─────────────────────────
    @staticmethod
    def _clinical_risk(combined: np.ndarray) -> tuple:
        """
        Given the full 3-class probability vector, extract clinical risk
        by renormalising normal + critical probabilities to sum to 1.0.
        Returns (risk_label, {"normal": float, "critical": float}).
        """
        p_normal   = float(combined[LABEL_ORDER.index("normal")])
        p_critical = float(combined[LABEL_ORDER.index("critical")])
        total      = p_normal + p_critical

        if total == 0:
            # Edge case: entire probability mass on device_error
            clinical_proba = {"normal": 0.5, "critical": 0.5}
        else:
            clinical_proba = {
                "normal":   p_normal   / total,
                "critical": p_critical / total,
            }

        risk_label = "critical" if clinical_proba["critical"] >= 0.5 else "normal"
        return risk_label, clinical_proba

    # ── Full ensemble inference on a DataFrame ────────────────────────────
    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns df with columns:
          pred_label, pred_proba_normal, pred_proba_critical,
          pred_proba_device_error, device_error_flag,
          clinical_risk, clinical_proba_normal, clinical_proba_critical
        """
        results = df.copy()
        for col in DELTA_COLS + STUCK_COLS:
            if col not in results.columns:
                results[col] = 0.0

        X_tab = results[FEATURE_COLS].fillna(0).values
        X_if  = results[VITAL_COLS + DELTA_COLS].fillna(0).values

        # Stage 1: Isolation Forest flag (does NOT short-circuit anymore)
        is_anomaly = self.if_gate(X_if)

        # Stage 2: XGBoost on ALL rows (including anomalies)
        proba_xgb = self.predict_tabular(X_tab)

        # Stage 3: Soft vote using XGBoost only (batch mode; LSTM
        # requires per-patient sequences — use realtime_predict for LSTM)
        final_proba = proba_xgb.copy()

        # For anomaly rows: override the device_error class probability
        # to 1.0 for label assignment, but keep XGBoost clinical probabilities
        # separately so the caller can still read clinical risk.
        de_idx = LABEL_ORDER.index("device_error")
        final_proba_for_label = final_proba.copy()
        for i in np.where(is_anomaly)[0]:
            final_proba_for_label[i] = 0.0
            final_proba_for_label[i, de_idx] = 1.0

        pred_idx   = final_proba_for_label.argmax(axis=1)
        pred_label = [LABEL_ORDER[i] for i in pred_idx]

        # Compute clinical risk for every row
        clinical_risks   = []
        clin_proba_norm  = []
        clin_proba_crit  = []
        for i in range(len(results)):
            risk, cproba = self._clinical_risk(final_proba[i])
            clinical_risks.append(risk)
            clin_proba_norm.append(cproba["normal"])
            clin_proba_crit.append(cproba["critical"])

        results["pred_label"]              = pred_label
        results["pred_proba_normal"]       = final_proba[:, 0]
        results["pred_proba_critical"]     = final_proba[:, 1]
        results["pred_proba_device_error"] = final_proba[:, 2]
        results["device_error_flag"]       = is_anomaly
        results["clinical_risk"]           = clinical_risks
        results["clinical_proba_normal"]   = clin_proba_norm
        results["clinical_proba_critical"] = clin_proba_crit

        return results

    # ── Save / Load ───────────────────────────────────────────────────────
    def save_config(self, path: str):
        cfg = {
            "xgb_weight":   self.xgb_weight,
            "label_order":  LABEL_ORDER,
            "feature_cols": FEATURE_COLS,
            "seq_features": SEQ_FEATURE_COLS,
            "seq_len":      SEQUENCE_LEN,
        }
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, model_dir: str, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        iso       = joblib.load(os.path.join(model_dir, "isolation_forest.pkl"))
        scaler_if = joblib.load(os.path.join(model_dir, "scaler_if.pkl"))

        booster = xgb.Booster()
        booster.load_model(os.path.join(model_dir, "xgboost_model.json"))

        scaler_lstm = joblib.load(os.path.join(model_dir, "scaler_lstm.pkl"))
        ckpt        = torch.load(os.path.join(model_dir, "lstm_best.pt"),
                                 map_location=device)
        lstm_model = VitalsLSTM(
            input_size=len(SEQ_FEATURE_COLS),
            hidden_size=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            num_classes=len(LABEL_ORDER),
        ).to(device)
        lstm_model.load_state_dict(ckpt["model_state"])
        lstm_model.eval()

        return cls(iso, scaler_if, booster, lstm_model, scaler_lstm, device)


# ─────────────────────────────────────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_ensemble(predictor: EnsemblePredictor, test_df: pd.DataFrame, le: LabelEncoder):
    print("\n" + "="*60)
    print("FINAL EVALUATION ON TEST SET")
    print("="*60)

    result_df = predictor.predict_df(test_df)
    y_true    = test_df["label"].values
    y_pred    = result_df["pred_label"].values

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=LABEL_ORDER))

    print("\n  Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)
    print(cm_df.to_string())

    # Per-class metrics
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_per   = f1_score(y_true, y_pred, average=None, labels=LABEL_ORDER)

    print(f"\n  F1-macro (overall) : {f1_macro:.4f}")
    for cls, f1 in zip(LABEL_ORDER, f1_per):
        print(f"  F1 [{cls:<15}]: {f1:.4f}")

    # AUC (one-vs-rest)
    proba_cols = ["pred_proba_normal", "pred_proba_critical", "pred_proba_device_error"]
    proba_mat  = result_df[proba_cols].values
    try:
        auc = roc_auc_score(
            pd.get_dummies(y_true).values, proba_mat,
            multi_class="ovr", average="macro"
        )
        print(f"\n  ROC-AUC (macro OvR)  : {auc:.4f}")
    except Exception:
        pass

    # Show sample device_error rows with clinical risk
    de_rows = result_df[result_df["device_error_flag"] == True].head(5)
    if len(de_rows):
        print("\n  Sample device_error rows with clinical risk:")
        cols = ["pred_label", "clinical_risk",
                "clinical_proba_normal", "clinical_proba_critical",
                "pred_proba_normal", "pred_proba_critical", "pred_proba_device_error"]
        print(de_rows[cols].to_string(index=False))

    return result_df


# ─────────────────────────────────────────────────────────────────────────────
# 7. REAL-TIME INFERENCE  (example for server-side use)
# ─────────────────────────────────────────────────────────────────────────────

def realtime_predict(predictor: EnsemblePredictor,
                     patient_history: list,
                     new_reading: dict) -> dict:
    """
    Call this from your IoT server whenever a new reading arrives.

    patient_history : list of last SEQUENCE_LEN-1 dicts (or fewer if new patient)
                      each dict has keys: HR, Temp, SpO2, RespRate, HR_delta, ...
    new_reading     : dict with current HR, Temp, SpO2, RespRate

    Even if the Isolation Forest flags the reading as a device_error, XGBoost
    and LSTM still run so that clinical risk is always available.

    Returns:
        {
          "label"            : "normal" | "critical" | "device_error",
          "confidence"       : float,
          "proba"            : {"normal": ..., "critical": ..., "device_error": ...},
          "device_error_flag": bool,
          "clinical_risk"    : "normal" | "critical",   # always present
          "clinical_proba"   : {"normal": ..., "critical": ...},  # renormalised
          "alert"            : bool,
          "alert_message"    : str or None,
        }
    """
    # Build tabular row for XGBoost
    history_df = pd.DataFrame(patient_history + [new_reading])
    for col in DELTA_COLS:
        vital = col.replace("_delta", "")
        if vital in history_df.columns:
            history_df[col] = history_df[vital].diff().fillna(0)
    for col in STUCK_COLS:
        vital = col.replace("_stuck", "")
        if vital in history_df.columns:
            rolled_std = history_df[vital].rolling(3, min_periods=3).std()
            history_df[col] = (rolled_std == 0).astype(int)
    for col in FEATURE_COLS:
        if col not in history_df.columns:
            history_df[col] = 0.0

    row = history_df.iloc[[-1]]  # last row = new reading

    # Stage 1: IF gate — flag but do NOT return early
    X_if       = row[VITAL_COLS + DELTA_COLS].fillna(0).values
    is_anomaly = predictor.if_gate(X_if)[0]

    # Stage 2: XGBoost always runs
    X_tab = row[FEATURE_COLS].fillna(0).values
    p_xgb = predictor.predict_tabular(X_tab)[0]

    # Stage 2: LSTM always runs if enough history exists
    all_rows = history_df[SEQ_FEATURE_COLS].fillna(0).values
    if len(all_rows) >= SEQUENCE_LEN:
        seq    = all_rows[-SEQUENCE_LEN:]
        p_lstm = predictor.predict_sequence(seq)[0]
        # Stage 3: Soft vote
        combined = (predictor.xgb_weight * p_xgb +
                    predictor.lstm_weight * p_lstm)
    else:
        combined = p_xgb   # fallback to XGBoost only

    # Clinical risk — always computed from soft-vote probabilities
    clinical_risk, clinical_proba = predictor._clinical_risk(combined)

    # Final label: if IF flagged anomaly → device_error wins regardless
    # of what XGBoost/LSTM said; otherwise pick the highest soft-vote class.
    # Either way, proba still shows the real XGBoost+LSTM numbers.
    if is_anomaly:
        label = "device_error"
        conf  = 1.0
    else:
        pred_idx = combined.argmax()
        label    = LABEL_ORDER[pred_idx]
        conf     = float(combined[pred_idx])

    proba_display = {LABEL_ORDER[i]: float(combined[i]) for i in range(3)}

    # Alerts
    alert = label in ("critical", "device_error")
    alert_message = None
    if label == "critical":
        alert_message = "⚠️  CRITICAL: Vitals outside safe range. Clinical review required."
    elif label == "device_error":
        risk_str = clinical_risk.upper()
        cp       = clinical_proba
        alert_message = (
            f"🔧 DEVICE ERROR: Sensor anomaly detected. Check device. "
            f"Last valid readings suggest {risk_str} risk "
            f"(normal={cp['normal']:.2f}, critical={cp['critical']:.2f})."
        )

    return {
        "label":             label,
        "confidence":        conf,
        "proba":             proba_display,
        "device_error_flag": bool(is_anomaly),
        "clinical_risk":     clinical_risk,
        "clinical_proba":    clinical_proba,
        "alert":             alert,
        "alert_message":     alert_message,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── 1. Load & split data ──────────────────────────────────────────────
    df, le = load_data(CLEANED_CSV)
    train_df, val_df, test_df = patient_aware_split(df)

    # ── 2. Stage 1: Isolation Forest ──────────────────────────────────────
    iso, scaler_if = train_isolation_forest(train_df)

    # ── 3. Stage 2a: XGBoost ──────────────────────────────────────────────
    booster = train_xgboost(train_df, val_df)

    # ── 4. Stage 2b: LSTM ─────────────────────────────────────────────────
    lstm_model, scaler_lstm, device = train_lstm(train_df, val_df)

    # ── 5. Build ensemble & save config ───────────────────────────────────
    predictor = EnsemblePredictor(
        iso, scaler_if, booster, lstm_model, scaler_lstm, device
    )
    predictor.save_config(os.path.join(MODEL_DIR, "ensemble_config.json"))
    print(f"\n✅  All models saved to: {MODEL_DIR}/")

    # ── 6. Final evaluation ───────────────────────────────────────────────
    evaluate_ensemble(predictor, test_df, le)

    # ── 7. Example — device_error reading with clinical risk passthrough ──
    print("\n" + "="*60)
    print("EXAMPLE: Device error with clinical risk passthrough")
    print("="*60)
    example_history = [
        {"HR": 140, "Temp": 39.5, "SpO2": 89, "RespRate": 28},
        {"HR": 145, "Temp": 39.7, "SpO2": 88, "RespRate": 30},
    ]
    # Sensor frozen/dead → IF will flag this
    new_reading = {"HR": 0, "Temp": 0, "SpO2": 0, "RespRate": 0}
    result = realtime_predict(predictor, example_history, new_reading)
    print(f"  Input  : {new_reading}")
    print(f"  Result : {json.dumps(result, indent=4)}")
    print()
    print("  Note: label=device_error (IF flagged), but proba and")
    print("  clinical_risk still reflect XGBoost+LSTM assessment.")

    # ── 8. Example — genuine critical reading ─────────────────────────────
    print("\n" + "="*60)
    print("EXAMPLE: Real-time prediction (no device error)")
    print("="*60)
    example_history2 = [
        {"HR": 72, "Temp": 36.8, "SpO2": 98, "RespRate": 16},
        {"HR": 74, "Temp": 36.9, "SpO2": 97, "RespRate": 17},
    ]
    new_reading2 = {"HR": 155, "Temp": 39.8, "SpO2": 88, "RespRate": 32}
    result2 = realtime_predict(predictor, example_history2, new_reading2)
    print(f"  Input  : {new_reading2}")
    print(f"  Result : {json.dumps(result2, indent=4)}")

    # ── 9. Loading example ────────────────────────────────────────────────
    print("\n  To load the trained models later:")
    print("    predictor = EnsemblePredictor.load('models/')")
    print("    result = realtime_predict(predictor, history, reading)")

    print("\n✅  Training complete.")