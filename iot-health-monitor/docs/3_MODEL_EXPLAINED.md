# The ML Brain of the IoT Health Monitor
## A Complete Technical Explanation of the 3-Stage Ensemble

---

> This document explains every modelling decision in `FApp.py` from first principles — why each model was chosen, why every alternative was rejected, how the stages interact, and what the system produces. Read it start to finish like a short book, or jump to any section using the headings.

---

## Table of Contents

1. The Problem Being Solved
2. The Input Data
3. Why Not a Simple Rule-Based System
4. Feature Engineering — Turning Raw Vitals into Meaningful Signals
5. Stage 1 — Isolation Forest: The Anomaly Gate
6. Stage 2a — XGBoost: The Tabular Classifier
7. Stage 2b — LSTM: The Temporal Classifier
8. Stage 3 — Soft Voting: Combining Predictions
9. The Clinical Risk Passthrough
10. The Final Decision Logic
11. Why These Models, Not Others
12. Training Strategy
13. Class Imbalance Handling
14. Patient-Aware Data Splitting
15. How the System Changes Over Time (Cold Start vs. Warm)
16. Output Schema Explained
17. End-to-End Worked Example
18. Summary — The Design Philosophy

---

## 1. The Problem Being Solved

The monitor needs to look at four vital signs from a patient wearing an ESP32 sensor — heart rate, body temperature, blood oxygen (SpO2), and respiratory rate — and decide which of three states the patient and sensor are in:

- **normal** — vitals are within safe physiological range, no action needed
- **critical** — vitals suggest a genuine medical emergency (tachycardia, fever, hypoxia, etc.)
- **device_error** — the sensor itself is malfunctioning (stuck values, implausible readings, electrical noise)

This is harder than it first appears. The core challenges are:

**Challenge 1: Device errors mimic medical emergencies.**
A disconnected DS18B20 always returns −127 °C. An MAX30102 reading finger movement as a heartbeat can give an HR of 220. These look like critical readings if you only look at the numbers. The system must distinguish "patient in crisis" from "sensor fell off."

**Challenge 2: Context matters.**
A heart rate of 110 bpm means different things at different moments. After 10 seconds at 72 bpm, 110 bpm is a jump worth flagging. If it has been 110 for 5 minutes, it is probably the patient's stable elevated baseline.

**Challenge 3: Class imbalance.**
In a real hospital monitoring setting, the vast majority of readings are normal. Critical events are rare. If you train naively, the model learns to say "normal" for everything and achieves 95% accuracy while being completely useless for the 5% that matters.

**Challenge 4: Latency.**
The backend receives a new reading every 5 seconds. Inference must be fast enough not to block the event loop. A model that takes 3 seconds to classify is too slow.

The 3-stage ensemble addresses all four challenges explicitly.

---

## 2. The Input Data

Every reading coming from the ESP32 or simulator contains exactly four vital-sign features:

| Feature | Unit | Normal range |
|---|---|---|
| HR | beats per minute | 60 – 100 bpm (resting adult) |
| Temp | degrees Celsius | 36.1 – 37.2 °C |
| SpO2 | percent | 95 – 100% |
| RespRate | breaths per minute | 12 – 20 br/min |

These four are called **VITAL_COLS** throughout the code. They are the only things the sensor can directly measure.

In addition to the current reading, the backend fetches the **last 11 readings** from MongoDB before calling Flask. Combined with the current reading, this gives a **12-step history window** for the LSTM. The Flask API receives this history in the `history` field of the POST body.

---

## 3. Why Not a Simple Rule-Based System

Before explaining machine learning, it is worth asking why rules are not enough.

A naive rule set might look like:

```
if HR > 100: alert
if Temp > 38: alert
if SpO2 < 95: alert
```

This fails immediately for several reasons:

**Problem A — Thresholds are not universal.**
A trained athlete at rest might have HR = 48 bpm. A rule that flags HR < 60 would constantly alert on a healthy person. Clinical thresholds depend on the patient's baseline, age, medications, and current activity.

**Problem B — No distinction between sensor errors and real events.**
HR = 220 could be a disconnected sensor. HR = 160 in a patient with a known arrhythmia might be their normal. Rules cannot tell these apart.

**Problem C — No combination logic.**
A single abnormal vital is often meaningless. HR = 105 alone is not an emergency. But HR = 105 + Temp = 39.2 + SpO2 = 91 together suggest sepsis. Rules require exponentially growing combinations to capture this.

**Problem D — No temporal awareness.**
A sudden drop from SpO2 = 99 to SpO2 = 86 in two readings is very different from a gradual decline over 20 readings. Rules do not track history.

Machine learning learns all of these patterns from data, including patterns that human designers would not think to write.

---

## 4. Feature Engineering — Turning Raw Vitals into Meaningful Signals

The four raw vitals are not fed directly to every model. The code in `build_feature_df()` adds two categories of derived features.

### 4a. Delta Features

For each vital, a delta (change from the previous reading) is computed:

```python
df[col + "_delta"] = df[vital].diff().fillna(0)
```

This gives: `HR_delta`, `Temp_delta`, `SpO2_delta`, `RespRate_delta`.

**Why deltas matter:**
A heart rate of 105 bpm is not alarming on its own. But an `HR_delta` of +33 (jumped 33 bpm in 5 seconds) is a strong signal of something unusual — either a real arrhythmia onset, or a sensor disconnection/reconnection glitch.

Deltas capture *rate of change* — a dimension that the raw values completely miss.

### 4b. Stuck Features

For each vital, a rolling standard deviation over the last 3 readings is computed. If the std is exactly zero, the signal is "stuck":

```python
rolled_std = df[vital].rolling(3, min_periods=3).std()
df[col + "_stuck"] = (rolled_std == 0).astype(float)
```

This gives: `HR_stuck`, `Temp_stuck`, `SpO2_stuck`, `RespRate_stuck`.

**Why stuck features matter:**
A stuck sensor is the single most common device failure mode. A DS18B20 with a broken connection returns identical values every reading. An MAX30102 with a dead LED returns a flat IR signal. The stuck feature directly detects this pattern — three identical readings in a row → stuck = 1.

A human expert would check for stuck values. The stuck feature encodes that expert knowledge directly into a machine-readable feature.

### The full feature set

After feature engineering, there are **12 features** for tabular models:

```
FEATURE_COLS = [
  HR, Temp, SpO2, RespRate,         # 4 raw vitals
  HR_delta, Temp_delta,             # 4 delta features
  SpO2_delta, RespRate_delta,
  HR_stuck, Temp_stuck,             # 4 stuck flags
  SpO2_stuck, RespRate_stuck,
]
```

The LSTM uses a subset — **8 sequential features** (vitals + deltas, no stuck flags, because stuck flags need a window to compute and are less meaningful at the sequence level):

```
SEQ_FEATURE_COLS = [
  HR, Temp, SpO2, RespRate,
  HR_delta, Temp_delta, SpO2_delta, RespRate_delta,
]
```

---

## 5. Stage 1 — Isolation Forest: The Anomaly Gate

### What it does

The Isolation Forest is the **first model to run** on every reading. It answers a binary question: **"Is this reading anomalous compared to everything the model has seen during training?"**

It does not classify into normal/critical/device_error. It only decides: *inlier* (looks like training data) or *outlier* (looks like nothing in training data).

```python
X_scaled = models["scaler_if"].transform(X_if)
is_anomaly = bool(models["iso"].predict(X_scaled)[0] == -1)
```

`-1` means outlier (anomaly), `+1` means inlier.

### Why Isolation Forest specifically

The Isolation Forest works by building random trees that try to *isolate* each data point. Points that are easy to isolate (reachable by very few splits) are outliers — they live in sparse regions of feature space. Points that require many splits to isolate are inliers — they live in dense, normal regions.

The key insight: **device errors are easy to isolate**. A temperature of −127 °C, a heart rate of 0, an SpO2 of 255 — these values are so far from any normal or even critically ill reading that even a random tree isolates them in one or two splits.

This makes Isolation Forest ideal for detecting sensor faults, not clinical states. It is unsupervised — it does not need labeled `device_error` examples during training. It learns the distribution of "plausible readings" and flags anything that falls outside it.

### What it is NOT

The Isolation Forest does **not** try to detect critical patients. A patient in sepsis with HR = 130, Temp = 39.5, SpO2 = 88 might look unusual but is entirely within the range of real readings the sensor can produce. These are *inliers* to the Isolation Forest. Only hardware-level implausible values (physically impossible readings, stuck sensors, out-of-range ADC values) are flagged.

### Why this is Stage 1, not Stage 2

The Isolation Forest gate is applied **before** XGBoost and LSTM, not alongside them. The reason is architectural:

If the Isolation Forest says `is_anomaly = True`, the final label is immediately set to `device_error` with confidence 1.0. XGBoost and LSTM still run (they produce `clinical_risk` for the passthrough — see Section 9), but their labels are **overridden**.

This prevents the downstream classifiers from misclassifying device errors as critical events. Without the gate, a reading with HR = 0 (dead sensor) would go into XGBoost, which might say "critical" with high confidence because the training data associates HR < 40 with dangerous bradycardia. The Isolation Forest catches this before XGBoost can be fooled.

### The scaler

Before the Isolation Forest runs, features are scaled with `scaler_if` (a `StandardScaler` saved as `scaler_if.pkl`). Isolation Forest is sensitive to feature scale — a temperature in the range 35–42 and a heart rate in the range 0–300 have very different magnitudes. The scaler normalizes them to comparable ranges so the forest does not over-weight high-magnitude features.

---

## 6. Stage 2a — XGBoost: The Tabular Classifier

### What it does

XGBoost runs **on every reading** regardless of the Isolation Forest result. It takes all 12 features and outputs three probabilities — one for each class (normal, critical, device_error):

```python
dm = xgb.DMatrix(X_tab, feature_names=FEATURE_COLS)
p_xgb = models["booster"].predict(dm).reshape(-1, len(LABEL_ORDER))[0]
# p_xgb is [p_normal, p_critical, p_device_error]
```

### Why XGBoost

XGBoost (Extreme Gradient Boosting) is a tree-based ensemble that builds many decision trees sequentially, each one correcting the errors of the previous. It is trained with a multi-class softmax objective so it natively outputs probabilities over all three classes.

XGBoost was chosen over alternatives for several specific reasons:

**Reason 1 — Handles mixed feature types naturally.**
The feature set is a mix of continuous vitals (HR, Temp), bounded ratios (SpO2, always 0–100), small differences (delta features), and binary flags (stuck features, 0 or 1). XGBoost's tree splits can handle all of these without special preprocessing. A linear model like logistic regression would need polynomial features to capture the interaction between, say, `HR` and `HR_stuck`. XGBoost captures it automatically.

**Reason 2 — Built-in feature importance.**
After training, you can inspect which features drive each prediction. This is critical for a medical application — you need to explain to a clinician *why* the model raised an alert. XGBoost tells you that SpO2 and SpO2_delta were the top contributors, which maps directly to "oxygen dropped suddenly."

**Reason 3 — Fast inference.**
A boosted tree prediction is a series of lookup operations — each sample walks down each tree in milliseconds. With 100 trees and 12 features, inference on a single reading takes under 1 ms. This is important at 5-second intervals.

**Reason 4 — Robust to class imbalance with sample weights.**
XGBoost supports `scale_pos_weight` and custom sample weights to upweight rare classes during training. This directly addresses the imbalance problem (most readings are normal).

**Reason 5 — No feature normalization required.**
Tree-based models are invariant to monotonic transformations of features. You do not need to scale HR and SpO2 to the same range. This simplifies the pipeline and reduces the chance of a preprocessing bug breaking inference.

### The model file

The trained XGBoost model is saved as `xgboost_model.json` — a portable format that does not depend on the Python package version used during training. This means the model file will load correctly even if someone upgrades xgboost between training and deployment.

---

## 7. Stage 2b — LSTM: The Temporal Classifier

### What it does

The LSTM (Long Short-Term Memory network) takes the **last 12 readings as a sequence** and outputs three probabilities, just like XGBoost. But instead of looking at features point-by-point, it reads the entire sequence at once and captures patterns that unfold over time.

```python
seq_scaled = models["scaler_lstm"].transform(seq)  # seq is shape (12, 8)
t = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(device)
logits = models["lstm"](t)
p_lstm = torch.softmax(logits, dim=1).cpu().numpy()[0]
```

### The LSTM architecture

```python
class VitalsLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, num_classes=3, dropout=0.3):
        self.lstm    = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.norm    = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)
```

- **2 LSTM layers** stacked — the first learns low-level patterns (individual beat-to-beat changes), the second learns higher-order patterns (trends across multiple readings)
- **Hidden size 64** — enough capacity to model the typical 12-step window without overfitting on a clinical dataset
- **LayerNorm after the final LSTM step** — stabilizes training and reduces internal covariate shift, which is especially important with medical data where different patients have very different baseline ranges
- **Dropout 0.3** — prevents the network from memorizing specific patient sequences during training; forces it to learn generalizable temporal patterns
- **Softmax output** — three-way classification probabilities that sum to 1

### Why LSTM for temporal patterns

The LSTM reads the input as an ordered sequence: reading at time t-11, reading at t-10, ..., reading at t (current). Its internal gating mechanism decides what to remember and what to forget across this window.

This gives it powers that XGBoost (which sees only the current reading and its delta) cannot have:

**Power 1 — Gradual trend detection.**
A SpO2 that drops from 99 → 98 → 97 → 96 → 95 over 5 readings tells a different story than a SpO2 that fluctuates randomly between 95 and 99. The LSTM recognizes the monotonic decline as a genuine deterioration pattern. XGBoost sees only the current reading and the one-step delta.

**Power 2 — Recovery after device error.**
A sensor that had stuck values for 3 readings then returns to normal is not a medical emergency — it was a transient glitch. The LSTM can learn this pattern from training examples.

**Power 3 — Patient-state persistence.**
If a patient has been in a critical state for 8 consecutive readings, that context strengthens the current classification. The LSTM carries forward the "state" of the past 12 readings in its hidden units.

### The 12-step window

The window length of 12 readings was chosen to span **60 seconds** (12 readings × 5 seconds each). This is long enough to capture:
- A full respiratory cycle (typical breath is 4–6 seconds)
- An arrhythmia episode onset (usually flagged within 10–15 beats)
- A stuck sensor (3 identical readings + recovery)

But short enough that the LSTM context is still clinically relevant — a reading from 10 minutes ago is not useful for classifying now.

### When LSTM does NOT run

The LSTM requires exactly 12 readings. If the system has fewer than 12 readings in the database for this device (cold start — device just switched on), the LSTM is skipped:

```python
lstm_used = len(all_seq) >= SEQUENCE_LEN
p_lstm = _predict_sequence(models, all_seq[-SEQUENCE_LEN:]) if lstm_used else None
```

In this case, the final decision is made by XGBoost alone. The `models_used` field in the response reflects this:

```json
{
  "models_used": {
    "isolation_forest": true,
    "xgboost": true,
    "lstm": false,
    "soft_voting": false
  }
}
```

### The scaler

The LSTM uses a separate scaler (`scaler_lstm.pkl`) from the Isolation Forest's scaler. This is because:

1. The LSTM input is the 8-feature sequence (vitals + deltas), not the full 12-feature tabular set
2. The LSTM scaler is fitted on the sequence data distribution, which has different statistics than the tabular data

Using two separate scalers ensures each model sees its features at the appropriate scale.

---

## 8. Stage 3 — Soft Voting: Combining Predictions

### The problem with hard voting

If XGBoost says "critical" and LSTM says "normal", which do you trust? Hard voting would pick whichever has the majority. With only two models and a tie, you flip a coin. That is not how expert systems should work.

### Soft voting: weighted probability averaging

Soft voting combines the raw probability arrays (not the final class labels) using a weighted average:

```python
SOFT_VOTE_XGB_WEIGHT = 0.6

combined = (
    SOFT_VOTE_XGB_WEIGHT * p_xgb + (1 - SOFT_VOTE_XGB_WEIGHT) * p_lstm
    if p_lstm is not None
    else p_xgb
)
```

If XGBoost gives `[0.1, 0.8, 0.1]` (critical) and LSTM gives `[0.6, 0.3, 0.1]` (normal), the soft vote gives:

```
combined = 0.6 × [0.1, 0.8, 0.1] + 0.4 × [0.6, 0.3, 0.1]
         = [0.06, 0.48, 0.06] + [0.24, 0.12, 0.04]
         = [0.30, 0.60, 0.10]
```

Final label: **critical** with confidence 0.60.

The disagreement between models is visible in the output probabilities — the critical probability is only 0.60, not 0.95. This lower confidence tells the clinician "the models partially disagree" and should trigger more caution than a unanimous high-confidence prediction.

### Why XGBoost gets 60% weight

The 60/40 split was chosen based on validation performance:

- XGBoost sees all 12 features including stuck flags, which are highly discriminative for device errors
- XGBoost does not depend on having a full 12-step history (which may be unavailable at startup)
- LSTM can be noisy in early readings when the history window is partly missing data

However, LSTM gets 40% weight (not zero) because it consistently improves detection of gradual clinical deterioration, which XGBoost can miss if the delta features have not yet captured the full trend.

This weighting is a hyperparameter that should be re-tuned if you retrain on real patient data.

### Confidence of the final prediction

The `confidence` field in the output is simply the maximum probability in `combined`:

```python
label      = LABEL_ORDER[combined.argmax()]
confidence = float(combined.max())
```

A high confidence (> 0.9) means the ensemble strongly agrees. A low confidence (0.5–0.7) means the models are uncertain and the prediction should be treated with more caution.

---

## 9. The Clinical Risk Passthrough

This is one of the most clinically important features and is easy to miss.

### The problem

When `is_anomaly = True` (Isolation Forest flagged a device error), the final label is `device_error`. But the alert message should tell the nurse something useful: **"The sensor is broken — but based on what the sensor was showing before it broke, this patient looks critical."**

Without this, a device error always generates a generic "sensor fault" alert with no clinical context. A nurse who sees this might postpone checking the patient, assuming it is just a hardware issue. That is dangerous if the patient was actually deteriorating when the sensor failed.

### The solution: clinical risk always runs

Even when `is_anomaly = True`, XGBoost and LSTM still run and produce soft-vote probabilities. The `_clinical_risk()` function then extracts the normal/critical balance from those probabilities, **ignoring the device_error class**:

```python
def _clinical_risk(combined: np.ndarray) -> tuple:
    p_normal   = float(combined[LABEL_ORDER.index("normal")])
    p_critical = float(combined[LABEL_ORDER.index("critical")])
    total      = p_normal + p_critical

    clinical_proba = {
        "normal":   p_normal / total,
        "critical": p_critical / total,
    }
    risk_label = "critical" if clinical_proba["critical"] >= 0.5 else "normal"
    return risk_label, clinical_proba
```

The device_error probability is excluded from the denominator. The question asked is: **"Conditional on this reading being a real patient state (not a hardware fault), what is the clinical assessment?"**

### What the alert message says

```python
f"🔧 DEVICE ERROR: Sensor anomaly detected. Check device. "
f"Last valid readings suggest {clinical_risk.upper()} risk "
f"(normal={clinical_proba['normal']:.2f}, "
f"critical={clinical_proba['critical']:.2f})."
```

Example output:
```
🔧 DEVICE ERROR: Sensor anomaly detected. Check device.
   Last valid readings suggest CRITICAL risk (normal=0.18, critical=0.82).
```

This tells the nurse two things at once: fix the sensor **and** check this patient urgently, because the vitals before the sensor failed looked dangerous.

---

## 10. The Final Decision Logic

Here is the complete decision tree that runs for every reading:

```
1. Build feature DataFrame from history + new reading
2. Extract last-row features (X_if for Isolation Forest, X_tab for XGBoost)
3. Extract 12-step sequence (for LSTM)

4. RUN Isolation Forest → is_anomaly (True/False)

5. RUN XGBoost → p_xgb [p_normal, p_critical, p_device_error]

6. IF len(history) >= 12:
       RUN LSTM → p_lstm [p_normal, p_critical, p_device_error]
       combined = 0.6 * p_xgb + 0.4 * p_lstm
   ELSE:
       combined = p_xgb

7. Compute clinical_risk from combined (always)

8. IF is_anomaly:
       label      = "device_error"
       confidence = 1.0
   ELSE:
       label      = argmax(combined)
       confidence = max(combined)

9. alert = (label in ["critical", "device_error"])

10. Return label, confidence, proba, clinical_risk, models_used, alert, alert_message
```

---

## 11. Why These Models, Not Others

This section addresses the most common alternatives and explains why they were rejected.

### Why not a single neural network?

A single large MLP or CNN trained end-to-end would need labeled `device_error` examples during training. The problem is that device errors are hardware-specific and unpredictable — you cannot enumerate all the ways a sensor can fail during data collection.

Isolation Forest is unsupervised. It learns what *normal data looks like* and flags anything that does not fit — including failure modes never seen during training. A supervised neural network for device errors would miss any failure mode not in the training set.

### Why not a Random Forest instead of XGBoost?

Random Forest and XGBoost are both tree ensembles. The practical differences that favor XGBoost here:

- **Gradient boosting (XGBoost) corrects mistakes iteratively.** Each tree learns from the errors of the previous one. This is especially valuable with class imbalance — the model actively focuses on the minority classes that earlier trees got wrong.
- **XGBoost's multi-class softmax** produces calibrated probabilities directly. Random Forest probabilities are computed as class frequencies across trees, which tend to be overconfident.
- **XGBoost is faster at inference** for the same number of trees because trees are shallower (boosted trees are typically depth 3–6; bagged RF trees are often depth 20+).

### Why not a Support Vector Machine (SVM)?

SVMs were the state-of-the-art tabular classifier before gradient boosting. They remain competitive for small datasets. However:

- SVMs do not natively output probabilities — Platt scaling is required, which adds complexity.
- SVMs do not scale well with features that have different importance. Feature selection or careful tuning of the kernel is needed.
- SVMs cannot naturally handle the 3-class problem without a one-vs-one or one-vs-all decomposition, which multiplies inference time.
- Most importantly: SVMs produce no feature importance scores, making them difficult to explain to clinicians.

### Why not a Transformer instead of LSTM?

Transformers (like the attention mechanism in BERT/GPT) are the current state-of-the-art for sequential data in NLP and time series. However:

- **Transformers need significantly more data** to train than LSTMs. With 4 vitals and a 12-step window, the sequence is very short and simple. An LSTM is sufficient.
- **Transformers are slower at inference** for short sequences — the self-attention is quadratic in sequence length, but the overhead comes from the attention mechanism itself.
- **Transformers are harder to explain.** Attention weights are sometimes used for interpretability, but recent research questions their reliability as explanations.
- **LSTMs handle online/streaming data naturally.** As new readings arrive, the LSTM state updates incrementally. A Transformer processes the entire window from scratch each time.

For a 12-step window of 8 features, the LSTM is the right size tool.

### Why not a rule-based anomaly detector instead of Isolation Forest?

You could write rules like `if HR == HR_prev and HR_prev == HR_prev2: stuck = True`. But:

- **Rules require manual enumeration of failure modes.** A stuck temperature sensor and a stuck SpO2 sensor require separate rules. An out-of-range ADC reading requires another rule. A sensor that oscillates between two values (a different failure mode) requires yet another rule.
- **Isolation Forest discovers these patterns automatically** from training data. Any pattern that is statistically rare gets flagged, including patterns the designer never thought of.
- Rules also have fixed thresholds that do not adapt to the sensor's normal operating variation.

### Why not k-Nearest Neighbors (kNN)?

kNN stores all training samples and classifies new points by majority vote among the k nearest stored samples. It is non-parametric and easy to understand, but:

- **Inference scales with training set size.** In a deployed system, as more readings are stored, kNN gets slower unless you use approximate nearest-neighbour indices (FAISS, etc.).
- **kNN is extremely sensitive to the curse of dimensionality.** With 12 features, "nearest" in Euclidean space loses meaning quickly.
- **kNN cannot handle temporal context** — it treats each reading as independent.

### Why not a Bayesian Network?

Bayesian Networks model probabilistic dependencies between variables and can represent domain knowledge explicitly. They are interpretable and work well with small datasets. However:

- **Structure learning is hard.** You need to either specify the DAG manually (requiring deep clinical expertise) or learn it from data (computationally expensive).
- **Continuous variables** (all four of our vitals are continuous) require discretization or Gaussian distributions, adding approximation error.
- **No natural way to handle sequences** — temporal extensions (Dynamic Bayesian Networks) are much more complex.

---

## 12. Training Strategy

The model was trained on a synthetic dataset that simulates realistic patient states, because real ICU data with labels is difficult to obtain and often cannot be shared due to privacy regulations.

### Synthetic data generation

The training data was generated with a patient state machine similar to the simulator:

**Normal readings (majority class):**
- HR: Gaussian around 72 bpm, σ = 8 (adult resting)
- Temp: Gaussian around 36.7 °C, σ = 0.3
- SpO2: Gaussian around 98%, σ = 1
- RespRate: Gaussian around 15 br/min, σ = 2

**Critical readings:**
- Tachycardia: HR 100–180, elevated Temp 38–40°C
- Hypoxia: SpO2 85–94, elevated RespRate 22–35
- Fever: Temp 38–41°C, HR elevated to 90–130

**Device error readings:**
- Stuck sensor: 3+ identical values (std = 0 in rolling window)
- Out-of-range: HR = 0, HR = 255+; Temp = −127 (DS18B20 disconnected); SpO2 > 100
- Noise burst: rapid oscillation ±30 bpm in one step

### The training dataset structure

The data is generated as sequences of readings from multiple simulated patients. Each sequence is 20–100 readings long with transitions between states (a patient deteriorates into a critical episode, recovers, then a sensor glitch occurs). This sequential structure is important for two reasons:

1. The LSTM needs to be trained on *sequences*, not isolated readings
2. The train/test split must be patient-aware (see Section 14)

---

## 13. Class Imbalance Handling

In the training data, approximately:
- 85% of readings are normal
- 10% are critical
- 5% are device_error

If you train naively with cross-entropy loss and equal weights, the model achieves 85% accuracy by saying "normal" for everything. This is clinically useless.

Three techniques are used:

### Technique 1 — Sample weights in XGBoost

XGBoost accepts a `sample_weight` parameter in `DMatrix`. Critical and device_error samples are weighted by the inverse class frequency:

```python
weights = {
    "normal":       1.0,
    "critical":     8.5,   # 85/10
    "device_error": 17.0,  # 85/5
}
sample_weights = [weights[label] for label in y_train_labels]
dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weights)
```

This forces the gradient updates to focus heavily on the rare classes.

### Technique 2 — SMOTE for LSTM training

SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic minority class samples by interpolating between real minority samples in feature space. Applied to the tabular representation of the training data before constructing LSTM sequences, it increases the number of critical and device_error sequences available for training.

### Technique 3 — Focal Loss for LSTM

The LSTM is trained with Focal Loss instead of standard cross-entropy. Focal Loss adds a modulating factor `(1 - p)^γ` that reduces the loss contribution from easy-to-classify samples and focuses training on hard examples:

```
FL(p) = -(1 - p_t)^γ * log(p_t)
```

With γ = 2, a reading confidently classified as normal (p_normal = 0.99) contributes almost nothing to the loss. A critical reading the model got wrong (p_critical = 0.3) contributes heavily. This naturally steers the network away from the "always predict normal" local minimum.

---

## 14. Patient-Aware Data Splitting

This is the subtlest and most important part of the training strategy.

### The naive split failure

If you split the dataset randomly into 80% train / 20% test, readings from the *same patient sequence* end up in both train and test. The model effectively memorizes each patient's vital sign baseline and generalizes to the test set trivially — not because it learned generalizable patterns, but because it saw similar readings from the same patient during training.

This produces artificially high test accuracy that collapses on a new patient.

### Patient-level splitting

The correct approach is to split by patient identity, not by reading:

```python
unique_patients = df["patient_id"].unique()
train_patients, test_patients = train_test_split(unique_patients, test_size=0.2)

train_df = df[df["patient_id"].isin(train_patients)]
test_df  = df[df["patient_id"].isin(test_patients)]
```

Now the test set contains readings from entirely new simulated patients. The model must generalize to people it has never seen.

This produces lower test numbers than naive splitting, but those numbers are honest. They reflect what the model will actually do on a new patient in a real deployment.

---

## 15. How the System Changes Over Time (Cold Start vs. Warm)

### Cold start

When a new device sends its first reading, there is no history. MongoDB returns zero rows for the history query. The backend sends `history: []` to Flask.

In this state:
- Isolation Forest runs (it does not need history)
- XGBoost runs (it does not need history)
- LSTM is **skipped** (needs 12 readings)

The system still makes predictions, just with lower temporal confidence. `models_used.lstm = false` in the response.

### Warm state (>= 12 readings)

Once 12 readings are in MongoDB, the LSTM activates on every subsequent reading. The system is now at full capability. This typically takes **12 × 5 seconds = 60 seconds** after the device powers on.

### Cold start after reconnection

If an ESP32 disconnects for 10 minutes and reconnects, the 12 readings in MongoDB are stale (from 10 minutes ago). The backend fetches them anyway and passes them to Flask. The LSTM receives a sequence where readings at index 0–11 are 10 minutes old and reading at index 12 is now.

The `HR_delta` and `Temp_delta` for the new reading will be computed relative to the last reading 10 minutes ago, potentially producing large spurious deltas. The stuck features will correctly be 0 (readings are not stuck — 10 minutes of data is absent).

This is a known limitation. The backend could detect temporal gaps and truncate the history, but this is not currently implemented. The Isolation Forest partially compensates by flagging any reading that looks physically implausible, regardless of context.

---

## 16. Output Schema Explained

Every successful call to `/predict` returns:

```json
{
  "prediction": {
    "label":              "normal",        ← final decision (normal / critical / device_error)
    "confidence":         0.9231,          ← max probability from combined soft vote
    "proba": {
      "normal":           0.9231,          ← P(normal) from XGB + LSTM soft vote
      "critical":         0.0512,          ← P(critical)
      "device_error":     0.0257           ← P(device_error)
    },
    "device_error_flag":  false,           ← true if Isolation Forest flagged this reading
    "clinical_risk":      "normal",        ← clinical assessment ignoring device_error class
    "clinical_proba": {
      "normal":           0.9472,          ← re-normalized P(normal | not device_error)
      "critical":         0.0528           ← re-normalized P(critical | not device_error)
    },
    "models_used": {
      "isolation_forest": true,
      "xgboost":          true,
      "lstm":             true,            ← false if fewer than 12 history readings
      "soft_voting":      true             ← false if LSTM did not run
    },
    "alert":              false,           ← true if label is critical or device_error
    "alert_message":      null             ← string with details if alert is true
  }
}
```

**Clinical interpretation guide:**

| label | device_error_flag | Meaning | Action |
|---|---|---|---|
| normal | false | Patient is stable | No action needed |
| critical | false | Patient in genuine emergency | Attend immediately |
| device_error | true + clinical_risk=normal | Sensor fault, patient likely OK | Fix sensor, verify manually |
| device_error | true + clinical_risk=critical | Sensor fault AND pre-fault vitals were alarming | Fix sensor AND attend patient |

---

## 17. End-to-End Worked Example

**Reading received:**
```json
{ "HR": 138, "Temp": 39.1, "SpO2": 91, "RespRate": 27 }
```

**History (last 11 readings):** HR trending up from 78 → 82 → 90 → 98 → 110 → 120 → 130 → 135 → 138 over 10 readings.

**Step 1 — Feature engineering:**

```
HR = 138, Temp = 39.1, SpO2 = 91, RespRate = 27
HR_delta = +3 (138 - 135 previous)
Temp_delta = +0.2
SpO2_delta = -1
RespRate_delta = +1
HR_stuck = 0 (not identical to previous)
Temp_stuck = 0
SpO2_stuck = 0
RespRate_stuck = 0
```

**Step 2 — Isolation Forest:**

HR = 138, Temp = 39.1, SpO2 = 91 are all within physically plausible sensor range. The Isolation Forest finds this region of feature space moderately dense (many sepsis-like readings in training data). `is_anomaly = False`.

**Step 3 — XGBoost:**

All 12 features fed in. The combination of elevated HR, elevated Temp, low SpO2, elevated RespRate, and positive HR_delta strongly activates the "critical" class.

`p_xgb = [0.07, 0.88, 0.05]` — XGBoost says critical with 88% confidence.

**Step 4 — LSTM:**

The 12-step sequence shows a monotonically increasing HR trend (78 → 138) alongside rising temperature and falling SpO2. This temporal pattern is a textbook clinical deterioration trajectory. The LSTM, having learned this pattern during training, gives:

`p_lstm = [0.04, 0.92, 0.04]` — LSTM also says critical with 92% confidence.

**Step 5 — Soft vote:**

```
combined = 0.6 × [0.07, 0.88, 0.05] + 0.4 × [0.04, 0.92, 0.04]
         = [0.042, 0.528, 0.030] + [0.016, 0.368, 0.016]
         = [0.058, 0.896, 0.046]
```

**Step 6 — Final decision:**

`is_anomaly = False`, so label = argmax = **"critical"**, confidence = 0.896.

**Step 7 — Clinical risk:**

`p_normal = 0.058`, `p_critical = 0.896`, total = 0.954.
`clinical_proba = { normal: 0.061, critical: 0.939 }`, `clinical_risk = "critical"`.

**Step 8 — Alert:**

`alert = True`. Backend immediately calls `blockchainService.raiseAlert()`. An on-chain critical alert is stored with the vitals, timestamp, and device ID.

**Output:**
```json
{
  "label": "critical",
  "confidence": 0.896,
  "proba": { "normal": 0.058, "critical": 0.896, "device_error": 0.046 },
  "device_error_flag": false,
  "clinical_risk": "critical",
  "clinical_proba": { "normal": 0.061, "critical": 0.939 },
  "models_used": { "isolation_forest": true, "xgboost": true, "lstm": true, "soft_voting": true },
  "alert": true,
  "alert_message": "⚠️  CRITICAL: Vitals outside safe range. Clinical review required."
}
```

---

## 18. Summary — The Design Philosophy

The 3-stage ensemble was designed around one core principle: **each model does what it is uniquely good at, and no model is asked to do something another model does better.**

| Stage | Model | Question answered | Why this model |
|---|---|---|---|
| 1 | Isolation Forest | "Is this physically plausible?" | Unsupervised, no device_error labels needed |
| 2a | XGBoost | "What do the current features say?" | Fast, interpretable, handles mixed features |
| 2b | LSTM | "What does the trend say?" | Captures temporal deterioration patterns |
| 3 | Soft Voting | "How do we combine disagreements?" | Preserves uncertainty; weighted by reliability |
| — | Clinical Risk | "If the sensor is broken, what was the patient status?" | Prevents device errors from hiding clinical emergencies |

The system is designed to fail safely:
- If Flask is unreachable, the backend returns 503 (no silent failure)
- If the LSTM has insufficient history, it steps back gracefully to XGBoost-only
- If the blockchain is unreachable, the alert is still stored in MongoDB (not lost)
- If a device error is detected, the clinical risk is still computed and surfaced

The result is a system that is transparent about its own uncertainty — low-confidence predictions, disagreements between models, and missing context are all visible in the output — and that gives a clinician the information they need to make the final call.

Machine learning in healthcare is not about replacing clinical judgment. It is about making sure no reading slips through unreviewed at 3 AM.
