"""
Train a binary health-status classifier and export it for TensorFlow.js.

The model takes two normalised features [temperature, bpm] and outputs
P(abnormal) as a sigmoid score.

Install dependencies:
    pip install tensorflow tensorflowjs scikit-learn numpy

Run:
    python train.py

Output:
    ./model/  — TF.js SavedModel (load with tf.loadLayersModel in Node.js)
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import tensorflowjs as tfjs

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

N = 4000  # samples per class

# ── Synthetic dataset ──────────────────────────────────────────────────────────
# Normal: resting BPM 60-90, core temp 36.2-37.5 °C
normal_bpm  = np.random.uniform(60, 90,   N)
normal_temp = np.random.uniform(36.2, 37.5, N)

# Abnormal: tachycardia/bradycardia, fever, or hypothermia
abn_bpm = np.concatenate([
    np.random.uniform(20,  50,  N // 2),   # bradycardia
    np.random.uniform(100, 180, N // 2),   # tachycardia
])
abn_temp = np.concatenate([
    np.random.uniform(33.5, 36.0, N // 2), # hypothermia
    np.random.uniform(38.0, 42.0, N // 2), # fever
])

bpm   = np.concatenate([normal_bpm,  abn_bpm])
temp  = np.concatenate([normal_temp, abn_temp])
y     = np.concatenate([np.zeros(N), np.ones(N)])

# ── Normalisation to [0, 1] (bounds must match inference.js NORM constants) ───
temp_norm = (temp - 35.0) / (42.0 - 35.0)
bpm_norm  = (bpm  - 40.0) / (160.0 - 40.0)
X = np.column_stack([temp_norm, bpm_norm])

# Shuffle
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

# ── Model ──────────────────────────────────────────────────────────────────────
model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation='relu', input_shape=(2,)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1,  activation='sigmoid'),
], name='health_classifier')

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
]

model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=64,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1,
)

# ── Evaluate ───────────────────────────────────────────────────────────────────
loss, acc, auc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nValidation  accuracy={acc:.4f}  AUC={auc:.4f}")

# ── Export for TF.js ───────────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
tfjs.converters.save_keras_model(model, 'model')
print("Model exported to ./model/ — ready for tf.loadLayersModel in Node.js")
