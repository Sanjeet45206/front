"""
LSTM Training Pipeline — trains on grid_data.csv and saves model + scaler.

Requirements: Python 3.9–3.12 + tensorflow>=2.12
Run:  python train_model.py
"""

import sys
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
from settings import CSV_PATH, MODEL_PATH, SCALER_PATH, WINDOW_SIZE

# ── TensorFlow guard (not yet available on Python 3.14) ───────────────────────
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
except ImportError:
    print("TensorFlow not found. Install in a Python 3.11/3.12 venv:")
    print("  py -3.12 -m venv .venv312 && .venv312\\Scripts\\activate")
    print("  pip install tensorflow==2.16.1")
    sys.exit(1)

# ── 1. Load data ──────────────────────────────────────────────────────────────
# Use explicit column names to handle both the old 3-column CSV header and the
# corrected 4-column header — both formats are parsed correctly this way.
df = pd.read_csv(
    CSV_PATH,
    names=["Timestamp", "Voltage", "Current", "Light"],
    header=0,           # first row is always a header line to skip
    on_bad_lines="skip",
)

df["Current"] = pd.to_numeric(df["Current"], errors="coerce")
df.dropna(subset=["Current"], inplace=True)
df = df[df["Current"] >= 0]   # drop physically impossible negatives

MIN_ROWS = WINDOW_SIZE + 100
if len(df) < MIN_ROWS:
    print(f"Only {len(df)} usable rows in {CSV_PATH}. Need ≥ {MIN_ROWS}.")
    print("Keep subscriber.py running until enough data is collected, then re-train.")
    sys.exit(1)

print(f"Loaded {len(df)} rows from {CSV_PATH}.")
data = df["Current"].values.astype(np.float32).reshape(-1, 1)

# ── 2. Pre-process ────────────────────────────────────────────────────────────
scaler      = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

X, y = [], []
for i in range(WINDOW_SIZE, len(scaled_data)):
    X.append(scaled_data[i - WINDOW_SIZE:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X).reshape(-1, WINDOW_SIZE, 1)
y = np.array(y)

split = int(len(X) * 0.85)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]
print(f"Train: {len(X_train)} sequences  |  Val: {len(X_val)} sequences")

# ── 3. Build model ────────────────────────────────────────────────────────────
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW_SIZE, 1)),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1),
])
model.compile(optimizer="adam", loss="mean_squared_error")
model.summary()

# ── 4. Train ──────────────────────────────────────────────────────────────────
print("\nTraining…")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=32,
    epochs=50,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1,
)

# ── 5. Save ───────────────────────────────────────────────────────────────────
model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
print(f"\nModel  → {MODEL_PATH}")
print(f"Scaler → {SCALER_PATH}")

# ── 6. Plot ───────────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"],     label="Train loss")
plt.plot(history.history["val_loss"], label="Val loss")
plt.title("LSTM Learning Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.tight_layout()
plt.show()
