"""
Central configuration — single source of truth for every Python script.
Any value can be overridden at launch time via environment variables,
making it trivial to run multiple nodes on the same machine or deploy
to a cloud VM without touching source files.

Usage example (Windows PowerShell):
    $env:GRID_NODE_ID = "node_02"; python ai_edge_controller.py

Usage example (Linux/macOS):
    GRID_NODE_ID=node_02 python ai_edge_controller.py
"""

import os

# ── Node identity ──────────────────────────────────────────────────────────────
# Each physical Smart Plug gets its own NODE_ID.
# This scopes all MQTT topics so multiple nodes share one broker without collisions.
NODE_ID   = os.environ.get("GRID_NODE_ID",   "node_01")
NODE_NAME = os.environ.get("GRID_NODE_NAME", f"Smart Plug — {NODE_ID}")

# ── MQTT broker ───────────────────────────────────────────────────────────────
# Default: public HiveMQ (no auth, good for demos).
# Production: swap MQTT_BROKER for a private broker URL and set credentials.
BROKER          = os.environ.get("MQTT_BROKER",    "broker.hivemq.com")
PORT            = int(os.environ.get("MQTT_PORT",  "1883"))
WS_PORT         = int(os.environ.get("MQTT_WS_PORT", "8000"))   # for React WebSocket
MQTT_USERNAME   = os.environ.get("MQTT_USERNAME",  "")           # empty = no auth
MQTT_PASSWORD   = os.environ.get("MQTT_PASSWORD",  "")
MQTT_TLS        = os.environ.get("MQTT_TLS", "false").lower() == "true"

# ── Node-scoped MQTT topics ───────────────────────────────────────────────────
# Pattern: grid/{node_id}/{channel}
# Adding a second node just means setting NODE_ID = "node_02" — no code changes.
DATA_TOPIC    = f"grid/{NODE_ID}/sensor_data"  # ESP32 → Python + React  (subscribe)
CONTROL_TOPIC = f"grid/{NODE_ID}/control"      # Python + React → ESP32   (publish)
STATUS_TOPIC  = f"grid/{NODE_ID}/status"       # Python → React            (publish, retained)

# ── Protection thresholds ─────────────────────────────────────────────────────
TRIP_LIMIT     = float(os.environ.get("TRIP_LIMIT",    "20.0"))  # Amps — hard trip threshold
RESTORE_RATIO  = float(os.environ.get("RESTORE_RATIO",  "0.80")) # restore = TRIP_LIMIT × ratio
RESTORE_LIMIT  = TRIP_LIMIT * RESTORE_RATIO                       # 16.0 A at defaults
RESTORE_STREAK = int(os.environ.get("RESTORE_STREAK",   "5"))    # consecutive safe readings

# Predictive trips only arm when actual current is already above this floor.
# Prevents the RoC extrapolation from tripping on a single large step-change
# (e.g. pot jumping 0→12 A predicts 24 A — a false trip at only 12 A actual).
PREDICTIVE_ARM_LIMIT = TRIP_LIMIT * float(os.environ.get("PREDICTIVE_ARM_RATIO", "0.85"))  # 17 A

# ── LSTM settings ─────────────────────────────────────────────────────────────
WINDOW_SIZE = int(os.environ.get("WINDOW_SIZE", "60"))   # must match train_model.py

# ── File paths ────────────────────────────────────────────────────────────────
import pathlib
_BASE = pathlib.Path(__file__).parent.parent.resolve()   # D:\iot\wifi

MODEL_PATH  = str(_BASE / "smart_grid_brain.h5")
SCALER_PATH = str(_BASE / "grid_scaler.pkl")
CSV_PATH    = str(_BASE / "grid_data.csv")
STATE_PATH  = str(_BASE / f"grid_state_{NODE_ID}.json")  # per-node state file
LOG_PATH    = str(_BASE / f"grid_{NODE_ID}.log")

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")  # DEBUG | INFO | WARNING | ERROR
