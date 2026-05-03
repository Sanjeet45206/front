"""
AI Controller Lite — LSTM + Rate-of-Change hybrid controller.
Falls back gracefully to Rate-of-Change when TensorFlow is unavailable
(e.g. Python 3.14 where TF is not yet supported).
"""

import json
import logging
import os
import sys
import time

import numpy as np
import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
from settings import (
    BROKER, PORT, NODE_ID,
    DATA_TOPIC, CONTROL_TOPIC, STATUS_TOPIC,
    TRIP_LIMIT, RESTORE_LIMIT, RESTORE_STREAK, PREDICTIVE_ARM_LIMIT,
    WINDOW_SIZE, MODEL_PATH, SCALER_PATH,
    STATE_PATH, LOG_PATH, LOG_LEVEL,
    MQTT_USERNAME, MQTT_PASSWORD, MQTT_TLS,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger("ai_lite")

# ── State persistence ─────────────────────────────────────────────────────────
def load_state() -> dict:
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"grid_tripped": False, "safe_streak": 0}

def save_state(tripped: bool, streak: int = 0) -> None:
    with open(STATE_PATH, "w") as f:
        json.dump({"grid_tripped": tripped, "safe_streak": streak,
                   "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)

_state        = load_state()
grid_tripped  = _state["grid_tripped"]
safe_streak   = _state.get("safe_streak", 0)
last_current  = None          # None = first reading guard (prevents startup false-trip)
current_window: list[float] = []
model  = None
scaler = None

# ── LSTM loader ───────────────────────────────────────────────────────────────
def load_model_and_scaler() -> None:
    global model, scaler

    try:
        from tensorflow.keras.models import load_model as tf_load
        model = tf_load(MODEL_PATH)
        log.info("LSTM model loaded from %s", MODEL_PATH)
    except ImportError:
        log.warning("TensorFlow not available (Python 3.14 not yet supported). Using RoC fallback.")
        return
    except (OSError, Exception) as e:
        log.warning("Could not load LSTM model: %s. Using RoC fallback.", e)
        return

    try:
        import joblib
        scaler = joblib.load(SCALER_PATH)
        log.info("Scaler loaded from %s", SCALER_PATH)
    except Exception as e:
        log.warning("Could not load scaler: %s. Re-run train_model.py.", e)

def lstm_predict(window: list[float]) -> float | None:
    try:
        arr = np.array(window, dtype=np.float32).reshape(-1, 1)
        if scaler is not None:
            scaled = scaler.transform(arr)
        else:
            from sklearn.preprocessing import MinMaxScaler
            s = MinMaxScaler(feature_range=(0, 1))
            scaled = s.fit_transform(arr)
        X   = scaled.reshape(1, WINDOW_SIZE, 1)
        out = model.predict(X, verbose=0)
        pred_arr = scaler.inverse_transform(out) if scaler else s.inverse_transform(out)
        return float(pred_arr[0][0])
    except Exception as e:
        log.error("LSTM inference error: %s", e)
        return None

def predict_next(current: float) -> tuple[float, str]:
    current_window.append(current)
    if len(current_window) > WINDOW_SIZE:
        del current_window[0]

    if model is not None and len(current_window) == WINDOW_SIZE:
        pred = lstm_predict(list(current_window))
        if pred is not None:
            return pred, "LSTM"

    if last_current is not None:
        return current + (current - last_current), "RoC"

    return current, "INIT"

# ── Status publish ────────────────────────────────────────────────────────────
def _publish_status(client: mqtt.Client, state: str, reason: str, current: float) -> None:
    payload = json.dumps({
        "state": state, "reason": reason,
        "current": round(current, 3), "node": NODE_ID,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    client.publish(STATUS_TOPIC, payload, qos=1, retain=True)

# ── MQTT callbacks ────────────────────────────────────────────────────────────
def on_connect(client, userdata, connect_flags, reason_code, properties) -> None:
    if reason_code.value == 0:
        client.subscribe(DATA_TOPIC, qos=1)
        log.info("Connected → %s:%d  |  node=%s  |  method=%s",
                 BROKER, PORT, NODE_ID, "LSTM" if model else "RoC")
        if grid_tripped:
            _publish_status(client, "TRIPPED", "controller-restart", last_current or 0.0)
    else:
        log.error("Connection refused — %s", reason_code)

def on_disconnect(client, userdata, disconnect_flags, reason_code, properties) -> None:
    log.warning("Disconnected (%s). Reconnecting…", reason_code)

def on_message(client: mqtt.Client, userdata, message) -> None:
    global grid_tripped, safe_streak, last_current

    try:
        parts   = message.payload.decode("utf-8").strip().split(",")
        voltage = float(parts[0])
        current = float(parts[1])
    except (ValueError, IndexError):
        log.warning("Malformed payload: %r", message.payload[:80])
        return

    predicted, method = predict_next(current)
    tag = "TRIPPED" if grid_tripped else "OK"
    log.info("[%s]  V:%6.2fV  I:%6.2fA  Pred:%6.2fA  [%s]",
             tag, voltage, current, predicted, method)

    if not grid_tripped:
        reason = None
        if current >= TRIP_LIMIT:
            reason = f"measured {current:.2f} A ≥ {TRIP_LIMIT} A"
        elif current >= PREDICTIVE_ARM_LIMIT and predicted >= TRIP_LIMIT:
            # Only predict a trip when actual current is already in the danger zone (≥ 17 A).
            reason = f"predicted {predicted:.2f} A — actual {current:.2f} A in danger zone"
        if reason:
            log.warning("TRIP  | %s", reason)
            client.publish(CONTROL_TOPIC, "OFF", qos=1)
            _publish_status(client, "TRIPPED", reason, current)
            grid_tripped = True
            safe_streak  = 0
            save_state(True, 0)
    else:
        if current < RESTORE_LIMIT and predicted < RESTORE_LIMIT:
            safe_streak += 1
            log.info("HEAL  | %d/%d  (%.2f A / pred %.2f A)",
                     safe_streak, RESTORE_STREAK, current, predicted)
            save_state(True, safe_streak)
            if safe_streak >= RESTORE_STREAK:
                log.info("RESTORE | closing relay")
                client.publish(CONTROL_TOPIC, "ON", qos=1)
                _publish_status(client, "HEALTHY", "auto-restore", current)
                grid_tripped = False
                safe_streak  = 0
                save_state(False, 0)
        else:
            if safe_streak > 0:
                log.info("HEAL  | streak reset (%.2f A / pred %.2f A)", current, predicted)
            safe_streak = 0
            save_state(True, 0)

    last_current = current

# ── Boot ──────────────────────────────────────────────────────────────────────
load_model_and_scaler()

log.info("Smart Grid Lite Controller active  [node=%s  method=%s]",
         NODE_ID, "LSTM+RoC" if model else "RoC-only")

client = mqtt.Client(
    callback_api_version=CallbackAPIVersion.VERSION2,
    client_id=f"ai_lite_{NODE_ID}_{int(time.time())}",
)
if MQTT_USERNAME:
    client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
if MQTT_TLS:
    client.tls_set()

client.on_connect    = on_connect
client.on_disconnect = on_disconnect
client.on_message    = on_message
client.reconnect_delay_set(min_delay=2, max_delay=30)

client.connect(BROKER, PORT, keepalive=60)
client.loop_forever()
