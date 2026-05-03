"""
AI Edge Controller v2.0 — Distributed Smart Plug Protection Node
================================================================
Run one instance per physical Smart Plug circuit.
Set GRID_NODE_ID environment variable to distinguish nodes:

    Windows:  $env:GRID_NODE_ID="node_02"; python ai_edge_controller.py
    Linux:    GRID_NODE_ID=node_02 python ai_edge_controller.py
"""

import json
import logging
import os
import sys
import time

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

# ── Load central config ───────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
from settings import (
    BROKER, PORT, NODE_ID, NODE_NAME,
    DATA_TOPIC, CONTROL_TOPIC, STATUS_TOPIC,
    TRIP_LIMIT, RESTORE_LIMIT, RESTORE_STREAK, PREDICTIVE_ARM_LIMIT,
    STATE_PATH, LOG_PATH, LOG_LEVEL,
    MQTT_USERNAME, MQTT_PASSWORD, MQTT_TLS,
)

# ── Structured logging (console + rotating file) ──────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger("edge")

# ── State persistence ─────────────────────────────────────────────────────────
def load_state() -> dict:
    """Read last-known relay state from disk so a crash/restart doesn't flip the grid."""
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"grid_tripped": False, "safe_streak": 0}

def save_state(tripped: bool, streak: int = 0) -> None:
    with open(STATE_PATH, "w") as f:
        json.dump({"grid_tripped": tripped, "safe_streak": streak,
                   "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)

_state      = load_state()
grid_tripped: bool  = _state["grid_tripped"]
safe_streak:  int   = _state.get("safe_streak", 0)
last_current: float | None = None    # None until first reading — prevents startup false-trip

# ── Prediction ────────────────────────────────────────────────────────────────
def predict_next(current: float) -> tuple[float, str]:
    """
    1-step forward Euler (Rate-of-Change) extrapolation.
    Returns (predicted_amps, method_label).
    On first reading returns (current, 'INIT') — never triggers a trip.
    """
    if last_current is None:
        return current, "INIT"
    return current + (current - last_current), "RoC"

# ── Control actions ───────────────────────────────────────────────────────────
def _publish_status(client: mqtt.Client, state: str, reason: str, current: float) -> None:
    payload = json.dumps({
        "state": state,
        "reason": reason,
        "current": round(current, 3),
        "node": NODE_ID,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    client.publish(STATUS_TOPIC, payload, qos=1, retain=True)

def trip(client: mqtt.Client, reason: str, current: float) -> None:
    global grid_tripped, safe_streak
    log.warning("TRIP  | %s  (%.2f A)", reason, current)
    client.publish(CONTROL_TOPIC, "OFF", qos=1)
    _publish_status(client, "TRIPPED", reason, current)
    grid_tripped = True
    safe_streak  = 0
    save_state(True, 0)

def restore(client: mqtt.Client, current: float) -> None:
    global grid_tripped, safe_streak
    log.info("RESTORE | load safe — closing relay  (%.2f A measured)", current)
    client.publish(CONTROL_TOPIC, "ON", qos=1)
    _publish_status(client, "HEALTHY", "auto-restore", current)
    grid_tripped = False
    safe_streak  = 0
    save_state(False, 0)

# ── MQTT callbacks (paho-mqtt 2.x CallbackAPIVersion.VERSION2) ────────────────
def on_connect(client: mqtt.Client, userdata, connect_flags, reason_code, properties) -> None:
    if reason_code.value == 0:
        client.subscribe(DATA_TOPIC, qos=1)
        log.info("Connected → %s:%d  |  node=%s  |  listening on [%s]",
                 BROKER, PORT, NODE_ID, DATA_TOPIC)
        # If we recovered from a crash while tripped, re-publish retained status
        # so the React dashboard doesn't show stale HEALTHY state on refresh.
        if grid_tripped:
            _publish_status(client, "TRIPPED", "controller-restart", last_current or 0.0)
    else:
        log.error("Connection refused — reason_code=%s", reason_code)

def on_disconnect(client: mqtt.Client, userdata, disconnect_flags, reason_code, properties) -> None:
    log.warning("Disconnected (reason=%s). Will reconnect automatically.", reason_code)

def on_message(client: mqtt.Client, userdata, message) -> None:
    global last_current, safe_streak

    # ── Parse payload ─────────────────────────────────────────────────────────
    try:
        parts   = message.payload.decode("utf-8").strip().split(",")
        voltage = float(parts[0])
        current = float(parts[1])
    except (ValueError, IndexError):
        log.warning("Malformed payload: %r", message.payload[:80])
        return

    # ── Predict next reading ──────────────────────────────────────────────────
    predicted, method = predict_next(current)

    tag = "TRIPPED" if grid_tripped else "OK"
    log.info("[%s]  V:%6.2fV  I:%6.2fA  Pred:%6.2fA  [%s]",
             tag, voltage, current, predicted, method)

    # ── Protection decision ───────────────────────────────────────────────────
    if not grid_tripped:
        if current >= TRIP_LIMIT:
            trip(client, f"measured {current:.2f} A ≥ {TRIP_LIMIT} A", current)
        elif current >= PREDICTIVE_ARM_LIMIT and predicted >= TRIP_LIMIT:
            # Predictive trip only arms when actual current is already ≥ 85 % of limit (17 A).
            # This prevents a single large step-change (e.g. 0→12 A) from producing an
            # over-estimated prediction that trips the relay at a safe actual current.
            trip(client, f"predicted {predicted:.2f} A — actual {current:.2f} A in danger zone", current)
    else:
        # Self-healing monitor
        if current < RESTORE_LIMIT and predicted < RESTORE_LIMIT:
            safe_streak += 1
            remaining = RESTORE_STREAK - safe_streak
            log.info("HEAL   | safe reading %d/%d%s",
                     safe_streak, RESTORE_STREAK,
                     f" — {remaining} more needed" if remaining > 0 else "")
            save_state(True, safe_streak)
            if safe_streak >= RESTORE_STREAK:
                restore(client, current)
        else:
            if safe_streak > 0:
                log.info("HEAL   | streak reset (%.2f A measured / %.2f A predicted)",
                         current, predicted)
            safe_streak = 0
            save_state(True, 0)

    last_current = current

# ── Startup ───────────────────────────────────────────────────────────────────
log.info("=" * 60)
log.info("AI SMART PLUG — Edge Protection Node v2.0")
log.info("Node      : %s  (%s)", NODE_ID, NODE_NAME)
log.info("Broker    : %s:%d%s", BROKER, PORT, "  [TLS]" if MQTT_TLS else "")
log.info("Trip limit: %.1f A   Restore below: %.1f A", TRIP_LIMIT, RESTORE_LIMIT)
log.info("Restore streak: %d consecutive safe readings", RESTORE_STREAK)
log.info("Startup state : %s", "TRIPPED (recovered from crash)" if grid_tripped else "HEALTHY")
log.info("=" * 60)

client = mqtt.Client(
    callback_api_version=CallbackAPIVersion.VERSION2,
    client_id=f"ai_edge_{NODE_ID}_{int(time.time())}",
)
if MQTT_USERNAME:
    client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
if MQTT_TLS:
    client.tls_set()

client.on_connect    = on_connect
client.on_disconnect = on_disconnect
client.on_message    = on_message
client.reconnect_delay_set(min_delay=2, max_delay=30)  # exponential back-off cap

client.connect(BROKER, PORT, keepalive=60)
client.loop_forever()
