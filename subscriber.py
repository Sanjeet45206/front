"""
Data Logger — subscribes to sensor_data and appends rows to grid_data.csv.
Safe to restart: never truncates existing data.
"""

import csv
import logging
import os
import sys
import time

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
from settings import (
    BROKER, PORT, NODE_ID,
    DATA_TOPIC, CSV_PATH, LOG_PATH, LOG_LEVEL,
    MQTT_USERNAME, MQTT_PASSWORD, MQTT_TLS,
)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger("subscriber")

HEADER = ["Timestamp", "Voltage", "Current", "Light"]

# Write header only when file is new or empty — never truncate existing data.
if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)
    log.info("Created %s with header.", CSV_PATH)
else:
    log.info("Appending to existing %s.", CSV_PATH)

def on_connect(client, userdata, connect_flags, reason_code, properties) -> None:
    if reason_code.value == 0:
        client.subscribe(DATA_TOPIC, qos=1)
        log.info("Subscribed to [%s]  —  logging to %s", DATA_TOPIC, CSV_PATH)
    else:
        log.error("Connection failed — %s", reason_code)

def on_disconnect(client, userdata, disconnect_flags, reason_code, properties) -> None:
    log.warning("Disconnected (%s). Reconnecting…", reason_code)

def on_message(client, userdata, message) -> None:
    try:
        raw    = message.payload.decode("utf-8").strip()
        parts  = raw.split(",")
        if len(parts) < 3:
            log.warning("Expected 3+ fields, got %d: %r", len(parts), raw[:80])
            return
        voltage = float(parts[0])
        current = float(parts[1])
        light   = float(parts[2])
        ts      = time.time()
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, voltage, current, light])
        log.info("Logged  V:%.2fV  I:%.2fA  L:%.0f", voltage, current, light)
    except (ValueError, IndexError) as e:
        log.warning("Parse error: %s  payload=%r", e, message.payload[:80])

client = mqtt.Client(
    callback_api_version=CallbackAPIVersion.VERSION2,
    client_id=f"subscriber_{NODE_ID}_{int(time.time())}",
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
