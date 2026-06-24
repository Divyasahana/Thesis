"""
ESP32 Device Simulator
Sends HR, Temp, SpO2, RespRate to the Node.js backend.

Single realistic simulation:
  - Mostly normal readings
  - Occasional critical episodes (burst of 5-10 readings)
  - Rare device_error events (sensor glitch, 1-3 readings)

Usage:
    pip install requests
    python device_simulator.py
    python device_simulator.py --interval 2   # faster
    python device_simulator.py --id ESP32-002
"""

import argparse
import math
import random
import signal
import sys
import time
from datetime import datetime

try:
    import requests
except ImportError:
    sys.exit("Missing: pip install requests")

# ── Vital ranges per state ────────────────────────────────────────────────────
STATES = {
    "normal": {
        "HR":       (75,  8),
        "Temp":     (36.8, 0.2),
        "SpO2":     (98,  0.5),
        "RespRate": (16,  2),
    },
    "critical": {
        "HR":       (135, 15),
        "Temp":     (39.5, 0.4),
        "SpO2":     (88,  2),
        "RespRate": (28,  4),
    },
    "device_error": {
        "HR":       (0,   0.05),
        "Temp":     (0,   0.05),
        "SpO2":     (0,   0.05),
        "RespRate": (0,   0.05),
    },
}

CLAMPS = {
    "HR":       (0,   300),
    "Temp":     (0,   45),
    "SpO2":     (0,   100),
    "RespRate": (0,   60),
}

# ── State machine ─────────────────────────────────────────────────────────────
class PatientStateMachine:
    """
    Drives realistic vital-sign transitions:
      - Normal most of the time
      - Critical episodes last 5-12 readings then recover
      - Device errors are 1-3 reading glitches
    """
    def __init__(self):
        self.state         = "normal"
        self.remaining     = 0    # readings left in current non-normal episode

    def next_state(self):
        if self.remaining > 0:
            self.remaining -= 1
            if self.remaining == 0:
                self.state = "normal"
            return self.state

        # Transition probabilities from normal
        r = random.random()
        if r < 0.04:                      # 4% chance: device_error glitch
            self.state     = "device_error"
            self.remaining = random.randint(1, 3)
        elif r < 0.15:                    # 11% chance: critical episode
            self.state     = "critical"
            self.remaining = random.randint(5, 12)
        else:
            self.state = "normal"

        return self.state

def generate_reading(state, t):
    profile = STATES[state]
    reading = {}
    for vital, (mean, std) in profile.items():
        drift = std * 0.4 * math.sin(2 * math.pi * t / 90)
        raw   = random.gauss(mean, std) + drift
        lo, hi = CLAMPS[vital]
        reading[vital] = round(max(lo, min(hi, raw)), 2)
    return reading

# ── ANSI colours ──────────────────────────────────────────────────────────────
def _c(code, text):
    return "\033[" + code + "m" + str(text) + "\033[0m"

def RED(t):    return _c("31", t)
def GREEN(t):  return _c("32", t)
def YELLOW(t): return _c("33", t)
def CYAN(t):   return _c("36", t)
def PURPLE(t): return _c("35", t)
def DIM(t):    return _c("2",  t)

LABEL_COLOR = {
    "normal":       GREEN,
    "critical":     RED,
    "device_error": YELLOW,
}

def pretty_print(payload, prediction, status, elapsed_ms, state):
    ts = datetime.now().strftime("%H:%M:%S")

    hr_col   = RED   if payload["HR"]       > 100 or payload["HR"]       < 50 else GREEN
    tmp_col  = RED   if payload["Temp"]     > 38  or payload["Temp"]     < 36  else GREEN
    spo2_col = RED   if payload["SpO2"]     < 95                               else GREEN
    rr_col   = RED   if payload["RespRate"] > 25                               else GREEN

    vitals = (
        hr_col(  "HR="   + str(int(payload["HR"])))       + "  " +
        tmp_col( "T="    + str(payload["Temp"]) + "C")    + "  " +
        spo2_col("SpO2=" + str(int(payload["SpO2"])) + "%") + "  " +
        rr_col(  "RR="   + str(int(payload["RespRate"])))
    )

    st = GREEN("201") if status == 201 else RED(str(status) if status else "ERR")

    pred_part = ""
    alert_part = ""

    if prediction:
        label = prediction.get("label", "?")
        conf  = prediction.get("confidence", 0)
        col   = LABEL_COLOR.get(label, DIM)
        pred_part = "  " + col(label.replace("_", " ").upper()) + " " + DIM(str(int(conf * 100)) + "%")

        if prediction.get("device_error_flag") and prediction.get("clinical_proba"):
            cp  = prediction["clinical_proba"]
            cr  = prediction.get("clinical_risk", "?")
            n_p = str(round(cp.get("normal",   0), 2))
            c_p = str(round(cp.get("critical", 0), 2))
            pred_part += "  " + PURPLE("[clinical:" + cr + " n=" + n_p + " c=" + c_p + "]")

        msg = prediction.get("alert_message") or ""
        if prediction.get("alert") and msg:
            alert_part = "\n         " + YELLOW(msg[:100])

    state_tag = DIM("[" + state + "]")
    print("[" + DIM(ts) + "] " + state_tag + "  " + vitals + "  " + st + " " + DIM(str(int(elapsed_ms)) + "ms") + pred_part + alert_part)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ESP32 Health Monitor Simulator")
    parser.add_argument("--url",      default="http://127.0.0.1:3000/api/data")
    parser.add_argument("--id",       default="ESP32-SIM-01", dest="device_id")
    parser.add_argument("--interval", default=5, type=float)
    args = parser.parse_args()

    signal.signal(signal.SIGINT, lambda *_: (print("\n[simulator] Stopped."), sys.exit(0)))

    print("=" * 60)
    print("  ESP32 Simulator  ->  " + args.url)
    print("  Device   : " + args.device_id)
    print("  Interval : " + str(args.interval) + "s")
    print("  Mode     : auto (normal mostly, rare critical/device_error)")
    print("=" * 60)
    print()

    machine = PatientStateMachine()
    start   = time.time()

    while True:
        t        = time.time() - start
        state    = machine.next_state()
        reading  = generate_reading(state, t)
        payload  = {"deviceId": args.device_id}
        payload.update(reading)

        status, prediction, elapsed = None, None, 0.0

        try:
            t0      = time.perf_counter()
            res     = requests.post(args.url, json=payload, timeout=10)
            elapsed = (time.perf_counter() - t0) * 1000
            status  = res.status_code
            body    = res.json()
            prediction = body.get("prediction") if res.ok else None
            if not res.ok:
                print(RED("Error " + str(status) + ": " + str(body)[:120]))
        except requests.ConnectionError:
            print(RED("[" + datetime.now().strftime("%H:%M:%S") + "] Connection refused — is Node.js running on port 3000?"))
        except requests.Timeout:
            print(YELLOW("[" + datetime.now().strftime("%H:%M:%S") + "] Request timed out."))
        except Exception as exc:
            print(RED("[" + datetime.now().strftime("%H:%M:%S") + "] " + str(exc)))

        if status:
            pretty_print(payload, prediction, status, elapsed, state)

        time.sleep(args.interval)

if __name__ == "__main__":
    main()
