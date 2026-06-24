# IoT Health Monitor — Complete Setup Guide
## From a Fresh Machine to a Running System

---

## Overview

This guide walks a new person through setting up the entire IoT Health Monitor stack from scratch. No prior knowledge of any single component is assumed, but basic comfort with a terminal is expected.

**Stack summary:**

```
ESP32 / Simulator
     ↓ HTTP POST (JSON vitals every 5 s)
Node.js / Express Backend          ← MongoDB stores all readings
     ↓ HTTP POST (vitals + history)
Flask ML API (FApp.py)             ← your trained ensemble
     ↓ prediction (label + probabilities)
Back to Node.js
     ↓ if critical / device_error
Ethereum Smart Contract (Polygon Amoy testnet)
     ↓
React Frontend (Vite)              ← reads from Node.js /api/*
```

Estimated total setup time: **30–45 minutes** (excluding blockchain, which is optional).

---

## Prerequisites — Install These First

### 1. Node.js (v18 or later)

Download from https://nodejs.org — choose the LTS version.

Verify:
```
node --version   # should print v18.x.x or higher
npm --version
```

### 2. Python 3.9 or 3.10

Download from https://python.org. During install on Windows, check **"Add Python to PATH"**.

Verify:
```
python --version   # should print 3.9.x or 3.10.x
pip --version
```

> Python 3.11+ may have PyTorch compatibility issues. Stick to 3.9 or 3.10 if you have a choice.

### 3. MongoDB Community Edition

Download from https://www.mongodb.com/try/download/community. Install with default settings. The installer will offer to install MongoDB Compass (the GUI) — accept it, it is useful.

After install, start MongoDB:

**Windows (PowerShell as Administrator):**
```
net start MongoDB
```

**Or run manually:**
```
mongod --dbpath "C:\data\db"
```

Verify it is running by opening MongoDB Compass and connecting to `mongodb://127.0.0.1:27017`.

### 4. Git

Download from https://git-scm.com if not already installed.

### 5. Arduino IDE (only if using real ESP32 hardware)

Download from https://www.arduino.cc/en/software — version 2.x recommended.

---

## Project Structure

After cloning / receiving the project folder, the layout is:

```
iot-health-monitor/
├── esp32/
│   └── health_monitor.ino       ← Arduino firmware
├── backend/
│   ├── src/
│   │   ├── app.js               ← Express entry point
│   │   ├── routes/
│   │   │   ├── data.js          ← POST /api/data, GET /api/data/*
│   │   │   └── analytics.js     ← GET /api/analytics/*, /api/blockchain/*
│   │   ├── models/
│   │   │   └── Reading.js       ← Mongoose schema
│   │   ├── services/
│   │   │   ├── mlService.js     ← calls Flask /predict
│   │   │   └── blockchainService.js ← ethers.js wrapper
│   │   └── middleware/
│   │       └── validate.js      ← Joi input validation
│   ├── contracts/
│   │   └── HealthMonitorV2.sol  ← Solidity smart contract
│   ├── .env                     ← secrets (do NOT commit)
│   └── package.json
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── Dashboard.jsx
│   │   │   ├── AnalyticsPage.jsx
│   │   │   ├── AlertsPage.jsx
│   │   │   └── BlockchainPage.jsx
│   │   └── api/
│   │       └── client.js
│   ├── vite.config.js
│   └── package.json
├── simulator/
│   └── device_simulator.py      ← Python script that mimics an ESP32
└── docs/
    ├── 1_WIRING.md
    ├── 2_SETUP_GUIDE.md         ← this file
    └── 3_MODEL_EXPLAINED.md
```

`FApp.py` lives one level **above** `iot-health-monitor/` in the parent folder (e.g., `F:/resetDivya/FApp.py`).

---

## Step 1 — Set Up the Flask ML API

The Flask API serves your trained ensemble. It must be running before the backend starts.

### 1a. Install Python dependencies

Open a terminal in the **parent folder** (where `FApp.py` lives):

```bash
pip install flask numpy pandas scikit-learn joblib xgboost torch torchvision torchaudio
```

If you have a GPU: install the CUDA-enabled PyTorch version from https://pytorch.org/get-started/locally instead of the plain `torch` above.

### 1b. Verify your trained model files exist

`FApp.py` expects a `models/` folder in the same directory as itself:

```
F:/resetDivya/
├── FApp.py
└── models/
    ├── isolation_forest.pkl
    ├── scaler_if.pkl
    ├── xgboost_model.json
    ├── scaler_lstm.pkl
    └── lstm_best.pt
```

If these files are missing you need to train the models first. See `docs/3_MODEL_EXPLAINED.md` for what each file is.

### 1c. Start Flask

```bash
python FApp.py
```

Expected output:
```
INFO  Loading models from 'models/'  (device: cpu)
INFO  All models loaded successfully.
INFO  Starting IoT Health Monitor API on port 5000
 * Running on http://0.0.0.0:5000
```

### 1d. Quick test

Open a second terminal and run:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"HR\":75,\"Temp\":36.8,\"SpO2\":98,\"RespRate\":16,\"history\":[]}"
```

You should receive a JSON response with `"label": "normal"` and probability scores. If you get an error about models not loaded, check that all 5 model files are present in `models/`.

**Leave this terminal open.** Flask must keep running for the whole session.

---

## Step 2 — Set Up the Backend (Node.js / Express)

### 2a. Install dependencies

```bash
cd iot-health-monitor/backend
npm install
```

### 2b. Create the `.env` file

Create a file called `.env` inside `iot-health-monitor/backend/`. Copy the template below:

```env
# MongoDB
MONGODB_URI=mongodb://127.0.0.1:27017/healthmonitor

# Flask ML API
FLASK_ML_URL=http://127.0.0.1:5000

# Server
PORT=3000

# Blockchain (optional — leave blank to disable)
RPC_URL=
PRIVATE_KEY=
CONTRACT_ADDRESS=

# Batch size (readings per blockchain commit)
BATCH_SIZE=10
```

**Important rules for `.env`:**
- Use `127.0.0.1`, not `localhost` — Node 18 resolves `localhost` to IPv6 (`::1`) which MongoDB does not listen on by default.
- If you are NOT setting up blockchain yet, leave `RPC_URL`, `PRIVATE_KEY`, and `CONTRACT_ADDRESS` as empty strings. The backend will start in "blockchain disabled" mode and still work fully.
- Never commit `.env` to git.

### 2c. Start the backend

```bash
npm run dev
```

Expected output:
```
[ML] Flask ensemble ready. Models: normal, critical, device_error
[DB] MongoDB connected: 127.0.0.1
[Blockchain] disabled (no RPC_URL configured)
[Server] Listening on port 3000
```

If you see `[ML] Flask API not reachable`, go back to Step 1 and make sure `FApp.py` is running.

If you see a MongoDB connection error, make sure MongoDB is started (Step 0, item 3).

**Leave this terminal open.**

### 2d. Quick test

```bash
curl http://127.0.0.1:3000/api/data/latest?deviceId=ESP32-001
```

Expected: `{ "error": "No data available yet" }` — this is correct, no data has been sent yet.

---

## Step 3 — Set Up the Frontend (React / Vite)

### 3a. Install dependencies

Open a new terminal:

```bash
cd iot-health-monitor/frontend
npm install
```

### 3b. Start the dev server

```bash
npm run dev
```

Expected output:
```
  VITE v5.x.x  ready in 300 ms

  ➜  Local:   http://localhost:5173/
```

Open http://localhost:5173 in your browser. You should see the HealthMonitor app with four tabs: Live, Analytics, Alerts, Blockchain.

The frontend talks to the backend through Vite's proxy — any request to `/api/*` is forwarded to `http://127.0.0.1:3000`. This is configured in `vite.config.js`:

```js
proxy: {
  '/api': { target: 'http://127.0.0.1:3000', changeOrigin: true }
}
```

**Leave this terminal open.**

---

## Step 4 — Run the Simulator

With Flask, the backend, and the frontend all running, start sending data.

### 4a. Install simulator dependencies

```bash
cd iot-health-monitor/simulator
pip install requests
```

### 4b. Configure the simulator (optional)

Open `device_simulator.py` and check the top section:

```python
SERVER_URL = "http://127.0.0.1:3000/api/data"
DEVICE_ID  = "ESP32-001"
INTERVAL   = 5   # seconds between readings
```

These defaults work without changes.

### 4c. Run the simulator

```bash
python device_simulator.py
```

Expected output:
```
=== IoT Health Monitor Simulator ===
[normal  ] HR=72  Temp=36.80  SpO2=98  RespRate=15 → 201 | label=normal   conf=0.9231
[normal  ] HR=74  Temp=36.75  SpO2=97  RespRate=16 → 201 | label=normal   conf=0.9104
[critical] HR=138 Temp=39.10  SpO2=91  RespRate=28 → 201 | label=critical  conf=0.8872
[device_e] HR=72  Temp=36.80  SpO2=98  RespRate=15 → 201 | label=device_error conf=1.0000
...
```

The simulator generates realistic patient states automatically:
- **84% of the time:** normal resting vitals
- **~11% of the time:** a critical episode (elevated HR, fever, low SpO2)
- **~4% of the time:** a device_error glitch (sensor stuck or implausible values)

Switch to the browser. Within a few seconds the **Live** tab will start showing vital signs and prediction probabilities.

After 10 readings, check the **Blockchain** tab — a batch hash should appear (even without a real blockchain, the tab shows MongoDB batch records).

After a critical or device_error reading, check the **Alerts** tab — a pending alert with a 15-minute countdown should appear.

---

## Step 5 — Use Real ESP32 Hardware (Optional)

If you have a physical ESP32 with MAX30102 and DS18B20 wired up (see `docs/1_WIRING.md`):

### 5a. Install Arduino libraries

Open Arduino IDE → Tools → Manage Libraries. Install:
- **SparkFun MAX3010x Sensor Library** (search: "MAX3010x")
- **DallasTemperature** (search: "DallasTemperature")
- **OneWire** (search: "OneWire" by Paul Stoffregen)
- **ArduinoJson** (search: "ArduinoJson" by Benoit Blanchon) — install v6

### 5b. Install ESP32 board support

Arduino IDE → File → Preferences → Additional Board Manager URLs, add:
```
https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
```

Then: Tools → Board → Boards Manager → search "esp32" → Install "esp32 by Espressif Systems".

### 5c. Configure the sketch

Open `esp32/health_monitor.ino`. Edit the configuration section at the top:

```cpp
const char* WIFI_SSID     = "YOUR_SSID";       // your WiFi network name
const char* WIFI_PASSWORD = "YOUR_PASSWORD";    // your WiFi password
const char* SERVER_URL    = "http://192.168.1.100:3000/api/data";  // your PC's local IP
const char* DEVICE_ID     = "ESP32-001";
```

To find your PC's local IP on Windows:
```
ipconfig
```
Look for "IPv4 Address" under your WiFi adapter — it will be something like `192.168.1.100`.

### 5d. Upload

- Connect ESP32 via USB
- Tools → Board → ESP32 Arduino → "ESP32 Dev Module"
- Tools → Port → select the COM port that appeared when you plugged in
- Click the Upload button (→)

### 5e. Monitor

Tools → Serial Monitor → set baud rate to **115200**.

Expected output:
```
=== Health Monitor v2 ===
[WiFi] Connecting to YourSSID................
[WiFi] Connected. IP: 192.168.1.105  RSSI: -52 dBm
[OK] DS18B20 ready.
[OK] MAX30102 configured (Red+IR, 100 Hz)
[..] Priming SpO2 buffer (4 s)...
[OK] Ready — sending data.
[SEND] HR=74  Temp=36.82  SpO2=98  RespRate=16
[HTTP] 201
```

If you see `[SKIP] No finger detected.` — place your fingertip on the MAX30102 sensor window.

---

## Step 6 — Blockchain Setup (Optional)

Skip this section if you just want the app to work without on-chain features. The app runs fully without blockchain — it just logs a "blockchain disabled" message.

### What blockchain adds

- On-chain **device registry** — prevents spoofed devices
- Immediate on-chain **critical alert** when ML flags a reading — tamper-proof, timestamped
- 15-minute **acknowledgment SLA** — clinician must ACK on-chain or alert is escalated
- **Batch hash** every 10 readings — data integrity audit trail

### 6a. Get a wallet and testnet MATIC

1. Install MetaMask browser extension: https://metamask.io
2. Create a new wallet. **Save the seed phrase in a secure location.**
3. In MetaMask: Networks → Add Network → Add Polygon Amoy testnet:
   - Network Name: Polygon Amoy Testnet
   - RPC URL: https://rpc-amoy.polygon.technology
   - Chain ID: 80002
   - Currency: MATIC
   - Block Explorer: https://amoy.polygonscan.com
4. Get test MATIC from the faucet: https://faucet.polygon.technology (select Amoy)

### 6b. Export your private key

In MetaMask: Account → three dots → Account Details → Show Private Key.

> **Security warning:** Never share your private key. Never commit it to git. This is a testnet key with no real value, but build good habits now.

### 6c. Deploy the smart contract

```bash
cd iot-health-monitor/backend
```

Edit `hardhat.config.js` — confirm the Amoy network is configured:

```js
networks: {
  amoy: {
    url:      process.env.RPC_URL,
    accounts: [process.env.PRIVATE_KEY],
    chainId:  80002,
  },
},
```

Create a temporary `.env` for deployment (or add to your existing backend `.env`):

```env
RPC_URL=https://rpc-amoy.polygon.technology
PRIVATE_KEY=0xYourPrivateKeyHere
```

Deploy:

```bash
npm run deploy:contract
```

Expected output:
```
Deploying HealthMonitorV2...
HealthMonitorV2 deployed to: 0xAbCd1234...
```

Copy the contract address.

### 6d. Update backend `.env`

```env
RPC_URL=https://rpc-amoy.polygon.technology
PRIVATE_KEY=0xYourPrivateKeyHere
CONTRACT_ADDRESS=0xAbCd1234...   ← paste the deployed address here
```

Restart the backend (`Ctrl+C` then `npm run dev`). You should now see:

```
[Blockchain] Connected to Polygon Amoy. Contract: 0xAbCd1234...
```

---

## Running the Full System — Daily Workflow

Once everything is installed, starting the system each day takes three commands in three terminals:

**Terminal 1 — Flask ML API:**
```bash
cd F:/resetDivya
python FApp.py
```

**Terminal 2 — Backend:**
```bash
cd iot-health-monitor/backend
npm run dev
```

**Terminal 3 — Frontend:**
```bash
cd iot-health-monitor/frontend
npm run dev
```

Then either plug in the ESP32 or run the simulator:
```bash
cd iot-health-monitor/simulator
python device_simulator.py
```

Open http://localhost:5173.

---

## Troubleshooting

### "No data available yet" on Live tab after simulator is running

Check that the simulator output shows `201` responses. If it shows `503`, Flask is not running or models are not loaded. If it shows `404` or `ECONNREFUSED`, the backend is not running.

### Backend says "MongoDB connection error"

MongoDB is not running. On Windows:
```
net start MongoDB
```

Or open Services (Win+R → services.msc) and start "MongoDB".

### Backend says "Flask API not reachable"

Make sure `python FApp.py` is running in a separate terminal. Also verify the models folder exists with all 5 files.

### Frontend shows "Error: HTTP 404" on any tab

The Vite proxy is not reaching the backend. Verify:
1. Backend is running on port 3000
2. `vite.config.js` proxy target is `http://127.0.0.1:3000` (not `localhost:3000`)

### Blockchain tab shows "Error: Cannot read properties of null"

This means MongoDB has readings with `null` batch stats. This was a known issue — the `BlockchainPage.jsx` has null guards to handle this. If you see this error, the frontend may need to be refreshed after a full build (`npm run build`).

### ESP32 shows "[FATAL] MAX30102 not found"

SDA or SCL is wired wrong. Check:
- SDA → GPIO 21
- SCL → GPIO 22
- VCC → 3.3V (NOT 5V)
- All grounds connected

### DS18B20 always returns -127°C

The 4.7 kΩ pull-up resistor between DATA and 3.3V is missing or disconnected.

### `[SKIP] No finger detected.`

The IR signal is below 50,000 counts — the sensor sees no finger. Press your fingertip gently on the optical window (the dark glass circle on the top of the MAX30102 board).

---

## API Reference (Quick)

All endpoints are relative to `http://127.0.0.1:3000`.

| Method | Path | Description |
|---|---|---|
| POST | `/api/data` | Submit vitals reading (ESP32 / simulator) |
| GET | `/api/data` | Recent readings (paginated) |
| GET | `/api/data/latest` | Most recent reading for a device |
| GET | `/api/analytics/stats` | Aggregate counts and averages |
| GET | `/api/analytics/anomalies` | Readings where an alert was raised |
| GET | `/api/blockchain/records` | Batch hash records |
| GET | `/api/blockchain/alerts/pending` | Pending on-chain alerts |

**POST `/api/data` body:**
```json
{
  "deviceId": "ESP32-001",
  "HR":       74,
  "Temp":     36.8,
  "SpO2":     98,
  "RespRate": 16
}
```

**Response:**
```json
{
  "id": "64a1b2...",
  "prediction": {
    "label":             "normal",
    "confidence":        0.9231,
    "proba":             { "normal": 0.9231, "critical": 0.0512, "device_error": 0.0257 },
    "device_error_flag": false,
    "clinical_risk":     "normal",
    "clinical_proba":    { "normal": 0.9473, "critical": 0.0527 },
    "models_used":       { "isolation_forest": true, "xgboost": true, "lstm": true, "soft_voting": true },
    "alert":             false,
    "alert_message":     null
  },
  "timestamp": "2026-04-29T10:23:41.000Z"
}
```
