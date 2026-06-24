/**
 * IoT Health Monitor — ESP32 Firmware v2
 * ========================================
 * Sensors : MAX30102 (HR + SpO2), DS18B20 (Temperature)
 * Outputs : HR, Temp, SpO2, RespRate → HTTP POST JSON every 5 s
 *
 * RespRate is estimated from the low-frequency oscillation of the
 * IR signal DC baseline — breathing modulates the PPG baseline.
 *
 * Libraries (install via Arduino Library Manager):
 *   - SparkFun MAX3010x Sensor Library  (SparkFun_MAX3010x)
 *   - DallasTemperature + OneWire
 *   - ArduinoJson  v6
 *
 * Wiring:
 *   MAX30102  SDA → GPIO 21
 *   MAX30102  SCL → GPIO 22
 *   DS18B20   DAT → GPIO 4  (4.7 kΩ pull-up to 3.3 V)
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <MAX30105.h>
#include <spo2_algorithm.h>   // Maxim HR + SpO2 algorithm (included with SparkFun lib)
#include <OneWire.h>
#include <DallasTemperature.h>

// ── Configuration ─────────────────────────────────────────────────────────────
const char* WIFI_SSID     = "YOUR_SSID";
const char* WIFI_PASSWORD = "YOUR_PASSWORD";
const char* SERVER_URL    = "http://YOUR_SERVER_IP:3000/api/data";
const char* DEVICE_ID     = "ESP32-001";

static const unsigned long SEND_INTERVAL    = 5000;   // ms between POSTs
static const unsigned long WIFI_RETRY_MS    = 30000;  // ms between wifi retries

// ── Pins ──────────────────────────────────────────────────────────────────────
#define ONE_WIRE_BUS 4

// ── Sensor objects ────────────────────────────────────────────────────────────
OneWire           oneWire(ONE_WIRE_BUS);
DallasTemperature tempSensor(&oneWire);
MAX30105          particleSensor;

// ── SpO2 / HR algorithm buffers ───────────────────────────────────────────────
// Maxim algorithm needs BUFFER_SIZE samples; we shift 25 out and refill 25 each cycle
#define BUFFER_SIZE   100
#define REFRESH_COUNT  25    // samples shifted per cycle

uint32_t irBuffer[BUFFER_SIZE];
uint32_t redBuffer[BUFFER_SIZE];

int32_t  spo2Value     = 0;
int8_t   spo2Valid     = 0;
int32_t  hrValue       = 0;
int8_t   hrValid       = 0;

// ── Respiratory rate estimation ───────────────────────────────────────────────
// IR DC baseline oscillates at breathing frequency (~0.1–0.5 Hz).
// We sample the DC envelope at ~10 Hz and count zero-crossings.
#define RESP_BUF_LEN  200         // ~20 s worth of DC samples at ~10 Hz
static float  irDC[RESP_BUF_LEN] = {0};
static int    respIdx             = 0;
static int    respRate            = 16;   // default until enough data

// ── Timing ────────────────────────────────────────────────────────────────────
static unsigned long lastSendTime   = 0;
static unsigned long lastWifiRetry  = 0;
static unsigned long lastDCsample   = 0;

// ── Declarations ──────────────────────────────────────────────────────────────
void connectWiFi();
void initMAX30102();
void primeBuffer();
void refreshBuffer();
void updateRespRate(uint32_t irSample);
int  calcRespRate();
void sendData(float temp, int hr, int spo2, int rr);

// ─────────────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.println("\n=== Health Monitor v2 ===");

  connectWiFi();

  tempSensor.begin();
  Serial.println("[OK] DS18B20 ready.");

  initMAX30102();

  Serial.println("[..] Priming SpO2 buffer (4 s)...");
  primeBuffer();
  Serial.println("[OK] Ready — sending data.");
}

// ─────────────────────────────────────────────────────────────────────────────
void loop() {
  unsigned long now = millis();

  // WiFi watchdog
  if (WiFi.status() != WL_CONNECTED && now - lastWifiRetry > WIFI_RETRY_MS) {
    lastWifiRetry = now;
    connectWiFi();
  }

  // Keep SpO2/HR algorithm fed with fresh samples
  refreshBuffer();

  // Send every SEND_INTERVAL
  if (now - lastSendTime >= SEND_INTERVAL) {
    lastSendTime = now;

    // Temperature
    tempSensor.requestTemperatures();
    float temperature = tempSensor.getTempCByIndex(0);
    if (temperature == DEVICE_DISCONNECTED_C) {
      Serial.println("[WARN] DS18B20 read error.");
      temperature = 0.0f;
    }

    // Extract HR + SpO2 from algorithm results
    int hr   = (hrValid   && hrValue   > 0 && hrValue   < 250) ? (int)hrValue   : 0;
    int spo2 = (spo2Valid && spo2Value > 0 && spo2Value <= 100) ? (int)spo2Value : 0;

    // Respiratory rate from IR DC oscillation
    int rr = calcRespRate();

    sendData(temperature, hr, spo2, rr);
  }
}

// ── MAX30102 setup ────────────────────────────────────────────────────────────
void initMAX30102() {
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("[FATAL] MAX30102 not found. Check SDA/SCL wiring.");
    while (true) delay(500);
  }

  // Settings tuned for fingertip measurement
  byte brightness    = 60;    // LED power (0–255 → 0–50 mA)
  byte avgSamples    = 4;     // hardware averaging
  byte ledMode       = 2;     // 2 = Red + IR (required for SpO2)
  int  sampleRateHz  = 100;   // samples per second
  int  pulseWidthUs  = 411;   // longer = more SNR, slower
  int  adcRange      = 4096;

  particleSensor.setup(brightness, avgSamples, ledMode, sampleRateHz, pulseWidthUs, adcRange);
  Serial.println("[OK] MAX30102 configured (Red+IR, 100 Hz).");
}

// ── Fill the entire 100-sample buffer before the first send ──────────────────
void primeBuffer() {
  for (int i = 0; i < BUFFER_SIZE; i++) {
    while (!particleSensor.available()) particleSensor.check();
    redBuffer[i] = particleSensor.getRed();
    irBuffer[i]  = particleSensor.getIR();
    particleSensor.nextSample();
    updateRespRate(irBuffer[i]);
  }
  maxim_heart_rate_and_oxygen_saturation(
    irBuffer, BUFFER_SIZE, redBuffer,
    &spo2Value, &spo2Valid, &hrValue, &hrValid
  );
}

// ── Shift oldest 25 samples out, fill 25 new ones, re-run algorithm ──────────
void refreshBuffer() {
  // Shift buffer left
  for (byte i = REFRESH_COUNT; i < BUFFER_SIZE; i++) {
    redBuffer[i - REFRESH_COUNT] = redBuffer[i];
    irBuffer[i  - REFRESH_COUNT] = irBuffer[i];
  }

  // Collect REFRESH_COUNT new samples
  for (byte i = BUFFER_SIZE - REFRESH_COUNT; i < BUFFER_SIZE; i++) {
    while (!particleSensor.available()) particleSensor.check();
    redBuffer[i] = particleSensor.getRed();
    irBuffer[i]  = particleSensor.getIR();
    particleSensor.nextSample();
    updateRespRate(irBuffer[i]);
  }

  // Re-run Maxim algorithm on updated window
  maxim_heart_rate_and_oxygen_saturation(
    irBuffer, BUFFER_SIZE, redBuffer,
    &spo2Value, &spo2Valid, &hrValue, &hrValid
  );
}

// ── Feed IR sample into the DC envelope buffer (~10 Hz) ──────────────────────
void updateRespRate(uint32_t irSample) {
  unsigned long now = millis();
  if (now - lastDCsample < 100) return; // sample at ~10 Hz
  lastDCsample = now;

  // Simple IIR low-pass to extract DC baseline (α = 0.05 → Fc ≈ 0.8 Hz)
  static float dcEstimate = 0;
  dcEstimate = 0.95f * dcEstimate + 0.05f * (float)irSample;

  irDC[respIdx % RESP_BUF_LEN] = dcEstimate;
  respIdx++;
}

// ── Count upward zero-crossings in the DC buffer to estimate RespRate ─────────
int calcRespRate() {
  if (respIdx < RESP_BUF_LEN) return 16; // not enough data yet

  // Compute mean
  float mean = 0;
  for (int i = 0; i < RESP_BUF_LEN; i++) mean += irDC[i];
  mean /= RESP_BUF_LEN;

  // Count upward crossings through the mean
  int crossings = 0;
  bool above = irDC[0] > mean;
  for (int i = 1; i < RESP_BUF_LEN; i++) {
    bool nowAbove = (irDC[i] > mean);
    if (!above && nowAbove) crossings++;
    above = nowAbove;
  }

  // RESP_BUF_LEN samples @ ~10 Hz = ~20 s window
  // breaths/min = crossings * (60 / 20) = crossings * 3
  float rr = crossings * 3.0f;

  // Clamp to physiological range
  rr = constrain(rr, 6.0f, 40.0f);
  return (int)rr;
}

// ── HTTP POST ─────────────────────────────────────────────────────────────────
void sendData(float temp, int hr, int spo2, int rr) {
  // No finger detected — skip send
  if (irBuffer[BUFFER_SIZE - 1] < 50000) {
    Serial.println("[SKIP] No finger detected.");
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[SKIP] WiFi not connected.");
    return;
  }

  StaticJsonDocument<256> doc;
  doc["deviceId"] = DEVICE_ID;
  doc["HR"]       = hr;
  doc["Temp"]     = serialized(String(temp, 2));
  doc["SpO2"]     = spo2;
  doc["RespRate"] = rr;

  String payload;
  serializeJson(doc, payload);

  Serial.printf("[SEND] HR=%d  Temp=%.2f  SpO2=%d  RespRate=%d\n",
                hr, temp, spo2, rr);

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(5000);

  int code = http.POST(payload);
  if (code > 0) {
    Serial.printf("[HTTP] %d  %s\n", code, http.getString().c_str());
  } else {
    Serial.printf("[HTTP] Error: %s\n", HTTPClient::errorToString(code).c_str());
  }
  http.end();
}

// ── WiFi ──────────────────────────────────────────────────────────────────────
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  for (int i = 0; i < 24 && WiFi.status() != WL_CONNECTED; i++) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi] Connected. IP: %s  RSSI: %d dBm\n",
                  WiFi.localIP().toString().c_str(), WiFi.RSSI());
  } else {
    Serial.println("[WiFi] Failed. Will retry.");
  }
}
