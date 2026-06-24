# ESP32 Hardware Wiring Guide
## IoT Health Monitor — MAX30102 + DS18B20

---

## Components Required

| Component | Purpose | Quantity |
|---|---|---|
| ESP32 DevKit v1 (38-pin or 30-pin) | Microcontroller + WiFi | 1 |
| MAX30102 breakout board | Heart Rate + SpO2 sensor | 1 |
| DS18B20 (waterproof probe recommended) | Body temperature sensor | 1 |
| Resistor 4.7 kΩ | DS18B20 pull-up | 1 |
| Breadboard | Prototyping | 1 |
| Jumper wires | Connections | ~10 |
| USB-A to Micro-USB cable | Power + programming | 1 |

---

## ESP32 Pinout Reference (38-pin DevKit)

```
                    ┌──────────────┐
               EN ──┤ 1         38 ├── GND
           GPIO36 ──┤ 2         37 ├── GPIO23
           GPIO39 ──┤ 3         36 ├── GPIO22  ◄── MAX30102 SCL
           GPIO34 ──┤ 4         35 ├── GPIO1
           GPIO35 ──┤ 5         34 ├── GPIO3
           GPIO32 ──┤ 6         33 ├── GPIO21  ◄── MAX30102 SDA
           GPIO33 ──┤ 7         32 ├── GND
           GPIO25 ──┤ 8         31 ├── GPIO19
           GPIO26 ──┤ 9         30 ├── GPIO18
           GPIO27 ──┤ 10        29 ├── GPIO5
           GPIO14 ──┤ 11        28 ├── GPIO17
           GPIO12 ──┤ 12        27 ├── GPIO16
            GND  ──┤ 13        26 ├── GPIO4   ◄── DS18B20 DATA
           GPIO13 ──┤ 14        25 ├── GPIO2
            SD2  ──┤ 15        24 ├── GPIO15
            SD3  ──┤ 16        23 ├── GND
            CMD  ──┤ 17        22 ├── GPIO8
            SD0  ──┤ 18        21 ├── 3.3V    ◄── Power for sensors
            SD1  ──┤ 19        20 ├── 5V
                    └──────────────┘
```

---

## Sensor 1: MAX30102 (Heart Rate + SpO2)

### Protocol: I2C (uses only 2 data wires)

| MAX30102 Pin | ESP32 Pin | Wire Color (suggested) | Notes |
|---|---|---|---|
| VCC / VIN | 3.3V | Red | DO NOT use 5V — will damage sensor |
| GND | GND | Black | Any GND pin |
| SDA | GPIO 21 | Blue | I2C data |
| SCL | GPIO 22 | Yellow | I2C clock |
| INT | Not connected | — | Optional interrupt pin |

### MAX30102 Wiring Diagram

```
MAX30102 Breakout          ESP32
┌─────────────┐            ┌──────────┐
│             │            │          │
│  VCC ───────┼────────────┼── 3.3V   │
│  GND ───────┼────────────┼── GND    │
│  SDA ───────┼────────────┼── GPIO21 │
│  SCL ───────┼────────────┼── GPIO22 │
│  INT  (NC)  │            │          │
│             │            └──────────┘
└─────────────┘

Place sensor face-up. User presses fingertip gently on the
optical window (the dark glass circle on top of the board).
```

### Important Notes for MAX30102
- Power with **3.3V only**. The ESP32's 3.3V pin can supply enough current.
- The I2C address is fixed at `0x57` — no configuration needed.
- Keep the sensor away from ambient light during measurement.
- The user must press their fingertip firmly but not tightly on the sensor.
- Readings take ~4 seconds to stabilise after placing the finger.

---

## Sensor 2: DS18B20 (Temperature)

### Protocol: 1-Wire (single data wire)

The DS18B20 has 3 pins. The waterproof probe version has 3 colored wires.

| DS18B20 Pin | Wire Color | ESP32 Pin | Notes |
|---|---|---|---|
| GND (Pin 1) | Black | GND | Any GND pin |
| DATA (Pin 2) | Yellow/White | GPIO 4 | Requires pull-up resistor |
| VCC (Pin 3) | Red | 3.3V | Can also use 5V |

### DS18B20 Pull-up Resistor (REQUIRED)

The 1-Wire protocol requires a pull-up resistor between DATA and VCC.
Without it the sensor will not communicate.

```
3.3V ────────┬───── DS18B20 VCC (Red)
             │
           4.7kΩ    ← resistor between 3.3V and DATA
             │
GPIO4 ───────┴───── DS18B20 DATA (Yellow)

GND  ────────────── DS18B20 GND (Black)
```

### DS18B20 Wiring Diagram

```
DS18B20 Probe              ESP32
┌─────────────┐            ┌──────────┐
│             │            │          │
│  VCC ───────┼────────────┼── 3.3V   │
│             │    4.7kΩ   │          │
│  DATA ──────┼──┤resistor├─┼── GPIO4 │
│             │            │          │
│  GND ───────┼────────────┼── GND    │
└─────────────┘            └──────────┘

The resistor connects DATA to 3.3V (pull-up).
```

---

## Complete Circuit Diagram

```
                        ESP32 DevKit
                   ┌─────────────────┐
                   │                 │
    ┌──── 3.3V ───┤ 3.3V            │
    │              │                 │
    │   ┌── GND ──┤ GND             │
    │   │          │                 │
    │   │          │   GPIO21 (SDA) ─┼─── MAX30102 SDA
    │   │          │   GPIO22 (SCL) ─┼─── MAX30102 SCL
    │   │          │                 │
    │   │          │   GPIO4  (DAT) ─┼─┬─ DS18B20 DATA
    │   │          │                 │ │
    │   │          └─────────────────┘ │
    │   │                              │
    ├───┼── MAX30102 VCC               │
    │   └── MAX30102 GND              4.7kΩ
    │                                  │
    ├──────────────────────────────────┘  (pull-up)
    │
    ├── DS18B20 VCC
    │
    └── (same 3.3V rail)

GND rail connects:
    - ESP32 GND
    - MAX30102 GND
    - DS18B20 GND
```

---

## Breadboard Layout

```
        +  -   1  2  3  4  5  6  7  8  9 10 ...
        │  │
3.3V ───┤  │   MAX30102     DS18B20
GND  ───│──┤   VCC SDA SCL  VCC DAT GND
        │  │    │   │   │    │   │   │
        │  │    │   │   │    │   │  GND rail (-)
        │  │    │   │   │    │   │
        │  │    │   │   │   3.3V  GPIO4
        │  │    │   │   │   rail
        │  │    │   │  GPIO22     4.7kΩ between
        │  │    │  GPIO21        DAT and 3.3V
        │  │   3.3V
        │  │   rail
        │  │
GND  ───┘  │
           │
3.3V ──────┘
```

---

## Verification Checklist

Before powering on, check:

- [ ] MAX30102 VCC connected to **3.3V** (not 5V)
- [ ] MAX30102 SDA → GPIO **21**
- [ ] MAX30102 SCL → GPIO **22**
- [ ] DS18B20 DATA → GPIO **4**
- [ ] **4.7 kΩ resistor** between DS18B20 DATA and 3.3V
- [ ] All GND pins connected to the same GND rail
- [ ] No exposed wire ends that could short together

---

## Common Wiring Mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| MAX30102 on 5V | Sensor gets hot, wrong readings or burns | Use 3.3V only |
| Missing 4.7kΩ pull-up | DS18B20 always returns -127°C | Add resistor between DATA and 3.3V |
| SDA/SCL swapped | "MAX30102 not found" on Serial Monitor | Swap GPIO21 and GPIO22 |
| Floating DATA pin | Garbage temperature readings | Confirm pull-up is connected |
| No common GND | Erratic I2C communication | Connect all GND pins together |

---

## Serial Monitor Test

After flashing, open Serial Monitor at **115200 baud**.
You should see:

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

If you see `[SKIP] No finger detected.` — place your fingertip on the MAX30102 sensor.
