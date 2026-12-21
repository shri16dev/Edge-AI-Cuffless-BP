# FusePulse — Cuffless Blood Pressure & Arterial Stiffness Monitor

> A wearable that estimates blood pressure **without a cuff**, using two optical pulse sensors and an ESP32. All signal processing runs **on the device** (no cloud), and results stream to a live web dashboard over the ESP32's own Wi-Fi.

![Platform](https://img.shields.io/badge/platform-ESP32-blue)
![Language](https://img.shields.io/badge/firmware-C%2B%2B%20(Arduino)-green)
![Edge AI](https://img.shields.io/badge/processing-on--device-orange)
![Status](https://img.shields.io/badge/status-working%20prototype-yellow)

<!-- Add a screenshot of the dashboard here: docs/dashboard.png -->
<!-- ![Dashboard](docs/dashboard.png) -->

---

## TL;DR (for a 30-second read)

| | |
|---|---|
| **Problem** | Cuff-based BP gives one snapshot at a time and can't track BP continuously. |
| **Idea** | A pulse wave reaches your wrist slightly *before* your fingertip. That delay (**Pulse Transit Time, PTT**) shrinks when BP rises. Measure the delay → estimate BP. |
| **What I built** | Two MAX30102 PPG sensors (wrist + finger) → ESP32 → PTT → BP + arterial stiffness → OLED + web dashboard. |
| **Why it's different** | No ECG electrode needed, no cloud, no I²C multiplexer, and it also outputs an arterial stiffness index from the same sensors. |
| **Cost** | ~₹1,200–1,600 (~$15–20) in parts. |

---

## Key features

- **Dual-site PPG → PTT** — PTT is computed from wrist and fingertip pulse peaks alone. No ECG needed.
- **100% edge processing** — DC removal, filtering, peak detection, PTT, BP and stiffness all run on the ESP32 at 100 Hz.
- **Arterial Stiffness Index (ASI)** — estimated as pulse wave velocity (PWV) from the same PTT measurement. No extra hardware.
- **One-shot calibration** — enter a single cuff reading in the dashboard and the model personalises to you.
- **Motion artifact detection** — MPU-6050 flags movement so you know when a reading is unreliable.
- **Self-hosted live dashboard** — ESP32 runs its own Wi-Fi access point and serves the page directly from flash. Live waveforms, BP trend, history table. No router or internet needed.
- **Local feedback** — OLED display (3 rotating pages) and a buzzer alert for high readings.

---

## How it works

```mermaid
flowchart LR
    A[Wrist MAX30102<br/>I2C Bus 0] --> E
    B[Finger MAX30102<br/>I2C Bus 1] --> E
    C[MPU-6050 IMU<br/>I2C Bus 0] --> E
    subgraph E[ESP32 - on-device pipeline]
      direction TB
      E1[DC removal + smoothing] --> E2[Adaptive peak detection]
      E2 --> E3[PTT extraction]
      E3 --> E4[BP + ASI estimation]
    end
    E --> O1[OLED display]
    E --> O2[Buzzer alert]
    E --> O3[WebSocket dashboard<br/>192.168.4.1]
```

### The physics in one paragraph

When your heart beats, a pressure wave travels down your arteries. Higher BP → stiffer, tenser arteries → the wave travels faster → **shorter PTT**. We place one sensor at the wrist and one at the fingertip, find the same heartbeat in both signals, and measure the time gap between them.

### Signal pipeline (runs at 100 Hz)

1. Read raw IR from both sensors; reject samples if no finger (IR < 50,000).
2. Track the DC baseline with an exponential moving average (fast-init for 0.3 s, then slow tracking).
3. Normalise: `AC = (raw − DC) / DC`, then 5-point moving average.
4. Detect peaks with an **adaptive threshold** (30% of a rolling signal envelope) so it works across skin tones and weak contact.
5. `PTT = t_finger_peak − t_wrist_peak`, accepted only if 50–500 ms; averaged over the last 8 beats.
6. Compute PWV/ASI and BP (formulas below).
7. A 3-second warm-up guard after finger placement prevents garbage readings while the baseline settles.

### Formulas

```
PWV = 0.20 m / PTT_seconds          (arterial path wrist → fingertip ≈ 20 cm)
ASI = PWV

Before calibration (population defaults):
  SBP = 9.0 / PTT_s + 88
  DBP = 5.0 / PTT_s + 50

After one-shot cuff calibration (Bramwell–Hill linearisation):
  ΔPTT = PTT_ref − PTT_now
  SBP  = SBP_ref + 0.7 × ΔPTT
  DBP  = DBP_ref + 0.4 × ΔPTT
```

Outputs are clipped to physiological ranges (SBP 80–200, DBP 50–130 mmHg). The 0.7 / 0.4 mmHg-per-ms sensitivities come from published PTT literature.

---

## Hardware

| Part | Qty | Role |
|---|---|---|
| ESP32 DevKit v1 | 1 | Processing, Wi-Fi AP, web server |
| MAX30102 PPG sensor | 2 | Wrist (radial artery) + fingertip |
| MPU-6050 IMU | 1 | Motion artifact detection |
| SSD1306 OLED 0.96" (I²C) | 1 | Local readout |
| Active buzzer | 1 (optional) | High-BP alert |

### Pin map

| ESP32 pin | Signal | Connected to |
|---|---|---|
| GPIO 21 | SDA0 | Wrist MAX30102, OLED (0x3C), MPU-6050 (0x68) |
| GPIO 22 | SCL0 | Same Bus-0 devices |
| GPIO 25 | SDA1 | Finger MAX30102 |
| GPIO 26 | SCL1 | Finger MAX30102 |
| GPIO 27 | — | Buzzer (+) |
| 3.3 V / GND | — | All modules |

### Design decision: two I²C buses instead of a multiplexer

Both MAX30102 chips have the **same fixed address (0x57)**, so they can't share a bus. The usual fix is a TCA9548A multiplexer. The ESP32 has two hardware I²C controllers, so I put the finger sensor on its own bus. One less part, less wiring, simpler firmware.

### Sensor placement

- **Wrist sensor:** inner wrist over the radial artery pulse, strapped snugly (not tight).
- **Finger sensor:** index or middle fingertip of the **same hand**.
- **MPU-6050:** on the same wrist.
- Rest the forearm flat, stay still, avoid cold hands and nail polish, keep strong light off the sensors.

---

## Getting started

### 1. Software requirements

- Arduino IDE with **ESP32 board package** (tested on core 3.3.7), board: *ESP32 Dev Module*
- Libraries (Library Manager):
  - `SparkFun MAX3010x Pulse and Proximity Sensor Library`
  - `Adafruit SSD1306`
  - `Adafruit GFX Library`
  - `ArduinoJson` — **v6.x** (v7 has breaking changes)
  - `WebSockets` by Markus Sattler (`arduinoWebSockets`)

### 2. Verify your wiring first

Flash `tests/fusepulse_hardware_test/fusepulse_hardware_test.ino`, open Serial Monitor at 115200 baud, and confirm all four devices report PASS. If the MPU-6050 acts up, use `tests/mpu6050_debug/mpu6050_debug.ino` for a full I²C scan.

### 3. Flash the firmware

1. Put `fusepulse.ino` and `web_interface.h` together in a folder named `fusepulse/`.
2. Open `fusepulse.ino`, select the board and COM port, upload.
3. Serial Monitor should print `Wrist MAX30102 OK`, `Finger MAX30102 OK`, `MPU-6050 OK`, `AP IP: 192.168.4.1`.

### 4. Open the dashboard

1. Connect your phone/laptop to Wi-Fi **`FusePulse-BP`** (password `bp123456`).
2. Browse to **http://192.168.4.1**.
3. Place the sensors, hold still for ~3 s warm-up.
4. For personalised readings: take one cuff measurement, enter it under **One-Shot Calibration**, click *Calibrate now*.

---

## Repository structure

```
Edge-AI-Cuffless-BP/
├── fusepulse/
│   ├── fusepulse.ino          # Main firmware (signal processing, BP/ASI, OLED, WebSocket)
│   └── web_interface.h        # Dashboard HTML/JS stored in flash (PROGMEM)
├── tests/
│   ├── fusepulse_hardware_test/   # Sensor + OLED + IMU diagnostic
│   └── mpu6050_debug/             # I2C scanner + MPU-6050 debug
├── docs/
│   ├── fusepulse_ieee.tex     # IEEE-format paper
│   └── dashboard_preview.jsx  # Browser-only dashboard simulator
└── README.md
```

---

## Engineering notes (bugs found and fixed)

Real problems hit while building this, and how they were solved:

| Problem | Fix |
|---|---|
| DC baseline started at 0 → huge fake AC spike on every finger placement | Seed DC to the first raw sample + fast-convergence phase |
| Stale peaks/baseline corrupted the next measurement | Reset all signal state when the finger is placed or removed |
| Fixed peak threshold missed beats on weak/dark-skin signals | Adaptive threshold from a rolling envelope |
| BP computed before the signal settled | 3-second warm-up guard + progress bar on OLED |
| `String` objects in the 20 Hz WebSocket loop fragment the heap | Build JSON with `snprintf` into a fixed stack buffer |
| `int16 × int16` overflow in motion magnitude | Cast to `int32_t` before squaring |
| Ambiguous `Wire.requestFrom()` overload on ESP32 core 3.x | Explicit `uint8_t` casts |
| Dashboard kept showing the last BP after the finger was removed | Reset all cards when `fin = 0`; show "Warming up…" during warm-up |

---

## Limitations (honest version)

- **Not a medical device.** It's an academic prototype and has not been clinically validated.
- **Pre-calibration BP is a population estimate** — expect it to be off for any individual. One cuff calibration is required for meaningful numbers, and it can drift over long sessions.
- **Formula-based, not a trained model.** It uses Moens–Korteweg / Bramwell–Hill relationships with literature constants rather than a learned regressor.
- **Timing resolution is 10 ms** (100 Hz sampling), which is coarse for a ~200–300 ms PTT. Peak mismatch between the two sites can skew PTT.
- **ASI/PWV is a relative index.** The 20 cm path length is fixed, so PWV values on this short segment (≈ 0.5–1.2 m/s observed) are not comparable to clinical carotid–femoral PWV, and the stiffness category labels on the OLED are indicative only.
- Motion is detected and flagged, but not yet actively compensated.

## Future work

- Hold the last valid reading during motion instead of dropping to zero
- Higher sampling rate / interpolation for finer PTT resolution
- Replace the linear model with a lightweight regressor (TFLite Micro) trained on a public dataset such as MIMIC / PulseDB
- Height- or arm-length-based correction for the path length
- Periodic auto-recalibration and clinical validation against a reference cuff on multiple subjects

---

## Tech stack

`C++ (Arduino/ESP32)` · `I²C (dual bus)` · `FreeRTOS-backed Wi-Fi AP` · `HTTP + WebSocket` · `HTML/CSS/JS (canvas charts)` · `Digital signal processing (EMA, moving average, adaptive peak detection)` · `LaTeX (IEEEtran)`

## Authors

<!-- Fill in names / GitHub handles -->
- Srikar Kulkarni — Dept. of CSE, KLE Technological University, Belagavi

## Disclaimer

For research and educational use only. Not intended for diagnosis or treatment.
