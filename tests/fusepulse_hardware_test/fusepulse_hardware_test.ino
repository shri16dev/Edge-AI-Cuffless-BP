/*
 * ============================================================
 *  FusePulse — Hardware Diagnostic Test
 *  Tests: OLED · Wrist MAX30102 · Finger MAX30102 · MPU-6050
 *
 *  Open Serial Monitor at 115200 baud after uploading.
 *  Results also shown live on OLED display.
 *
 *  Wiring reminder:
 *    Bus 0 (GPIO21 SDA, GPIO22 SCL) → Wrist MAX30102 + OLED + MPU6050
 *    Bus 1 (GPIO25 SDA, GPIO26 SCL) → Finger MAX30102
 *    All VCC → 3.3V  |  All GND → GND
 * ============================================================
 */

#include <Wire.h>
#include "MAX30105.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ── Pin definitions ──────────────────────────────────────────
#define I2C0_SDA  21
#define I2C0_SCL  22
#define I2C1_SDA  25
#define I2C1_SCL  26
#define MPU_ADDR  0x68

// ── I2C buses ────────────────────────────────────────────────
TwoWire Bus0 = TwoWire(0);   // Wrist PPG + OLED + MPU
TwoWire Bus1 = TwoWire(1);   // Finger PPG

// ── Objects ──────────────────────────────────────────────────
MAX30105 wristSensor;
MAX30105 fingerSensor;
Adafruit_SSD1306 oled(128, 64, &Bus0, -1);

// ── Test results ─────────────────────────────────────────────
bool passOLED   = false;
bool passWrist  = false;
bool passFinger = false;
bool passMPU    = false;

// ============================================================
void setup() {
  Serial.begin(115200);
  delay(500);

  printBanner();

  Bus0.begin(I2C0_SDA, I2C0_SCL, 400000);
  Bus1.begin(I2C1_SDA, I2C1_SCL, 400000);
  delay(100);

  testOLED();
  testWristPPG();
  testFingerPPG();
  testMPU();

  printSummary();
  oledSummary();
}

// ============================================================
//  LOOP — continuous live readings after tests pass
// ============================================================
void loop() {
  if (!passWrist && !passFinger) {
    delay(2000);
    return;
  }

  Serial.println("\n──────────────────────────────────────");
  Serial.println("  LIVE READINGS  (Ctrl+C or reset to stop)");
  Serial.println("──────────────────────────────────────");

  while (true) {
    // ── Wrist ────────────────────────────────────────────────
    if (passWrist) {
      wristSensor.check();
      if (wristSensor.available()) {
        long ir  = wristSensor.getIR();
        long red = wristSensor.getRed();
        wristSensor.nextSample();
        Serial.printf("  [WRIST]  IR: %7ld   RED: %7ld   %s\n",
                      ir, red,
                      ir > 50000 ? "<< FINGER ON" : "(no finger)");
      }
    }

    // ── Finger ───────────────────────────────────────────────
    if (passFinger) {
      fingerSensor.check();
      if (fingerSensor.available()) {
        long ir  = fingerSensor.getIR();
        long red = fingerSensor.getRed();
        fingerSensor.nextSample();
        Serial.printf("  [FINGER] IR: %7ld   RED: %7ld   %s\n",
                      ir, red,
                      ir > 50000 ? "<< FINGER ON" : "(no finger)");
      }
    }

    // ── MPU-6050 every 500 ms ────────────────────────────────
    if (passMPU) {
      static unsigned long tMPU = 0;
      if (millis() - tMPU > 500) {
        tMPU = millis();
        int16_t ax, ay, az, gx, gy, gz;
        readMPU(ax, ay, az, gx, gy, gz);
        float ax_g = ax / 16384.0f;
        float ay_g = ay / 16384.0f;
        float az_g = az / 16384.0f;
        float mag  = sqrtf(ax_g*ax_g + ay_g*ay_g + az_g*az_g);
        Serial.printf("  [MPU]    Ax:%.2fg Ay:%.2fg Az:%.2fg  |Acc|:%.2fg  %s\n",
                      ax_g, ay_g, az_g, mag,
                      fabsf(mag - 1.0f) > 0.3f ? "<< MOTION!" : "stable");
      }
    }

    delay(20);
  }
}

// ============================================================
//  TEST 1 — OLED
// ============================================================
void testOLED() {
  Serial.println("\n[1/4] Testing OLED SSD1306 (I2C addr 0x3C, Bus0)...");

  if (!oled.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("  ✗  OLED not found — check SDA/SCL on GPIO21/22 and VCC=3.3V");
    Serial.println("     Also try address 0x3D (some clones differ)");
    return;
  }

  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);

  // Test 1: fill screen white
  oled.fillScreen(SSD1306_WHITE);
  oled.display();
  delay(400);

  // Test 2: draw text
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setCursor(0, 0);  oled.print("FusePulse Diag v1");
  oled.setCursor(0, 14); oled.print("Testing hardware...");
  oled.setCursor(0, 34); oled.print("OLED: ");
  oled.setTextColor(SSD1306_WHITE);
  oled.print("PASS");
  oled.display();

  passOLED = true;
  Serial.println("  ✓  OLED OK — display responding and rendering");
  delay(600);
}

// ============================================================
//  TEST 2 — Wrist MAX30102 (Bus0, addr 0x57)
// ============================================================
void testWristPPG() {
  Serial.println("\n[2/4] Testing Wrist MAX30102 (I2C addr 0x57, Bus0)...");

  oledStatus("Wrist MAX30102...", "");

  if (!wristSensor.begin(Bus0, I2C_SPEED_FAST)) {
    Serial.println("  ✗  Wrist MAX30102 not found");
    Serial.println("     Check: SDA=GPIO21, SCL=GPIO22, VCC=3.3V, GND");
    oledStatus("Wrist MAX30102:", "FAIL");
    return;
  }

  // Configure: 60mA LED, 4 avg, IR-only, 100 sps, 69us PW, 4096 range
  wristSensor.setup(60, 4, 2, 100, 69, 4096);
  wristSensor.setPulseAmplitudeRed(0);
  wristSensor.setPulseAmplitudeGreen(0);
  delay(100);

  // Collect 20 samples and check IR values
  Serial.println("  Sampling 20 readings from wrist sensor...");
  long irSum = 0; int count = 0;
  unsigned long t = millis();
  while (count < 20 && millis() - t < 3000) {
    wristSensor.check();
    if (wristSensor.available()) {
      long ir = wristSensor.getIR();
      irSum += ir;
      count++;
      wristSensor.nextSample();
    }
  }

  if (count < 10) {
    Serial.println("  ✗  Wrist MAX30102: no samples received — sensor unresponsive");
    oledStatus("Wrist MAX30102:", "NO DATA");
    return;
  }

  long avgIR = irSum / count;
  passWrist = true;
  Serial.printf("  ✓  Wrist MAX30102 OK — %d samples, avg IR = %ld", count, avgIR);
  if (avgIR > 50000)
    Serial.println("  << finger detected on wrist sensor");
  else
    Serial.println("  (ambient — place wrist on sensor for real readings)");

  oledStatus("Wrist MAX30102:", "PASS");
  delay(500);
}

// ============================================================
//  TEST 3 — Finger MAX30102 (Bus1, addr 0x57)
// ============================================================
void testFingerPPG() {
  Serial.println("\n[3/4] Testing Finger MAX30102 (I2C addr 0x57, Bus1)...");

  oledStatus("Finger MAX30102...", "");

  if (!fingerSensor.begin(Bus1, I2C_SPEED_FAST)) {
    Serial.println("  ✗  Finger MAX30102 not found");
    Serial.println("     Check: SDA=GPIO25, SCL=GPIO26, VCC=3.3V, GND");
    Serial.println("     Note: this sensor MUST be on Bus1 (different from wrist)");
    oledStatus("Finger MAX30102:", "FAIL");
    return;
  }

  fingerSensor.setup(60, 4, 2, 100, 69, 4096);
  fingerSensor.setPulseAmplitudeRed(0);
  fingerSensor.setPulseAmplitudeGreen(0);
  delay(100);

  Serial.println("  Sampling 20 readings from finger sensor...");
  long irSum = 0; int count = 0;
  unsigned long t = millis();
  while (count < 20 && millis() - t < 3000) {
    fingerSensor.check();
    if (fingerSensor.available()) {
      long ir = fingerSensor.getIR();
      irSum += ir;
      count++;
      fingerSensor.nextSample();
    }
  }

  if (count < 10) {
    Serial.println("  ✗  Finger MAX30102: no samples received — sensor unresponsive");
    oledStatus("Finger MAX30102:", "NO DATA");
    return;
  }

  long avgIR = irSum / count;
  passFinger = true;
  Serial.printf("  ✓  Finger MAX30102 OK — %d samples, avg IR = %ld", count, avgIR);
  if (avgIR > 50000)
    Serial.println("  << finger detected");
  else
    Serial.println("  (ambient — place fingertip on sensor for real readings)");

  oledStatus("Finger MAX30102:", "PASS");
  delay(500);
}

// ============================================================
//  TEST 4 — MPU-6050 (Bus0, addr 0x68)
// ============================================================
void testMPU() {
  Serial.println("\n[4/4] Testing MPU-6050 (I2C addr 0x68, Bus0)...");

  oledStatus("MPU-6050...", "");

  // Reset Bus0 — clears dirty state left by MAX30102 reads
  Bus0.end();
  delay(50);
  Bus0.begin(I2C0_SDA, I2C0_SCL, 100000);
  delay(100);

  // Wake up MPU
  Bus0.beginTransmission(MPU_ADDR);
  Bus0.write(0x6B);
  Bus0.write(0x00);
  byte err = Bus0.endTransmission();

  if (err != 0) {
    Serial.printf("  ✗  MPU-6050 not found (I2C error %d)\n", err);
    Serial.println("     Check: SDA=GPIO21, SCL=GPIO22, VCC=3.3V, GND, AD0=GND");
    oledStatus("MPU-6050:", "FAIL");
    return;
  }

  // Read WHO_AM_I register (should return 0x68)
  Bus0.beginTransmission(MPU_ADDR);
  Bus0.write(0x75);
  Bus0.endTransmission(false);
  Bus0.requestFrom(MPU_ADDR, 1, true);
  byte who = Bus0.read();

  if (who != 0x68) {
    Serial.printf("  ✗  MPU-6050 WHO_AM_I = 0x%02X (expected 0x68)\n", who);
    oledStatus("MPU-6050:", "WRONG ID");
    return;
  }

  // Read accel + gyro
  int16_t ax, ay, az, gx, gy, gz;
  delay(100);
  readMPU(ax, ay, az, gx, gy, gz);

  float ax_g = ax / 16384.0f;
  float ay_g = ay / 16384.0f;
  float az_g = az / 16384.0f;
  float mag  = sqrtf(ax_g*ax_g + ay_g*ay_g + az_g*az_g);

  // At rest, |acc| should be ~1g (gravity)
  bool accelSane = (mag > 0.5f && mag < 1.5f);

  passMPU = true;
  Serial.printf("  ✓  MPU-6050 OK — WHO_AM_I=0x68\n");
  Serial.printf("     Accel: Ax=%.2fg  Ay=%.2fg  Az=%.2fg  |A|=%.2fg %s\n",
                ax_g, ay_g, az_g, mag, accelSane ? "(sane)" : "(check mounting)");
  Serial.printf("     Gyro:  Gx=%d  Gy=%d  Gz=%d  (raw)\n", gx, gy, gz);

  oledStatus("MPU-6050:", "PASS");
  delay(500);
}

// ============================================================
//  MPU raw read helper
// ============================================================
void readMPU(int16_t &ax, int16_t &ay, int16_t &az,
             int16_t &gx, int16_t &gy, int16_t &gz) {
  Bus0.beginTransmission(MPU_ADDR);
  Bus0.write(0x3B);
  Bus0.endTransmission(false);
  Bus0.requestFrom(MPU_ADDR, 14, true);

  ax = ((int16_t)Bus0.read() << 8) | Bus0.read();
  ay = ((int16_t)Bus0.read() << 8) | Bus0.read();
  az = ((int16_t)Bus0.read() << 8) | Bus0.read();
  Bus0.read(); Bus0.read(); // skip temp
  gx = ((int16_t)Bus0.read() << 8) | Bus0.read();
  gy = ((int16_t)Bus0.read() << 8) | Bus0.read();
  gz = ((int16_t)Bus0.read() << 8) | Bus0.read();
}

// ============================================================
//  SUMMARY
// ============================================================
void printBanner() {
  Serial.println("============================================");
  Serial.println("   FusePulse — Hardware Diagnostic Test");
  Serial.println("   ESP32 + 2x MAX30102 + MPU6050 + OLED");
  Serial.println("============================================");
}

void printSummary() {
  Serial.println("\n============================================");
  Serial.println("  DIAGNOSTIC SUMMARY");
  Serial.println("============================================");
  Serial.printf("  OLED  SSD1306  (Bus0 0x3C) : %s\n", passOLED   ? "✓ PASS" : "✗ FAIL");
  Serial.printf("  Wrist MAX30102 (Bus0 0x57) : %s\n", passWrist  ? "✓ PASS" : "✗ FAIL");
  Serial.printf("  Finger MAX30102(Bus1 0x57) : %s\n", passFinger ? "✓ PASS" : "✗ FAIL");
  Serial.printf("  MPU-6050       (Bus0 0x68) : %s\n", passMPU    ? "✓ PASS" : "✗ FAIL");
  Serial.println("--------------------------------------------");

  int passed = passOLED + passWrist + passFinger + passMPU;
  if (passed == 4) {
    Serial.println("  ALL SYSTEMS GO — ready to run fusepulse.ino");
  } else {
    Serial.printf("  %d/4 passed — fix the FAIL items above\n", passed);
    Serial.println("\n  Common fixes:");
    if (!passOLED)   Serial.println("  → OLED:   re-check SDA=21 SCL=22, VCC=3.3V");
    if (!passWrist)  Serial.println("  → Wrist:  re-check SDA=21 SCL=22, VCC=3.3V");
    if (!passFinger) Serial.println("  → Finger: re-check SDA=25 SCL=26, VCC=3.3V");
    if (!passMPU)    Serial.println("  → MPU:    re-check SDA=21 SCL=22, AD0 pin to GND");
  }

  Serial.println("============================================");
  if (passWrist || passFinger)
    Serial.println("  Entering live stream — place fingers on sensors...\n");
}

void oledStatus(const char* label, const char* result) {
  if (!passOLED) return;   // can't use OLED until it passes its own test
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);  oled.print("FusePulse Diag");
  oled.drawLine(0, 10, 128, 10, SSD1306_WHITE);
  oled.setCursor(0, 16); oled.print(label);
  if (strlen(result) > 0) {
    oled.setCursor(0, 32);
    oled.setTextSize(2);
    oled.print(result);
  }
  oled.display();
}

void oledSummary() {
  if (!passOLED) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0); oled.print("== DIAG RESULTS ==");

  auto tick = [](bool p) { return p ? "OK" : "XX"; };
  oled.setCursor(0, 12); oled.printf("OLED    : %s", tick(passOLED));
  oled.setCursor(0, 22); oled.printf("Wrist   : %s", tick(passWrist));
  oled.setCursor(0, 32); oled.printf("Finger  : %s", tick(passFinger));
  oled.setCursor(0, 42); oled.printf("MPU6050 : %s", tick(passMPU));

  int passed = passOLED + passWrist + passFinger + passMPU;
  oled.setCursor(0, 54);
  if (passed == 4) oled.print("ALL PASS - Ready!");
  else             oled.printf("%d/4 passed - fix wiring", passed);

  oled.display();
}
