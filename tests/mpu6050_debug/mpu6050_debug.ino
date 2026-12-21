/*
 * FusePulse — MPU-6050 Dedicated Debug
 * Scans both possible addresses (0x68 and 0x69)
 * and tries a full I2C bus scan on Bus0.
 * Open Serial Monitor at 115200 baud.
 */

#include <Wire.h>

#define I2C0_SDA 21
#define I2C0_SCL 22

TwoWire Bus0 = TwoWire(0);

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("=================================");
  Serial.println("  MPU-6050 Debug Sketch");
  Serial.println("=================================\n");

  Bus0.begin(I2C0_SDA, I2C0_SCL, 100000);  // slower 100kHz for reliability
  delay(200);

  // ── Step 1: Full I2C bus scan ──────────────────────────────
  Serial.println("[STEP 1] Full I2C scan on Bus0 (GPIO21/22)...");
  Serial.println("  Addr  Status");
  int found = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Bus0.beginTransmission(addr);
    byte err = Bus0.endTransmission();
    if (err == 0) {
      Serial.printf("  0x%02X  FOUND", addr);
      if      (addr == 0x3C || addr == 0x3D) Serial.print("  <- OLED");
      else if (addr == 0x57)                 Serial.print("  <- MAX30102");
      else if (addr == 0x68)                 Serial.print("  <- MPU-6050 (AD0=GND)");
      else if (addr == 0x69)                 Serial.print("  <- MPU-6050 (AD0=3.3V)");
      Serial.println();
      found++;
    }
  }
  if (found == 0) Serial.println("  No devices found — check wiring!");
  else Serial.printf("  %d device(s) found\n", found);

  // ── Step 2: Try both MPU addresses ────────────────────────
  Serial.println("\n[STEP 2] Probing MPU-6050 at 0x68 and 0x69...");
  byte mpuAddr = 0;

  for (byte addr : {0x68, 0x69}) {
    Bus0.beginTransmission(addr);
    byte err = Bus0.endTransmission();
    Serial.printf("  0x%02X -> %s\n", addr,
      err == 0 ? "ACK (device present)" :
      err == 2 ? "NACK (not at this address)" : "error");
    if (err == 0 && mpuAddr == 0) mpuAddr = addr;
  }

  if (mpuAddr == 0) {
    Serial.println("\n  ✗ MPU-6050 not responding on either address.");
    Serial.println("  Check these one by one:");
    Serial.println("  1. VCC  → 3.3V  (NOT 5V)");
    Serial.println("  2. GND  → GND");
    Serial.println("  3. SDA  → GPIO21");
    Serial.println("  4. SCL  → GPIO22");
    Serial.println("  5. AD0  → GND   (sets address to 0x68)");
    Serial.println("     AD0  → 3.3V  (sets address to 0x69)");
    Serial.println("  6. Try swapping SDA and SCL wires");
    Serial.println("  7. Some modules need 4.7k pull-ups on SDA+SCL");
    return;
  }

  Serial.printf("\n  ✓ MPU-6050 found at 0x%02X\n", mpuAddr);

  // ── Step 3: WHO_AM_I register ──────────────────────────────
  Serial.println("\n[STEP 3] Reading WHO_AM_I register (0x75)...");
  Bus0.beginTransmission(mpuAddr);
  Bus0.write(0x75);
  Bus0.endTransmission(false);
  Bus0.requestFrom((int)mpuAddr, 1, true);
  byte whoami = Bus0.read();
  Serial.printf("  WHO_AM_I = 0x%02X ", whoami);
  if (whoami == 0x68)      Serial.println("(correct for MPU-6050)");
  else if (whoami == 0x70) Serial.println("(MPU-6500 — compatible)");
  else if (whoami == 0x19) Serial.println("(MPU-6886 — M5Stack variant, compatible)");
  else                     Serial.printf("(unexpected, but may still work)\n");

  // ── Step 4: Wake it up ────────────────────────────────────
  Serial.println("\n[STEP 4] Waking up MPU (clearing sleep bit)...");
  Bus0.beginTransmission(mpuAddr);
  Bus0.write(0x6B);  // PWR_MGMT_1
  Bus0.write(0x00);  // clear sleep
  byte wakeErr = Bus0.endTransmission();
  Serial.printf("  Wake command: %s\n", wakeErr == 0 ? "OK" : "FAILED");
  delay(100);

  // ── Step 5: Read accel ────────────────────────────────────
  Serial.println("\n[STEP 5] Reading accelerometer...");
  Bus0.beginTransmission(mpuAddr);
  Bus0.write(0x3B);
  Bus0.endTransmission(false);
  Bus0.requestFrom((int)mpuAddr, 6, true);

  int16_t ax = ((int16_t)Bus0.read() << 8) | Bus0.read();
  int16_t ay = ((int16_t)Bus0.read() << 8) | Bus0.read();
  int16_t az = ((int16_t)Bus0.read() << 8) | Bus0.read();

  float ax_g = ax / 16384.0f;
  float ay_g = ay / 16384.0f;
  float az_g = az / 16384.0f;
  float mag  = sqrtf(ax_g*ax_g + ay_g*ay_g + az_g*az_g);

  Serial.printf("  Raw:  ax=%d  ay=%d  az=%d\n", ax, ay, az);
  Serial.printf("  G:    ax=%.2f  ay=%.2f  az=%.2f  |A|=%.2f\n", ax_g, ay_g, az_g, mag);

  if (ax == 0 && ay == 0 && az == 0)
    Serial.println("  ✗ All zeros — still in sleep mode or bad connection");
  else if (mag > 0.5f && mag < 1.8f)
    Serial.println("  ✓ Accel looks healthy (gravity ~1g)");
  else
    Serial.println("  ⚠ Unusual values — check power supply (needs stable 3.3V)");

  Serial.println("\n=================================");
  Serial.printf("  MPU address to use: 0x%02X\n", mpuAddr);
  Serial.println("  Update MPU_ADDR in fusepulse.ino");
  Serial.println("  if it shows 0x69 instead of 0x68");
  Serial.println("=================================");
}

void loop() {}
