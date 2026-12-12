// Records real training data from the bench: one CSV line every 100 ms on the serial port.
//   t_ms,bus_V,current_mA
// Capture it with:  python ml/capture_serial.py COM5 data/real/run01.csv
//
// For each recording (5-10 min): start with the +5 V -> VIN+ wire UNPLUGGED, plug it in and let
// the motor run freely 5 s (that is the calibration), then do what will happen in front of the
// jury: unplug / replug, hold the shaft lightly, let it run... Never falsify anything here:
// these are the honest readings the model learns from.
#include <Wire.h>
#include <Adafruit_INA219.h>

Adafruit_INA219 ina(0x40);
const uint32_t PERIOD_MS = 100;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  if (!ina.begin(&Wire)) {
    Serial.println("# INA219 not found at 0x40");
    while (true) delay(1000);
  }
  ina.setCalibration_32V_2A();
  // same configuration as sypen_meter.ino: shunt averaged over 128 conversions
  const uint16_t cfg = 0x2000 | 0x1800 | 0x0180 | 0x0078 | 0x0007;
  Wire.beginTransmission(0x40);
  Wire.write(0x00);
  Wire.write(cfg >> 8);
  Wire.write(cfg & 0xFF);
  Wire.endTransmission();
  Serial.println("t_ms,bus_V,current_mA");
}

void loop() {
  static uint32_t next = millis();
  if ((int32_t)(millis() - next) < 0) return;
  next += PERIOD_MS;
  Serial.printf("%lu,%.3f,%.1f\n", (unsigned long)millis(), ina.getBusVoltage_V(), ina.getCurrent_mA());
}
