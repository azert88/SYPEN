// SYPEN meter test bench - ESP32 DevKit V1
//
// INA219 (0x40) = the customer's meter, measures the DC motor 130 on the 5 V rail.
// The XGBoost "reference meter" (sypen_model.h) predicts, from the bus voltage only, what the
// motor should draw. The push button falsifies the meter: it then shows MORE than the real
// consumption (over-billing). The detector compares the meter with the model's plausible range
// and raises the alarm (red LED + buzzer). A meter showing far LESS (theft) is caught too.
//
// Button D15: short press = falsification on/off (meter reports FRAUD_FACTOR x real current)
//             long press (2 s) = recalibrate (motor must be running)
// Bus 1 (D21 SDA, D22 SCL): INA219 + OLED (0x3C)   Bus 2 (D32 SDA, D33 SCL): LCD 1602 I2C
//
// Libraries (Arduino Library Manager): Adafruit INA219, Adafruit GFX, LiquidCrystal_PCF8574
// (Matthias Hertel), and Adafruit SSD1306 (0.96" OLED) or Adafruit SH110X (1.3" OLED).
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <Adafruit_GFX.h>

// OLED controller: 1 = SSD1306 (most 0.96" modules), 0 = SH1106 (most 1.3" modules).
// A wrong choice shows a shifted image or noise: just flip it.
#define OLED_SSD1306 1
#if OLED_SSD1306
#include <Adafruit_SSD1306.h>
#define OLED_WHITE SSD1306_WHITE
#else
#include <Adafruit_SH110X.h>
#define OLED_WHITE SH110X_WHITE
#endif
#include <LiquidCrystal_PCF8574.h>

#include "sypen_detector.h"

const int PIN_BUTTON = 15, PIN_BUZZER = 4, PIN_LED = 5;
const float FRAUD_FACTOR = 3.0f;            // the falsified meter shows 3 x the real current
const uint32_t PERIOD_MS = 100;             // 10 Hz: the model was trained at this rate
const uint32_t LONG_PRESS_MS = 2000;

Adafruit_INA219 ina(0x40);
#if OLED_SSD1306
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
#else
Adafruit_SH1106G oled(128, 64, &Wire, -1);
#endif
LiquidCrystal_PCF8574 *lcd = nullptr;
SypenDetector det;

bool fraud = false;
bool oled_ok = false;

// INA219 config: 32 V range, PGA /8, 12-bit bus, shunt averaged over 128 conversions (68 ms),
// continuous. The averaging smooths the motor's brush ripple. firmware/logger uses the same.
void ina219Averaging() {
  const uint16_t cfg = 0x2000 | 0x1800 | 0x0180 | 0x0078 | 0x0007;
  Wire.beginTransmission(0x40);
  Wire.write(0x00);
  Wire.write(cfg >> 8);
  Wire.write(cfg & 0xFF);
  Wire.endTransmission();
}

uint8_t findLcd() {
  for (uint8_t a : {(uint8_t)0x27, (uint8_t)0x3F}) {
    Wire1.beginTransmission(a);
    if (Wire1.endTransmission() == 0) return a;
  }
  return 0;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LED, OUTPUT);

  Wire.begin(21, 22);
  Wire1.begin(32, 33);

  if (!ina.begin(&Wire)) {
    Serial.println("INA219 not found at 0x40 - check wiring");
    while (true) { digitalWrite(PIN_LED, !digitalRead(PIN_LED)); delay(200); }
  }
  ina.setCalibration_32V_2A();
  ina219Averaging();

#if OLED_SSD1306
  oled_ok = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
#else
  oled_ok = oled.begin(0x3C, true);
#endif
  if (oled_ok) { oled.clearDisplay(); oled.setTextColor(OLED_WHITE); oled.display(); }
  Wire.setClock(400000);    // a full OLED frame at 100 kHz takes ~100 ms and would break 10 Hz

  uint8_t addr = findLcd();
  if (addr) {
    lcd = new LiquidCrystal_PCF8574(addr);
    lcd->begin(16, 2, Wire1);
    lcd->setBacklight(255);
  }
  Serial.println("t_ms,bus_V,real_mA,meter_mA,ref_mA,floor_mA,ceil_mA,fraud,suspect,alarm");
}

void handleButton() {
  static bool last = HIGH;
  static uint32_t pressed_at = 0;
  static bool long_done = false;
  bool now = digitalRead(PIN_BUTTON);
  uint32_t t = millis();
  if (now == LOW && last == HIGH) { pressed_at = t; long_done = false; }
  if (now == LOW && !long_done && t - pressed_at >= LONG_PRESS_MS) {
    long_done = true;
    fraud = false;
    det.restartCalibration();
  }
  if (now == HIGH && last == LOW && !long_done && t - pressed_at > 30) {
    if (det.calibrated()) fraud = !fraud;   // never falsify during calibration
  }
  last = now;
}

// <= 16 characters so it also fits the LCD
const char *alarmText(const SypenOutput &o, const char *ok_text) {
  if (o.alarm == SYPEN_ALARM_OVER) return "OVER-BILLING!";
  if (o.alarm == SYPEN_ALARM_UNDER) return "UNDER-BILLING!";
  return o.active ? ok_text : "motor stopped";
}

void showOled(float v, float meter, const SypenOutput &o) {
  if (!oled_ok) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setCursor(0, 0);
  oled.print("SYPEN  "); oled.print(v, 2); oled.print(" V");
  if (!o.calibrated) {
    oled.setCursor(0, 20);
    oled.print(o.t_on ? "Calibrating..." : "Plug in the motor");
    oled.setCursor(0, 34);
    oled.print(det.calibrationProgress()); oled.print("/"); oled.print(SYPEN_CAL_SAMPLES);
  } else {
    oled.setCursor(0, 14); oled.print("Meter     : "); oled.print(meter, 0); oled.print(" mA");
    oled.setCursor(0, 26); oled.print("AI ref    : "); oled.print(o.ref_mA, 0); oled.print(" mA");
    oled.setCursor(0, 38); oled.print("AI min-max: "); oled.print(o.floor_mA, 0); oled.print("-");
    oled.print(o.ceil_mA, 0);
    oled.setCursor(0, 52);
    oled.setTextSize(1);
    oled.print(alarmText(o, "OK - consistent"));
  }
  oled.display();
}

void showLcd(float meter, const SypenOutput &o) {
  if (!lcd) return;
  char l1[17], l2[17];
  if (!o.calibrated) {
    snprintf(l1, sizeof l1, "Calibration %2d/%d", det.calibrationProgress(), SYPEN_CAL_SAMPLES);
    snprintf(l2, sizeof l2, "%-16s", o.t_on ? "Do not touch" : "Motor OFF");
  } else {
    snprintf(l1, sizeof l1, "M%5.0f  R%5.0fmA", meter, o.ref_mA);
    snprintf(l2, sizeof l2, "%-16s", alarmText(o, fraud ? "OK (test...)" : "OK"));
  }
  lcd->setCursor(0, 0); lcd->print(l1);
  lcd->setCursor(0, 1); lcd->print(l2);
}

void loop() {
  static uint32_t next = millis();
  static uint8_t tick = 0;
  handleButton();
  if ((int32_t)(millis() - next) < 0) return;
  next += PERIOD_MS;

  const float v = ina.getBusVoltage_V();
  const float real_mA = ina.getCurrent_mA();
  const float meter_mA = fraud ? real_mA * FRAUD_FACTOR : real_mA;

  SypenOutput o = det.update(v, meter_mA);

  digitalWrite(PIN_LED, o.alarm ? HIGH : LOW);
  digitalWrite(PIN_BUZZER, (o.alarm && (tick % 4) < 2) ? HIGH : LOW);   // beep 200 ms on / off

  Serial.printf("%lu,%.3f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d\n", (unsigned long)millis(), v, real_mA,
                meter_mA, o.ref_mA, o.floor_mA, o.ceil_mA, fraud, o.suspect, o.alarm);

  if (++tick % 3 == 0) {          // refresh the screens at ~3 Hz
    showOled(v, meter_mA, o);
    showLcd(meter_mA, o);
  }
}
