// SYPEN reference meter: features + calibration + alarm rule, shared by the ESP32 sketch and
// the PC host test (firmware/host_test). Must stay identical to ml/features.py and
// run_detector() in ml/train.py; the host test checks it does.
#pragma once
#include "sypen_model.h"

#define SYPEN_WIN 10
#define SYPEN_V_ON 1.5
#define SYPEN_T_ON_CAP 100
#define SYPEN_CAL_START_TON 5
#define SYPEN_CAL_SAMPLES 30

// Alarm types
#define SYPEN_ALARM_NONE 0
#define SYPEN_ALARM_UNDER 1   // meter < SYPEN_RATIO_THR x floor        : under-billing (energy theft)
#define SYPEN_ALARM_OVER 2    // meter > SYPEN_RATIO_THR_HIGH x ceiling : over-billing (inflated meter)

struct SypenOutput {
  bool calibrated;   // false during the first 3 s of motor running after boot / recalibration
  int t_on;          // samples since the motor got power
  float ref_norm;    // raw model outputs (current / i_cal)
  float floor_norm;
  float ceil_norm;
  float ref_mA;      // expected current (the reference meter)
  float floor_mA;    // lowest plausible honest current
  float ceil_mA;     // highest plausible honest current
  bool active;       // motor running, past the start-up transient
  int suspect;       // this sample: SYPEN_ALARM_UNDER / _OVER / _NONE
  int alarm;         // confirmed type (SYPEN_N_CONFIRM suspect samples in a row), 0 = none
};

class SypenDetector {
 public:
  SypenDetector() { reset(); }

  // Board just booted: no voltage history, not calibrated.
  void reset() {
    for (int j = 0; j < SYPEN_WIN; ++j) buf_[j] = 0.0;
    head_ = 0;
    t_on_ = 0;
    calibrated_ = false;
    restartCalibration();
  }

  // Keep the voltage history, forget the calibration (long press on the button).
  void restartCalibration() {
    calibrated_ = false;
    cal_n_ = 0;
    cal_i_ = cal_v_ = 0.0;
    susp_ = ok_ = 0;
    alarm_ = SYPEN_ALARM_NONE;
    last_ = SYPEN_ALARM_NONE;
  }

  bool calibrated() const { return calibrated_; }
  double iCal() const { return i_cal_; }
  double vCal() const { return v_cal_; }
  int calibrationProgress() const { return cal_n_; }  // 0 .. SYPEN_CAL_SAMPLES

  // One INA219 sample every 100 ms. v = bus voltage (V), i_meter = current the meter reports (mA).
  SypenOutput update(double v, double i_meter) {
    SypenOutput o = {};
    const double prev = buf_[(head_ + SYPEN_WIN - 1) % SYPEN_WIN];
    buf_[head_] = v;
    head_ = (head_ + 1) % SYPEN_WIN;
    t_on_ = (v >= SYPEN_V_ON) ? (t_on_ + 1 > SYPEN_T_ON_CAP ? SYPEN_T_ON_CAP : t_on_ + 1) : 0;
    o.t_on = t_on_;

    if (!calibrated_) {
      if (t_on_ >= SYPEN_CAL_START_TON) {
        cal_i_ += i_meter;
        cal_v_ += v;
        if (++cal_n_ == SYPEN_CAL_SAMPLES) {
          i_cal_ = cal_i_ / SYPEN_CAL_SAMPLES;
          v_cal_ = cal_v_ / SYPEN_CAL_SAMPLES;
          calibrated_ = true;
        }
      } else if (cal_n_ > 0) {  // power lost during calibration: start again
        cal_n_ = 0;
        cal_i_ = cal_v_ = 0.0;
      }
      o.calibrated = false;
      return o;
    }
    o.calibrated = true;

    // window oldest -> newest, sequential sum (same order as Python)
    double sum = 0.0, mn = 0.0;
    for (int j = 0; j < SYPEN_WIN; ++j) {
      const double x = buf_[(head_ + j) % SYPEN_WIN];
      sum = (j == 0) ? x : sum + x;
      mn = (j == 0 || x < mn) ? x : mn;
    }
    const double mean = sum / SYPEN_WIN;
    const bool on = t_on_ > 0;
    float x[SYPEN_N_FEATURES];
    x[0] = (float)t_on_;
    x[1] = (float)(v - prev);
    x[2] = on ? (float)(v - v_cal_) : 0.0f;
    x[3] = on ? (float)(mean - v_cal_) : 0.0f;
    x[4] = on ? (float)(mn - v_cal_) : 0.0f;
    x[5] = on ? (float)(v - mean) : 0.0f;

    o.ref_norm = sypen_predict_ref(x);
    o.floor_norm = sypen_predict_floor(x);
    o.ceil_norm = sypen_predict_ceiling(x);
    const float ical = (float)i_cal_;
    o.ref_mA = (o.ref_norm > 0.0f ? o.ref_norm : 0.0f) * ical;
    o.floor_mA = (o.floor_norm > 0.0f ? o.floor_norm : 0.0f) * ical;
    o.ceil_mA = (o.ceil_norm > 0.0f ? o.ceil_norm : 0.0f) * ical;

    o.active = t_on_ >= SYPEN_MIN_TON && o.ref_mA >= SYPEN_MIN_PRED_MA;
    const bool under = o.active && i_meter < (double)(SYPEN_RATIO_THR * o.floor_mA);
    const bool over = o.active && i_meter > (double)(SYPEN_RATIO_THR_HIGH * o.ceil_mA);
    o.suspect = under ? SYPEN_ALARM_UNDER : (over ? SYPEN_ALARM_OVER : SYPEN_ALARM_NONE);
    if (o.suspect) { ++susp_; ok_ = 0; last_ = o.suspect; } else { ++ok_; susp_ = 0; }
    if (alarm_ == SYPEN_ALARM_NONE) {
      if (susp_ >= SYPEN_N_CONFIRM) alarm_ = last_;
    } else if (ok_ >= SYPEN_N_CLEAR) {
      alarm_ = SYPEN_ALARM_NONE;
    } else if (susp_ > 0) {
      alarm_ = last_;
    }
    o.alarm = alarm_;
    return o;
  }

 private:
  double buf_[SYPEN_WIN];
  int head_, t_on_;
  bool calibrated_;
  int cal_n_;
  double cal_i_, cal_v_, i_cal_ = 0.0, v_cal_ = 0.0;
  int susp_, ok_;
  int alarm_, last_;
};
