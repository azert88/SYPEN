// Replays results/replay/*.csv through the ESP32 detector code on the PC and checks it gives
// the same calibration, model outputs and alarms as Python.
//   python ml/verify_c.py      (builds this with zig c++ and runs it)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../sypen_meter/sypen_detector.h"

int main(int argc, char **argv) {
  int failures = 0;
  for (int a = 1; a < argc; ++a) {
    FILE *f = std::fopen(argv[a], "r");
    if (!f) { std::printf("cannot open %s\n", argv[a]); return 2; }
    char line[512];
    double i_cal = 0, v_cal = 0; int cal_end = -1;
    std::fgets(line, sizeof line, f);
    std::sscanf(line, "# i_cal=%lf v_cal=%lf cal_end=%d", &i_cal, &v_cal, &cal_end);
    std::fgets(line, sizeof line, f);  // column names

    SypenDetector det;
    int k = 0, compared = 0, alarm_mismatch = 0, alarms = 0, over = 0, cal_at = -1;
    double max_diff = 0;
    while (std::fgets(line, sizeof line, f)) {
      double v, i_rep, ref, flo, cei; int alarm;
      if (std::sscanf(line, "%lf,%lf,%lf,%lf,%lf,%d", &v, &i_rep, &ref, &flo, &cei, &alarm) != 6) continue;
      const bool was_cal = det.calibrated();
      SypenOutput o = det.update(v, i_rep);
      if (!was_cal && det.calibrated()) cal_at = k;
      if (o.calibrated) {
        max_diff = std::fmax(max_diff, std::fabs(o.ref_norm - ref));
        max_diff = std::fmax(max_diff, std::fabs(o.floor_norm - flo));
        max_diff = std::fmax(max_diff, std::fabs(o.ceil_norm - cei));
        if (o.alarm != alarm) ++alarm_mismatch;
        alarms += o.alarm != 0;
        over += o.alarm == SYPEN_ALARM_OVER;
        ++compared;
      }
      ++k;
    }
    std::fclose(f);
    const bool ok = compared > 100 && cal_end >= 0 && cal_at == cal_end && std::fabs(det.iCal() - i_cal) < 1e-9 &&
                    std::fabs(det.vCal() - v_cal) < 1e-12 && max_diff < 1e-5 && alarm_mismatch == 0;
    std::printf("%s: %d samples, calibrated at %d (py %d), i_cal %.4f (py %.4f) mA, "
                "max |model diff| %.2e, alarm samples %d (OVER %d), alarm mismatches %d -> %s\n",
                argv[a], compared, cal_at, cal_end, det.iCal(), i_cal, max_diff, alarms, over,
                alarm_mismatch, ok ? "OK" : "FAIL");
    failures += !ok;
  }
  return failures ? 1 : 0;
}
