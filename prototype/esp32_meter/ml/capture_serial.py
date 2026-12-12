"""Save the logger's serial output to a CSV (Ctrl+C to stop).

    python ml/capture_serial.py COM5 data/real/run01.csv
"""
import sys
from pathlib import Path

import serial  # pyserial

port, out = sys.argv[1], Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with serial.Serial(port, 115200, timeout=2) as s, open(out, "w", newline="") as f:
    s.reset_input_buffer()
    header = False
    try:
        while True:
            line = s.readline().decode(errors="ignore").strip()
            if not line:
                continue
            if line.startswith("t_ms"):
                if not header:
                    f.write(line + "\n"); header = True
                continue
            if not header or line.startswith("#") or line.count(",") != 2:
                continue
            f.write(line + "\n"); n += 1
            if n % 50 == 0:
                print(f"\r{n} samples ({n / 10:.0f} s)  last: {line}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
print(f"\nsaved {n} samples to {out}")
