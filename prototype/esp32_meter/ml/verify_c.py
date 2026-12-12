"""Compile the ESP32 detector for the PC (zig c++) and replay the Python sessions through it.

    python ml/verify_c.py

Run it after every ml/train.py: it proves the C++ that goes on the ESP32 computes the same
features, predictions and alarms as the Python that was evaluated.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
exe = ROOT / "firmware" / "host_test" / "host_test.exe"
src = ROOT / "firmware" / "host_test" / "host_test.cpp"

subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O2", "-std=c++17", "-o", str(exe), str(src)],
               check=True)
files = sorted(str(p) for p in (ROOT / "results" / "replay").glob("*.csv"))
r = subprocess.run([str(exe), *files])
sys.exit(r.returncode)
