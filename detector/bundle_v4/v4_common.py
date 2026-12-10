"""The constants the teammate's features_lib.py imports (copied from improve_xgb/scripts/common.py, which also sets
up their folders: not needed to score a house)."""
import numpy as np

HOUSES = [f"house_{i:02d}" for i in range(1, 14)]
TYPE_A = ["house_02", "house_04", "house_09", "house_11"]      # PV + battery + hybrid inverter
U_BASE = 400 / np.sqrt(3)      # 230.94 V phase-to-neutral base used by the power flow
PH = ["1", "2", "3"]
METER_CH = ([f"U_{k}" for k in PH] + [f"I_{k}" for k in PH] + [f"P_{k}" for k in PH] + [f"Q_{k}" for k in PH]
            + [f"S_{k}" for k in PH] + [f"PF_{k}" for k in PH] + ["P_TOT", "Q_TOT", "S_TOT", "PF_TOT"])  # 22 channels
