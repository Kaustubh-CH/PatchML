"""Generate a synthetic patch-clamp CSV for Gate 1 testing."""
import csv
import math
import sys
from pathlib import Path

FS = 20000        # 20 kHz
DURATION = 0.5    # seconds
N = int(FS * DURATION)

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/test_sweep.csv")

with out.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time_s", "voltage_mV", "current_pA"])
    for i in range(N):
        t = i / FS
        # Resting potential ~-70 mV with noise + one action potential at 0.25 s
        v = -70.0 + 2.0 * (0.5 - abs(t - 0.5)) + 0.5 * math.sin(2 * math.pi * 1000 * t)
        if 0.24 < t < 0.26:
            v += 90.0 * math.exp(-((t - 0.25) ** 2) / (2 * 0.002 ** 2))
        c = 100.0 if 0.1 < t < 0.4 else 0.0
        writer.writerow([round(t, 6), round(v, 4), round(c, 2)])

print(f"Written to {out}")
