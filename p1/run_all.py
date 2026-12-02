import os
import subprocess
import sys

SCRIPTS = [
    "validate1.py", "validate2.py", "lcr.py", "tdl.py", "afd.py",
    "ber.py", "qpsk.py", "mrc.py", "ber_rician.py", "classifier.py",
]

env = dict(os.environ, MPLBACKEND="Agg")

for name in SCRIPTS:
    print("running", name, flush=True)
    result = subprocess.run([sys.executable, name], env=env)
    if result.returncode != 0:
        print("FAILED:", name)
        sys.exit(1)

print("all figures saved")
