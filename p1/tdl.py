import numpy as np
import matplotlib.pyplot as plt
from channel import rayleigh

fd, fs, n = 100, 10000, 50000
L = 6
Td = 1e-6
tau = 2e-6
delays = np.arange(L) * Td

p = np.exp(-delays / tau)
p = p / p.sum()

taps = np.array([np.sqrt(p[k]) * rayleigh(n, fd, fs, 64, 10 + k) for k in range(L)])
p_meas = np.mean(np.abs(taps) ** 2, axis=1)

def rms_ds(pp):
    m = np.sum(pp * delays) / np.sum(pp)
    return np.sqrt(np.sum(pp * delays ** 2) / np.sum(pp) - m ** 2)

print("theory power:", np.round(p, 3))
print("measured power:", np.round(p_meas, 3))
print("rms delay spread theory (us):", rms_ds(p) * 1e6)
print("rms delay spread measured (us):", rms_ds(p_meas) * 1e6)

x = np.arange(L)
plt.figure()
plt.bar(x - 0.2, p, 0.4, label="Theory")
plt.bar(x + 0.2, p_meas, 0.4, label="Simulation")
plt.xlabel("Tap index (delay = k x 1 us)")
plt.ylabel("Average power")
plt.title("TDL with exponential PDP")
plt.legend()
plt.grid(True)
plt.savefig("fig_tdl.png", dpi=200)
print("saved")