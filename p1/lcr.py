import numpy as np
import matplotlib.pyplot as plt
from channel import rayleigh

fd, fs = 100, 10000
n = 100000
h = rayleigh(n, fd, fs, 64, 3)
r = np.abs(h)
r = r / np.sqrt(np.mean(r ** 2))
T = n / fs

rho = np.linspace(0.1, 2.5, 25)
sim = []
for L in rho:
    crossings = np.sum((r[:-1] < L) & (r[1:] >= L))
    sim.append(crossings / T)

theory = np.sqrt(2 * np.pi) * fd * rho * np.exp(-rho ** 2)

plt.figure()
plt.plot(rho, theory, "-", label="Theory")
plt.plot(rho, sim, "o", label="Simulation")
plt.grid(True)
plt.xlabel("Normalized level rho = R / R_rms")
plt.ylabel("Level crossing rate (crossings/s)")
plt.legend()
plt.title("Level crossing rate, Rayleigh, fd = 100 Hz")
plt.savefig("fig_lcr.png", dpi=200)
print("saved")