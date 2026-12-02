import numpy as np
import matplotlib.pyplot as plt
from channel import rayleigh

h = rayleigh(200000, fd=100, fs=10000, n_sin=64, seed=1)
r = abs(h)

x = np.linspace(0, 3, 300)
theory = 2 * x * np.exp(-x**2)

plt.hist(r, bins=60, density=True, alpha=0.6, label="simulation")
plt.plot(x, theory, "r", label="theory (Rayleigh)")
plt.xlabel("envelope r")
plt.ylabel("pdf")
plt.legend()
plt.savefig("fig_pdf.png", dpi=200)
plt.show()
