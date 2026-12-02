import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import channel

FD = 100.0
FS = 10_000.0
N = 100_000
SEEDS = range(1, 21)
LEVELS = np.arange(0.1, 1.51, 0.1)

below_time = np.zeros(len(LEVELS))
fades = np.zeros(len(LEVELS))
total_time = 0.0

for seed in SEEDS:
    h = channel.rayleigh(N, FD, FS, seed=seed)
    r = np.abs(h)
    r = r / np.sqrt(np.mean(r ** 2))
    total_time += N / FS
    for i, rho in enumerate(LEVELS):
        b = r < rho
        below_time[i] += np.sum(b) / FS
        fades[i] += np.sum(b[1:] & ~b[:-1])

afd_sim = below_time / np.maximum(fades, 1)
afd_th = (np.exp(LEVELS ** 2) - 1) / (LEVELS * FD * np.sqrt(2 * np.pi))

for rho, s, t in zip(LEVELS, afd_sim, afd_th):
    print("rho = %.1f   sim = %.2f ms   theory = %.2f ms" % (rho, s * 1e3, t * 1e3))

plt.figure(figsize=(6, 4))
plt.semilogy(LEVELS, afd_th * 1e3, "k-", label="theory")
plt.semilogy(LEVELS, afd_sim * 1e3, "o", mfc="none", label="simulation")
plt.xlabel(r"threshold $\rho = R/R_{rms}$")
plt.ylabel("average fade duration (ms)")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("fig_afd.png", dpi=150)
print("saved fig_afd.png")