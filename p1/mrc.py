import numpy as np
import matplotlib.pyplot as plt
from math import comb
from channel import rayleigh

rng = np.random.default_rng(0)

# 4 قنوات مستقلة (فرع لكل قناة)
branches = [
    np.concatenate([rayleigh(100000, 100, 10000, 64, seed=1000*l + s)[::100] for s in range(60)])
    for l in range(4)
]
n = len(branches[0])

snr_db = np.arange(0, 15, 2)
colors = {1: "r", 2: "g", 4: "b"}

def theory(L, g):
    mu = np.sqrt(g / (1 + g))
    s = sum(comb(L - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(L))
    return ((1 - mu) / 2) ** L * s

for L in [1, 2, 4]:
    ber = []
    for s in snr_db:
        g = 10 ** (s / 10)
        sigma = np.sqrt(1 / (2 * g))
        x = 2 * rng.integers(0, 2, n) - 1
        z = 0
        for l in range(L):
            h = branches[l]
            noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            y = h * x + noise
            z = z + (np.conj(h) * y).real
        ber.append(np.mean((z > 0) != (x > 0)))
    g = 10 ** (snr_db / 10)
    plt.semilogy(snr_db, ber, colors[L] + "o", label=f"L={L} sim")
    plt.semilogy(snr_db, [theory(L, gi) for gi in g], colors[L] + "-", label=f"L={L} theory")

plt.ylim(1e-4, 1)
plt.xlabel("Eb/N0 per branch (dB)")
plt.ylabel("BER")
plt.grid(True, which="both")
plt.legend()
plt.savefig("fig_mrc.png", dpi=200)
plt.show()