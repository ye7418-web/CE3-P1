import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from channel import rayleigh

rng = np.random.default_rng(0)

# قناة Rayleigh: ناخد عينة كل 100 عشان تبقى شبه مستقلة
hs = np.concatenate([rayleigh(100000, 100, 10000, 64, seed=s)[::100] for s in range(100)])
n = len(hs)
n_awgn = 2000000

snr_db = np.arange(0, 21, 2)
ber_awgn, ber_ray = [], []

for s in snr_db:
    g = 10 ** (s / 10)
    sigma = np.sqrt(1 / (2 * g))

    # AWGN
    x = 2 * rng.integers(0, 2, n_awgn) - 1
    y = x + sigma * rng.standard_normal(n_awgn)
    ber_awgn.append(np.mean((y > 0) != (x > 0)))

    # Rayleigh مع استقبال coherent
    x = 2 * rng.integers(0, 2, n) - 1
    noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    y = hs * x + noise
    z = (np.conj(hs) * y).real
    ber_ray.append(np.mean((z > 0) != (x > 0)))

g = 10 ** (snr_db / 10)
th_awgn = 0.5 * erfc(np.sqrt(g))
th_ray = 0.5 * (1 - np.sqrt(g / (1 + g)))

plt.semilogy(snr_db, ber_awgn, "bo", label="AWGN sim")
plt.semilogy(snr_db, th_awgn, "b-", label="AWGN theory")
plt.semilogy(snr_db, ber_ray, "rs", label="Rayleigh sim")
plt.semilogy(snr_db, th_ray, "r-", label="Rayleigh theory")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("BER")
plt.grid(True, which="both")
plt.legend()
plt.ylim(1e-5, 1)
plt.savefig("fig_ber.png", dpi=200)
plt.show()