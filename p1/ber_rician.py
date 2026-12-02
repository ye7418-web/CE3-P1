import numpy as np
import matplotlib.pyplot as plt
from channel import rician

rng = np.random.default_rng(0)
snr_db = np.arange(0, 31, 3)
Ks = [0, 3, 10]
dec = 50
nsym = 8000

plt.figure()
for K in Ks:
    h = rician(nsym * dec, 100, 10000, K, seed=7)[::dec]
    h = h / np.sqrt(np.mean(np.abs(h) ** 2))
    bits = rng.integers(0, 2, nsym)
    s = 2 * bits - 1
    ber = []
    for snr in snr_db:
        n0 = 10 ** (-snr / 10)
        noise = np.sqrt(n0 / 2) * (rng.standard_normal(nsym) + 1j * rng.standard_normal(nsym))
        y = h * s + noise
        z = np.real(np.conj(h) * y)
        ber.append(np.mean((z > 0) != (bits == 1)))
    plt.semilogy(snr_db, np.maximum(ber, 1e-5), marker="o", label="K=%d" % K)

plt.ylim(1e-4, 1)
plt.grid(True, which="both")
plt.xlabel("SNR (dB)")
plt.ylabel("BER")
plt.legend()
plt.title("BPSK over Rician fading")
plt.savefig("fig_ber_rician.png", dpi=200)
print("saved")
