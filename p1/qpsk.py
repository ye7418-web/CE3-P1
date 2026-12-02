"""
qpsk.py -- BER of Gray-mapped QPSK and BPSK over AWGN and Rayleigh fading.
Run:   py qpsk.py
Saves: qpsk_ber.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfc

import channel

FD = 100.0
FS = 10_000.0
CHUNK = 20_000
MAX_BITS = 1_000_000
MIN_ERRORS = 100
MIN_PLOT_ERRORS = 10
SEED = 2026

SNR_AWGN = np.arange(0.0, 13.0, 2.0)
SNR_RAY = np.arange(0.0, 31.0, 2.0)


def rayleigh_gain(n, rng):
    return channel.rayleigh(n, FD, FS, seed=int(rng.integers(1 << 31)))


def make_bits(mod, n, rng):
    if mod == "BPSK":
        return rng.integers(0, 2, n)
    return rng.integers(0, 2, (n, 2))


def modulate(mod, bits):
    if mod == "BPSK":
        return (1.0 - 2.0 * bits).astype(complex)
    s = (1.0 - 2.0 * bits[:, 0]) + 1j * (1.0 - 2.0 * bits[:, 1])
    return s / np.sqrt(2.0)


def decide(mod, y):
    if mod == "BPSK":
        return (y.real < 0).astype(np.int8)
    return np.stack([y.real < 0, y.imag < 0], axis=1).astype(np.int8)


def simulate(mod, fading, ebn0_db, rng):
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    bps = 1 if mod == "BPSK" else 2
    eb = 1.0 / bps
    n0 = eb / ebn0
    sigma = np.sqrt(n0 / 2.0)

    errors = 0
    bits_total = 0
    while errors < MIN_ERRORS and bits_total < MAX_BITS:
        bits = make_bits(mod, CHUNK, rng)
        s = modulate(mod, bits)
        noise = sigma * (rng.standard_normal(CHUNK) + 1j * rng.standard_normal(CHUNK))
        if fading == "awgn":
            r = s + noise
        else:
            h = rayleigh_gain(CHUNK, rng)
            r = h * s + noise
            r = r * np.conj(h) / np.maximum(np.abs(h) ** 2, 1e-12)
        bits_hat = decide(mod, r)
        errors += int(np.sum(bits_hat != bits))
        bits_total += bits.size
    return errors / bits_total, errors


def theory_awgn(ebn0_db):
    return 0.5 * erfc(np.sqrt(10.0 ** (np.asarray(ebn0_db) / 10.0)))


def theory_rayleigh(ebn0_db):
    g = 10.0 ** (np.asarray(ebn0_db) / 10.0)
    return 0.5 * (1.0 - np.sqrt(g / (1.0 + g)))


def run(fading, snr_db, rng):
    out = {}
    for mod in ("BPSK", "QPSK"):
        ber, err = [], []
        for s in snr_db:
            p, e = simulate(mod, fading, s, rng)
            ber.append(p)
            err.append(e)
            print("  %-4s %-8s Eb/N0 = %4.1f dB  BER = %.3e (%d errors)"
                  % (mod, fading, s, p, e))
        out[mod] = (np.array(ber), np.array(err))
    return out


def main():
    rng = np.random.default_rng(SEED)
    print("AWGN")
    awgn = run("awgn", SNR_AWGN, rng)
    print("Rayleigh")
    ray = run("rayleigh", SNR_RAY, rng)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, snr, res, th, title in (
            (ax[0], SNR_AWGN, awgn, theory_awgn(SNR_AWGN), "(a) AWGN"),
            (ax[1], SNR_RAY, ray, theory_rayleigh(SNR_RAY), "(b) Rayleigh fading")):
        a.semilogy(snr, th, "k-", lw=1.4, label="theory (BPSK and Gray QPSK)")
        for mod, marker, ms in (("BPSK", "o", 6), ("QPSK", "s", 5)):
            ber, err = res[mod]
            keep = err >= MIN_PLOT_ERRORS
            a.semilogy(snr[keep], ber[keep], marker, ms=ms, mfc="none",
                       label="%s simulation" % mod)
        a.set_xlabel(r"$E_b/N_0$ (dB)")
        a.set_ylabel("Bit-error rate")
        a.set_title(title)
        a.set_ylim(1e-5, 0.6)
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("qpsk_ber.png", dpi=150)
    print("saved qpsk_ber.png")


if __name__ == "__main__":
    main()
    