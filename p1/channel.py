import numpy as np

def rayleigh(n_samples, fd, fs, n_sin=64, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    alpha = rng.uniform(0, 2*np.pi, n_sin)
    phi = rng.uniform(0, 2*np.pi, n_sin)
    f = fd * np.cos(alpha)
    h = np.exp(1j*(2*np.pi*np.outer(t, f) + phi)).sum(axis=1)
    return h / np.sqrt(n_sin)
def rician(n_samples, fd, fs, K, n_sin=64, seed=0):
    rng = np.random.default_rng(seed + 12345)
    theta = rng.uniform(0, 2*np.pi)
    los = np.sqrt(K / (K + 1)) * np.exp(1j * theta)
    nlos = np.sqrt(1 / (K + 1)) * rayleigh(n_samples, fd, fs, n_sin, seed)
    return los + nlos
