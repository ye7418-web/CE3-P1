import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0
from channel import rayleigh

fd, fs = 100, 10000
h = rayleigh(200000, fd=fd, fs=fs, n_sin=512
            , seed=1)

lags = np.arange(0, 400)
acf = np.array([np.mean(h[:len(h)-k] * np.conj(h[k:])) for k in lags]).real
acf = acf / acf[0]
tau = lags / fs
theory = j0(2 * np.pi * fd * tau)

plt.plot(tau * 1000, acf, label="simulation")
plt.plot(tau * 1000, theory, "r--", label="theory J0(2*pi*fd*tau)")
plt.xlabel("lag (ms)")
plt.ylabel("normalized autocorrelation")
plt.legend()
plt.savefig("fig_acf.png", dpi=200)
plt.show()
