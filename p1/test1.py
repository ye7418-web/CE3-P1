import numpy as np
import matplotlib.pyplot as plt
from channel import rayleigh

h = rayleigh(100000, fd=100, fs=10000)
print(np.mean(abs(h)**2))
plt.plot(20*np.log10(abs(h[:2000])))
plt.xlabel("sample")
plt.ylabel("envelope (dB)")
plt.show()
