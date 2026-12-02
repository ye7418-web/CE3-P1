import numpy as np
from channel import rician
h = rician(20000, 100, 10000, 5, seed=1)
print("mean power:", np.mean(np.abs(h)**2))
print("K measured:", np.abs(np.mean(h))**2 / (np.mean(np.abs(h)**2) - np.abs(np.mean(h))**2))
