import numpy as np
from channel import rician
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

rng = np.random.default_rng(1)

def feats(w):
    a = np.abs(w)
    p = a ** 2
    rms = np.sqrt(np.mean(p))
    return [a.mean() / rms, a.std() / a.mean(), np.var(p) / np.mean(p) ** 2, a.min() / rms]

def make(r_start, r_end):
    X, y = [], []
    for r in range(r_start, r_end):
        label = r % 2
        K = rng.uniform(3, 10) if label == 1 else 0
        h = rician(20000, 100, 10000, K, seed=r)[::10]
        for i in range(0, 2000, 200):
            X.append(feats(h[i:i + 200]))
            y.append(label)
    return np.array(X), np.array(y)

Xtr, ytr = make(0, 100)
Xte, yte = make(100, 160)
mu, sd = Xtr.mean(0), Xtr.std(0)
clf = LogisticRegression().fit((Xtr - mu) / sd, ytr)
pred = clf.predict((Xte - mu) / sd)
print("test accuracy:", accuracy_score(yte, pred))
print(confusion_matrix(yte, pred))

import matplotlib.pyplot as plt

test_K = [0.5, 1, 2, 3, 5, 10]
accs = []
for K in test_K:
    X, y = [], []
    for r in range(300, 340):
        h0 = rician(20000, 100, 10000, 0, seed=r)[::10]
        h1 = rician(20000, 100, 10000, K, seed=r + 1000)[::10]
        for i in range(0, 2000, 200):
            X.append(feats(h0[i:i + 200])); y.append(0)
            X.append(feats(h1[i:i + 200])); y.append(1)
    accs.append(accuracy_score(y, clf.predict((np.array(X) - mu) / sd)))
    print("K =", K, "accuracy =", accs[-1])

plt.figure()
plt.plot(test_K, accs, marker="o")
plt.grid(True)
plt.xlabel("K-factor of LoS class")
plt.ylabel("Accuracy")
plt.title("LoS/NLoS classifier accuracy vs K")
plt.savefig("fig_clf.png", dpi=200)
print("saved")