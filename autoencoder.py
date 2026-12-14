"""Dense autoencoder in NumPy for unsupervised anomaly detection.

Trained only on benign traffic, so reconstruction error is a *novelty* score:
it flags attack classes the labelled training set has never contained, which is
the gap every purely supervised IDS has.
"""
from __future__ import annotations

import numpy as np


class Autoencoder:
    def __init__(self, d_in: int, hidden=(32, 12), seed: int = 0):
        rng = np.random.default_rng(seed)
        dims = [d_in, *hidden, *reversed(hidden[:-1]), d_in]
        self.W, self.b = [], []
        for a, b in zip(dims[:-1], dims[1:]):
            self.W.append(rng.normal(0, np.sqrt(2.0 / a), (a, b)))
            self.b.append(np.zeros(b))
        self.n = len(self.W)
        self._m = [np.zeros_like(w) for w in self.W]
        self._v = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(x) for x in self.b]
        self._vb = [np.zeros_like(x) for x in self.b]
        self._t = 0

    def forward(self, X):
        acts = [X]
        for i in range(self.n):
            z = acts[-1] @ self.W[i] + self.b[i]
            acts.append(z if i == self.n - 1 else np.maximum(z, 0.01 * z))
        return acts

    def fit(self, X, epochs=60, batch=256, lr=2e-3, seed=0):
        rng = np.random.default_rng(seed)
        hist = []
        for ep in range(epochs):
            perm = rng.permutation(len(X))
            losses = []
            for s in range(0, len(X) - batch + 1, batch):
                xb = X[perm[s:s + batch]]
                acts = self.forward(xb)
                err = acts[-1] - xb
                losses.append(float((err ** 2).mean()))
                d = 2 * err / xb.size
                self._t += 1
                for i in reversed(range(self.n)):
                    gW = acts[i].T @ d
                    gb = d.sum(0)
                    if i:
                        d = (d @ self.W[i].T) * np.where(acts[i] > 0, 1.0, 0.01)
                    self._step(i, gW, gb, lr)
            hist.append(float(np.mean(losses)))
        return hist

    def _step(self, i, gW, gb, lr, b1=0.9, b2=0.999, eps=1e-8):
        for p, m, v, g in ((self.W[i], self._m[i], self._v[i], gW),
                           (self.b[i], self._mb[i], self._vb[i], gb)):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1 ** self._t)) / \
                (np.sqrt(v / (1 - b2 ** self._t)) + eps)

    def reconstruction_error(self, X) -> np.ndarray:
        return ((self.forward(X)[-1] - X) ** 2).mean(1)
