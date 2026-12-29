"""Autoencoder (learns normal cells) + small neural network (fuses all signals)."""
import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor

PERSIST = 3   # readings in a row above the limit before an alarm


def squash(z):
    return np.sign(z) * np.log1p(np.abs(z))      # keeps extreme readings in range


class CellSentry:
    def fit(self, normal, x, y, seed=0):
        self.mean, self.std = normal.mean(0), normal.std(0) + 1e-6
        z = self._z(normal)
        self.ae = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", max_iter=60, random_state=seed).fit(z, z)
        self.fusion = MLPClassifier(hidden_layer_sizes=(16,), activation="tanh", alpha=1e-3, max_iter=80, random_state=seed)
        self.fusion.fit(self._fused(x), y)
        return self

    def _z(self, x):
        return squash((x - self.mean) / self.std)

    def novelty(self, x):
        z = self._z(x)
        return np.log1p(((self.ae.predict(z) - z) ** 2).mean(1) * 10)

    def _fused(self, x):
        return np.column_stack([self._z(x), self.novelty(x)])

    def risk(self, x):
        return self.fusion.predict_proba(self._fused(x))[:, 1]

    def export(self, limit):
        f = lambda m: [{"w": np.round(w, 6).tolist(), "b": np.round(b, 6).tolist()} for w, b in zip(m.coefs_, m.intercepts_)]
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), ae=f(self.ae), fusion=f(self.fusion),
                    limit=float(limit), persist=PERSIST)


def first_alarm(flag, persist=PERSIST):
    """First index where a (runs, steps) flag has held for `persist` readings; -1 if never."""
    c = np.cumsum(np.concatenate([np.zeros((len(flag), 1), int), flag.astype(int)], 1), 1)
    held = np.zeros_like(flag, bool); held[:, persist - 1:] = (c[:, persist:] - c[:, :-persist]) == persist
    return np.where(held.any(1), held.argmax(1), -1)
