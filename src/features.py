"""Eight signals per cell. Each uses present and past readings only."""
import numpy as np

NAMES = ["voltage gap", "voltage gap trend", "temperature gap", "temperature gap trend",
         "impedance gap", "off-gas", "off-gas trend", "module heat"]
SMOOTH, BACK = 6, 60      # 1 minute average, 10 minute trend


def _smooth(x):
    c = np.cumsum(np.concatenate([np.zeros_like(x[:, :1]), x], 1, dtype=np.float64), 1)
    k = np.arange(1, x.shape[1] + 1); lo = np.maximum(k - SMOOTH, 0)
    d = (k - lo).reshape((1, -1) + (1,) * (x.ndim - 2))
    return (c[:, k] - c[:, lo]) / d


def _trend(x):
    k = np.arange(x.shape[1])
    return x - x[:, np.maximum(k - BACK, 0)]


def build(m, ambient):
    gap = lambda x: x - np.median(x, 2, keepdims=True)
    v, t = _smooth(gap(m["V"]) * 1000), _smooth(gap(m["T"]))
    r = _smooth((m["R"] / np.median(m["R"], 2, keepdims=True) - 1) * 100)
    g = _smooth(m["gas"]); heat = _smooth(np.median(m["T"], 2)) - np.asarray(ambient)[:, None]
    wide = lambda x: np.repeat(x[:, :, None], v.shape[2], 2)
    return np.stack([v, _trend(v), t, _trend(t), r, wide(g), wide(_trend(g)), wide(heat)], 3).astype(np.float32)
