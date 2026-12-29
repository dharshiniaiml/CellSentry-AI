"""Simulated 16-cell LFP module (280 Ah cells) with a developing internal short.

Lumped thermal model per cell, one step every 10 s. Values are typical
engineering assumptions, not measurements from a real pack.
docs/engine.js holds the same equations; tests check that both agree.
"""
import numpy as np

CELLS, DT, STEPS = 16, 10.0, 2160            # 6 hours
AH, HEAT_CAP, HA, NEIGHBOUR = 280.0, 5400.0, 1.5, 0.5
VENT_C, RUNAWAY_C = 130.0, 200.0
KINDS = ["healthy", "aged_cell", "cooling_failure", "sensor_drift", "gas_nuisance", "short"]


def ocv(s):
    s = np.clip(s, 0, 1)
    return 3.27 + 0.06 * s - 0.6 * np.exp(-35 * s) + 0.25 * np.exp(-35 * (1 - s))


def make_params(n, rng, kinds=None):
    if kinds is None:
        kinds = np.where(rng.random(n) < 0.5, 5, rng.integers(0, 5, n))
    kinds = np.asarray(kinds)
    rate = rng.uniform(0.5, 1.0, n)
    return dict(
        kind=kinds, rate=rate, block=0.6 * 3600 / rate, rest=rng.uniform(0, 1800, n),
        ambient=rng.uniform(18, 35, n), soc0=0.85 + rng.normal(0, 0.005, (n, CELLS)),
        r=0.25e-3 * (1 + rng.normal(0, 0.05, (n, CELLS))), cell=rng.integers(0, CELLS, n),
        onset=rng.uniform(1800, 9000, n), tau=rng.uniform(600, 3000, n),
        floor=rng.uniform(0.012, 0.035, n), aged=rng.uniform(1.3, 1.9, n),
        cooling=rng.uniform(0.3, 0.6, n), drift=rng.uniform(2, 6, n) * rng.choice([-1, 1], n),
        nuisance=rng.uniform(15, 60, n))


def current(p, t):
    """Positive = discharging. Cycle: discharge, rest, charge, rest."""
    k = np.floor((t - p["rest"]) / p["block"]) % 4
    i = np.where(k == 0, 1.0, np.where(k == 2, -1.0, 0.0)) * p["rate"] * AH
    return np.where(t < p["rest"], 0.0, i)


def run(p, rng=None, steps=STEPS):
    """Returns measured V, T, R, gas and the true temperature, shaped (runs, steps, cells)."""
    n = len(p["kind"]); idx = np.arange(n); c = p["cell"]
    noise = (lambda sd, shape: rng.normal(0, sd, shape)) if rng is not None else (lambda sd, shape: 0.0)
    soc, temp = p["soc0"].copy(), np.repeat(p["ambient"][:, None], CELLS, 1)
    res = p["r"].copy(); aged = p["kind"] == 1; res[idx[aged], c[aged]] *= p["aged"][aged]
    short, cool = p["kind"] == 5, p["kind"] == 2
    gas = np.zeros(n)
    out = {k: np.zeros((n, steps, CELLS), np.float32) for k in ("V", "T", "R", "true_T")}
    out["gas"] = np.zeros((n, steps), np.float32); out["q_short"] = np.zeros((n, steps), np.float32)
    for k in range(steps):
        t = k * DT; since = t - p["onset"]; i = current(p, t)[:, None]
        r_now = res * np.exp(-0.012 * (np.clip(temp, 10, 80) - 25))
        r_isc = np.full((n, CELLS), 1e9)
        on = short & (since > 0)
        r_isc[idx[on], c[on]] = np.maximum(2.0 * np.exp(-since[on] / p["tau"][on]), p["floor"][on])
        open_v = ocv(soc) * (soc > 0)
        leak = open_v / r_isc
        volt = open_v - (i + leak) * r_now
        q_short = open_v * leak
        exo = np.minimum(5000 * np.exp(np.minimum((temp - RUNAWAY_C) / 12, 5)), 60000) * (temp > 90) * (temp < 700)
        ha = np.where(cool & (since > 0), HA * p["cooling"], HA)[:, None]
        left, right = np.roll(temp, 1, 1), np.roll(temp, -1, 1)
        left[:, 0], right[:, -1] = temp[:, 0], temp[:, -1]
        heat = i ** 2 * r_now + q_short + exo - ha * (temp - p["ambient"][:, None]) + NEIGHBOUR * (left + right - 2 * temp)
        source = 0.004 * np.clip(temp.max(1) - 70, 0, 60) * DT + 40 * (temp.max(1) > VENT_C)
        gas = gas * (1 - DT / 1200) + source
        nuis = np.where((p["kind"] == 4) & (since > 0), p["nuisance"] * np.exp(-np.maximum(since, 0) / 1500), 0)
        drift = np.zeros((n, CELLS)); d = (p["kind"] == 3) & (since > 0)
        drift[idx[d], c[d]] = p["drift"][d] * np.minimum(since[d] / 7200, 1)
        out["V"][:, k] = volt + noise(0.001, volt.shape)
        out["T"][:, k] = temp + drift + noise(0.3, temp.shape)
        out["R"][:, k] = r_now * 1e3 * (1 + noise(0.03, temp.shape))
        out["gas"][:, k] = gas + nuis + noise(1.5, n)
        out["true_T"][:, k] = temp; out["q_short"][:, k] = q_short.max(1)
        temp = np.minimum(temp + heat * DT / HEAT_CAP, 800)
        soc = np.clip(soc - (i + leak) * DT / 3600 / AH, 0, 1)
    return out
