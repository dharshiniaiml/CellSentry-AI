"""Simulate, train, choose the alarm limit on validation runs, test on unseen runs, export."""
import json
from pathlib import Path
import numpy as np
from . import barrier, protection
from .features import build
from .model import CellSentry, first_alarm
from .simulate import CELLS, DT, KINDS, VENT_C, make_params, run

ROOT = Path(__file__).resolve().parents[1]
WARMUP = 60


def dataset(n, seed):
    rng = np.random.default_rng(seed); p = make_params(n, rng); m = run(p, rng)
    hot = m["true_T"].max(2) >= VENT_C
    vent = np.where(hot.any(1), hot.argmax(1), -1)
    return p, m, build(m, p["ambient"]), vent


def evaluate(model, n, seed, batch=50):
    """Peak risk and baseline alarm per run and step, computed in batches to save memory."""
    ps, risks, bms, vents = [], [], [], []
    for b in range(n // batch):
        p, m, x, vent = dataset(batch, seed * 1000 + b)
        risks.append(model.risk(x.reshape(-1, 8)).reshape(x.shape[:3]).max(2))
        bms.append(bms_flag(m)); vents.append(vent); ps.append(p)
    p = {k: np.concatenate([q[k] for q in ps]) for k in ps[0]}
    return p, np.concatenate(risks), np.concatenate(bms), np.concatenate(vents)


def samples(p, m, x, vent, rng, per_run=220):
    xs, ys, normal = [], [], []
    for j in range(len(x)):
        end = vent[j] if vent[j] > 0 else x.shape[1]
        k = rng.integers(WARMUP, end, per_run); c = rng.integers(0, CELLS, per_run)
        if p["kind"][j] == 5:
            c[: per_run // 2] = p["cell"][j]
        y = (p["kind"][j] == 5) & (c == p["cell"][j]) & (m["q_short"][j, k] > 10)
        xs.append(x[j, k, c]); ys.append(y)
        if p["kind"][j] == 0:
            normal.append(x[j, k, c])
    return np.concatenate(xs), np.concatenate(ys).astype(int), np.concatenate(normal)


def bms_flag(m):
    """Strong conventional baseline: over 60 C, rising over 1 C/min, or voltage out of range."""
    t = m["T"]; s = np.stack([t[:, np.maximum(np.arange(t.shape[1]) - j, 0)] for j in range(6)]).mean(0)
    rise = s - s[:, np.maximum(np.arange(t.shape[1]) - 12, 0)]
    return ((s > 60) | (rise > 2) | (m["V"] < 2.5) | (m["V"] > 3.65)).any(2)


def score(flag, p, vent):
    flag = flag.copy(); flag[:, :WARMUP] = False
    a = first_alarm(flag); short = p["kind"] == 5; onset = p["onset"] / DT
    early = short & (a >= 0) & (a < onset)
    vented = short & (vent > 0)
    caught = vented & (a >= 0) & (a < vent) & ~early
    lead = (vent - a)[caught] * DT / 60
    pct = lambda q: round(float(np.percentile(lead, q)), 1) if len(lead) else None
    return dict(venting_runs=int(vented.sum()), warned_before_venting=int(caught.sum()),
                median_warning_min=pct(50), slowest_10pct_warning_min=pct(10),
                runs_without_short=int((~short).sum()), false_alarms=int(((a >= 0) & ~short).sum()),
                alarms_before_onset=int(early.sum()),
                false_alarms_by_kind={KINDS[k]: f"{int(((a >= 0) & (p['kind'] == k)).sum())}/{int((p['kind'] == k).sum())}" for k in range(5)})


def main():
    rng = np.random.default_rng(1)
    parts = []
    for b in range(8):
        p, m, x, vent = dataset(50, 11000 + b)
        parts.append(samples(p, m, x, vent, rng))
    xs, ys, normal = (np.concatenate(q) for q in zip(*parts))
    model = CellSentry().fit(normal, xs, ys)
    p, r, _, vent = evaluate(model, 300, 22)
    limit = 0.99
    for q in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
        s = score(r > q, p, vent)
        if s["false_alarms"] + s["alarms_before_onset"] <= 1:
            limit = q; break
    p, r, bms, vent = evaluate(model, 600, 33)
    res = dict(note="All runs are simulated. No real battery was tested.", alarm_limit=limit,
               cellsentry=score(r > limit, p, vent), conventional_bms=score(bms, p, vent))
    t1, i1, _ = protection.clear_fault(True); t2, i2, _ = protection.clear_fault(False)
    res["fast_path"] = dict(solid_state_clear_us=round(t1 * 1e6, 1), solid_state_peak_a=round(i1),
                            contactor_clear_ms=round(t2 * 1e3, 1), contactor_peak_a=round(i2))
    res["barrier_next_rack_c_after_60_min"] = {f"{d} mm": round(barrier.neighbour_temp(d)[0]) for d in (0, 25, 50, 75, 100)}
    (ROOT / "results.json").write_text(json.dumps(res, indent=2))
    (ROOT / "docs/model.js").write_text("var MODEL=" + json.dumps(model.export(limit)) + ";\nif(typeof module!=='undefined')module.exports=MODEL;\n")
    (ROOT / "docs/results.js").write_text("var RESULTS=" + json.dumps(res) + ";\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
