import json
import subprocess
from pathlib import Path
import numpy as np
from src import barrier, protection
from src.features import build
from src.simulate import make_params, run

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results.json").read_text())


def test_browser_matches_python():
    """Same physics, features and risk in docs/engine.js as in Python, for all six conditions."""
    kinds = np.arange(6)
    p = make_params(6, np.random.default_rng(5), kinds)
    m = run(p, None, steps=900); x = build(m, p["ambient"])
    runs = [{k: (v[j].tolist()) for k, v in p.items()} for j in kinds]
    js = """const E=require('./docs/engine.js'),M=require('./docs/model.js');let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{
      console.log(JSON.stringify(JSON.parse(d).map(p=>{const s=E.makeModule(p,null);let f,r,t;for(let k=0;k<900;k++){const m=E.step(s);f=E.features(s,m);t=m.trueT;}
      return {f,t,r:f.map(q=>E.risk(M,q))}})))})"""
    out = json.loads(subprocess.run(["node", "-e", js], input=json.dumps(runs), capture_output=True, text=True, cwd=ROOT, check=True).stdout)
    M = json.loads((ROOT / "docs/model.js").read_text().split("=", 1)[1].split(";\n")[0])
    for j in kinds:
        assert np.allclose(out[j]["t"], m["true_T"][j, -1], atol=0.02)
        assert np.allclose(out[j]["f"], x[j, -1], atol=0.03)
        assert np.allclose(out[j]["r"], [py_risk(M, f) for f in x[j, -1]], atol=0.02)


def py_risk(M, f):
    q = (np.asarray(f, float) - M["mean"]) / M["std"]; z = np.sign(q) * np.log1p(np.abs(q))
    def net(a, layers):
        for i, l in enumerate(layers):
            a = a @ np.array(l["w"]) + l["b"]
            a = np.tanh(a) if i < len(layers) - 1 else a
        return a
    err = ((net(z, M["ae"]) - z) ** 2).mean()
    return 1 / (1 + np.exp(-net(np.append(z, np.log1p(err * 10)), M["fusion"])[0]))


def test_features_never_look_ahead():
    p = make_params(2, np.random.default_rng(3), [5, 0]); m = run(p, np.random.default_rng(3), steps=400)
    full = build(m, p["ambient"])[:, 200]
    cut = build({k: v[:, :201] for k, v in m.items()}, p["ambient"])[:, 200]
    assert np.allclose(full, cut, atol=1e-4)


def test_breaker_meets_one_millisecond():
    fast, peak, _ = protection.clear_fault(True)
    slow, peak_slow, _ = protection.clear_fault(False)
    assert fast < 1e-3 < slow and peak < peak_slow


def test_thicker_barrier_is_cooler():
    t = [barrier.neighbour_temp(d)[0] for d in (0, 25, 50)]
    assert t[0] > t[1] > t[2]


def test_ai_warns_earlier_than_conventional_bms():
    assert RESULTS["cellsentry"]["median_warning_min"] > RESULTS["conventional_bms"]["median_warning_min"]
