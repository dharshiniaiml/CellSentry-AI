# CellSentry

**An AI early-warning system that finds a failing battery cell before it catches fire.**

Pick a fault, watch the neural network score 16 cells, and decide whether to isolate the module. Then short-circuit the rack and size the fire barrier.

<a href="https://dharshiniaiml.github.io/CellSentry-AI/"><img src="assets/preview.gif" width="100%" alt="A cell heats up, the AI warns, then the cell vents. Open the simulator."></a>

<p align="center"><a href="https://dharshiniaiml.github.io/CellSentry-AI/"><img src="assets/open-demo.svg" height="52" alt="Open the simulator"></a></p>

It runs in the browser, on a phone or computer. You can also download the repository and open `docs/index.html`.

| 600 unseen simulated runs | CellSentry | Conventional BMS |
|---|---|---|
| Median warning before venting | **112 min** | 45 min |
| Venting shorts caught | 289 of 289 | 289 of 289 |
| False alarms in 299 runs without a short | 1 | **0** |

**All data is simulated. No real battery was tested.** Read the [Round 1 submission](PROBLEM_STATEMENT.md) for the full case and its limits.

## Things to try in the simulator

1. Let the internal short run. When the AI warns, press **Keep running** and see how much later the BMS notices.
2. Restart, and press **Isolate and cool** instead.
3. Choose **Faulty sensor** or **Stray gas** and check that the AI stays quiet.
4. Press **Short the rack** to compare a solid-state breaker with a contactor.
5. Drag the barrier below 60 mm and watch the next rack overheat.

## How it works

```mermaid
flowchart LR
  A[Cell sensors] --> B[8 signals per cell]
  B --> C[Autoencoder]
  B --> D[Risk network]
  C --> D
  D --> E[Operator isolates and cools]
  F[Current sensor] --> G[Comparator, no AI]
  G --> H[Solid-state breaker, 31 µs]
```

![Circuit diagram](assets/circuit.svg)

- **Model:** an autoencoder trained on healthy cells feeds a small neural network that scores risk.
- **No leakage:** training, validation and test runs are separate, and signals use only past readings.
- **In the browser:** `docs/engine.js` runs the trained weights. A test checks that it matches Python.

## Run it yourself

```bash
pip install -r requirements.txt
python -m src.train      # about 30 seconds, rewrites results.json and docs/model.js
python -m pytest         # needs Node.js for the browser check
```

| Folder | Contents |
|---|---|
| `src/` | Battery simulator, signals, model, breaker, barrier, training |
| `docs/` | The interactive simulator |
| `tests/` | Five checks, including browser against Python |

Built for Design Hacks 2026, EEE track, problem E-01.
