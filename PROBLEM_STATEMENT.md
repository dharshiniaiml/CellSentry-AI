# Round 1 submission: CellSentry

**Design Hacks 2026. Track: EEE. Problem E-01: Stopping Thermal Runaway & Fire Spread in Utility-Scale Battery Storage.**

> One failing cell can set fire to a whole battery container. We designed a system that spots the failing cell early, cuts a hard short in microseconds, and holds back the heat if a rack still burns.

## 1. Problem analysis and root cause

Grid batteries pack hundreds of cells into each rack at up to 1,500 V DC. A small internal short in one cell turns stored energy into heat. The cell warms slowly at first, then vents flammable gas, then runs away and heats its neighbours.

Three separate weaknesses let this become a large fire:

| Weakness | Why it happens |
|---|---|
| The fault is noticed late | A conventional BMS waits for fixed limits. A cell only 3 °C warmer than its neighbours passes every limit. |
| The current is cut late | A mechanical contactor takes milliseconds to open and can weld shut on a DC arc. |
| The heat spreads | Cutting the current does not stop a cell that is already in runaway. |

## 2. Objectives and scope

Scope: one 26-module LFP rack, 416 cells of 280 Ah in series, about 373 kWh, for a 1,500 V DC system.

| Requirement in the brief | Our design | Basis |
|---|---|---|
| Detect faults early | 112 min median warning before venting | Simulated, 289 unseen shorts |
| Isolate in under 1 ms | 31 µs | Circuit simulation |
| Block rack-to-rack spread for 60 min | 75 mm ceramic fibre keeps the next rack at 102 °C | 1-D heat simulation |
| Round-trip efficiency 88% or more | About 90% | Estimate, below |
| Auxiliary power below 3% | 0.04% for sensing and computing | Estimate, cooling not included |
| Swap one faulty unit | Module is isolated, disconnected and replaced | Design |

**Efficiency estimate.** At 1C, cell resistance (0.104 Ω in total) loses about 2.2% each way. A 2 V breaker drop adds about 0.15%. With an assumed 97% converter each way, the round trip is about 90%. Cooling power depends on the site and must be added.

## 3. Proposed solution

1. **Slow path, AI.** Scores every cell every 10 seconds and warns an operator, who approves isolation and cooling.
2. **Fast path, hardware.** A comparator trips a solid-state breaker at 840 A. It never waits for the AI.
3. **Physical path.** Fire barriers separate the racks.

Each path works if the others fail.

## 4. Methodology

![Circuit diagram](assets/circuit.svg)

```mermaid
flowchart LR
  A[Voltage, temperature, impedance, off-gas] --> B[8 signals per cell]
  B --> C[Autoencoder: how unusual is this?]
  B --> D[Neural network: risk score]
  C --> D
  D -->|3 readings above limit| E[Warn operator]
  E --> F[Isolate and cool]
  F --> G[Swap the module]
```

- Signals compare each cell with the median of its module, so load and weather largely cancel out.
- The autoencoder trains on healthy cells only. The fusion network trains on healthy cells, four harmless disturbances and internal shorts.
- The alarm limit was chosen on 300 validation runs. The 600 test runs were used once the limit was fixed.

## 5. Novelty and feasibility

AI for battery faults is an active research field, and we do not claim to be first. Our contribution is the split: AI gets the job that needs judgement and has minutes to spare, hardware gets the job that has microseconds, and insulation covers the case where both are too late.

The model has under 500 weights. It runs in a web page, so a low-cost edge processor is enough. It uses sensors a BMS already has, plus impedance and off-gas sensing.

## 6. Testing and validation plan

**Done, in simulation**

| 600 unseen six-hour runs | CellSentry | Conventional BMS |
|---|---|---|
| Venting shorts caught | 289 of 289 | 289 of 289 |
| Median warning | 112 min | 45 min |
| Shortest 10% of warnings | 65 min or less | 33 min or less |
| False alarms in 299 runs without a short | 1 | 0 |

**Known limits**

- All data is simulated from typical engineering values. No real battery was tested.
- Both methods caught every short. The gain is warning time.
- One false alarm in 299 module runs is still too many for a site with thousands of modules. This is why the AI warns and a person decides.
- The breaker trips on hard shorts. A series arc, which limits its own current, needs a separate arc detector.
- Sensor lag inside the cell, and gas flow between racks, are not modelled.

**Next steps**

1. Check normal behaviour against public battery ageing data.
2. Test the breaker on a low-voltage bench supply with an EEE mentor.
3. Test abuse conditions only at a certified battery laboratory.
4. Run beside an existing BMS at one site, in monitoring mode only.
