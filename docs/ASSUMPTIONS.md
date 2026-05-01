# Assumptions

The pipeline writes a 12-row assumption register to
`outputs/assumptions_register.md` after each run. That document is the single
source of truth — this file is a quick pointer.

## Top-three assumptions a director should challenge

These are the ones that materially move the answer if wrong:

### 1. `picked_up` field semantics

**Assumed:** `picked_up == 1` means the rider has the food and is en route to
the customer (per case prompt).

**Disclosed anomaly:** within failed orders, `picked_up == 1` is 50.7% — a
coin-flip rate, suggesting the field may not behave as case-prompt implies.

**If wrong:** the wastage definition shifts, but lever sizing is robust
because levers are sized off the failure-reason Pareto, not `picked_up`.

### 2. Cash loss = order value (avg SAR 73.64)

**Assumed:** vendor + rider compensation combined ≈ what the customer would
have paid (case prompt: "pays vendor and rider, collects no revenue").

**Basis:** loss/order ratio = 1.00, exactly matches data.

**If wrong:** at 70% cash exposure, monthly loss is SAR 793K (-15%);
at 110%, SAR 1.04M (+11%). Lever percentages unchanged.

### 3. Intervention success rates

**Assumed:**
- L0: 85% / 92% (gating mechanism)
- L1: 50% / 65% (channel-switched reach)
- L2: 40% / 55% (deposit + cancel window combined)
- L3: 55% / 70% (receipt-match + ops pause combined)
- L4: 30% / 45% (risk-scored dispatch + fraud)

**Basis:** delivery-platform A/B literature mid-range.

**If wrong:** if success rates land 30% below base, portfolio drops from 50%
to ~35%. The Wk-10 pilot gate is sized to detect this with 5pp MDE at 80%
power.

## The full register

Run the pipeline; open `outputs/assumptions_register.md`. 12 rows, sorted by
sensitivity, three columns: *Assumption · Basis · If wrong*.
