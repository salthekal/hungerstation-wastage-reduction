# Methodology — Residual-Flow Lever Simulator

The five-lever portfolio is sized via a residual-flow simulator that prevents
the L0/L1 double-counting problem inherent to flat addressable-share sums.

## The double-counting problem

L0 (Reliability-Gated Checkout) and L1 (Channel-Switched Reach Stack) both
address `customer_unreachable_via_phone` (30.5% of cash loss). A naïve sum
would count the same loss twice:

```
L0 catch on this reason  : 40% of pool
L1 catch on this reason  : 70% of pool

Naïve sum                : 110% (impossible)
```

The simulator handles this by treating each lever as operating on the
*residual* pool not yet prevented by upstream levers.

## The simulator

For each reason `r`, we maintain a residual fraction `R[r]` initialised to
`1.0`. Levers are applied in `sequence_order` (L0 → L4). For each lever `L`
and each reason `r` it addresses:

```
caught          = R[r] × catch_fraction[L][r]
prevented       = caught × success_rate[L]
contribution    = prevented × cash_share[r]      # SAR-weighted
R[r]            = R[r] − prevented               # update residual
```

The lever's total prevented share is the sum of `contribution` across reasons.
Total prevention per reason is bounded by 100% by construction, because
`R[r]` cannot go below 0.

## Why sequence_order matters

Putting L0 (broadest catch, highest gating efficacy) first means L1 only
operates on what L0 missed. If L1 catches 70% of `customer_unreachable_via_phone`
*after* L0 has already eliminated 40% × 0.85 = 34%, L1's effective catch on
the original pool is `(1 − 0.34) × 0.70 = 46%`, not 70%.

This is correct accounting and prevents the "we'll just add L0 on top" double-
counting trap.

## Three scenarios

The simulator runs under three intervention-success scenarios:

| Scenario     | Multiplier | Interpretation                          |
|--------------|------------|-----------------------------------------|
| Conservative | 0.7×       | Below literature mid-range              |
| Base         | 1.0×       | Literature mid-range (committed)        |
| Aggressive   | use `success_rate_aggressive` | Best-in-class delivery-platform |

Output:

```
Conservative:  37%  reduction · SAR 4.1M / yr
Base case:     50%  reduction · SAR 5.6M / yr  ← committed
Aggressive:    58%  reduction · SAR 6.5M / yr  ← upside
```

## Loss model (three scenarios, separate from intervention scenarios)

Cash loss per wasted order is modelled under three scenarios:

| Scenario     | Components                                     | Loss/Order |
|--------------|------------------------------------------------|-----------|
| Conservative | 85% × order value                              | ~0.85     |
| Base         | order value                                    | 1.00      |
| Aggressive   | order value + rider 12 SAR + support 1.5 SAR + 5% credit (conditional) | ~1.10 |

Avg cash loss per wasted order in the base scenario is **SAR 73.64**, which
exactly matches the average order value of wasted orders in the dataset
(loss-to-order-value ratio = 1.00). Lost commission is reported separately
as opportunity cost, never added to cash.

## Why this beats v1's loss model

v1 bolted vendor compensation, lost commission, customer credit, AND support
cost onto every wasted order, producing a 153% loss-to-order-value ratio —
i.e. claiming HungerStation loses MORE than the order is worth on every
failure. v2 uses conditional components by reason and scenario-bounds the
range, keeping the base case data-aligned at 1.00.

## Reproducibility

All scenarios deterministic given the same input workbook:

- `numpy.random.seed(42)`
- `sklearn.model_selection.StratifiedKFold(random_state=42)`
- `HistGradientBoostingClassifier(random_state=42)`

Run `python src/main.py` twice and `outputs/tables/path_to_50_scenarios.csv`
will be byte-identical.
