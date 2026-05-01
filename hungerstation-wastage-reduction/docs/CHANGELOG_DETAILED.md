# What Changed: v1 → v2.2.1

This is the master rebuild summary. v1 was the original submission. v2.0–v2.1 fixed pipeline and analytics issues; v2.2 closed the case-prompt-fit gaps; **v2.2.1 polishes the package after a final director-cold-read audit.**

---

## v2.2.1 changes (this iteration) — final polish

After re-reading v2.2 cold as a director would, five issues surfaced. Three were material correctness/format issues; two were judgement calls. **Items 1–3 fixed; items 4–5 deferred to Sal's narrative pass.**

### 1. Number formatting now matches Sal's stated preference (no commas)

Every numeric output across the package — exec summary, Q&A, assumptions register, slide blueprint, validation report — had been printed with comma thousand-separators (`SAR 933,669`, `374,875`). This violated the explicit memory preference for numbers without commas. Fixed at the source: all `:,.0f`-style format specs stripped to `:.0f` (and `:,}` → `}`), and any hardcoded literal numbers in narrative text rewritten without separators. ~80 instances across the codebase.

### 2. Three executive-summary tables had empty columns

- **WHAT table:** the "Prevented (aggressive)" column was `–` for every row. Fixed by computing per-lever aggressive-prevented from the residual-flow simulator's aggressive scenario and surfacing it inline. Also replaced the redundant "Mechanism" column with "Description" and combined base/aggressive success rates into a single column. The WHAT table now reads as a complete strategy-and-numbers view in one place.
- **WHEN table:** the "Window" column was `–` for every row while the same week ranges were already inside the Phase column. Dropped.
- **WHO table:** the "Cross-functional partners" column was `–` for every row. Dropped.

### 3. Removed a "Why now" claim that didn't survive a calendar check

v2.2 wrote: *"the 9-month timeline is exactly the window in which the first three levers can be built and tested before peak-season pressure (Ramadan / Hajj) compounds the cost."* But Ramadan and Hajj fall *within* most plausible 9-month windows starting now, not after them. Replaced with a defensible claim about fiscal-cycle alignment plus Phase 5 covering seasonality validation explicitly.

### 4-5. Deferred to Sal's narrative pass

- **(4) Confident-vs-defensive framing of the "ask".** Current text reads *"41% at base, with a path to 50% at aggressive."* Confident reframe would be *"committing to 50% via the aggressive efficacy path; 41% as the floor."* Same numbers, opposite confidence level. Sal's call which fits his style.
- **(5) Promote the cash-payment 3.4× finding from diagnostics into the WHY block.** Currently mentioned as a bullet in WHY plus repeated in diagnostics; could be a standalone visual block in WHY with the 22.5%/75.9% cohort numbers as a mini-table. Best done live in the deck.

### 6. Q&A consistency fixes

- Q6 "9-month commitment ~40%" → "41%" (matches actual base-case calculation)
- Q9 reconciled: L1 pilot launches Wk 5 (start of Phase 2), gate at Wk 10, full results by Wk 12 — matches the roadmap exactly
- Slide 9 key_message updated to "L1 pilot launches Wk 5"
- Assumptions register sensitivity rows updated to use 41% base case (was "~40%")

---

## v2.2 changes (prior iteration) — case-prompt fit

### a. Path-to-50% defensible (added L0 lever)

**v2.0–v2.1 problem:** the four-lever portfolio (L1–L4) topped out at ~24% base and ~42% aggressive. The submission was honest about the gap to 50% — but a director reading it would ask: *where is the strategy that hits 50%?*

**v2.2 fix:** added **L0 — Address & contact validation at checkout**. This is the highest-leverage prevention in the data because three of the top-five failure reasons (`customer_unreachable_via_phone` 30.5%, `customer_location_outside_serving_area` 9.0%, `customer_restricted_area` 0.8%) are upstream data-quality problems detectable *before* an order is placed. L0 *eliminates* failures rather than catching them — a customer with an unverifiable phone or out-of-area address cannot place the order. Once gating works (90% success rate), prevention is structural.

**Final portfolio totals (residual-flow simulator):**

| Scenario | Total reduction | Monthly prevented | Annual prevented |
|---|---|---|---|
| Conservative | **29%** | SAR 275088 | SAR 3301051 |
| **Base (literature mid-range)** | **41%** | **SAR 382970** | **SAR 4595639** |
| **Aggressive (best-in-class)** | **50%** | **SAR 469858** | **SAR 5638296** |

### b. Residual-flow simulator (avoids L0/L1 double-counting)

L0 and L1 both address `customer_unreachable_via_phone`. A naive sum would double-count. Solution: each `Lever` declares `reason_catch_fractions` (per-reason fraction of the *current residual pool* it can catch) and a `sequence_order`. Levers are applied upstream-to-downstream, each operating on what's left after upstream levers. Total prevention per reason is bounded by 100% by construction. See `simulate_portfolio()` in `src/main.py`.

### c. Executive summary restructured around Why · What · Who · When

Mirrors the case prompt's structure exactly. Top-level sections in order: Strategic answer → What we are NOT doing → WHY → WHAT → WHO → WHEN → The ask.

### d. Assumptions register added

Single page, 12 assumptions, three columns: *What we assumed · Basis · If wrong, what changes*. Sorted by sensitivity. Top three for director challenge: `picked_up` semantics, cash-loss model, intervention success rates.

### e. Director Q&A expanded

New Q6b (*Why is L0 the highest-leverage lever?*), new Q11 risk on L0 conversion friction, updated Q9 (L0 + L1 timing), updated Q12.

### f. Slide blueprint and roadmap updated for 5-lever portfolio

Slide 1 opens with the five choices; Slide 4 highlights the 3.4× cash-payment over-index; Slide 5 is the Five-Lever Portfolio with L0 prominent. Phase 2 spans Wk 5-12 (was 5-10) including both L0 build and L1 pilot.

---

## v2.0 → v2.1 (kept from prior iteration)

- **Date locale flip detection:** Excel had stored 145k rows as `datetime` with the day stuck at 7 because of a DD/MM → MM/DD locale flip. The parser now detects this empirically and flips back automatically.
- **Period correctly identified as 1 month (July 2023):** 99.8% of rows in July, 0.2% on 30/06/2023. All cash figures are observed monthly numbers, not extrapolations.
- **Cash loss = order value:** loss/order ratio = 1.00 (was 1.53 in v1). Avg cash loss per wasted = SAR 73.64 = avg order value of wasted, exactly. Sensitivity range SAR 793K – SAR 1104K monthly.
- **Cohort comparison added:** 4-way A/B/C/D split surfaces the 3.4× cash-payment over-index for wastage and the 2.3× value-band over-index — the strongest single signals in the data.

---

## v1 → v2.0 (the original audit fixes)

| Audit issue | v1 status | v2 status |
|---|---|---|
| Pipeline runs end-to-end | Crashed (sparse/dense incompatibility) | Runs cleanly; full log written |
| Target leakage via `root_cause` | Present (ROC-AUC 0.977 was leakage) | Removed; honest CV-5 ROC-AUC 0.786 |
| `picked_up` validated | Not tested | Tested; 50/50 anomaly disclosed; strategy still works because levers are sized off reason Pareto |
| Date parsing | Mixed-type corruption | Type-split parsing with locale-flip detection |
| Lookup-table contamination | Carried silently | Dropped on ingest, logged |
| Loss model | Inflated 37% (153% loss/order ratio) | Conditional + scenario-bounded; ratio = 1.00 in base |
| Roadmap percentages | Aspirational (10/25/50%) | Tied to lever-level Pareto sizing via residual-flow simulator |
| 50% target framing | Implied operational | Honest gap closed via L0 (aggressive scenario hits 50%) |
| Repeat-offender lists | Missing | Customer top-200 exported |

---

## Final accountability table — v2.2.1 portfolio

| Lever | Mechanism | Addressable | Base success | Prevented (base) | Prevented (aggressive) | Owner |
|---|---|---|---|---|---|---|
| **L0** | Address & contact validation at checkout | 26.3% | 90% | **23.7%** (SAR 220972/mo) | 25.0% | CX Product + Data Engineering |
| **L1** | Risk-scored confirmation at order placement | 42.1% | 30% | **12.6%** (SAR 118006/mo) | 18.7% | CX Product + Live Ops |
| **L2** | COD pre-auth + threshold gating | 4.9% | 35% | **1.7%** (SAR 16174/mo) | 2.2% | Payments Product + Risk |
| **L3** | Vendor compensation redesign (cost-share) | 2.1% | 50% | **1.1%** (SAR 9920/mo) | 1.4% | Commercial + Vendor Ops |
| **L4** | Risk-scored dispatch + fraud | 7.7% | 25% | **1.9%** (SAR 17898/mo) | 3.0% | Logistics Optimization + T&S |
| **TOTAL** | — | — | — | **41%** (SAR 4.6M/yr) | **50%** (SAR 5.6M/yr) | Director Logistics Optimization |

---

## What's deferred to Sal's deck/narrative pass

1. **Strategic-choices opening of the deck.** Slide 1 is structured for it (the five choices precede the numbers in the speaker notes), but the actual narrative is a delivery thing.
2. **Customer-segment strategy off the cash-payment finding.** Slide 4 is structured for it (cohort numbers + repeat-offender CSV exported), but the segmentation table is best built live.
3. **Confident-vs-defensive framing of the ask.** Currently measured ("41% with a path to 50%"); a confident alternative ("committing to 50% via the aggressive path; 41% as the floor") is Sal's call.
4. **Cash-payment 3.4× finding promoted to a standalone visual in WHY.** Currently a bullet in WHY plus a diagnostics line; could be a mini-table block.

All four are mentioned in the slide blueprint speaker notes so they're not lost.


---
