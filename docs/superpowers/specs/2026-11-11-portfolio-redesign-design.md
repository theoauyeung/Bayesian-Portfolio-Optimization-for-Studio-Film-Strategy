# Design: Bayesian Portfolio Optimization — Revised Framing

**Date:** 2026-11-11
**Project:** STAT 425 Final Project — Betting the Slate
**Author:** Theo Auyeung

---

## Context

The original proposal framed the decision layer as Thompson Sampling — a multi-armed bandit algorithm for online exploration/exploitation. This is a mismatch: the analysis is retrospective (fixed historical dataset), so there is no real exploration/exploitation tension. This spec replaces Thompson Sampling with **Bayesian posterior predictive allocation**, a cleaner and more honest framing.

---

## Research Question

> Given a fixed annual budget, what mix of genres, budget tiers, and release seasons should a major film studio greenlight to maximize expected portfolio ROI — and how should that recommendation update as the studio observes actual outcomes year over year?

This is framed as a **Bayesian decision problem under uncertainty**. The studio holds beliefs about ROI per film type encoded in a posterior. Each year it commits capital, observes outcomes, and updates beliefs via Bayesian inference. The optimal slate at any point is the one that maximizes expected portfolio ROI under current beliefs.

---

## Model Structure (unchanged from original proposal)

**Response:** `sqrt(ROI + 1)`, winsorized at 1st/99th percentile. Transformation choice justified in EDA notebook via QQ plots and skewness comparison against raw ROI and `log(ROI + 1)`.

**M1 (baseline):**
```
sqrt_roi_i ~ Normal(mu_i, sigma^2)
mu_i = alpha + beta_genre * X_genre + beta_tier * X_tier + beta_ip * is_franchise
```

**M2 (full):**
```
mu_i = alpha
     + beta_genre  * X_genre       [17 binary genre indicators]
     + beta_tier   * X_tier        [4 budget tier dummies, Micro baseline]
     + beta_ip     * is_franchise
     + beta_season * X_season      [4 season dummies, Summer baseline]
     + beta_decade * X_decade      [2 decade dummies, 1990s baseline]
     + alpha_studio[studio_i]      [partial pooling, 11 studio groups]

alpha_studio[u] ~ Normal(0, sigma_studio)
sigma_studio ~ HalfNormal(0.5)
```

**Priors:** Normal(0, 1) on all fixed effects; HalfNormal(1) on sigma.
**Fit:** NUTS in PyMC.
**Model comparison:** WAIC on M1 vs M2.
**Train/update split:** fit on 1990–2014; hold out 2015–2017 for sequential updates.

---

## Decision Layer: Posterior Predictive Allocation

Replaces Thompson Sampling entirely. Run once per year window.

### Arm definition
Enumerate all (genre, budget tier, release season) combinations present in the training data with ≥ 10 observations. Each arm also carries an IP type fixed at the training-data mode for that combination (or treated as a separate arm dimension if support allows).

### Budget and slate-size constraints
Computed from the training data, not hardcoded:
- **Slate size (N):** median number of films released per studio per year across all major studio-years in the training window.
- **Total budget (B):** median total production budget per studio per year (inflation-adjusted to 2017 USD).

These are computed fresh at each sequential step using only training data up to that year, so they reflect realistic industry norms at the time of the decision.

### Allocation procedure (per year window)
1. Draw S = 2,000 samples from the M2 posterior.
2. For each draw, evaluate `mu` at every arm's covariate values → predicted `sqrt(ROI + 1)` per arm.
3. For each draw, run a greedy knapsack: sort arms by predicted ROI descending, select arms assigning each the midpoint budget of its tier, until N films selected or B exhausted.
4. Aggregate: for each arm, compute its selection frequency across the 2,000 draws. Report the top arms by frequency with median predicted ROI and 90% credible interval.

### Output interpretation
- High frequency + narrow CI → robust recommendation (exploit)
- High frequency + wide CI → potentially high return but uncertain (worth noting)
- Low frequency → not favored under current beliefs

---

## Sequential Update Mechanism

| Step | Training data | Output |
|------|--------------|--------|
| Year 0 (baseline) | 1990–2014 | M2 posterior + Year 1 slate distribution |
| Year 1 update | 1990–2015 | Refitted M2 + Year 2 slate distribution |
| Year 2 update | 1990–2016 | Refitted M2 + Year 3 slate distribution |

At each step, report:
- Posterior summaries of key coefficients (franchise premium, top genre effects, budget tier effects)
- Slate distribution (arm selection frequencies)
- Narrative: which arms gained/lost probability across years and whether this tracks observable industry trends

No comparison against actual studio greenlight decisions — that matching problem is out of scope.

---

## Deliverables

| File | Purpose |
|------|---------|
| `scripts/EDA/eda.ipynb` | EDA + transformation justification (QQ plots, skewness, Shapiro-Wilk) |
| `scripts/modeling/model.py` | Fit M1 and M2, WAIC comparison, save traces |
| `scripts/modeling/allocate.py` | Load trace, enumerate arms, run posterior predictive allocation for all three year windows, save results |
| `proposal_draft.md` | Rewritten to replace Thompson Sampling paragraph with posterior predictive framing |
| Final report | Model writeup, WAIC results, posterior summaries, Year 0/1/2 slate distributions, narrative |

---

## What Changed vs Original Proposal

| Original | Revised |
|----------|---------|
| Thompson Sampling (bandit) | Posterior predictive allocation (decision theory) |
| "Exploration vs exploitation" framing | "Optimal slate under current beliefs" framing |
| 8 films / $400M hardcoded | Data-derived median slate size and budget |
| Arms sampled stochastically per Thompson draw | Arms evaluated per posterior draw, greedy knapsack |
| Framed as online learning | Framed as retrospective Bayesian decision simulation |

The Bayesian hierarchical model (M1, M2), WAIC comparison, train/update split, and three-year sequential arc are **unchanged**.
