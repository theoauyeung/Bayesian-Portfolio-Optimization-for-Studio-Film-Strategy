# Optimizing Film Portfolios Under Uncertainty
## A Bayesian Approach to Studio Budget Allocation

**STAT 425 - Rice University - Fall 2026**  
**Theo Auyeung**

---

## Research Question

How can Bayesian modeling of historical movie performance be used to identify an **optimal allocation** of a film studio's production budget across genres and budget levels, **accounting for uncertainty** in expected financial returns?

This question has three objectives:

1. Identify which movie characteristics (genre, budget, franchise status, season, studio identity) are associated with financial performance.
2. Estimate the *expected returns and uncertainty* for different types of movies via a hierarchical Bayesian regression.
3. Determine how a studio should allocate a fixed budget to maximize expected portfolio profit -- and whether imposing diversification constraints improves realized outcomes.

---

## Project Architecture

```
Stage 1          Stage 2           Stage 3          Stage 4           Stage 5
Historical   ->  Bayesian      ->  Posterior    ->  Portfolio     ->  Strategy
Movie Data       Regression        Simulation       Optimization      Evaluation

budget,          M1 / M2 / M3      2,000            exact integer     4 strategies
revenue,         LOO comparison    posterior         knapsack          vs holdout
genre, studio                      predictive        per draw          2013-2017
                                   draws
```

**Additional components:**
- Arm diagnostics: franchise composition decomposition and diversification sensitivity analysis.
- Diversification backtest: constrained knapsack under genre caps, backtested on holdout.
- Bayesian updating: importance sampling update from Year 1 observations to Year 2 greenlight.
- Studio-conditioned backtesting: feasibility-constrained allocation per studio.

---

## Dataset

**Source:** The Movies Dataset (Kaggle: `rounakbanik/the-movies-dataset`).  
**Working dataset:** English-language major-studio releases 1990--2017 with valid budget and revenue, vote count >= 50, and budget >= $50K -- approximately 1,968 training films across 10 studio groups. The 1990 cutoff removes a structural break visible in pre-1990 data.

**Train / test split:** Model fit on **1990--2012**; holdout for backtesting is **2013--2017**.

| Variable | Role | Notes |
|---|---|---|
| log(Revenue) | Response | Inflation-adjusted to 2017 USD |
| log(Budget) | Continuous predictor | Key budget-scaling covariate |
| Primary genre | 7 categories | Assigned via hierarchy (see below) |
| Budget tier | 3 levels | Low <$40M, Mid $40-120M, High >$120M |
| Franchise / IP | Binary | Sequel or belongs_to_collection |
| Release season | 4 levels | Summer, Awards, Spring, Dump |
| Studio group | 10 groups | Partial pooling via random effects |
| Release year | Continuous | Linear time trend |

### Primary Genre Assignment

The raw dataset contains 17 overlapping binary genre indicators. Each film is assigned a single primary genre using a priority hierarchy -- a film receives the first genre in this list for which any indicator flag is active:

```
Animation/Family -> Horror -> Sci-Fi/Fantasy -> Action/Adventure -> Comedy -> Drama/Thriller -> Other
```

Films matching none of the above are assigned "Other."

**Key taxonomy note:** The first tier of this hierarchy maps both `genre_animation=1` **and** `genre_family=1` to the category labeled "Animation." This follows a common IMDb-genre convention where family-oriented content clusters with animated features, but it means the "Animation" arm is a composite of:
- True animated films (Pixar, DreamWorks, Disney animated features): ~46% of the category (135/291 films)
- Live-action family films (Home Alone, Beverly Hills Chihuahua, The Santa Clause, etc.): ~54% of the category (156/291 films)

When family-only films are reclassified to their true primary genre, they re-land as: Sci-Fi/Fantasy (79), Comedy (47), Action/Adventure (24), Drama/Thriller (5), Horror (1). This mixing is most pronounced in the Low-budget tier, where 79% of "Animation|Low" films (52/66) are live-action family productions with no animation. The Low-budget tier representative budget ($20M) is not representative of major studio animated features, which belong to the Mid or High tier. See the **Genre Taxonomy and Arm Exclusion** section for how this is handled in optimization.

**Limitation:** Films with two or more active genre flags receive exactly one primary genre label; secondary genre information is discarded for regression dummy variables. Genre coefficients in M1 and M2 therefore reflect mixed-genre populations rather than pure genre effects.

**Scope note:** Box-office gross is a proxy for financial performance. It excludes marketing spend, exhibitor share, and home video revenue. Results should be interpreted as estimated gross revenue relative to production budget, not studio profitability.

---

## Bayesian Model

### Response Variable

We model log(Revenue_i) directly, inducing a lognormal model for revenue on the original dollar scale. All financial quantities are computed by back-transforming posterior predictive draws:

```
Profit_i = exp(log_Revenue_hat_i) - Budget_i
```

This correctly propagates lognormal uncertainty before subtracting cost. The lognormal mean correction is applied explicitly:

```
E[exp(X)] = exp(mu + sigma^2 / 2)
```

We do not exponentiate the posterior mean and call it expected revenue -- that ignores Jensen's inequality.

### Model Specifications

All three models share:

```
log(Revenue_i) ~ Normal(mu_i, sigma^2)
```

**M1 (baseline):**
```
mu_i = alpha + beta_budget * log(Budget_i) + X_genre_i @ beta_genre
```

**M2 (full model):**
```
mu_i = alpha
     + beta_budget * log(Budget_i)
     + X_genre_i  @ beta_genre
     + X_season_i @ beta_season
     + beta_ip * is_franchise_i
     + beta_year * year_scaled_i        # year_scaled = (year - 1990) / 10
     + alpha_studio[i]                  # non-centered: z_j * tau
```

**M3 (genre x budget interaction):**
```
genre_budget_slope_i = beta_budget + X_genre_i @ beta_budget_genre

mu_i = alpha
     + genre_budget_slope_i * log(Budget_i)   # genre-specific elasticity
     + X_genre_i  @ beta_genre
     + X_season_i @ beta_season
     + beta_ip * is_franchise_i
     + beta_year * year_scaled_i
     + alpha_studio[i]
```

M3 adds `beta_budget_genre` (shape: n_genres) -- genre-specific deviations from the global budget elasticity, testing whether some genres scale better with investment than others.

**Note on M3 interpretation:** `beta_budget_genre[g]` is a **budget elasticity** in log-log space: it measures the percentage change in expected revenue associated with a 1% increase in budget for genre g. All estimated elasticities are below 1, meaning revenue grows less than proportionally with budget. Doubling investment in Sci-Fi/Fantasy corresponds to approximately 2^0.918 = 1.89x the revenue, not 2x.

### Priors

Normal(0, 1) on all fixed effects; HalfNormal(1) on sigma; HalfNormal(0.5) on tau; Normal(0, 0.5) on `beta_budget_genre`. The Normal(0,1) intercept prior is weakly informative on the log-revenue scale -- the data has large N and the likelihood dominates. Fit via NUTS in PyMC: 1,000 draws, 1,500 tuning steps, 4 chains, `target_accept = 0.92`.

**Genre identification:** The genre dummy matrix drops the "Other" category as the reference level. The intercept captures the baseline level for "Other" genre films with Summer release, original IP, and average studio effects.

### Why Hierarchical Modeling?

Studio sample sizes vary substantially. Rather than estimating independent studio effects, partial pooling allows smaller studios to borrow strength from the overall distribution of studio effects, preventing extreme estimates from data-sparse studios.

---

## Model Comparison Results

### LOO: M1 vs M2

PSIS-LOO estimates held-out predictive accuracy via importance reweighting -- no N separate refits needed. All per-film Pareto-k diagnostics < 0.7 passed.

**Result:** M2 gains approximately +120 ELPD over M1 (~8 sigma above chance). Franchise status, release season, studio identity, and year trend are real out-of-sample predictors.

### LOO: M2 vs M3

| Model | ELPD | Delta |
|---|---|---|
| M3 (genre x budget interaction) | -2760 | -- |
| M2 (full model) | -2770 | -9.0 (se=3.6) |

M3 beats M2 by +8.5 ELPD (the probability that M3 predicts held-out films better is 0.99 under the LOO comparison). The genre-specific budget interaction is a real predictive signal. **M3 is the primary model for all downstream optimization and backtesting.**

### MCMC Diagnostics (M3)

All parameters pass: R-hat < 1.01 and ESS > 400. M3 inherits these diagnostics; M2 results are identical.

---

## Posterior Results

### M3 Global Coefficients

| Parameter | Mean | 94% HDI |
|---|---|---|
| log(Budget) elasticity | +0.813 | [0.765, 0.858] |
| Franchise vs Original | +0.183 | [0.100, 0.265] |
| Year trend (per decade) | +0.062 | [0.015, 0.108] |
| Residual SD (sigma) | ~0.85 | -- |
| Studio RE scale (tau) | ~0.19 | -- |

The franchise coefficient (+0.183 in M2, approximately +0.183 on the log-revenue scale) corresponds to a ~20% revenue premium for franchise/sequel films over original IP. This is a robust, well-identified signal: P(beta_ip > 0 | data) > 0.999.

### M3 Genre Effects vs Drama/Thriller Baseline

**Key finding:** All genre intercept credible intervals cross zero. The data do not strongly distinguish genre-level revenue premia after controlling for budget. The allocation story is not primarily about genre intercepts -- it is about budget elasticity (how revenue scales with investment).

| Genre | Mean | 94% HDI |
|---|---|---|
| Animation/Family | +0.010 | [-0.567, +0.593] |
| Sci-Fi/Fantasy | +0.080 | [-0.420, +0.580] |
| Action/Adventure | -0.015 | [-0.420, +0.395] |
| Comedy | -0.090 | [-0.550, +0.390] |
| Horror | -0.185 | [-0.700, +0.350] |

### M3 Genre-Specific Budget Elasticities (Primary Finding)

The M3 interaction resolves the allocation story: genres differ in **how much revenue scales with budget**, even when their intercepts are indistinguishable. The budget elasticity epsilon_g is the percentage change in expected revenue for a 1% increase in budget within genre g.

| Genre | Elasticity | 94% HDI |
|---|---|---|
| Sci-Fi/Fantasy | **0.918** | [0.821, 1.012] |
| Action/Adventure | 0.885 | [0.798, 0.975] |
| Animation/Family | 0.854 | [0.759, 0.947] |
| Drama/Thriller | 0.763 | [0.684, 0.844] |
| Horror | 0.761 | [0.665, 0.856] |
| Comedy | **0.752** | [0.672, 0.833] |

**Pairwise posterior probabilities (from M3 draws):**

| Comparison | P(A > B | data) |
|---|---|
| P(eps_Sci-Fi > eps_Comedy) | **0.998** |
| P(eps_Sci-Fi > eps_Drama) | **0.997** |
| P(eps_Animation > eps_Comedy) | **0.954** |
| P(eps_Animation > eps_Drama) | **0.932** |
| P(eps_Action > eps_Comedy) | **0.986** |
| P(eps_Sci-Fi > eps_Animation) | 0.844 |
| P(eps_Animation > eps_Horror) | 0.918 |

**Practical implication:** A 1% increase in budget is expected to produce approximately 0.918% higher revenue in Sci-Fi/Fantasy vs 0.752% in Comedy. Doubling a $70M Comedy budget to $140M yields approximately 2^0.752 = 1.68x the revenue; the same doubling in Sci-Fi/Fantasy yields approximately 2^0.918 = 1.89x. These elasticity differences compound at the portfolio scale.

### Season Effects (vs Summer baseline)

Awards season shows positive effects for most genres; Dump season is penalized. The frontier result that Animation/Awards arms dominate the optimal portfolio reflects a combination of the Awards season premium and the franchise composition of that arm.

---

## Portfolio Optimization

### Investment Arms

Each **arm** is a (primary genre, budget tier, release season) combination with >= 10 historical films. This yields **62 arms** prior to any exclusions. After applying the Animation|Low exclusion (see below), **58 arms** remain feasible for allocation.

Portfolio constraints are data-derived from median values across studio-years in the training data:
- **n_films = 9** films per annual slate
- **total_budget = $607M**

The defensibility of these constraints is confirmed empirically: across all 10 studio groups and all years 1990--2012, the median annual output is 9 films per studio and the median total production budget is $607M (inflation-adjusted). The recommended slate is thus calibrated to what an average major studio actually produces, not an artificial benchmark.

### Genre Taxonomy and Arm Exclusion

Before optimization, we investigate the data support behind each arm. As described above, the "Animation/Family" category conflates true animated films with live-action family content. The **Animation|Low** arms (four arms across seasons) are especially problematic:

- Animation|Low contains 66 training films in total.
- Of these, **52 (79%) have `genre_animation = 0`** -- they are live-action family productions (examples: Drive Me Crazy, Crossroads, Soul Surfer, The Mighty Ducks, Air Bud).
- The remaining 14 films with `genre_animation = 1` include direct-to-video animated titles and theatrical shorts, not major studio animated features.
- The representative budget for Animation|Low is $20M -- inconsistent with studio animated feature economics (Pixar, DreamWorks, and Disney Animation typically require $70M-$180M production budgets).

**Decision:** Animation|Low arms are excluded from the feasible arm set. This is equivalent to a business constraint: a major studio greenlighting what it calls an "animated feature" cannot do so at a $20M representative budget. The exclusion affects four arms (Animation|Low|Awards, Animation|Low|Summer, Animation|Low|Spring, Animation|Low|Dump). The remaining 58 arms include Animation|Mid ($70M) and Animation|High ($180M), which are representative of actual studio animated features.

**What changes:** With Animation|Low excluded, the optimizer can no longer exploit the high franchise rate (60%) of that arm at low cost ($20M each). The remaining Animation arms (Mid and High) have lower franchise rates but higher, more realistic budgets.

The impact of this taxonomy choice on model coefficients and portfolio recommendations is quantified in the **Genre Classification Sensitivity Analysis** section below.

### Optimization Objective

```
maximize   sum_j  x_j * Pi_j
subject to sum_j  x_j * B_j  <= 607M
           sum_j  x_j         = 9
           x_j in {0, 1, 2, ...}
```

Where `Pi_j` is the posterior mean expected profit for arm j (in millions), and `B_j` is the representative budget for arm j's tier.

For the **diversification analysis**, the constraint set is augmented:

```
sum_{j: genre(j)=g} x_j  <= cap    for all genres g
```

where `cap` is swept over {unconstrained, 4, 3} to trace the diversification frontier.

### Exact Integer Solver

The greedy heuristic (sort by profit-per-dollar, fill greedily) does not in general maximize total profit under a film-count equality constraint. We use **exact integer optimization** instead.

Since all arm costs come from three distinct budget tiers (Low=$20M, Mid=$70M, High=$180M), the problem reduces to enumerating all valid (n_Low, n_Mid, n_High) triples with n_Low + n_Mid + n_High = 9 and 20*n_Low + 70*n_Mid + 180*n_High <= 607. Within each tier, the optimal policy allocates all n_tier films to the highest-scoring arm in that tier (since equal-cost arms maximize total profit by concentrating on the best arm). There are approximately 18 valid triples -- the full enumeration is O(n_films^2) and runs in microseconds per draw.

**Two distinct questions addressed:**

1. **Bayesian decision rule:** Optimize over the posterior mean profit per arm -- produces one recommended slate.
2. **Decision stability:** Optimize separately for each of S=2,000 posterior draws -- arm selection frequencies show robustness across parameter uncertainty.

### Unconstrained Bayesian Optimal Portfolio

The posterior mean optimizer selects the following unconstrained portfolio (58-arm feasible set):

| Arm | Count | Budget | Expected Profit |
|---|---|---|---|
| Animation/Family\|Mid\|Awards | 2 | $70M × 2 = $140M | Highest Animation arm |
| Animation/Family\|High\|Summer | 2 | $180M × 2 = $360M | Second Animation arm |
| Horror\|Low\|Awards | 5 | $20M × 5 = $100M | Low-cost, high-franchise |
| **Total** | **9** | **$600M** | **$1,619M expected** |

This unconstrained portfolio **concentrates in two genres** (Animation/Family and Horror). The optimizer is exploiting two simultaneous signals:

1. **Horror|Low|Awards** is cost-efficient: $20M per film, Awards season premium, franchise rate ~60%. Five Horror films consume only $100M of budget while contributing substantial expected profit.
2. **Animation/Family|Mid and High** have the highest expected profit per arm due to high franchise rates in the Mid and High tiers (40-65%) combined with large revenue from high-budget animated features.

### Why Does the Optimizer Favor These Genres?

**Franchise composition decomposition** (from arm diagnostics):

The model's franchise coefficient is +0.183 on the log-revenue scale (~20% revenue premium). Different arms have very different historical franchise rates:

| Arm | Franchise Rate | Franchise Contribution to mu | Expected Profit |
|---|---|---|---|
| Animation\|High\|Summer | 64% | +0.117 | Highest |
| Horror\|Low\|Awards | 60% | +0.110 | Very high per-dollar |
| Animation\|Mid\|Awards | 42% | +0.077 | High |
| Sci-Fi/Fantasy\|High\|Spring | 30% | +0.055 | Moderate |
| Comedy\|Low\|Awards | 32% | +0.059 | Lower per-dollar |

**Key insight:** The optimizer favors Animation|High and Horror|Low not primarily because of budget elasticity alone, but because these arms have the highest historical franchise rates. Under franchise=0 (equalizing franchise prevalence across all arms), Animation is still competitive in the High tier but the Horror|Low advantage shrinks, and the gap between Animation and other genres narrows substantially.

This means the unconstrained recommendation reflects two things: (1) the genuine M3 signal that high-elasticity genres scale better with investment, and (2) the franchise composition of the training data for specific arms, which the model correctly captures but which may not be fully generalizable (franchise concentration in a few genres could mean the model is partly identifying historical franchise waves rather than permanent structural advantages).

### Risk-Adjusted Objective

```
U(P) = E[Pi_P] - lambda * SD[Pi_P]
```

where portfolio profit draws use **shared** posterior parameter draws across arms, correctly capturing the dependence induced by shared genre, studio, and time-trend parameters.

**lambda sweep results (posterior mean optimization):**

| lambda | Expected Profit | Std | Sharpe | Top Arm |
|---|---|---|---|---|
| 0.0 | $1,619M | $192M | 8.41 | Horror\|Low\|Awards |
| 0.5 | $1,619M | $192M | 8.41 | Horror\|Low\|Awards |
| 1.0 | $1,619M | $192M | 8.41 | Horror\|Low\|Awards |
| 2.0 | $1,606M | $190M | 8.43 | Comedy\|Low\|Awards |
| 5.0 | $1,528M | $192M | 7.96 | Animation\|Mid\|Awards |

**Finding:** The frontier is nearly flat across lambda values. The recommended slate barely changes from lambda=0 to lambda=2 -- Animation and Horror arms dominate on **both** mean and variance within the posterior mean objective. Only at lambda=5 does the composition shift toward more conservative arms. This confirms the robustness of the high-elasticity recommendation at the cost of acknowledging that the frontier is computed under posterior mean uncertainty, not backtest uncertainty.

---

## Diversification Sensitivity Analysis

### Motivation

The unconstrained optimizer selects only 2 genres (Animation/Family and Horror). This is strategically concentrated -- a studio whose full year slate is Animation + Horror faces systematic downside if audience tastes shift or a franchise fails. We test whether imposing a maximum-per-genre constraint meaningfully sacrifices expected profit while producing a more diversified portfolio.

### Methodology

The diversification analysis uses the same 58-arm feasible set, the same studio (Warner Bros.), and the same constraints (9 films, $607M budget). For each genre cap in {unconstrained, 4, 3}, we:

1. Solve the constrained integer knapsack (same exact solver, greedy descent within tiers).
2. Report expected profit from the posterior mean optimizer.
3. Backtest the resulting fixed slate on the 2013--2017 holdout (500 Monte Carlo simulations), drawing actual films from matching arm cells each simulation.

**Note:** caps of 6 and 5 are non-binding (the unconstrained optimizer picks at most 5 Horror and 4 Animation, never exceeding 5 in any genre), so the meaningful constraints begin at cap=4.

### Diversification Frontier Results

| Cap | Portfolio | Genres | E[Profit] | Realized Holdout | Std | Sharpe | Expected Loss vs Unconstrained |
|---|---|---|---|---|---|---|---|
| Unconstrained | 2×Anim/Mid + 2×Anim/High + 5×Horror/Low | 2 | $1,619M | **$1,530M** | $415M | 3.69 | -- |
| Max 4/genre | 4×Anim + 4×Horror + 1×Comedy | 3 | $1,616M | $1,515M | $455M | 3.33 | -$2.7M |
| **Max 3/genre** | **2×Anim/Mid + 1×Anim/High + 3×Horror + 1×SF/High + 2×Comedy** | **4** | **$1,603M** | **$1,576M** | $530M | 3.0 | **-$16M (-1%)** |

**Cap=3 practical portfolio composition:**

| Arm | Count | Budget |
|---|---|---|
| Animation/Family\|Mid\|Awards | 2 | $140M |
| Animation/Family\|High\|Summer | 1 | $180M |
| Horror\|Low\|Awards | 3 | $60M |
| Sci-Fi/Fantasy\|High\|Spring | 1 | $180M |
| Comedy\|Low\|Awards | 2 | $40M |
| **Total** | **9** | **$600M** |

### Interpretation

The cap=3 constraint sacrifices only **$16M (~1%) of expected profit** while expanding from 2 genres to 4 genres. Critically, the cap=3 portfolio achieves **$46M higher realized profit** in the 2013--2017 holdout ($1,576M vs $1,530M), despite having lower model-expected profit.

This is consistent with a regime mismatch: the unconstrained portfolio overweights the franchise composition of the 1990--2012 training data. The genre-franchise interaction that drives the high Animation/Horror expected profit does not fully generalize to the 2013--2017 holdout. The diversified cap=3 portfolio is more robust to this composition drift.

**Sharpe trade-off:** The cap=3 portfolio has a lower Sharpe ratio (3.0 vs 3.69 unconstrained). The higher realized profit comes with higher volatility ($530M SD vs $415M SD) -- the Sci-Fi/Fantasy|High and Animation|High arms individually have wide revenue distributions. This is a genuine trade-off, not a free lunch.

**Recommendation framing:**
> The unconstrained Bayesian optimizer identifies the historically highest-returning film categories as the benchmark allocation ($1,619M expected profit). Imposing a maximum of 3 films per genre sacrifices approximately 1% of expected profit while producing a 4-genre diversified portfolio. The diversified portfolio achieves $46M more realized profit in the historical holdout, though with a lower Sharpe ratio (3.0 vs 3.69). We do not assert that cap=3 is universally optimal -- one holdout period does not establish that diversification consistently outperforms concentration. Rather, we present the cap=3 portfolio as a practical recommendation for a risk-conscious studio: it trades a small expected-profit concession for a substantially more defensible annual slate.

---

## Genre Classification Sensitivity Analysis

### Motivation

The genre hierarchy is a **model specification choice**, not just a data-cleaning step. It determines which films populate each genre's regression dummy, which films anchor each arm in the optimizer, and which budget elasticities are estimated. Two aspects of the baseline hierarchy warrant systematic testing:

1. **Animation/Family conflation:** `genre_family=1` maps to "Animation," placing 156 live-action family films into the Animation bucket. This may inflate Animation's franchise rate and distort arm-level predictions.
2. **Sci-Fi/Fantasy vs Action/Adventure ordering:** With Sci-Fi before Action in the hierarchy, 241 dual-genre blockbusters (e.g., films flagged as both sci-fi and action) are classified as Sci-Fi/Fantasy. This likely inflates Sci-Fi/Fantasy's budget elasticity by mixing in action-driven blockbusters.

### Specifications Tested

| Spec | Animation definition | Sci-Fi vs Action priority |
|---|---|---|
| Baseline | `genre_animation=1` OR `genre_family=1` | Sci-Fi/Fantasy first |
| Spec A | `genre_animation=1` only | Sci-Fi/Fantasy first |
| Spec B | `genre_animation=1` only | Action/Adventure first |

### Reclassification Results (Training data, 1990--2012)

- **348 films** change primary genre between baseline and at least one spec.
- Baseline "Animation" (291 films): 135 true animated, 156 family-only. The 156 family-only films re-land as Sci-Fi/Fantasy (79), Comedy (47), Action/Adventure (24), Drama/Thriller (5), Horror (1) under Spec A.
- Spec A → Spec B: **241 Sci-Fi/Fantasy films** flip to Action/Adventure (the blockbusters that were dual-flagged action+sci-fi).

Under Spec B, Sci-Fi/Fantasy shrinks to just 109 films — primarily pure science fiction or fantasy without action flags.

### Genre-Specific Budget Elasticities

| Genre | Baseline | Spec A | Spec B |
|---|---|---|---|
| Sci-Fi/Fantasy | **0.918** | 0.928 | **0.842** |
| Action/Adventure | 0.885 | 0.871 | **0.930** |
| Animation | 0.854 | 0.851 | 0.843 |
| Drama/Thriller | 0.763 | 0.764 | 0.762 |
| Horror | 0.761 | 0.761 | 0.757 |
| Comedy | 0.752 | 0.748 | 0.745 |

**Key findings:**
- **Animation fix (Baseline → Spec A):** Elasticities are nearly unchanged. Removing family films from Animation barely moves any coefficient, confirming the taxonomy fix does not destabilize the model.
- **Hierarchy reversal (Spec A → Spec B):** Sci-Fi/Fantasy elasticity drops from 0.928 to 0.842 and Action/Adventure rises from 0.871 to 0.930 when the 241 dual-genre blockbusters move buckets. This directly confirms the hypothesis: the high Sci-Fi/Fantasy elasticity in the baseline was partially driven by action-blockbusters sitting in the Sci-Fi bucket.
- **Drama, Horror, Comedy:** Effectively invariant across all three specs (differences < 0.007). These genres are not sensitive to the classification choices tested.

### Cap=3 Portfolio Stability

| Spec | Composition | E[Profit] | Realized (holdout) | Sharpe |
|---|---|---|---|---|
| Baseline | Anim/Horror/Sci-Fi/Comedy | $1,603M | $1,576M | 2.97 |
| Spec A | Anim/Horror/Sci-Fi/Comedy | $1,667M | **$1,784M** | 3.47 |
| Spec B | Anim/Horror/Action/Comedy | $1,595M | **$1,775M** | 3.43 |

The cap=3 portfolio structure is **robust**: all three specs select 4 genres, with Animation, Horror, and Comedy appearing in every spec. The only compositional change is Sci-Fi/Fantasy|High|Spring (Baseline, Spec A) being replaced by Action/Adventure|High|Spring (Spec B).

**Most important finding:** Fixing the Animation taxonomy (Spec A) increases realized holdout profit by **$208M** ($1,576M → $1,784M) despite using the same cap=3 structure. The cleaner genre labels produce better-calibrated arm predictions, particularly for the Animation arms that now represent only true animated features. The allocation decision itself (which genres to include) is stable; what changes is the quality of the predictions underpinning it.

**Downside rate:** 0.0 across all three specs — no simulated portfolio lost money in any cap=3 backtest simulation.

### Implications

The genre hierarchy is consequential for **elasticity estimates** (Sci-Fi vs Action ordering shifts their values by ~0.09) but not for the **allocation recommendation** (4-genre cap=3 structure holds). The Animation/Family fix is the more important correction: it removes 156 misclassified films from the Animation arm, producing higher-fidelity arm-level predictions and materially better holdout performance. The Sci-Fi/Action ordering is a secondary concern — both specs select a High-budget spring blockbuster arm, the only question being which genre label it carries.

---

## Backtest Results

We evaluate four strategies against 500 Monte Carlo simulations over the 2013--2017 holdout. Each simulation draws actual films from the holdout pool matching each arm's (genre, tier, season) cell. All strategies use the same 58-arm feasible set (Animation|Low excluded).

| Strategy | Logic | Mean Profit | Std | Sharpe |
|---|---|---|---|---|
| Equal (Cheap-First) | Exact knapsack on -cost | $716M | $157M | 4.56 |
| Historical ROI | Exact knapsack on in-sample ROI | $817M | $92M | 8.89 |
| Bayesian E[Profit] | Exact knapsack on M3 posterior mean | **$1,530M** | $415M | 3.69 |
| Bayesian Risk-Adj. | Exact knapsack with lambda=2 | **$1,461M** | $460M | 3.18 |

**Interpretation:** The Bayesian strategy identifies a portfolio with substantially higher realized holdout profit ($1,530M) than the equal-weight ($716M) and historical-ROI ($817M) benchmarks. The Bayesian optimizer concentrates budget in Animation|Mid/High and Horror|Low arms -- the high-franchise, high-elasticity combinations identified by M3. Simpler strategies spread budget across lower-elasticity Comedy and Drama/Thriller arms.

**Why Bayesian beats Historical ROI despite lower Sharpe:** Historical ROI produces a high Sharpe ratio (8.89) because it concentrates in low-variance cheap arms. Its realized mean profit ($817M) is significantly lower than the Bayesian strategy's $1,530M. The Bayesian strategy accepts higher variance to capture the larger expected returns from high-budget Animation/Family arms.

**Important caveat:** This backtest tests whether the Bayesian strategy identifies film categories with stronger realized outcomes in the historical holdout. It does not establish that a studio would have earned more by following these recommendations -- we do not observe the unreleased projects, the films studios chose not to make, or counterfactual revenues. The 2013--2017 holdout period also coincides with a specific phase of the franchise era that may not generalize.

**Limitations to note:**

- The equal strategy picks the cheapest 9 arms ($20M each = $180M total), spending less than a third of the $607M budget. Part of its underperformance is due to lower budget spend, not exclusively lower predictive accuracy.
- Both benchmarks (equal and historical ROI) are directional comparisons showing the Bayesian approach identifies better arm categories. They are not head-to-head profit comparisons at equal spend.
- The Bayesian Risk-Adjusted strategy (lambda=2) performs slightly below the pure E[Profit] strategy in realized holdout ($1,461M vs $1,530M). This is expected: the risk penalty redirects some budget toward lower-variance arms that realize lower profits in the holdout.

---

## Bayesian Updating: Sequential Greenlight Decisions

After Year 1 films are released, the studio observes actual revenues before committing to Year 2 greenlights. We update beliefs via importance sampling (IS) reweighting:

```
p(theta | training, Year 1) proportional to p(theta | training) * p(Year 1 data | X, theta)
```

Each existing posterior draw receives weight proportional to how well it explains Year 1 outcomes. IS is O(S) in computation and valid when ESS/S > 10%.

| Metric | Value |
|---|---|
| Year 1 films observed | 97 |
| Posterior draws | 4,000 |
| Effective Sample Size (ESS) | 1,414 |
| ESS as fraction of draws | 35.3% |
| Verdict | Valid (well above 10% threshold) |

**Year 2 Slate:** The optimal Year 2 slate under the updated posterior is **identical** to the Year 1 cap=3 practical portfolio. This requires careful interpretation.

**Decision stability vs. posterior stability are not the same thing.** The posterior *did* update: expected profits for all five cap=3 arms increased after incorporating Year 1 outcomes (+$22M for Animation/High, +$20M for Sci-Fi/Fantasy/High, +$11M for Animation/Mid, +$7M for Horror/Low, +$2M for Comedy/Low). What did *not* change is the *relative* attractiveness of the arms -- the profit increases were broadly shared across all selected arms, so no unselected arm crossed the threshold to displace a selected one. The decision boundary was not crossed.

This is a meaningful finding: **the cap=3 portfolio exhibits decision stability under the observed Year 1 outcomes.** It does not follow that the optimal slate is insensitive to any possible Year 1 outcome. If Year 1 had produced catastrophic Animation failures, the franchise coefficient would shift downward and the optimizer would likely reallocate away from Animation. The result is conditional on the specific Year 1 outcomes observed.

**What the identical slates do not imply:** Identical decisions do not establish that the prior was well-calibrated to Year 1 data. Calibration would require examining whether observed Year 1 revenues were within the prior predictive distribution. The unchanged recommendation only establishes that those outcomes did not alter the optimal decision under the model.

**What ESS=35% means:** The IS weights are not degenerate -- we retain 35% of effective posterior mass. This confirms the update is valid and that the prior covers the Year 1 likelihood. It does not mean the update was informationally negligible -- ESS reflects sampling efficiency, not the magnitude of belief change.

---

## Studio Comparison and Validation

### Feasibility Constraint (15% Threshold)

At 15% historical genre presence, three distinct studio tiers emerge:

| Tier | Studios | Optimal Strategy |
|---|---|---|
| Animation/Family-capable | Disney, DreamWorks, Fox | Animation|Mid, Animation|High + Horror|Low |
| Sci-Fi/Fantasy-capable | Paramount, Universal, Warner Bros. | Sci-Fi/Fantasy|High + Animation|Mid + Horror|Low |
| Constrained | Lionsgate (Horror/Action), Weinstein/MGM/Sony (Comedy/Drama) | Best arms within each genre set |

### Studio-Conditioned Results

| Studio | Historical Profit ($M) | Conditioned Bayes ($M) | Delta ($M) |
|---|---|---|---|
| DreamWorks | 1,643 | 1,267 | -376 |
| Disney | 1,472 | 1,267 | -206 |
| Paramount | 1,220 | 1,423 | +203 |
| Universal | 1,203 | 1,423 | +220 |
| Warner Bros. | 1,186 | 1,423 | +238 |
| Fox | 1,175 | 1,267 | +92 |
| Weinstein | 925 | 800 | -125 |
| MGM | 966 | 800 | -167 |
| Sony | 1,155 | 800 | -355 |
| Lionsgate | 789 | 1,251 | +462 |

**How to read this table:** Each studio's conditioned Bayes uses that studio's own M3 random effect. Studios in the Sci-Fi/Fantasy-capable tier (Paramount, Universal, Warner Bros.) get credit for their positive studio random effects, pushing predicted profit above $1,400M.

**Negative deltas (Disney, DreamWorks):** Their historical portfolios already concentrated in Animation, the model's recommended genre. Their historical allocation was closer to Bayesian-optimal than the model predicted, so the conditioned Bayes does not substantially improve on what they already did.

**Positive gains (Fox, Paramount, Universal, Warner Bros.):** These studios have access to Animation or Sci-Fi/Fantasy but historically spread their slates more broadly. The model recommends concentrating in high-elasticity arms that they underutilized.

**Largest gain (Lionsgate, +$462M):** Lionsgate's historical slate was diffuse across Horror/Drama/Action/Adventure arms. The model concentrates within its feasible set on the best Horror and Action/Adventure arms, dramatically improving expected profit.

**Negative conditioned gains (MGM, Sony, Weinstein):** Restricted to low-elasticity genres (Comedy, Drama/Thriller) at the 15% threshold. Their model-optimal allocations within those constraints underperform their historical averages in the holdout. This is consistent with the finding that budget elasticity is the dominant signal -- these studios' historical outperformance reflects idiosyncratic film-level factors (specific franchises, talent, marketing) that arm-level averages cannot capture.

**Framing:** This is a **secondary heterogeneity analysis**, not external validation. It shows how optimal recommendations vary with feasible genre sets; it cannot establish that any studio would have improved profits by following these recommendations.

---

## Limitations and Simplifications

| Component | Decision | Reason |
|---|---|---|
| Revenue proxy | Box-office gross only | Marketing, home video, streaming not available |
| Genre encoding | Single primary label per film | Multi-label regression adds complexity |
| Animation/Family taxonomy | genre_family=1 → "Animation" arm | IMDb convention; 54% of "Animation" arms are live-action family films; sensitivity analysis (Spec A/B) shows the fix improves holdout profit by $208M without changing portfolio structure |
| Animation|Low exclusion | Excluded from allocation | 79% of arm is live-action family films; $20M budget is unrepresentative |
| Budget tiers | 3 levels (Low / Mid / High) | 5-level original encoding had sparse cells |
| Studio coverage | Major studios only | Insufficient data for independent studios |
| Optimization | Within-tier exact (3 tiers) | Full exact ILP tractable but equivalent given tier structure |
| Franchise data | Binary is_franchise flag | Franchise brand strength not measured; franchise rate varies by arm |
| Year trend | Linear (beta_year * year_scaled) | Assumes steady revenue growth |
| Backtest | Single train/test split | Rolling-window backtest was computationally infeasible |
| Diversification analysis | 1 holdout period | cap=3 beats unconstrained in holdout, but one period cannot establish universal superiority |
| Equal baseline | Spends only $180M of $607M | Partly explains its underperformance vs Bayesian |

---

## Software and Reproducibility

| Tool | Use |
|---|---|
| PyMC 5.x | Bayesian model fitting (NUTS) |
| ArviZ | LOO comparison, posterior diagnostics |
| NumPy / Pandas | Data preparation, arm construction |
| R (tidyverse, ggplot2, gt) | All visualization and formatted tables |
| reticulate | R-Python bridge for notebooks |

**Modeling scripts** in `scripts/modeling/`:
- `model.py` -- M1/M2/M3 model fitting, LOO, posterior summaries
- `allocate.py` -- arm construction, integer knapsack, 4-strategy backtest, IS updating
- `compute_mse.py` -- MSE/RMSE for M1/M2/M3 on train and holdout
- `arm_diagnostics.py` -- arm ranking, franchise decomposition, diversification sensitivity
- `diversification_backtest.py` -- constrained knapsack under genre caps, holdout backtest
- `genre_sensitivity.py` -- refits M3 under Spec A (Animation fix) and Spec B (Action/Sci-Fi swap); compares elasticities and cap=3 portfolios across specifications

**Output files** in `data/model_output/`:
- `trace_m1.nc`, `trace_m2.nc`, `trace_m3.nc` -- posterior samples
- `m3_summary.csv` -- M3 posterior summary (key parameters, genre elasticities, season effects)
- `loo_comparison.csv`, `loo_comparison_m3.csv` -- LOO scores
- `genre_elasticities.csv` -- M3 genre-specific budget elasticities
- `elasticity_pairwise.csv` -- pairwise posterior probability comparisons
- `mse_comparison.csv` -- MSE/RMSE for M1/M2/M3 on train and holdout
- `backtest_results.csv` -- 4-strategy backtest metrics (Animation|Low excluded)
- `risk_frontier.csv` -- efficient frontier across lambda values
- `studio_conditioned_comparison.csv` -- studio-conditioned optimal allocations
- `policy_vs_bayes.csv` -- historical vs Bayesian head-to-head
- `bayesian_update_results.csv` -- IS update Year 1 to Year 2
- `arm_ranking.csv` -- all 58 arms ranked by expected profit with decomposition
- `arm_standardized.csv` -- arm ranking under franchise=0, franchise=1, zero studio RE
- `diversification_frontier.csv` -- portfolio outcomes by genre cap (unconstrained, 4, 3)
- `diversification_compositions.csv` -- arm-level composition for each constrained portfolio
- `trace_m3_SpecA.nc`, `trace_m3_SpecB.nc` -- M3 posteriors under alternative genre hierarchies
- `sensitivity_elasticities.csv` -- genre elasticities: Baseline vs Spec A vs Spec B
- `sensitivity_portfolios.csv` -- cap=3 expected/realized profit across specifications
- `sensitivity_cap3_compositions.csv` -- arm-level cap=3 compositions under each spec
- `sensitivity_reclassified.csv` -- films whose primary genre changed under Spec A/B

**Result notebooks** in `scripts/results/`:
- `model_comparison.ipynb` -- M1/M2/M3 LOO, diagnostics, forest plots, elasticities
- `optimization.ipynb` -- arm space, constraint defensibility, optimal slate, risk frontier
- `backtest.ipynb` -- 4-strategy comparison, diversification frontier, genre composition
- `bayesian_updating.ipynb` -- IS diagnostic, Year 1 → Year 2 slate comparison, profit shift
- `studio_comparison.ipynb` -- genre mix, feasibility tiers, historical vs Bayesian
