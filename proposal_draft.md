# STAT 425 — Final Project Proposal

**Title:** Optimizing Film Portfolios Under Uncertainty: A Bayesian Approach

**Team:** Theo Auyeung · NetID: [INSERT]

---

## Research Question

How can Bayesian modeling of historical movie performance be used to identify an optimal allocation of a film studio's production budget across genres and budget levels, accounting for uncertainty in expected financial returns?

**Three objectives:**

1. Identify which movie characteristics are associated with financial performance.
2. Estimate expected returns and uncertainty for different types of movies.
3. Determine how a studio should allocate a fixed budget to maximize expected portfolio profit — and whether accounting for uncertainty changes the answer.

---

## Dataset

**Source:** The Movies Dataset (Kaggle: `rounakbanik/the-movies-dataset`) — ~45,000 films.

**Working dataset:** English-language major-studio releases (1990–2017) with valid budget and revenue, vote count ≥ 50, budget ≥ $50K: approximately 2,400 films across 11 studio groups. The 1990 cutoff removes a structural break visible in the pre-1990 data.

**Train / test split:** Model fit on **1990–2012**; holdout for backtesting evaluation is **2013–2017**.

**Key variables:**

| Variable | Role |
|----------|------|
| log(Revenue) | Response — box-office gross (inflation-adjusted to 2017 USD) |
| log(Budget) | Continuous predictor |
| Primary genre | 6–8 broad categories (Action/Adventure, Comedy, Drama/Thriller, Horror, Animation/Family, Sci-Fi/Fantasy, Other) |
| Budget tier | 3 levels: Low (<$40M), Mid ($40–120M), High (>$120M) |
| Franchise/IP | Binary: sequel or belongs_to_collection vs. original |
| Release season | 4 levels: Summer, Awards, Spring, Dump |
| Studio group | 11 major studio parent companies |
| Release year | Continuous time trend |

**Note on scope:** Box-office revenue is a proxy for financial performance. It excludes marketing spend, exhibitor share, and home video — results should be interpreted as expected gross revenue relative to production budget, not studio profitability.

---

## Bayesian Model

**Response:** log(Revenue_i), which induces a lognormal model for revenue on the original scale. Posterior predictive draws are back-transformed to compute expected profit (Revenue − Budget) and ROI.

**Two models for comparison:**

```
M1 (baseline):
  log(Revenue_i) ~ Normal(mu_i, sigma^2)
  mu_i = alpha + beta_budget * log(Budget_i) + beta_genre * X_genre_i

M2 (full):
  mu_i = alpha
       + beta_budget  * log(Budget_i)
       + beta_genre   * X_genre_i         [primary genre dummies]
       + beta_season  * X_season_i        [3 season dummies, Summer baseline]
       + beta_ip      * is_franchise_i
       + beta_year    * year_i            [linear time trend]
       + alpha_studio[studio_i]           [partial pooling across 11 studio groups]

  alpha_studio[u] ~ Normal(0, tau)
  tau ~ HalfNormal(0.5)
```

Weakly informative priors: Normal(0, 1) on all fixed effects; HalfNormal(1) on sigma.

**Model comparison:** LOO (leave-one-out cross-validation) on M1 vs. M2 to test whether franchise status, season, year trend, and studio identity credibly improve out-of-sample predictive accuracy.

**Key posterior quantities:**

- Genre and budget tier effects on log revenue
- Franchise premium: P(ROI_franchise > ROI_original | data)
- Studio-level variation (tau) — how much of the variance is between studios vs. within
- Posterior predictive distributions of profit and ROI per film type

---

## Portfolio Optimization

**Investment arms:** Defined by (primary genre, budget tier, release season) combinations with ≥ 10 historical films in the training data. Each arm's covariate vector uses the empirical mean genre indicator mix of its historical films — capturing realistic multi-genre fingerprints rather than a pure one-hot representation.

**Budget constraint:** Data-derived: median annual production spend per studio-year in the training data (total budget and film count). This grounds the constraint in industry norms rather than an arbitrary assumption.

**Optimization objective — expected total profit:**

Maximize E[Σ_j x_j * Profit_j] subject to Σ_j x_j * Budget_j ≤ B and Σ_j x_j = N

where x_j is the number of films allocated to arm j, Profit_j = Revenue_j − Budget_j, and B and N are the data-derived budget and film-count constraints.

**Why total profit, not ROI:** A $10M horror film with 300% ROI and a $150M action film with 100% ROI contribute very differently to a studio's total earnings. Optimizing total profit captures the actual financial stakes.

**Procedure:**

1. Draw S = 2,000 samples from the M2 posterior.
2. For each draw, compute expected log(Revenue) per arm → back-transform to revenue → compute expected profit per arm under that draw's parameters.
3. Solve a greedy knapsack over arms for each draw (integer-valued x_j).
4. Aggregate arm selection frequencies across draws to get the **recommended slate distribution**.

**Risk-adjusted extension:** Compare the expected-profit optimal portfolio against a risk-averse alternative that maximizes E[Profit] − λ * Var[Profit] across posterior draws. Examine how the recommended slate shifts as λ increases — do high-ROI but volatile categories (e.g., Horror/Low) give way to more predictable ones?

---

## Evaluation: Historical Backtesting

We evaluate whether Bayesian optimization actually produces better decisions than simpler rules.

**Four strategies:**

| Strategy | Allocation rule |
|----------|----------------|
| Equal allocation | Budget split evenly across all arms |
| Historical average ROI | Greedy knapsack using in-sample mean ROI per arm |
| Bayesian expected profit | Greedy knapsack using posterior mean profit per arm |
| Bayesian risk-adjusted | Knapsack maximizing E[Profit] − λ * Var[Profit] |

**Backtesting procedure:**

1. Fit M2 on 1990–2012.
2. Each strategy generates a recommended slate.
3. Evaluate each strategy's predicted portfolio against actual 2013–2017 film outcomes: realized profit, realized ROI, and downside frequency (fraction of simulated portfolios with negative profit).
4. Report: does Bayesian optimization outperform historical-average greedy on the holdout?

---

## Plan

| Week | Work |
|------|------|
| Nov 3–9 | Data cleaning complete; EDA notebook with ROI/revenue distributions, transformation comparison |
| Nov 10–16 | Fit M1 and M2 in PyMC; LOO/WAIC comparison; rewrite proposal |
| Nov 17–23 | Portfolio optimization and backtesting; risk-adjusted extension |
| Nov 24–30 | R visualization notebook; presentation prep |
| Dec 1–4 | Final report write-up; code cleanup; AI-use record |
