# STAT 425 — Final Project Proposal

**Title:** Optimizing Film Portfolios Under Uncertainty: A Bayesian Approach

**Team:** Theo Auyeung · NetID: [INSERT]

---

## Research Question

How can Bayesian modeling of historical movie performance be used to identify an **optimal allocation** of a film studio's production budget across genres and budget levels, **accounting for uncertainty** in expected financial returns?

**Three objectives:**

1. Identify which movie characteristics are associated with financial performance.
2. Estimate the expected returns *and uncertainty* for different types of movies.
3. Determine how a studio should allocate a fixed budget to maximize expected portfolio profit — and whether accounting for uncertainty changes the answer.

This is a real decision-making problem. It combines **prediction**, **Bayesian uncertainty quantification**, **optimization**, and **performance evaluation**.

---

## Dataset

**Source:** The Movies Dataset (Kaggle: `rounakbanik/the-movies-dataset`) — ~45,000 films.

**Working dataset:** English-language major-studio releases (1990–2017) with valid budget and revenue, vote count ≥ 50, budget ≥ $50K: approximately 2,400 films across 11 studio groups. The 1990 cutoff removes a structural break visible in pre-1990 data.

**Train / test split:** Model fit on **1990–2012**; holdout for backtesting is **2013–2017**.

| Variable | Role | Notes |
|----------|------|-------|
| log(Revenue) | Response | Inflation-adjusted to 2017 USD |
| log(Budget) | Continuous predictor | Key budget-scaling covariate |
| Primary genre | 7 categories | Assigned via hierarchy (see below) |
| Budget tier | 3 levels | Low <$40M, Mid $40–120M, High >$120M |
| Franchise/IP | Binary | Sequel or belongs_to_collection |
| Release season | 4 levels | Summer, Awards, Spring, Dump |
| Studio group | 11 groups | Partial pooling via random effects |
| Release year | Continuous | Linear time trend |

**Primary genre assignment:** The raw data has 17 overlapping binary genre indicators. Each film is assigned one primary genre using a fixed priority hierarchy:

> Animation → Horror → Sci-Fi/Fantasy → Action/Adventure → Comedy → Drama/Thriller → Other

A film gets the first genre in this order for which any of its indicator flags are active. Films matching none are assigned "Other."

**Scope note:** Box-office gross is a proxy for financial performance. It excludes marketing spend, exhibitor share, and home video revenue. Results should be interpreted as expected gross revenue relative to production budget, not studio profitability.

---

## Bayesian Model

**Response:** `log(Revenue_i)`, which induces a lognormal model for revenue on the original scale. All financial quantities (profit, ROI) are computed by back-transforming posterior predictive draws:

```
Profit_i = exp(predicted log Revenue_i) - Budget_i
```

Crucially, we do *not* exponentiate the posterior mean and subtract budget — that ignores Jensen's inequality and understates uncertainty.

**Two models for comparison:**

```
M1 (baseline):
  log(Revenue_i) ~ Normal(mu_i, sigma^2)
  mu_i = alpha + beta_budget * log(Budget_i) + beta_genre * X_genre_i

M2 (full):
  mu_i = alpha
       + beta_budget  * log(Budget_i)
       + beta_genre   * X_genre_i          [primary genre dummies, Other = baseline]
       + beta_season  * X_season_i         [3 season dummies, Summer = baseline]
       + beta_ip      * is_franchise_i
       + beta_year    * year_scaled_i      [(year - 1990) / 10]
       + alpha_studio[studio_i]            [partial pooling across 11 studio groups]

  alpha_studio[u] ~ Normal(0, tau)
  tau              ~ HalfNormal(0.5)
```

Weakly informative priors: Normal(0, 1) on all fixed effects; HalfNormal(1) on sigma.
Fit via NUTS in PyMC (1,000 draws, 1,500 tuning steps, 4 chains, target_accept = 0.92).

**Why hierarchical modeling?** Studio sample sizes vary substantially — Disney and Universal have far more films than A24 or DreamWorks. Rather than estimating independent studio effects, partial pooling lets smaller studios borrow strength from the overall distribution, preventing their estimates from becoming artificially extreme.

**Model comparison:** LOO (leave-one-out cross-validation via PSIS) on M1 vs. M2. The key question is whether adding franchise status, season, year trend, and studio identity credibly improves out-of-sample predictive accuracy — not just in-sample fit.

**Key posterior quantities:**
- Posterior distributions of genre and budget effects on log revenue
- P(ROI_franchise > ROI_original | data) — a direct probabilistic statement about franchise value
- Studio-level variance τ — how much revenue variation is between studios vs. within
- Posterior predictive distributions of profit and ROI per film type

---

## Portfolio Optimization

**Investment arms:** Each arm is a (primary genre, budget tier, release season) combination with ≥ 10 historical films in the training data. Arms are **studio-plausibility filtered**: only combinations a given studio has historically produced are included. This prevents nonsensical recommendations such as advising an animation-focused studio to produce horror films.

**Portfolio constraints:** Data-derived from the training set — median annual film count and total production spend per studio-year. This grounds the constraint in industry norms rather than an arbitrary assumption.

**Genre diversity in arms:** Although each film is assigned one primary genre for arm labeling, an arm's covariate vector uses the *empirical mean genre-indicator mix* of all historical films in that cell, not a pure one-hot. This preserves realistic multi-genre fingerprints (e.g., a Horror/Low/Dump arm reflects that such films are typically also ~30% thriller and ~15% drama).

**Optimization objective — expected total profit:**

Maximize E[Σⱼ xⱼ · Profitⱼ]  subject to  Σⱼ xⱼ · Bⱼ ≤ B,  Σⱼ xⱼ = N,  xⱼ ∈ {0, 1, 2, ...}

where xⱼ is the number of films allocated to arm j, Bⱼ the representative budget (tier midpoint), and B and N are data-derived.

**Why total profit, not ROI:** A $10M horror film with 300% ROI and a $150M action film with 100% ROI contribute very differently to total studio earnings. Optimizing total profit captures the actual financial stakes.

**Procedure for each of S = 2,000 posterior draws:**
1. Compute expected log(Revenue) per arm under that draw's parameters.
2. Back-transform to expected profit: Profitⱼ⁽ˢ⁾ = exp(μ̂ⱼ⁽ˢ⁾) − Bⱼ
3. Solve a greedy knapsack over arms.

Aggregating across draws gives a **distribution over recommended slates** — arm selection frequencies show how robustly each arm appears across posterior uncertainty.

**Risk-adjusted extension:** Compare the expected-profit portfolio against a risk-averse alternative maximizing E[Profit] − λ · Var[Profit], sweeping λ ∈ {0, 0.5, 1, 2, 5}. Do high-ROI but volatile arms (e.g., Horror/Low) give way to more predictable ones as risk aversion increases?

**Technical note:** Portfolio profit draws use *shared* posterior parameter draws across arms, so dependence induced by shared genre, studio, and time-trend parameters is correctly captured. We do not simply sum individual posterior variances.

---

## Evaluation: Historical Backtesting

| Strategy | Allocation rule |
|----------|----------------|
| Equal allocation | Budget split evenly across all arms |
| Historical average ROI | Greedy knapsack using in-sample mean ROI per arm |
| Bayesian expected profit | Greedy knapsack using posterior mean profit per arm |
| Bayesian risk-adjusted | Knapsack maximizing E[Profit] − λ · Var[Profit] |

**Procedure:**
1. Fit M2 on 1990–2012.
2. Each strategy generates a recommended slate.
3. For each arm selected, draw the corresponding number of actual films from the 2013–2017 holdout matching that arm's (genre, tier, season) cell. Repeat 500 times.
4. Compute realized portfolio profit, ROI, and downside frequency (fraction of samplings with negative profit) per strategy.
5. Report: does Bayesian optimization outperform historical-average greedy on holdout data?

---

## Expected Results

Five main results:

1. **Financial performance:** Which movie characteristics are associated with higher expected revenue and ROI?
2. **Uncertainty:** Which movie categories have the most predictable vs. uncertain financial outcomes?
3. **Optimal allocation:** What portfolio maximizes expected profit under the studio's data-derived budget constraint?
4. **Risk sensitivity:** How does the recommended portfolio change when the studio prioritizes lower financial risk?
5. **Strategy evaluation:** Does Bayesian optimization outperform simpler portfolio allocation strategies on the 2013–2017 holdout?

---

## Plan

| Week | Work |
|------|------|
| Nov 3–9 | Data cleaning complete; EDA notebook with revenue/ROI distributions, transformation comparison (QQ plots, skewness, Shapiro-Wilk) |
| Nov 10–16 | Fit M1 and M2 in PyMC; LOO comparison; finalize proposal |
| Nov 17–23 | Portfolio optimization and backtesting; risk-adjusted extension |
| Nov 24–30 | R visualization notebook; presentation prep |
| Dec 1–4 | Final report write-up; code cleanup; AI-use record |
