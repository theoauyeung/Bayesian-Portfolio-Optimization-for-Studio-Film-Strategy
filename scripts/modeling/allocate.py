"""
Bayesian posterior predictive portfolio optimization and backtesting.

Requires model.py to have been run first (trace_m2.nc and model_meta.pkl must exist).

Pipeline
--------
1. Build arms: (primary_genre, budget_tier, season) cells with >= MIN_SUPPORT films.
   Each arm's covariate vector uses the empirical mean genre-indicator mix of its
   historical films (preserves multi-genre fingerprints; see model.py docstring).

2. Compute data-derived portfolio constraints: median annual film count and total
   production spend per studio-year in the training data.

3. For each of S=2000 posterior draws, generate expected log(Revenue) per arm,
   back-transform to expected profit (Revenue - Budget), then run a greedy
   knapsack to fill the slate.

4. Run four allocation strategies for backtesting comparison:
     (a) Equal allocation         — budget split evenly across all arms
     (b) Historical average ROI   — greedy knapsack on in-sample mean ROI
     (c) Bayesian expected profit — greedy knapsack on posterior mean profit
     (d) Bayesian risk-adjusted   — knapsack maximizing E[profit] - lambda * Var[profit]

5. Evaluate each strategy against actual 2013-2017 film outcomes:
   realized profit, realized ROI, downside frequency.

Outputs written to data/model_output/
  slate_bayes.csv          Arm selection frequencies across 2000 posterior draws
  slate_comparison.csv     All four strategy slates side by side
  backtest_results.csv     Realized performance of each strategy on 2013-2017 holdout
  risk_frontier.csv        Risk-adjusted slate compositions across a range of lambda values

Run:  python scripts/modeling/allocate.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import arviz as az

from model import (
    DATA_PATH, OUT_DIR,
    GENRE_COLS, PRIMARY_GENRES, GENRE_HIERARCHY,
    TIER_ORDER, TIER_BUDGETS, SEASON_ORDER,
    assign_primary_genre, recode_budget_tier, load_model_data,
)

MIN_SUPPORT = 10     # minimum historical films for an arm to be included
N_DRAWS     = 2000   # posterior draws per allocation run
LAMBDA_VALS = [0.0, 0.5, 1.0, 2.0, 5.0]   # risk aversion levels for extension


# ── 1. Compute data-derived portfolio constraints ─────────────────────────────

def compute_portfolio_constraints(df):
    """
    Compute median annual film count and total production budget per studio-year
    from the training dataframe. Returns (n_films: int, total_budget: float).

    TODO: group df by (studio_group, year)
    TODO: for each group-year, compute n_films = count of rows and
          total_budget = sum(budget_adj)
    TODO: take the median across all group-year cells
    TODO: round n_films to nearest integer
    TODO: print the derived constraints for sanity-checking
    """
    pass


# ── 2. Build arm set ──────────────────────────────────────────────────────────

def build_arms(df):
    """
    Enumerate all (primary_genre, budget_tier, season) combinations with
    >= MIN_SUPPORT films in df.

    For each arm, store:
      arm_id          str   "{genre}|{tier}|{season}"
      primary_genre   str
      budget_tier     str   (3-level: Low / Mid / High)
      season          str
      n_films         int   number of historical films in this cell
      budget_mid      float representative production cost (from TIER_BUDGETS)
      genre_means     dict  empirical mean of each GENRE_COLS indicator within the cell
                            — these become the arm's X_genre covariate vector
      is_franchise    float empirical franchise rate within the cell
                            — used as the arm's X_ip value

    Returns a DataFrame with one row per arm.

    TODO: iterate over unique values of primary_genre, budget_tier, season
    TODO: filter df to subset matching all three; skip if len < MIN_SUPPORT
    TODO: compute genre_means as subset[GENRE_COLS].mean() (not one-hot — real mix)
    TODO: compute is_franchise as (subset['ip_type'] == 'Franchise').mean()
    TODO: append row to list; return as DataFrame
    """
    pass


# ── 3. Arm covariate vectors ──────────────────────────────────────────────────

def arm_covariates(arm_row, year_val=2013):
    """
    Build the covariate arrays for a single arm row (from build_arms()).
    These match exactly the encoding in load_model_data().

    Returns a dict:
      log_budget    float    log of arm's representative budget midpoint
      X_genre       np.ndarray (len(PRIMARY_GENRES)-1,)   genre dummies (Other dropped)
      X_season      np.ndarray (3,)   season dummies (Summer dropped)
      X_ip          float    empirical franchise rate for this arm
      year_scaled   float    (year_val - 1990) / 10

    For X_genre: build a one-hot vector over PRIMARY_GENRES for this arm's
    primary_genre, then drop the 'Other' column. This aligns with M2's encoding.

    NOTE: unlike the prediction model (which used mean genre indicators as the
    arm's X_genre), the covariate vector here uses a one-hot on primary_genre
    to match what the model coefficients were estimated against. The genre_means
    are stored in the arm row for reference and EDA but are NOT used in the
    linear predictor.

    TODO: build X_genre as one-hot over PRIMARY_GENRES; drop 'Other' entry
    TODO: build X_season as one-hot over SEASON_ORDER; drop 'Summer' entry
    TODO: compute year_scaled from year_val
    """
    pass


# ── 4. Flatten posterior draws ────────────────────────────────────────────────

def flatten_posterior(trace):
    """
    Reshape M2 posterior arrays from (chain, draw, ...) to (S, ...) where
    S = chains * draws.

    Variables needed:
      alpha, beta_budget, beta_genre, beta_season, beta_ip, beta_year,
      alpha_studio

    TODO: for each variable, trace.posterior[var].values.reshape(-1, *rest_dims)
    TODO: return as a dict
    """
    pass


# ── 5. Expected log-revenue per arm per draw ──────────────────────────────────

def predict_log_revenue(arms_df, posterior, studio_idx, year_val=2013):
    """
    For each of S posterior draws and each arm, compute the expected
    log(Revenue) under M2.

    Returns a np.ndarray of shape (S, n_arms).

    mu_i = alpha + beta_budget * log_budget
                 + X_genre @ beta_genre
                 + X_season @ beta_season
                 + beta_ip * X_ip
                 + beta_year * year_scaled
                 + alpha_studio[studio_idx]

    TODO: build covariate arrays for all arms (call arm_covariates() per row,
          stack into matrices)
    TODO: vectorise the mu computation across all S draws and all arms at once
          using array broadcasting — avoid a Python loop over draws
    TODO: return (S, n_arms) array
    """
    pass


# ── 6. Expected profit per arm ────────────────────────────────────────────────

def log_revenue_to_profit(log_rev_draws, arm_budgets):
    """
    Convert log(Revenue) draws to expected profit (Revenue - Budget).

    log_rev_draws  np.ndarray (S, n_arms)
    arm_budgets    np.ndarray (n_arms,)   — representative budget per arm

    Returns np.ndarray (S, n_arms) of profit values.

    IMPORTANT: do not exponentiate the posterior mean and subtract budget.
    For each draw s and arm j:
      profit[s, j] = exp(log_rev_draws[s, j]) - arm_budgets[j]

    This correctly propagates lognormal uncertainty before subtracting cost.

    TODO: implement
    """
    pass


# ── 7. Greedy knapsack ────────────────────────────────────────────────────────

def greedy_knapsack(scores, arm_costs, total_budget, n_films):
    """
    Greedy integer knapsack: sort arms by scores descending, allocate greedily
    until n_films films are selected or total_budget is exhausted.

    scores      np.ndarray (n_arms,)  — objective value per arm (e.g. expected profit)
    arm_costs   np.ndarray (n_arms,)  — representative budget per arm
    total_budget  float
    n_films     int

    Returns np.ndarray (n_arms,) of integer counts x_j.

    TODO: argsort scores descending
    TODO: iterate, decrementing remaining_budget and remaining_films
    TODO: return counts array
    """
    pass


# ── 8. Run Bayesian allocation ────────────────────────────────────────────────

def run_bayesian_allocation(arms_df, trace_path, total_budget, n_films,
                            studio="Warner Bros.", lam=0.0):
    """
    Draw N_DRAWS samples from the M2 posterior. For each draw, compute
    expected profit per arm and solve a greedy knapsack.

    lam (lambda): if 0.0, maximise E[profit]; if > 0, maximise
                  E[profit] - lam * Var[profit] using the cross-draw variance
                  of profit per arm as the risk estimate.

    Returns a DataFrame of shape (N_DRAWS, n_arms) with knapsack allocation
    counts per draw.

    TODO: load trace with az.from_netcdf(trace_path)
    TODO: load model_meta.pkl to get studio_groups list; find studio_idx
    TODO: flatten_posterior(trace)
    TODO: predict_log_revenue() -> (S, n_arms)
    TODO: log_revenue_to_profit() -> (S, n_arms)
    TODO: for lam > 0, compute arm_variance = profit_draws.var(axis=0)
          and adjust scores: score[s, j] = profit[s, j] - lam * arm_variance[j]
    TODO: for each of N_DRAWS draws, call greedy_knapsack()
    TODO: return DataFrame with arm_id columns
    """
    pass


# ── 9. Baseline strategies ────────────────────────────────────────────────────

def equal_allocation(arms_df, total_budget, n_films):
    """
    Distribute n_films slots evenly across arms (round-robin by arm index).
    If not evenly divisible, fill remaining slots with the cheapest arms first.

    Returns a dict mapping arm_id -> count.

    TODO: implement
    """
    pass


def historical_roi_allocation(arms_df, df_train, total_budget, n_films):
    """
    For each arm, compute the in-sample mean ROI = mean((revenue_adj - budget_adj) / budget_adj)
    of historical films in that arm's cell. Run greedy_knapsack() using mean ROI as scores.

    Returns a dict mapping arm_id -> count.

    TODO: join arms_df to df_train on (primary_genre, budget_tier, season)
    TODO: compute mean ROI per arm
    TODO: call greedy_knapsack()
    """
    pass


# ── 10. Backtesting evaluation ────────────────────────────────────────────────

def evaluate_strategy(allocation_counts, arms_df, df_holdout):
    """
    Given an allocation (arm -> count), evaluate realized performance against
    actual holdout films.

    For each arm j with x_j > 0, draw x_j films at random from df_holdout
    matching that arm's (primary_genre, budget_tier, season). Compute realized:
      - total_profit     = sum(revenue_adj - budget_adj) across drawn films
      - portfolio_roi    = total_profit / sum(budget_adj) across drawn films
      - downside         = 1 if total_profit < 0 else 0

    Repeat this sampling 500 times to get a distribution over realized outcomes.

    Returns a dict with keys: mean_profit, std_profit, mean_roi, downside_rate.

    NOTE: if an arm has fewer holdout films than x_j, sample with replacement
    and note this in comments.

    TODO: implement
    """
    pass


# ── 11. Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Load data
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)

    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()

    print(f"Training films: {len(df_train)}  |  Holdout films: {len(df_holdout)}")

    # TODO: compute_portfolio_constraints(df_train) → (n_films, total_budget)

    # TODO: build_arms(df_train) → arms_df; print arm count

    # ── Bayesian expected-profit slate ────────────────────────────────────────
    # TODO: run_bayesian_allocation(arms_df, trace_path=OUT_DIR/trace_m2.nc,
    #         total_budget, n_films, lam=0.0) → bayes_draws DataFrame
    # TODO: compute arm selection frequency = bayes_draws.mean(axis=0)
    # TODO: save slate_bayes.csv
    # TODO: print top 10 arms by selection frequency

    # ── Risk-adjusted slates (extension) ─────────────────────────────────────
    # TODO: for each lam in LAMBDA_VALS, run run_bayesian_allocation(..., lam=lam)
    # TODO: collect slate compositions; save risk_frontier.csv
    # TODO: note how the top arms shift as lambda increases

    # ── Baseline strategies ───────────────────────────────────────────────────
    # TODO: equal_allocation(arms_df, total_budget, n_films)
    # TODO: historical_roi_allocation(arms_df, df_train, total_budget, n_films)
    # TODO: build Bayesian point-estimate allocation:
    #         use posterior mean profit per arm (mean over draws) as scores,
    #         run greedy_knapsack() once — this is the "expected profit" strategy
    # TODO: build Bayesian risk-adjusted point-estimate:
    #         scores = posterior mean profit - lambda * posterior std profit per arm

    # ── Backtesting ───────────────────────────────────────────────────────────
    # TODO: for each of the 4 strategies, call evaluate_strategy()
    # TODO: collect results into a comparison DataFrame
    # TODO: save backtest_results.csv
    # TODO: print the comparison table

    # ── Compile slate comparison ──────────────────────────────────────────────
    # TODO: build a wide DataFrame: arm_id | equal | hist_roi | bayes | bayes_risk
    # TODO: save slate_comparison.csv

    print(f"\nDone — outputs in {OUT_DIR}")
