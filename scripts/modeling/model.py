"""
Bayesian hierarchical model for studio film revenue.

Response:  log(revenue_adj)  — lognormal model; back-transform via exp() for dollar quantities
Scope:     major studios only (studio_group != 'Independent')
Window:    1990-2012 (training); 2013-2017 held out for backtesting in allocate.py

Models
------
M1 (baseline)  : log(budget_adj) + primary genre dummies
M2 (full)      : M1 + is_franchise + season dummies + year (linear trend)
                     + studio random effects (partial pooling across 11 groups)

Primary genre hierarchy (priority order for multi-genre films):
  Animation > Horror > Sci-Fi/Fantasy > Action/Adventure > Comedy > Drama/Thriller > Other

Genre arm covariate vectors use empirical mean genre-indicator mix within each arm cell,
not a pure one-hot, so multi-genre fingerprints are preserved.

Outputs written to data/model_output/
  trace_m1.nc       ArviZ InferenceData — M1 posterior
  trace_m2.nc       ArviZ InferenceData — M2 posterior
  loo_comparison.csv  LOO scores for M1 and M2
  m2_summary.csv    az.summary() for M2 (mean, sd, hdi_3%, hdi_97%, r_hat)
  model_meta.pkl    dict with LOO scores, variable name lists, studio group list,
                    primary genre mapping, arm budget midpoints

Run:  python scripts/modeling/model.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

DATA_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/cleaned/movies_clean.csv")
)
OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/model_output")
)
os.makedirs(OUT_DIR, exist_ok=True)

GENRE_COLS = [
    "genre_action", "genre_adventure", "genre_animation", "genre_comedy",
    "genre_crime", "genre_drama", "genre_family", "genre_fantasy",
    "genre_history", "genre_horror", "genre_music", "genre_mystery",
    "genre_romance", "genre_sci_fi", "genre_thriller", "genre_war", "genre_western",
]

# Priority order for primary genre assignment (highest priority first).
# A film gets the first genre in this list that it belongs to.
GENRE_HIERARCHY = [
    ("Animation",        ["genre_animation", "genre_family"]),
    ("Horror",           ["genre_horror"]),
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]
PRIMARY_GENRES = [g for g, _ in GENRE_HIERARCHY] + ["Other"]

# Budget tiers — 3 levels after collapsing from original 5
TIER_ORDER   = ["Low", "Mid", "High"]          # Low <$40M, Mid $40-120M, High >$120M
SEASON_ORDER = ["Summer", "Spring", "Dump", "Awards"]  # Summer = baseline (dropped)

# Representative production budget midpoints per tier (2017 USD), used in knapsack
TIER_BUDGETS = {
    "Low":  20_000_000,
    "Mid":  70_000_000,
    "High": 180_000_000,
}


def assign_primary_genre(row):
    """Assign a single primary genre to a film using the GENRE_HIERARCHY priority order."""
    # TODO: iterate GENRE_HIERARCHY; return the first genre whose indicator columns
    #       include at least one column where row[col] == 1
    # TODO: return "Other" if no hierarchy entry matches
    pass


def recode_budget_tier(tier_str):
    """
    Map the original 5-level budget_tier to the 3-level TIER_ORDER.
    Micro + Indie -> Low,  Mid -> Mid,  Tentpole + Mega -> High
    """
    # TODO: implement mapping
    pass


def load_model_data(train_cutoff=2012):
    """
    Load and encode the training dataset.

    Returns a dict with keys:
      log_revenue   np.ndarray (N,)   — log(revenue_adj), the response
      log_budget    np.ndarray (N,)   — log(budget_adj), continuous predictor
      X_genre       np.ndarray (N, len(PRIMARY_GENRES)-1)  — primary genre dummies
                                        (Other = baseline, dropped)
      X_season      np.ndarray (N, 3) — season dummies (Summer dropped)
      X_ip          np.ndarray (N,)   — is_franchise binary
      year_scaled   np.ndarray (N,)   — (year - 1990) / 10, centered time trend
      studio_idx    np.ndarray (N,)   — integer index into studio_groups list
      n_studios     int
      studio_groups list[str]
      df            pd.DataFrame      — filtered training dataframe with primary_genre column
    """
    # TODO: read DATA_PATH, filter studio_group != 'Independent' and year <= train_cutoff
    # TODO: apply assign_primary_genre() row-wise to add a 'primary_genre' column
    # TODO: apply recode_budget_tier() to recode budget_tier to 3 levels
    # TODO: build log_revenue = np.log(df['revenue_adj'])
    # TODO: build log_budget  = np.log(df['budget_adj'])
    # TODO: build X_genre using pd.get_dummies on primary_genre with Other as baseline (drop_first not needed; drop 'Other' column explicitly)
    # TODO: build X_season using pd.get_dummies with SEASON_ORDER, Summer baseline dropped
    # TODO: build X_ip = (df['ip_type'] == 'Franchise').astype(float)
    # TODO: build year_scaled = (df['year'] - 1990) / 10
    # TODO: encode studio_idx as integer index into sorted(df['studio_group'].unique())
    pass


# ── 1. Load & prepare ─────────────────────────────────────────────────────────

# TODO: call load_model_data(), unpack the returned dict
# TODO: print: N films, year range, N studio groups, N arms preview


# ── 2. M1: log(budget) + primary genre (baseline) ────────────────────────────

# TODO: build M1 with pm.Model():
#   priors:  alpha ~ Normal(0,1)
#            beta_budget ~ Normal(0,1)        — expect ~1 (revenue scales with budget)
#            beta_genre  ~ Normal(0,1) shape=(len(PRIMARY_GENRES)-1,)
#            sigma       ~ HalfNormal(1)
#   mu:      alpha + beta_budget * log_budget + X_genre @ beta_genre
#   likelihood: pm.Normal('log_revenue_obs', mu=mu, sigma=sigma, observed=log_revenue)
#   sample:  draws=1000, tune=1000, chains=4, target_accept=0.9
#            idata_kwargs={'log_likelihood': True}
# TODO: save trace_m1.nc to OUT_DIR


# ── 3. M2: M1 + franchise + season + year + studio random effects ─────────────

# TODO: build M2 with pm.Model():
#   same fixed effects as M1, plus:
#   beta_season  ~ Normal(0,1) shape=(3,)       — 3 season dummies
#   beta_ip      ~ Normal(0,1)                  — franchise flag
#   beta_year    ~ Normal(0,1)                  — linear time trend on year_scaled
#   non-centered studio random effect:
#     tau          ~ HalfNormal(0.5)
#     z_studio     ~ Normal(0,1) shape=(n_studios,)
#     alpha_studio  = pm.Deterministic('alpha_studio', z_studio * tau)
#   mu: add X_season @ beta_season + beta_ip * X_ip + beta_year * year_scaled
#          + alpha_studio[studio_idx]
#   sample: draws=1000, tune=1500, chains=4, target_accept=0.92
#           idata_kwargs={'log_likelihood': True}
# TODO: save trace_m2.nc to OUT_DIR


# ── 4. LOO model comparison ───────────────────────────────────────────────────

# TODO: az.loo() on both traces (requires log_likelihood in InferenceData)
# TODO: az.compare({'M1': trace_m1, 'M2': trace_m2}, ic='loo') — print and save to loo_comparison.csv
# TODO: note elpd_diff and se: does M2 credibly outperform M1?


# ── 5. Posterior summaries ────────────────────────────────────────────────────

# TODO: az.summary(trace_m2, var_names=['alpha','beta_budget','beta_genre','beta_season',
#                  'beta_ip','beta_year','tau','sigma'], hdi_prob=0.94)
# TODO: save to m2_summary.csv in OUT_DIR
# TODO: print beta_genre rows — check that genres with more blockbusters (Action, Animation)
#       have higher coefficients than Drama


# ── 6. Key posterior probabilities ───────────────────────────────────────────

# TODO: from trace_m2.posterior, compute:
#   P(franchise > original) = fraction of draws where beta_ip > 0
#   P(genre_A > genre_B | data) for a few interesting pairs from beta_genre draws
# TODO: print these as interpretable statements, e.g.
#   "P(Franchise ROI > Original ROI | data) = 0.72"


# ── 7. Save metadata ──────────────────────────────────────────────────────────

# TODO: build a dict with:
#   loo_m1, loo_m2  (elpd_loo scalars)
#   primary_genres, genre_hierarchy, genre_cols
#   tier_order, tier_budgets, season_order
#   studio_groups
#   train_cutoff
# TODO: pickle.dump to model_meta.pkl in OUT_DIR
# TODO: print "Done — outputs in {OUT_DIR}"
