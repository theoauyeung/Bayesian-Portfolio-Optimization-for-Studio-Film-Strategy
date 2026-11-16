"""
Bayesian hierarchical model for studio film ROI.

Target:  sqrt(roi + 1)
Scope:   major studios only (studio_group != 'Independent')
Window:  1990-2014 (training); 2015-2017 held out for sequential updates in allocate.py

Models
------
M1 (baseline)  : genre (17 binary) + budget tier (4 dummies, Micro baseline) + is_franchise
M2 (full)      : M1 + season (4 dummies, Summer baseline)
                     + decade (2 dummies, 1990s baseline)
                     + studio random effects (partial pooling across 11 groups)

Outputs written to data/model_output/
  trace_m1.nc       ArviZ InferenceData — M1 posterior
  trace_m2.nc       ArviZ InferenceData — M2 posterior
  m2_summary.csv    az.summary() for M2 (mean, sd, hdi_3%, hdi_97%, r_hat)
  model_meta.pkl    dict with WAIC scores, variable name lists, studio group list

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

GENRE_COLS   = [
    "genre_action", "genre_adventure", "genre_animation", "genre_comedy",
    "genre_crime", "genre_drama", "genre_family", "genre_fantasy",
    "genre_history", "genre_horror", "genre_music", "genre_mystery",
    "genre_romance", "genre_sci_fi", "genre_thriller", "genre_war", "genre_western",
]
TIER_ORDER   = ["Micro", "Indie", "Mid", "Tentpole", "Mega"]   # Micro = baseline (dropped)
SEASON_ORDER = ["Summer", "Dump", "Spring", "Fall", "Awards"]  # Summer = baseline (dropped)
DECADE_ORDER = ["1990s", "2000s", "2010s"]                     # 1990s = baseline (dropped)


def back_transform(arr):
    """Undo sqrt(roi + 1) → original ROI scale."""
    return np.asarray(arr) ** 2 - 1


def load_model_data(train_cutoff=2014):
    """
    Load and encode the training dataset.

    Returns a dict with keys:
      y             np.ndarray (N,)   — sqrt(roi + 1), the response
      X_genre       np.ndarray (N,17) — binary genre indicators
      X_tier        np.ndarray (N,4)  — budget tier dummies (Micro dropped)
      X_ip          np.ndarray (N,1)  — is_franchise binary flag
      X_season      np.ndarray (N,4)  — season dummies (Summer dropped)
      X_decade      np.ndarray (N,2)  — decade dummies (1990s dropped)
      studio_idx    np.ndarray (N,)   — integer index into studio_groups list
      n_studios     int
      studio_groups list[str]         — ordered list of studio group names
      df            pd.DataFrame      — filtered training dataframe
    """
    # TODO: read DATA_PATH, filter to studio_group != 'Independent' and year <= train_cutoff
    # TODO: build y = sqrt(df['roi'] + 1)
    # TODO: build X_genre from GENRE_COLS
    # TODO: build X_ip = (df['ip_type'] == 'Franchise').astype(float)
    # TODO: build X_tier using pd.get_dummies with TIER_ORDER, drop_first=True (Micro baseline)
    # TODO: build X_season using pd.get_dummies with SEASON_ORDER, drop_first=True (Summer baseline)
    # TODO: build X_decade using pd.get_dummies with DECADE_ORDER, drop_first=True (1990s baseline)
    # TODO: encode studio_idx as integer index into sorted(df['studio_group'].unique())
    pass


# ── 1. Load & prepare ─────────────────────────────────────────────────────────

# TODO: call load_model_data(), unpack the returned dict into local variables
# TODO: print a summary line: N films, N studio groups, year range


# ── 2. M1: genre + budget tier + IP (baseline model) ─────────────────────────

# TODO: build M1 with pm.Model():
#   priors:  alpha ~ Normal(0,1), beta_genre ~ Normal(0,1) shape=17,
#            beta_tier ~ Normal(0,1) shape=4, beta_ip ~ Normal(0,1), sigma ~ HalfNormal(1)
#   mu:      alpha + X_genre @ beta_genre + X_tier @ beta_tier + X_ip[:,0] * beta_ip
#   likelihood: pm.Normal('y_obs', mu=mu, sigma=sigma, observed=y)
#   sample:  draws=1000, tune=1000, chains=4, target_accept=0.9
#            idata_kwargs={'log_likelihood': True}  ← needed for WAIC
# TODO: save trace_m1.nc to OUT_DIR


# ── 3. M2: M1 + season + decade + studio random effects (full model) ──────────

# TODO: build M2 with pm.Model() — same fixed effects as M1, plus:
#   beta_season ~ Normal(0,1) shape=4
#   beta_decade ~ Normal(0,1) shape=2
#   non-centered studio random effect:
#     sigma_studio ~ HalfNormal(0.5)
#     z_studio     ~ Normal(0,1) shape=n_studios
#     alpha_studio  = pm.Deterministic('alpha_studio', z_studio * sigma_studio)
#   mu: add pt.dot(X_season, beta_season) + pt.dot(X_decade, beta_decade) + alpha_studio[studio_idx]
#   sample: draws=1000, tune=1500, chains=4, target_accept=0.92
#           idata_kwargs={'log_likelihood': True}
# TODO: save trace_m2.nc to OUT_DIR


# ── 4. WAIC comparison ────────────────────────────────────────────────────────

# TODO: az.waic() on both traces
# TODO: az.compare({'M1': trace_m1, 'M2': trace_m2}) and print the table
# TODO: note which model wins and by how much (d_waic, weight)


# ── 5. Posterior summaries ────────────────────────────────────────────────────

# TODO: az.summary(trace_m2, var_names=[all named params], hdi_prob=0.94)
# TODO: save to m2_summary.csv in OUT_DIR
# TODO: print the beta_genre and beta_tier rows so you can sanity-check the signs


# ── 6. Save metadata ──────────────────────────────────────────────────────────

# TODO: build a dict with waic_m1, waic_m2, genre_cols, tier_names, season_names,
#       decade_names, studio_groups, tier_order, season_order, decade_order
# TODO: pickle.dump to model_meta.pkl in OUT_DIR
# TODO: print "Done — outputs in {OUT_DIR}"
