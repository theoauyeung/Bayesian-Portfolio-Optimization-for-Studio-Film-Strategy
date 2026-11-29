"""
Bayesian hierarchical model for studio film revenue.

Response:  log(revenue_adj)  — lognormal model; back-transform via exp() for dollar quantities
Scope:     major studios only (studio_group != 'Independent')
Window:    1990-2012 (training); 2013-2017 held out for backtesting in allocate.py

Models
------
M1 (baseline)  : log(budget_adj) + primary genre dummies
M2 (full)      : M1 + is_franchise + season dummies + year (linear trend)
                     + studio random effects (partial pooling across 10 groups)

Primary genre hierarchy (priority order for multi-genre films):
  Animation > Horror > Sci-Fi/Fantasy > Action/Adventure > Comedy > Drama/Thriller > Other

Outputs written to data/model_output/
  trace_m1.nc         ArviZ InferenceData — M1 posterior
  trace_m2.nc         ArviZ InferenceData — M2 posterior
  loo_comparison.csv  LOO scores for M1 and M2
  m2_summary.csv      az.summary() for M2 (mean, sd, hdi_3%, hdi_97%, r_hat)
  model_meta.pkl      dict with LOO scores, variable name lists, studio group list,
                      primary genre mapping, tier budgets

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
# A film gets the first genre in this list for which any indicator flag is active.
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

# 3-level budget tiers collapsed from the original 5
TIER_ORDER = ["Low", "Mid", "High"]   # Low <$40M, Mid $40-120M, High >$120M

# 5 release seasons in data; Summer = baseline (dropped in dummies)
SEASON_ORDER = ["Summer", "Spring", "Dump", "Fall", "Awards"]

# Representative production budget midpoints per tier (2017 USD)
TIER_BUDGETS = {
    "Low":  20_000_000,
    "Mid":  70_000_000,
    "High": 180_000_000,
}


def assign_primary_genre(row):
    """Assign a single primary genre to a film via GENRE_HIERARCHY priority order."""
    for genre_name, cols in GENRE_HIERARCHY:
        if any(row[col] == 1 for col in cols):
            return genre_name
    return "Other"


def recode_budget_tier(tier_str):
    """Map original 5-level budget_tier to 3-level TIER_ORDER."""
    mapping = {
        "Micro":    "Low",
        "Indie":    "Low",
        "Mid":      "Mid",
        "Tentpole": "High",
        "Mega":     "High",
    }
    return mapping[tier_str]


def load_model_data(train_cutoff=2012):
    """
    Load and encode the training dataset.

    Returns a dict with keys:
      log_revenue   np.ndarray (N,)
      log_budget    np.ndarray (N,)
      X_genre       np.ndarray (N, 6)   — primary genre dummies, Other = baseline dropped
      X_season      np.ndarray (N, 4)   — season dummies, Summer = baseline dropped
      X_ip          np.ndarray (N,)     — is_franchise binary (Franchise=1, all else=0)
      year_scaled   np.ndarray (N,)     — (year - 1990) / 10
      studio_idx    np.ndarray (N,)     — integer index into studio_groups
      n_studios     int
      studio_groups list[str]           — sorted list of studio group names
      df            pd.DataFrame        — filtered dataframe with primary_genre column
    """
    df = pd.read_csv(DATA_PATH)
    df = df[df["studio_group"] != "Independent"].copy()
    df = df[df["year"] <= train_cutoff].copy().reset_index(drop=True)

    df["primary_genre"] = df.apply(assign_primary_genre, axis=1)
    df["budget_tier"]   = df["budget_tier"].apply(recode_budget_tier)

    log_revenue = np.log(df["revenue_adj"].values).astype(float)
    log_budget  = np.log(df["budget_adj"].values).astype(float)

    # Primary genre dummies — Other is baseline, so drop it explicitly
    genre_cat = pd.Categorical(df["primary_genre"], categories=PRIMARY_GENRES)
    X_genre = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)

    # Season dummies — Summer is baseline
    season_cat = pd.Categorical(df["season"], categories=SEASON_ORDER)
    X_season = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)

    # Franchise binary flag
    X_ip = (df["ip_type"] == "Franchise").values.astype(float)

    # Centered time trend
    year_scaled = ((df["year"].values - 1990) / 10).astype(float)

    # Studio integer index
    studio_groups = sorted(df["studio_group"].unique())
    studio_map    = {s: i for i, s in enumerate(studio_groups)}
    studio_idx    = df["studio_group"].map(studio_map).values.astype(int)

    return {
        "log_revenue":  log_revenue,
        "log_budget":   log_budget,
        "X_genre":      X_genre,
        "X_season":     X_season,
        "X_ip":         X_ip,
        "year_scaled":  year_scaled,
        "studio_idx":   studio_idx,
        "n_studios":    len(studio_groups),
        "studio_groups": studio_groups,
        "df":           df,
    }


if __name__ == "__main__":

    # ── 1. Load & prepare ─────────────────────────────────────────────────────
    print("Loading data...")
    data = load_model_data(train_cutoff=2012)

    log_revenue  = data["log_revenue"]
    log_budget   = data["log_budget"]
    X_genre      = data["X_genre"]
    X_season     = data["X_season"]
    X_ip         = data["X_ip"]
    year_scaled  = data["year_scaled"]
    studio_idx   = data["studio_idx"]
    n_studios    = data["n_studios"]
    studio_groups = data["studio_groups"]
    df           = data["df"]

    n_genres  = X_genre.shape[1]   # 6  (Other dropped)
    n_seasons = X_season.shape[1]  # 4  (Summer dropped)

    print(f"  {len(log_revenue)} films | "
          f"{df['year'].min()}-{df['year'].max()} | "
          f"{n_studios} studios | "
          f"{n_genres} genre dummies | "
          f"{n_seasons} season dummies")
    print(f"  Primary genre counts:\n{df['primary_genre'].value_counts()}")
    print(f"  Budget tier counts:\n{df['budget_tier'].value_counts()}")

    # ── 2. M1: log(budget) + primary genre ───────────────────────────────────
    print("\nFitting M1...")
    with pm.Model() as m1:
        alpha       = pm.Normal("alpha",       mu=0, sigma=1)
        beta_budget = pm.Normal("beta_budget", mu=0, sigma=1)
        beta_genre  = pm.Normal("beta_genre",  mu=0, sigma=1, shape=n_genres)
        sigma       = pm.HalfNormal("sigma",   sigma=1)

        mu = alpha + beta_budget * log_budget + pt.dot(X_genre, beta_genre)
        pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=log_revenue)

        trace_m1 = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            return_inferencedata=True,
            random_seed=42,
        )
    pm.compute_log_likelihood(trace_m1, model=m1)

    trace_m1.to_netcdf(os.path.join(OUT_DIR, "trace_m1.nc"))
    print("  M1 saved.")

    # ── 3. M2: M1 + franchise + season + year + studio random effects ─────────
    print("\nFitting M2...")
    with pm.Model() as m2:
        alpha       = pm.Normal("alpha",       mu=0, sigma=1)
        beta_budget = pm.Normal("beta_budget", mu=0, sigma=1)
        beta_genre  = pm.Normal("beta_genre",  mu=0, sigma=1, shape=n_genres)
        beta_season = pm.Normal("beta_season", mu=0, sigma=1, shape=n_seasons)
        beta_ip     = pm.Normal("beta_ip",     mu=0, sigma=1)
        beta_year   = pm.Normal("beta_year",   mu=0, sigma=1)

        # Non-centered parameterisation for studio random effects
        tau      = pm.HalfNormal("tau",      sigma=0.5)
        z_studio = pm.Normal("z_studio",     mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * tau)

        sigma = pm.HalfNormal("sigma", sigma=1)

        mu = (alpha
              + beta_budget * log_budget
              + pt.dot(X_genre,  beta_genre)
              + pt.dot(X_season, beta_season)
              + beta_ip   * X_ip
              + beta_year * year_scaled
              + alpha_studio[studio_idx])

        pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=log_revenue)

        trace_m2 = pm.sample(
            draws=1000, tune=1500, chains=4, target_accept=0.92,
            return_inferencedata=True,
            random_seed=42,
        )
    pm.compute_log_likelihood(trace_m2, model=m2)

    trace_m2.to_netcdf(os.path.join(OUT_DIR, "trace_m2.nc"))
    print("  M2 saved.")

    # ── 4. LOO model comparison ───────────────────────────────────────────────
    print("\nComputing LOO...")
    loo_m1 = az.loo(trace_m1)
    loo_m2 = az.loo(trace_m2)

    loo_comp = az.compare({"M1_baseline": trace_m1, "M2_full": trace_m2})
    print(loo_comp)

    loo_comp.to_csv(os.path.join(OUT_DIR, "loo_comparison.csv"))

    elpd_diff = float(loo_m2.elpd_loo) - float(loo_m1.elpd_loo)
    print(f"\n  elpd_diff (M2 - M1): {elpd_diff:+.1f}  "
          f"({'M2 better' if elpd_diff > 0 else 'M1 better'})")

    # ── 5. Posterior summaries ────────────────────────────────────────────────
    print("\nSummarising M2 posterior...")
    var_names = [
        "alpha", "beta_budget", "beta_genre", "beta_season",
        "beta_ip", "beta_year", "tau", "sigma",
    ]
    summary = az.summary(trace_m2, var_names=var_names, ci_prob=0.94)
    summary.to_csv(os.path.join(OUT_DIR, "m2_summary.csv"))

    # Attach readable labels to beta_genre rows
    genre_labels  = [g for g, _ in GENRE_HIERARCHY]   # 6 names, Other dropped
    season_labels = SEASON_ORDER[1:]                   # 4 names, Summer dropped
    print("\n  Genre effects (log Revenue scale):")
    for i, name in enumerate(genre_labels):
        row = summary.loc[f"beta_genre[{i}]"]
        print(f"    {name:20s}  mean={row['mean']:+.3f}  "
              f"94% HDI [{row['hdi_3%']:+.3f}, {row['hdi_97%']:+.3f}]")

    # ── 6. Key posterior probabilities ───────────────────────────────────────
    print("\n  Posterior probabilities:")
    post = trace_m2.posterior

    # P(franchise > original | data)
    beta_ip_flat = post["beta_ip"].values.flatten()
    p_franchise  = (beta_ip_flat > 0).mean()
    print(f"    P(Franchise > Original | data) = {p_franchise:.2f}")

    # P(genre A > genre B | data) for selected interesting pairs
    beta_genre_flat = post["beta_genre"].values.reshape(-1, n_genres)
    pairs = [
        ("Animation",        "Drama/Thriller"),
        ("Horror",           "Drama/Thriller"),
        ("Action/Adventure", "Comedy"),
        ("Sci-Fi/Fantasy",   "Comedy"),
    ]
    idx = {name: i for i, name in enumerate(genre_labels)}
    for g1, g2 in pairs:
        if g1 in idx and g2 in idx:
            p = (beta_genre_flat[:, idx[g1]] > beta_genre_flat[:, idx[g2]]).mean()
            print(f"    P({g1} > {g2} | data) = {p:.2f}")

    # ── 7. M3: genre × budget interaction ────────────────────────────────────
    print("\nFitting M3 (genre × budget interaction)...")
    with pm.Model() as m3:
        alpha       = pm.Normal("alpha",       mu=0, sigma=1)
        beta_budget = pm.Normal("beta_budget", mu=0, sigma=1)

        # Genre main effects
        beta_genre  = pm.Normal("beta_genre",  mu=0, sigma=1,   shape=n_genres)
        # Genre-specific budget elasticity deviations from global slope
        beta_budget_genre = pm.Normal("beta_budget_genre", mu=0, sigma=0.5, shape=n_genres)

        beta_season = pm.Normal("beta_season", mu=0, sigma=1,   shape=n_seasons)
        beta_ip     = pm.Normal("beta_ip",     mu=0, sigma=1)
        beta_year   = pm.Normal("beta_year",   mu=0, sigma=1)

        tau      = pm.HalfNormal("tau",    sigma=0.5)
        z_studio = pm.Normal("z_studio",   mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * tau)

        sigma = pm.HalfNormal("sigma", sigma=1)

        # Per-observation effective budget slope (N,)
        genre_budget_slope = beta_budget + pt.dot(X_genre, beta_budget_genre)

        mu = (alpha
              + genre_budget_slope * log_budget
              + pt.dot(X_genre,  beta_genre)
              + pt.dot(X_season, beta_season)
              + beta_ip   * X_ip
              + beta_year * year_scaled
              + alpha_studio[studio_idx])

        pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=log_revenue)

        trace_m3 = pm.sample(
            draws=1000, tune=1500, chains=4, target_accept=0.92,
            return_inferencedata=True,
            random_seed=42,
        )
    pm.compute_log_likelihood(trace_m3, model=m3)

    trace_m3.to_netcdf(os.path.join(OUT_DIR, "trace_m3.nc"))
    print("  M3 saved.")

    # M3 LOO
    loo_m3   = az.loo(trace_m3)
    loo_comp3 = az.compare({"M2_full": trace_m2, "M3_interaction": trace_m3})
    print(loo_comp3.to_string())

    # Genre-specific budget elasticities
    post3 = trace_m3.posterior
    beta_budget_genre_flat = post3["beta_budget_genre"].values.reshape(-1, n_genres)
    print("\n  Genre-specific budget elasticity (beta_budget + beta_budget_genre[i]):")
    beta_budget_flat3 = post3["beta_budget"].values.flatten()
    for i, name in enumerate(genre_labels):
        eff = beta_budget_flat3 + beta_budget_genre_flat[:, i]
        print(f"    {name:20s}  mean={eff.mean():+.3f}  "
              f"P(>global) = {(beta_budget_genre_flat[:, i] > 0).mean():.2f}")

    # ── 8. Save metadata ──────────────────────────────────────────────────────
    meta = {
        "loo_m1":          float(loo_m1.elpd),
        "loo_m2":          float(loo_m2.elpd),
        "loo_m3":          float(loo_m3.elpd),
        "primary_genres":  PRIMARY_GENRES,
        "genre_hierarchy": GENRE_HIERARCHY,
        "genre_labels":    genre_labels,
        "genre_cols":      GENRE_COLS,
        "tier_order":      TIER_ORDER,
        "tier_budgets":    TIER_BUDGETS,
        "season_order":    SEASON_ORDER,
        "season_labels":   season_labels,
        "studio_groups":   studio_groups,
        "train_cutoff":    2012,
        "n_genres":        n_genres,
        "n_seasons":       n_seasons,
        "n_studios":       n_studios,
    }
    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"\nDone — outputs in {OUT_DIR}")
