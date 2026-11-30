"""
Compute posterior mean MSE for M1, M2, M3 on training and holdout data.
Saves data/model_output/mse_comparison.csv with columns:
  model, split, mse, rmse, n_films
Also saves data/model_output/log_revenue_dist.csv for QQ plot.

Run:  python scripts/modeling/secondary/evaluate_fit.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import arviz as az

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'primary'))
from fit_models import (
    DATA_PATH, OUT_DIR,
    load_model_data, assign_primary_genre, recode_budget_tier,
    PRIMARY_GENRES, SEASON_ORDER,
)


def build_design(df, studio_groups):
    """Build covariate matrices for a dataframe using training-time encodings."""
    log_revenue = np.log(df["revenue_adj"].values).astype(float)
    log_budget  = np.log(df["budget_adj"].values).astype(float)

    genre_cat = pd.Categorical(df["primary_genre"], categories=PRIMARY_GENRES)
    X_genre   = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)

    season_cat = pd.Categorical(df["season"], categories=SEASON_ORDER)
    X_season   = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)

    X_ip = (df["ip_type"] == "Franchise").values.astype(float)

    year_scaled = ((df["year"].values - 1990) / 10).astype(float)

    studio_map = {s: i for i, s in enumerate(studio_groups)}
    studio_idx = df["studio_group"].map(studio_map).fillna(0).values.astype(int)

    return log_revenue, log_budget, X_genre, X_season, X_ip, year_scaled, studio_idx


def posterior_mean_mu_m1(post, log_budget, X_genre):
    alpha       = post["alpha"].values.reshape(-1)           # (S,)
    beta_budget = post["beta_budget"].values.reshape(-1)     # (S,)
    beta_genre  = post["beta_genre"].values.reshape(-1, X_genre.shape[1])  # (S, G)

    # mu: (N, S)
    mu = (alpha[None, :]
          + np.outer(log_budget, beta_budget)
          + X_genre @ beta_genre.T)
    return mu.mean(axis=1)   # posterior mean per film


def posterior_mean_mu_m2(post, log_budget, X_genre, X_season, X_ip, year_scaled, studio_idx):
    alpha       = post["alpha"].values.reshape(-1)
    beta_budget = post["beta_budget"].values.reshape(-1)
    beta_genre  = post["beta_genre"].values.reshape(-1, X_genre.shape[1])
    beta_season = post["beta_season"].values.reshape(-1, X_season.shape[1])
    beta_ip     = post["beta_ip"].values.reshape(-1)
    beta_year   = post["beta_year"].values.reshape(-1)
    alpha_studio = post["alpha_studio"].values.reshape(-1, post["alpha_studio"].values.shape[-1])

    mu = (alpha[None, :]
          + np.outer(log_budget, beta_budget)
          + X_genre  @ beta_genre.T
          + X_season @ beta_season.T
          + np.outer(X_ip, beta_ip)
          + np.outer(year_scaled, beta_year)
          + alpha_studio[:, studio_idx].T)   # (N, S)
    return mu.mean(axis=1)


def posterior_mean_mu_m3(post, log_budget, X_genre, X_season, X_ip, year_scaled, studio_idx):
    alpha       = post["alpha"].values.reshape(-1)
    beta_budget = post["beta_budget"].values.reshape(-1)
    beta_genre  = post["beta_genre"].values.reshape(-1, X_genre.shape[1])
    beta_budget_genre = post["beta_budget_genre"].values.reshape(-1, X_genre.shape[1])
    beta_season = post["beta_season"].values.reshape(-1, X_season.shape[1])
    beta_ip     = post["beta_ip"].values.reshape(-1)
    beta_year   = post["beta_year"].values.reshape(-1)
    alpha_studio = post["alpha_studio"].values.reshape(-1, post["alpha_studio"].values.shape[-1])

    # genre-specific budget slope per film: (N, S)
    genre_slope_dev = X_genre @ beta_budget_genre.T   # (N, S)
    slope = beta_budget[None, :] + genre_slope_dev    # (N, S)

    mu = (alpha[None, :]
          + slope * log_budget[:, None]
          + X_genre  @ beta_genre.T
          + X_season @ beta_season.T
          + np.outer(X_ip, beta_ip)
          + np.outer(year_scaled, beta_year)
          + alpha_studio[:, studio_idx].T)
    return mu.mean(axis=1)


if __name__ == "__main__":

    # ── 1. Training data ──────────────────────────────────────────────────────
    print("Loading training data...")
    train_data = load_model_data(train_cutoff=2012)
    studio_groups = train_data["studio_groups"]

    log_rev_tr  = train_data["log_revenue"]
    log_bud_tr  = train_data["log_budget"]
    Xg_tr       = train_data["X_genre"]
    Xs_tr       = train_data["X_season"]
    Xip_tr      = train_data["X_ip"]
    yr_tr       = train_data["year_scaled"]
    sid_tr      = train_data["studio_idx"]

    # ── 2. Holdout data ───────────────────────────────────────────────────────
    print("Loading holdout data...")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_hold = df_full[df_full["year"] >= 2013].copy().reset_index(drop=True)
    df_hold["primary_genre"] = df_hold.apply(assign_primary_genre, axis=1)
    df_hold["budget_tier"]   = df_hold["budget_tier"].apply(recode_budget_tier)
    # Keep only studios seen in training
    df_hold = df_hold[df_hold["studio_group"].isin(studio_groups)].reset_index(drop=True)

    log_rev_ho, log_bud_ho, Xg_ho, Xs_ho, Xip_ho, yr_ho, sid_ho = build_design(
        df_hold, studio_groups
    )

    # ── 3. Load traces ────────────────────────────────────────────────────────
    print("Loading traces...")
    t1 = az.from_netcdf(os.path.join(OUT_DIR, "trace_m1.nc"))
    t2 = az.from_netcdf(os.path.join(OUT_DIR, "trace_m2.nc"))
    t3 = az.from_netcdf(os.path.join(OUT_DIR, "trace_m3.nc"))

    # Convert DataTree posterior to Dataset for array access
    p1 = t1.posterior.to_dataset()
    p2 = t2.posterior.to_dataset()
    p3 = t3.posterior.to_dataset()

    # ── 4. Compute MSE ────────────────────────────────────────────────────────
    rows = []
    for label, post, fn_tr, fn_ho in [
        ("M1", p1,
         lambda p: posterior_mean_mu_m1(p, log_bud_tr, Xg_tr),
         lambda p: posterior_mean_mu_m1(p, log_bud_ho, Xg_ho)),
        ("M2", p2,
         lambda p: posterior_mean_mu_m2(p, log_bud_tr, Xg_tr, Xs_tr, Xip_tr, yr_tr, sid_tr),
         lambda p: posterior_mean_mu_m2(p, log_bud_ho, Xg_ho, Xs_ho, Xip_ho, yr_ho, sid_ho)),
        ("M3", p3,
         lambda p: posterior_mean_mu_m3(p, log_bud_tr, Xg_tr, Xs_tr, Xip_tr, yr_tr, sid_tr),
         lambda p: posterior_mean_mu_m3(p, log_bud_ho, Xg_ho, Xs_ho, Xip_ho, yr_ho, sid_ho)),
    ]:
        print(f"  {label} train...", end=" ", flush=True)
        mu_tr = fn_tr(post)
        mse_tr = float(np.mean((mu_tr - log_rev_tr) ** 2))
        rows.append({"model": label, "split": "Train (1990-2012)", "mse": mse_tr,
                     "rmse": float(np.sqrt(mse_tr)), "n_films": len(log_rev_tr)})
        print(f"RMSE={np.sqrt(mse_tr):.4f}")

        print(f"  {label} holdout...", end=" ", flush=True)
        mu_ho = fn_ho(post)
        mse_ho = float(np.mean((mu_ho - log_rev_ho) ** 2))
        rows.append({"model": label, "split": "Holdout (2013-2017)", "mse": mse_ho,
                     "rmse": float(np.sqrt(mse_ho)), "n_films": len(log_rev_ho)})
        print(f"RMSE={np.sqrt(mse_ho):.4f}")

    mse_df = pd.DataFrame(rows)
    mse_df.to_csv(os.path.join(OUT_DIR, "mse_comparison.csv"), index=False)
    print(f"\nSaved mse_comparison.csv")
    print(mse_df.to_string(index=False))

    # ── 5. Save log-revenue values for QQ plot ────────────────────────────────
    qq_df = pd.DataFrame({"log_revenue": log_rev_tr})
    qq_df.to_csv(os.path.join(OUT_DIR, "log_revenue_dist.csv"), index=False)
    print(f"Saved log_revenue_dist.csv ({len(qq_df)} films)")

    # ── 6. M3 posterior summary (key parameters only) ─────────────────────────
    print("\nComputing M3 posterior summary...")
    genre_labels  = ["Animation","Horror","Sci-Fi/Fantasy","Action/Adventure","Comedy","Drama/Thriller"]
    season_labels = ["Spring","Dump","Fall","Awards"]

    def summarise(arr, name):
        flat = arr.reshape(-1)
        return {
            "param": name,
            "mean":  float(flat.mean()),
            "sd":    float(flat.std()),
            "hdi_3": float(np.percentile(flat, 3)),
            "hdi_97": float(np.percentile(flat, 97)),
        }

    rows3 = []
    rows3.append(summarise(p3["alpha"].values,       "Intercept"))
    rows3.append(summarise(p3["beta_budget"].values, "Budget elasticity (global)"))
    rows3.append(summarise(p3["beta_ip"].values,     "Franchise vs Original"))
    rows3.append(summarise(p3["beta_year"].values,   "Year trend (per decade)"))
    rows3.append(summarise(p3["sigma"].values,       "Residual SD"))
    rows3.append(summarise(p3["tau"].values,         "Studio RE scale"))

    bg = p3["beta_budget_genre"].values.reshape(-1, len(genre_labels))
    bb = p3["beta_budget"].values.reshape(-1)
    for i, g in enumerate(genre_labels):
        rows3.append(summarise(bb + bg[:, i], f"Elasticity: {g}"))

    bs = p3["beta_season"].values.reshape(-1, len(season_labels))
    for i, s in enumerate(season_labels):
        rows3.append(summarise(bs[:, i], f"Season: {s} vs Summer"))

    bg2 = p3["beta_genre"].values.reshape(-1, len(genre_labels))
    for i, g in enumerate(genre_labels):
        rows3.append(summarise(bg2[:, i], f"Genre intercept: {g}"))

    m3_sum = pd.DataFrame(rows3)
    m3_sum.to_csv(os.path.join(OUT_DIR, "m3_summary.csv"), index=False)
    print(f"Saved m3_summary.csv ({len(m3_sum)} parameters)")
    print(m3_sum.to_string(index=False))
