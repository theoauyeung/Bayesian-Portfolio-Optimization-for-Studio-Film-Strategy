"""
Diagnostic 1: Rank all arms by expected profit, decompose predictor contributions.
Diagnostic 2: Re-score arms under standardized predictors (franchise fixed, studio RE zeroed).
Diagnostic 3: Diversification sensitivity -- max_per_genre in {unconstrained, 6, 5, 4}.

Outputs (all in data/model_output/):
  arm_ranking.csv          -- all arms ranked by E[profit], with decomposition
  arm_standardized.csv     -- arm ranking under franchise=0 and franchise=1
  diversification_sensitivity.csv -- portfolio outcomes by genre cap

Run:  python scripts/modeling/rank_arms.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import arviz as az

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'primary'))
from fit_models import DATA_PATH, OUT_DIR, load_model_data, assign_primary_genre, recode_budget_tier
from optimize_portfolio import (
    build_arms, arm_covariates, flatten_posterior,
    predict_log_mu, mu_to_profit, compute_portfolio_constraints,
    exact_knapsack,
)

# ── Load data and model ───────────────────────────────────────────────────────
print("Loading training data and model artifacts...")
train_data = load_model_data(train_cutoff=2012)

df_full = pd.read_csv(DATA_PATH)
df_full = df_full[df_full["studio_group"] != "Independent"].copy()
df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)
df_train = df_full[df_full["year"] <= 2012].copy()

with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
    meta = pickle.load(f)

trace = az.from_netcdf(os.path.join(OUT_DIR, "trace_m3.nc"))
post  = flatten_posterior(trace)

arms_df = build_arms(df_train)
n_films, total_budget = compute_portfolio_constraints(df_train)

studio_name = "Universal"
studio_idx  = meta["studio_groups"].index(studio_name)
S = post["alpha"].shape[0]

print(f"  {len(arms_df)} arms | {n_films} films/yr | ${total_budget/1e6:.0f}M budget | studio={studio_name}")

# ── Diagnostic 1: Full arm ranking with decomposition ─────────────────────────
print("\n[Diag 1] Scoring all arms (Universal studio RE)...")

mu_draws    = predict_log_mu(arms_df, post, studio_idx)        # (S, n_arms)
profit_draws = mu_to_profit(mu_draws, arms_df["budget_mid"].values, post["sigma"])
mean_profit  = profit_draws.mean(axis=0)
std_profit   = profit_draws.std(axis=0)
mean_revenue = np.exp(mu_draws + 0.5 * post["sigma"][:, None] ** 2).mean(axis=0)

# Decompose mu into additive components for each arm (using posterior means)
alpha_m       = post["alpha"].mean()
beta_b_m      = post["beta_budget"].mean()
beta_g_m      = post["beta_genre"].mean(axis=0)       # (6,)
beta_bg_m     = post["beta_budget_genre"].mean(axis=0) # (6,)
beta_s_m      = post["beta_season"].mean(axis=0)      # (4,)
beta_ip_m     = post["beta_ip"].mean()
beta_yr_m     = post["beta_year"].mean()
alpha_stu_m   = post["alpha_studio"].mean(axis=0)     # (n_studios,)

rows = []
for i, (arm_id, arm) in enumerate(arms_df.iterrows()):
    cov = arm_covariates(arm, year_val=2013)
    lb  = cov["log_budget"]
    Xg  = cov["X_genre"]
    Xs  = cov["X_season"]
    xip = cov["X_ip"]
    yr  = cov["year_scaled"]

    genre_slope = beta_b_m + float(beta_bg_m @ Xg)   # genre-specific elasticity contribution
    contrib_budget  = genre_slope * lb
    contrib_genre   = float(beta_g_m @ Xg)
    contrib_season  = float(beta_s_m @ Xs)
    contrib_ip      = beta_ip_m * xip
    contrib_studio  = float(alpha_stu_m[studio_idx])
    contrib_year    = beta_yr_m * yr
    mu_check        = alpha_m + contrib_budget + contrib_genre + contrib_season + contrib_ip + contrib_studio + contrib_year

    rows.append({
        "arm_id":           arm_id,
        "genre":            arm["primary_genre"],
        "tier":             arm["budget_tier"],
        "season":           arm["season"],
        "n_hist_films":     int(arm["n_films"]),
        "budget_M":         arm["budget_mid"] / 1e6,
        "franchise_rate":   round(arm["is_franchise"], 3),
        "mean_revenue_M":   round(mean_revenue[i] / 1e6, 1),
        "mean_profit_M":    round(mean_profit[i] / 1e6, 1),
        "std_profit_M":     round(std_profit[i] / 1e6, 1),
        "profit_per_dollar": round(mean_profit[i] / arm["budget_mid"], 3),
        "contrib_budget_slope": round(contrib_budget, 3),
        "contrib_genre_intercept": round(contrib_genre, 3),
        "contrib_season":   round(contrib_season, 3),
        "contrib_franchise": round(contrib_ip, 3),
        "contrib_studio_re": round(contrib_studio, 3),
        "mu_reconstituted": round(mu_check, 3),
    })

rank_df = pd.DataFrame(rows).sort_values("mean_profit_M", ascending=False).reset_index(drop=True)
rank_df.index += 1
rank_df.to_csv(os.path.join(OUT_DIR, "arm_ranking.csv"))
print(f"  Saved arm_ranking.csv ({len(rank_df)} arms)")
print(rank_df[["arm_id","franchise_rate","mean_profit_M","contrib_franchise","contrib_budget_slope","contrib_genre_intercept"]].head(15).to_string())

# ── Diagnostic 2: Standardized re-scoring ─────────────────────────────────────
print("\n[Diag 2] Re-scoring under standardized predictors...")

def rescore_arms(arms_df, post, studio_idx, franchise_override=None, zero_studio_re=False, zero_genre_re=False):
    """Re-score arms with controlled predictor values."""
    out_rows = []
    sigma2 = post["sigma"][:, None] ** 2

    alpha_stu = post["alpha_studio"].copy()
    if zero_studio_re:
        alpha_stu = np.zeros_like(alpha_stu)

    beta_g = post["beta_genre"].copy()
    if zero_genre_re:
        beta_g = np.zeros_like(beta_g)

    for i, (arm_id, arm) in enumerate(arms_df.iterrows()):
        cov = arm_covariates(arm, year_val=2013)
        lb  = cov["log_budget"]
        Xg  = cov["X_genre"]
        Xs  = cov["X_season"]
        xip = float(arm["is_franchise"]) if franchise_override is None else franchise_override
        yr  = cov["year_scaled"]

        if "beta_budget_genre" in post:
            budget_slope = post["beta_budget"][:, None] + (post["beta_budget_genre"] @ Xg)[:, None]
        else:
            budget_slope = post["beta_budget"][:, None]

        mu = (
            post["alpha"][:, None]
            + budget_slope * lb
            + (beta_g @ Xg)[:, None]
            + (post["beta_season"] @ Xs)[:, None]
            + post["beta_ip"][:, None] * xip
            + post["beta_year"][:, None] * yr
            + alpha_stu[:, studio_idx, None]
        )  # (S, 1)

        exp_rev    = np.exp(mu + 0.5 * sigma2).mean()
        exp_profit = (exp_rev - arm["budget_mid"])
        out_rows.append({
            "arm_id":          arm_id,
            "genre":           arm["primary_genre"],
            "tier":            arm["budget_tier"],
            "season":          arm["season"],
            "franchise_used":  xip if franchise_override is not None else arm["is_franchise"],
            "mean_profit_M":   round(exp_profit / 1e6, 1),
        })
    return pd.DataFrame(out_rows).sort_values("mean_profit_M", ascending=False).reset_index(drop=True)

std_fr0  = rescore_arms(arms_df, post, studio_idx, franchise_override=0.0)
std_fr1  = rescore_arms(arms_df, post, studio_idx, franchise_override=1.0)
std_no_stu = rescore_arms(arms_df, post, studio_idx, zero_studio_re=True)

# Merge for comparison
base_rank = rank_df[["arm_id","genre","tier","season","franchise_rate","mean_profit_M"]].copy()
base_rank.columns = ["arm_id","genre","tier","season","franchise_rate","profit_baseline_M"]

fr0  = std_fr0[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_franchise0_M"})
fr1  = std_fr1[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_franchise1_M"})
nostu = std_no_stu[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_no_studio_re_M"})

std_df = base_rank.merge(fr0).merge(fr1).merge(nostu)
std_df["franchise_lift_M"] = std_df["profit_franchise1_M"] - std_df["profit_franchise0_M"]
std_df = std_df.sort_values("profit_baseline_M", ascending=False).reset_index(drop=True)
std_df.index += 1
std_df.to_csv(os.path.join(OUT_DIR, "arm_standardized.csv"))
print(f"  Saved arm_standardized.csv")
print("\n  Top 10 arms -- baseline vs franchise=0 vs franchise=1:")
print(std_df[["arm_id","franchise_rate","profit_baseline_M","profit_franchise0_M","profit_franchise1_M"]].head(10).to_string())

# Check genre rankings under franchise=0
print("\n  Top genre per tier under franchise=0:")
fr0_top = std_fr0.groupby(["genre","tier"]).first().reset_index()
print(fr0_top.sort_values("mean_profit_M", ascending=False).head(10).to_string())

# ── Diagnostic 3: Diversification sensitivity ─────────────────────────────────
print("\n[Diag 3] Diversification sensitivity (max_per_genre constraints)...")

# Score arms (baseline)
arm_scores  = mean_profit
arm_costs   = arms_df["budget_mid"].values
arm_genres  = arms_df["primary_genre"].values
n_arms      = len(arms_df)

def constrained_knapsack(scores, arm_costs, arm_genres, total_budget, n_films, max_per_genre=None):
    """
    Integer knapsack with optional per-genre cap.
    Uses greedy enumeration: enumerate tier-count triples, within each tier
    pick best arms respecting genre cap.
    """
    from itertools import product as iproduct

    costs_m  = np.round(arm_costs / 1e6).astype(int)
    budget_m = int(round(total_budget / 1e6))
    n        = int(n_films)
    unique_costs = sorted(set(costs_m))
    n_tiers = len(unique_costs)

    # Group arms by tier
    tier_groups = {c: np.where(costs_m == c)[0] for c in unique_costs}

    best_profit = -np.inf
    best_alloc  = np.zeros(n_arms, dtype=int)

    # Enumerate how many films to put in each tier
    tier_counts_range = [range(n + 1)] * n_tiers
    for counts in iproduct(*tier_counts_range):
        if sum(counts) != n:
            continue
        if sum(c * k for c, k in zip(unique_costs, counts)) > budget_m:
            continue

        # For this tier allocation, greedily pick best arms respecting genre cap
        alloc = np.zeros(n_arms, dtype=int)
        genre_used = {}
        total_p = 0.0

        for c, k in zip(unique_costs, counts):
            if k == 0:
                continue
            idxs = tier_groups[c]
            # Sort arms in this tier by score descending
            sorted_idxs = idxs[np.argsort(-scores[idxs])]
            remaining = k
            for idx in sorted_idxs:
                if remaining == 0:
                    break
                g = arm_genres[idx]
                cap = max_per_genre if max_per_genre is not None else n
                already = genre_used.get(g, 0)
                can_take = min(remaining, cap - already)
                if can_take <= 0:
                    continue
                alloc[idx] += can_take
                genre_used[g] = already + can_take
                total_p += can_take * scores[idx]
                remaining -= can_take

            if remaining > 0:
                # Could not fill tier -- skip this allocation
                total_p = -np.inf
                break

        if total_p > best_profit:
            best_profit = total_p
            best_alloc  = alloc.copy()

    return best_alloc, best_profit

div_rows = []
for cap in [None, 6, 5, 4, 3, 2]:
    alloc, profit = constrained_knapsack(
        arm_scores, arm_costs, arm_genres, total_budget, n_films, max_per_genre=cap
    )
    selected = arms_df.iloc[np.where(alloc > 0)[0]].copy()
    selected["count"] = alloc[alloc > 0]
    genre_counts = selected.groupby("primary_genre")["count"].sum().to_dict()
    n_genres = len(genre_counts)
    exp_profit_M = profit / 1e6

    div_rows.append({
        "max_per_genre": cap if cap is not None else "unconstrained",
        "expected_profit_M": round(exp_profit_M, 1),
        "n_distinct_genres": n_genres,
        "genre_counts": str(genre_counts),
        "profit_loss_vs_unconstrained_M": None,  # fill below
    })
    print(f"  cap={str(cap):>13}: E[profit]=${exp_profit_M:.1f}M | {n_genres} genres | {genre_counts}")

# Fill profit loss
unconstrained_profit = div_rows[0]["expected_profit_M"]
for r in div_rows:
    r["profit_loss_vs_unconstrained_M"] = round(unconstrained_profit - r["expected_profit_M"], 1)

div_df = pd.DataFrame(div_rows)
div_df.to_csv(os.path.join(OUT_DIR, "diversification_sensitivity.csv"), index=False)
print(f"\n  Saved diversification_sensitivity.csv")
print(div_df.to_string(index=False))
