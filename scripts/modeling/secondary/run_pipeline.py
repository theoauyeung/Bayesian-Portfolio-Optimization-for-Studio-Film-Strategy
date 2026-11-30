"""
Single-entry-point results generator.

Steps 1 and 3 call fit_models.py / optimize_portfolio.py as subprocesses (they also export
functions used by notebooks, so they stay as separate files).

Steps 2, 4, 5, 6, 7 run inline — their logic was previously split across
evaluate_fit.py, genre_cap_sensitivity.py, rank_arms.py,
validate.py, and genre_classification_sensitivity.py (all now deleted).

Skips any step whose guard files already exist on disk.

Usage
-----
  python scripts/modeling/run_pipeline.py          # skip existing outputs
  python scripts/modeling/run_pipeline.py --force  # refit everything
  python scripts/modeling/run_pipeline.py --step 5 # run only step 5
"""

import os
import sys
import time
import pickle
import argparse
import subprocess
from itertools import product as iproduct

import numpy as np
import pandas as pd
import arviz as az

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PRIMARY_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "primary"))
OUT_DIR     = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../data/model_output"))
PROJECT     = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

sys.path.insert(0, PRIMARY_DIR)
sys.path.insert(0, SCRIPT_DIR)
from fit_models import (
    DATA_PATH, PRIMARY_GENRES, GENRE_COLS,
    TIER_ORDER, TIER_BUDGETS, SEASON_ORDER,
    load_model_data, assign_primary_genre, recode_budget_tier,
)
from optimize_portfolio import (
    build_arms, arm_covariates, flatten_posterior,
    predict_log_mu, mu_to_profit, compute_portfolio_constraints,
    exact_knapsack, evaluate_strategy, studio_feasible_arms,
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def out(filename):
    return os.path.join(OUT_DIR, filename)

def exists(filename):
    return os.path.exists(out(filename))

def constrained_knapsack(scores, arm_costs, arm_genres, total_budget, n_films,
                          max_per_genre=None):
    """Integer knapsack with optional per-genre cap."""
    costs_m      = np.round(arm_costs / 1e6).astype(int)
    budget_m     = int(round(total_budget / 1e6))
    n            = int(n_films)
    unique_costs = sorted(set(costs_m))
    tier_groups  = {c: np.where(costs_m == c)[0] for c in unique_costs}

    best_profit = -np.inf
    best_alloc  = np.zeros(len(scores), dtype=int)

    for counts in iproduct(*[range(n + 1)] * len(unique_costs)):
        if sum(counts) != n:
            continue
        if sum(c * k for c, k in zip(unique_costs, counts)) > budget_m:
            continue

        alloc      = np.zeros(len(scores), dtype=int)
        genre_used = {}
        total_p    = 0.0
        feasible   = True

        for c, k in zip(unique_costs, counts):
            if k == 0:
                continue
            remaining = k
            for idx in tier_groups[c][np.argsort(-scores[tier_groups[c]])]:
                if remaining == 0:
                    break
                g        = arm_genres[idx]
                cap      = max_per_genre if max_per_genre is not None else n
                already  = genre_used.get(g, 0)
                can_take = min(remaining, cap - already)
                if can_take <= 0:
                    continue
                alloc[idx]     += can_take
                genre_used[g]   = already + can_take
                total_p        += can_take * float(scores[idx])
                remaining      -= can_take
            if remaining > 0:
                feasible = False
                break

        if feasible and total_p > best_profit:
            best_profit = total_p
            best_alloc  = alloc.copy()

    return best_alloc, best_profit


# ── Step 2: MSE / posterior summary ──────────────────────────────────────────

def _build_design(df, studio_groups):
    log_revenue = np.log(df["revenue_adj"].values).astype(float)
    log_budget  = np.log(df["budget_adj"].values).astype(float)
    genre_cat   = pd.Categorical(df["primary_genre"], categories=PRIMARY_GENRES)
    X_genre     = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)
    season_cat  = pd.Categorical(df["season"], categories=SEASON_ORDER)
    X_season    = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)
    X_ip        = (df["ip_type"] == "Franchise").values.astype(float)
    year_scaled = ((df["year"].values - 1990) / 10).astype(float)
    studio_map  = {s: i for i, s in enumerate(studio_groups)}
    studio_idx  = df["studio_group"].map(studio_map).fillna(0).values.astype(int)
    return log_revenue, log_budget, X_genre, X_season, X_ip, year_scaled, studio_idx


def _pm_m1(post, lb, Xg):
    alpha = post["alpha"].values.reshape(-1)
    bb    = post["beta_budget"].values.reshape(-1)
    bg    = post["beta_genre"].values.reshape(-1, Xg.shape[1])
    return (alpha[None, :] + np.outer(lb, bb) + Xg @ bg.T).mean(axis=1)


def _pm_m2(post, lb, Xg, Xs, Xi, yr, sid):
    alpha = post["alpha"].values.reshape(-1)
    bb    = post["beta_budget"].values.reshape(-1)
    bg    = post["beta_genre"].values.reshape(-1, Xg.shape[1])
    bs    = post["beta_season"].values.reshape(-1, Xs.shape[1])
    bi    = post["beta_ip"].values.reshape(-1)
    by    = post["beta_year"].values.reshape(-1)
    ast   = post["alpha_studio"].values.reshape(-1, post["alpha_studio"].values.shape[-1])
    mu = (alpha[None, :] + np.outer(lb, bb) + Xg @ bg.T + Xs @ bs.T
          + np.outer(Xi, bi) + np.outer(yr, by) + ast[:, sid].T)
    return mu.mean(axis=1)


def _pm_m3(post, lb, Xg, Xs, Xi, yr, sid):
    alpha = post["alpha"].values.reshape(-1)
    bb    = post["beta_budget"].values.reshape(-1)
    bg    = post["beta_genre"].values.reshape(-1, Xg.shape[1])
    bbg   = post["beta_budget_genre"].values.reshape(-1, Xg.shape[1])
    bs    = post["beta_season"].values.reshape(-1, Xs.shape[1])
    bi    = post["beta_ip"].values.reshape(-1)
    by    = post["beta_year"].values.reshape(-1)
    ast   = post["alpha_studio"].values.reshape(-1, post["alpha_studio"].values.shape[-1])
    slope = bb[None, :] + Xg @ bbg.T
    mu = (alpha[None, :] + slope * lb[:, None] + Xg @ bg.T + Xs @ bs.T
          + np.outer(Xi, bi) + np.outer(yr, by) + ast[:, sid].T)
    return mu.mean(axis=1)


def run_compute_mse():
    print("\n[Step 2] MSE / posterior summary")
    train_data    = load_model_data(train_cutoff=2012)
    studio_groups = train_data["studio_groups"]
    lr_tr, lb_tr, Xg_tr, Xs_tr, Xi_tr, yr_tr, sid_tr = (
        train_data["log_revenue"], train_data["log_budget"],
        train_data["X_genre"], train_data["X_season"],
        train_data["X_ip"], train_data["year_scaled"], train_data["studio_idx"],
    )

    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_hold = df_full[df_full["year"] >= 2013].copy().reset_index(drop=True)
    df_hold["primary_genre"] = df_hold.apply(assign_primary_genre, axis=1)
    df_hold["budget_tier"]   = df_hold["budget_tier"].apply(recode_budget_tier)
    df_hold = df_hold[df_hold["studio_group"].isin(studio_groups)].reset_index(drop=True)
    lr_ho, lb_ho, Xg_ho, Xs_ho, Xi_ho, yr_ho, sid_ho = _build_design(df_hold, studio_groups)

    t1 = az.from_netcdf(out("trace_m1.nc"))
    t2 = az.from_netcdf(out("trace_m2.nc"))
    t3 = az.from_netcdf(out("trace_m3.nc"))
    p1, p2, p3 = t1.posterior.to_dataset(), t2.posterior.to_dataset(), t3.posterior.to_dataset()

    rows = []
    for label, post, fn_tr, fn_ho in [
        ("M1", p1, lambda p: _pm_m1(p, lb_tr, Xg_tr), lambda p: _pm_m1(p, lb_ho, Xg_ho)),
        ("M2", p2, lambda p: _pm_m2(p, lb_tr, Xg_tr, Xs_tr, Xi_tr, yr_tr, sid_tr),
                   lambda p: _pm_m2(p, lb_ho, Xg_ho, Xs_ho, Xi_ho, yr_ho, sid_ho)),
        ("M3", p3, lambda p: _pm_m3(p, lb_tr, Xg_tr, Xs_tr, Xi_tr, yr_tr, sid_tr),
                   lambda p: _pm_m3(p, lb_ho, Xg_ho, Xs_ho, Xi_ho, yr_ho, sid_ho)),
    ]:
        for split, fn, lr in [("Train (1990-2012)", fn_tr, lr_tr),
                               ("Holdout (2013-2017)", fn_ho, lr_ho)]:
            mu  = fn(post)
            mse = float(np.mean((mu - lr) ** 2))
            rows.append({"model": label, "split": split,
                         "mse": mse, "rmse": float(np.sqrt(mse)), "n_films": len(lr)})
            print(f"  {label} {split}: RMSE={np.sqrt(mse):.4f}")

    pd.DataFrame(rows).to_csv(out("mse_comparison.csv"), index=False)
    pd.DataFrame({"log_revenue": lr_tr}).to_csv(out("log_revenue_dist.csv"), index=False)

    # M3 posterior summary
    genre_labels  = ["Animation","Horror","Sci-Fi/Fantasy","Action/Adventure","Comedy","Drama/Thriller"]
    season_labels = ["Spring","Dump","Fall","Awards"]

    def summ(arr, name):
        flat = arr.reshape(-1)
        return {"param": name, "mean": float(flat.mean()), "sd": float(flat.std()),
                "hdi_3": float(np.percentile(flat, 3)), "hdi_97": float(np.percentile(flat, 97))}

    rows3  = [summ(p3["alpha"].values, "Intercept"),
              summ(p3["beta_budget"].values, "Budget elasticity (global)"),
              summ(p3["beta_ip"].values,     "Franchise vs Original"),
              summ(p3["beta_year"].values,   "Year trend (per decade)"),
              summ(p3["sigma"].values,       "Residual SD"),
              summ(p3["tau"].values,         "Studio RE scale")]
    bb_flat = p3["beta_budget"].values.reshape(-1)
    bbg     = p3["beta_budget_genre"].values.reshape(-1, len(genre_labels))
    for i, g in enumerate(genre_labels):
        rows3.append(summ(bb_flat + bbg[:, i], f"Elasticity: {g}"))
    bs = p3["beta_season"].values.reshape(-1, len(season_labels))
    for i, s in enumerate(season_labels):
        rows3.append(summ(bs[:, i], f"Season: {s} vs Summer"))
    bg2 = p3["beta_genre"].values.reshape(-1, len(genre_labels))
    for i, g in enumerate(genre_labels):
        rows3.append(summ(bg2[:, i], f"Genre intercept: {g}"))

    # Genre elasticities table for notebooks
    elast_rows = []
    for i, g in enumerate(genre_labels):
        eff = bb_flat + bbg[:, i]
        elast_rows.append({
            "genre": g, "mean_elasticity": float(eff.mean()),
            "hdi_3pct": float(np.percentile(eff, 3)),
            "hdi_97pct": float(np.percentile(eff, 97)),
        })
    pd.DataFrame(elast_rows).to_csv(out("genre_elasticities.csv"), index=False)

    # Pairwise elasticity comparisons
    pw_rows = []
    for i, g1 in enumerate(genre_labels):
        for j, g2 in enumerate(genre_labels):
            if i >= j:
                continue
            diff = (bb_flat + bbg[:, i]) - (bb_flat + bbg[:, j])
            pw_rows.append({
                "genre_a": g1, "genre_b": g2,
                "mean_diff": float(diff.mean()),
                "p_a_gt_b":  float((diff > 0).mean()),
            })
    pd.DataFrame(pw_rows).to_csv(out("elasticity_pairwise.csv"), index=False)

    pd.DataFrame(rows3).to_csv(out("m3_summary.csv"), index=False)
    print("  Saved mse_comparison.csv, log_revenue_dist.csv, m3_summary.csv, "
          "genre_elasticities.csv, elasticity_pairwise.csv")


# ── Step 4: Diversification frontier ─────────────────────────────────────────

def run_diversification():
    print("\n[Step 4] Diversification frontier")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)
    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()

    n_films, total_budget = compute_portfolio_constraints(df_train)
    arms_df = build_arms(df_train)
    arms_df = arms_df[~arms_df.index.str.startswith("Animation|Low|")].copy()

    with open(out("model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    studio_name = "Warner Bros."
    studio_idx  = meta["studio_groups"].index(studio_name)
    trace       = az.from_netcdf(out("trace_m3.nc"))
    post        = flatten_posterior(trace)

    arm_budgets  = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])
    arm_genres   = arms_df["primary_genre"].values
    mu_all       = predict_log_mu(arms_df, post, studio_idx)
    profits_all  = mu_to_profit(mu_all, arm_budgets, post["sigma"])
    mean_profits = profits_all.mean(axis=0)

    print(f"  {len(arms_df)} arms | studio={studio_name} | "
          f"{n_films} films | ${total_budget/1e6:.0f}M budget")

    frontier_rows, composition_rows = [], []
    for cap in [None, 6, 5, 4, 3]:
        label = "Unconstrained" if cap is None else f"Max {cap}/genre"
        alloc_arr, exp_profit = constrained_knapsack(
            mean_profits, arm_budgets, arm_genres, total_budget, n_films, max_per_genre=cap)
        alloc_counts = {arm_id: int(alloc_arr[i])
                        for i, arm_id in enumerate(arms_df.index) if alloc_arr[i] > 0}
        genre_alloc = {}
        bud_used = 0.0
        for arm_id, cnt in alloc_counts.items():
            g = arm_id.split("|")[0]
            genre_alloc[g] = genre_alloc.get(g, 0) + cnt
            bud_used += arms_df.loc[arm_id, "budget_mid"] * cnt

        exp_M = exp_profit / 1e6
        print(f"  {label}: E[profit]=${exp_M:.1f}M | {len(genre_alloc)} genres | {genre_alloc}")
        bt = evaluate_strategy(alloc_counts, arms_df, df_holdout, n_sims=500)
        print(f"    realized=${bt['mean_profit_M']:.1f}M  SD=${bt['std_profit_M']:.1f}M  Sharpe={bt['sharpe']:.2f}")

        frontier_rows.append({
            "cap": label, "max_per_genre": cap if cap is not None else 9,
            "n_genres": len(genre_alloc),
            "expected_profit_M": round(exp_M, 1),
            "realized_profit_M": round(bt["mean_profit_M"], 1),
            "realized_std_M":    round(bt["std_profit_M"], 1),
            "sharpe":            round(bt["sharpe"], 2),
            "p5_profit_M":       round(bt["p5_profit_M"], 1),
            "p95_profit_M":      round(bt["p95_profit_M"], 1),
            "downside_rate":     round(bt["downside_rate"], 3),
            "budget_used_M":     round(bud_used / 1e6, 1),
            "profit_loss_vs_unconstrained_M": None,
        })
        for arm_id, cnt in alloc_counts.items():
            g, t, s = arm_id.split("|")
            composition_rows.append({"cap": label, "arm_id": arm_id,
                                     "genre": g, "tier": t, "season": s, "count": cnt})

    unconstrained_realized = frontier_rows[0]["realized_profit_M"]
    unconstrained_expected = frontier_rows[0]["expected_profit_M"]
    for r in frontier_rows:
        r["profit_loss_vs_unconstrained_M"]  = round(unconstrained_realized - r["realized_profit_M"], 1)
        r["expected_loss_vs_unconstrained_M"] = round(unconstrained_expected - r["expected_profit_M"], 1)

    pd.DataFrame(frontier_rows).to_csv(out("diversification_frontier.csv"), index=False)
    pd.DataFrame(composition_rows).to_csv(out("diversification_compositions.csv"), index=False)
    print("  Saved diversification_frontier.csv, diversification_compositions.csv")


# ── Step 5: Arm diagnostics ───────────────────────────────────────────────────

def run_arm_diagnostics():
    print("\n[Step 5] Arm diagnostics")
    train_data = load_model_data(train_cutoff=2012)
    df_full    = pd.read_csv(DATA_PATH)
    df_full    = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)
    df_train = df_full[df_full["year"] <= 2012].copy()

    with open(out("model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    trace = az.from_netcdf(out("trace_m3.nc"))
    post  = flatten_posterior(trace)
    arms_df = build_arms(df_train)
    n_films, total_budget = compute_portfolio_constraints(df_train)

    studio_name = "Universal"
    studio_idx  = meta["studio_groups"].index(studio_name)
    print(f"  {len(arms_df)} arms | studio={studio_name}")

    mu_draws     = predict_log_mu(arms_df, post, studio_idx)
    profit_draws = mu_to_profit(mu_draws, arms_df["budget_mid"].values, post["sigma"])
    mean_profit  = profit_draws.mean(axis=0)
    std_profit   = profit_draws.std(axis=0)
    mean_revenue = np.exp(mu_draws + 0.5 * post["sigma"][:, None] ** 2).mean(axis=0)

    alpha_m     = post["alpha"].mean()
    beta_b_m    = post["beta_budget"].mean()
    beta_g_m    = post["beta_genre"].mean(axis=0)
    beta_bg_m   = post["beta_budget_genre"].mean(axis=0)
    beta_s_m    = post["beta_season"].mean(axis=0)
    beta_ip_m   = post["beta_ip"].mean()
    beta_yr_m   = post["beta_year"].mean()
    alpha_stu_m = post["alpha_studio"].mean(axis=0)

    rows = []
    for i, (arm_id, arm) in enumerate(arms_df.iterrows()):
        cov  = arm_covariates(arm, year_val=2013)
        lb   = cov["log_budget"]
        Xg   = cov["X_genre"]
        Xs   = cov["X_season"]
        xip  = cov["X_ip"]
        yr   = cov["year_scaled"]
        gs   = beta_b_m + float(beta_bg_m @ Xg)
        rows.append({
            "arm_id":                   arm_id,
            "genre":                    arm["primary_genre"],
            "tier":                     arm["budget_tier"],
            "season":                   arm["season"],
            "n_hist_films":             int(arm["n_films"]),
            "budget_M":                 arm["budget_mid"] / 1e6,
            "franchise_rate":           round(arm["is_franchise"], 3),
            "mean_revenue_M":           round(mean_revenue[i] / 1e6, 1),
            "mean_profit_M":            round(mean_profit[i] / 1e6, 1),
            "std_profit_M":             round(std_profit[i] / 1e6, 1),
            "profit_per_dollar":        round(mean_profit[i] / arm["budget_mid"], 3),
            "contrib_budget_slope":     round(gs * lb, 3),
            "contrib_genre_intercept":  round(float(beta_g_m @ Xg), 3),
            "contrib_season":           round(float(beta_s_m @ Xs), 3),
            "contrib_franchise":        round(beta_ip_m * xip, 3),
            "contrib_studio_re":        round(float(alpha_stu_m[studio_idx]), 3),
            "mu_reconstituted":         round(alpha_m + gs*lb + float(beta_g_m@Xg)
                                              + float(beta_s_m@Xs) + beta_ip_m*xip
                                              + float(alpha_stu_m[studio_idx]) + beta_yr_m*yr, 3),
        })

    rank_df = pd.DataFrame(rows).sort_values("mean_profit_M", ascending=False).reset_index(drop=True)
    rank_df.index += 1
    rank_df.to_csv(out("arm_ranking.csv"))

    # Standardized re-scoring
    def rescore(arms_df, post, studio_idx, franchise_override=None, zero_studio_re=False):
        out_rows = []
        sigma2   = post["sigma"][:, None] ** 2
        alpha_stu = np.zeros_like(post["alpha_studio"]) if zero_studio_re else post["alpha_studio"].copy()
        for i, (arm_id, arm) in enumerate(arms_df.iterrows()):
            cov  = arm_covariates(arm, year_val=2013)
            xip  = float(arm["is_franchise"]) if franchise_override is None else franchise_override
            if "beta_budget_genre" in post:
                slope = post["beta_budget"][:, None] + (post["beta_budget_genre"] @ cov["X_genre"])[:, None]
            else:
                slope = post["beta_budget"][:, None]
            mu = (post["alpha"][:, None] + slope * cov["log_budget"]
                  + (post["beta_genre"] @ cov["X_genre"])[:, None]
                  + (post["beta_season"] @ cov["X_season"])[:, None]
                  + post["beta_ip"][:, None] * xip
                  + post["beta_year"][:, None] * cov["year_scaled"]
                  + alpha_stu[:, studio_idx, None])
            ep = (np.exp(mu + 0.5 * sigma2).mean() - arm["budget_mid"])
            out_rows.append({"arm_id": arm_id, "genre": arm["primary_genre"],
                             "tier": arm["budget_tier"], "season": arm["season"],
                             "franchise_used": xip if franchise_override is not None else arm["is_franchise"],
                             "mean_profit_M": round(ep / 1e6, 1)})
        return pd.DataFrame(out_rows).sort_values("mean_profit_M", ascending=False).reset_index(drop=True)

    base = rank_df[["arm_id","genre","tier","season","franchise_rate","mean_profit_M"]].copy()
    base.columns = ["arm_id","genre","tier","season","franchise_rate","profit_baseline_M"]
    fr0  = rescore(arms_df, post, studio_idx, franchise_override=0.0)[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_franchise0_M"})
    fr1  = rescore(arms_df, post, studio_idx, franchise_override=1.0)[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_franchise1_M"})
    nostu = rescore(arms_df, post, studio_idx, zero_studio_re=True)[["arm_id","mean_profit_M"]].rename(columns={"mean_profit_M":"profit_no_studio_re_M"})
    std_df = base.merge(fr0).merge(fr1).merge(nostu)
    std_df["franchise_lift_M"] = std_df["profit_franchise1_M"] - std_df["profit_franchise0_M"]
    std_df.sort_values("profit_baseline_M", ascending=False).reset_index(drop=True).to_csv(out("arm_standardized.csv"))

    # Diversification sensitivity
    arm_scores = mean_profit
    arm_costs  = arms_df["budget_mid"].values
    arm_genres = arms_df["primary_genre"].values
    div_rows = []
    for cap in [None, 6, 5, 4, 3, 2]:
        alloc, profit = constrained_knapsack(arm_scores, arm_costs, arm_genres,
                                              total_budget, n_films, max_per_genre=cap)
        selected = arms_df.iloc[np.where(alloc > 0)[0]].copy()
        selected["count"] = alloc[alloc > 0]
        gc = selected.groupby("primary_genre")["count"].sum().to_dict()
        div_rows.append({
            "max_per_genre": cap if cap is not None else "unconstrained",
            "expected_profit_M": round(profit / 1e6, 1),
            "n_distinct_genres": len(gc),
            "genre_counts": str(gc),
            "profit_loss_vs_unconstrained_M": None,
        })

    unconstrained_p = div_rows[0]["expected_profit_M"]
    for r in div_rows:
        r["profit_loss_vs_unconstrained_M"] = round(unconstrained_p - r["expected_profit_M"], 1)

    pd.DataFrame(div_rows).to_csv(out("diversification_sensitivity.csv"), index=False)
    print("  Saved arm_ranking.csv, arm_standardized.csv, diversification_sensitivity.csv")


# ── Step 6: Studio comparison ─────────────────────────────────────────────────

N_SIMS = 1000

def _extract_studio_policy(studio, df_train, arms_df):
    studio_df = df_train[df_train["studio_group"] == studio]
    epsilon   = 1.0 / max(len(studio_df), 1)
    counts    = {}
    for arm_id in arms_df.index:
        g, t, s = arm_id.split("|")
        n = len(studio_df[(studio_df["primary_genre"] == g) &
                           (studio_df["budget_tier"]   == t) &
                           (studio_df["season"]        == s)])
        counts[arm_id] = float(n) + epsilon
    total = sum(counts.values())
    return pd.Series({a: c / total for a, c in counts.items()})


def _simulate_policy(arm_probs, arms_df, df_holdout, n_films, total_budget,
                     n_sims=N_SIMS, seed=42,
                     alpha_studio_map=None, target_studio=None):
    """Sample a stochastic arm-probability policy against holdout films.

    When `alpha_studio_map` and `target_studio` are provided, sampled revenue
    is rescaled by exp(alpha[target] - alpha[source]) so the simulation
    reflects the target studio's quality effect rather than the source studio's.
    """
    rng      = np.random.default_rng(seed=seed)
    arm_ids  = list(arms_df.index)
    prob_arr = np.array([arm_probs.get(a, 0.0) for a in arm_ids], dtype=float)
    prob_arr = prob_arr / prob_arr.sum()
    pools    = {arm_id: df_holdout[(df_holdout["primary_genre"] == arm_id.split("|")[0]) &
                                    (df_holdout["budget_tier"]   == arm_id.split("|")[1]) &
                                    (df_holdout["season"]        == arm_id.split("|")[2])]
                for arm_id in arm_ids}
    apply_alpha = alpha_studio_map is not None and target_studio is not None
    tgt_alpha   = float(alpha_studio_map.get(target_studio, 0.0)) if apply_alpha else 0.0
    profits = np.zeros(n_sims)
    for sim in range(n_sims):
        for _ in range(20):
            arm_indices = rng.choice(len(arm_ids), size=n_films, p=prob_arr)
            if sum(arms_df.iloc[i]["budget_mid"] for i in arm_indices) <= total_budget * 1.5:
                break
        sp = 0.0
        for idx in arm_indices:
            aid  = arm_ids[idx]
            pool = pools[aid]
            if len(pool) == 0:
                sp -= arms_df.iloc[idx]["budget_mid"]
                continue
            film = pool.sample(n=1, random_state=int(rng.integers(10**8)))
            rev  = float(film["revenue_adj"].iloc[0])
            bud  = float(film["budget_adj"].iloc[0])
            if apply_alpha:
                src       = str(film["studio_group"].iloc[0])
                src_alpha = float(alpha_studio_map.get(src, 0.0))
                rev       = rev * np.exp(tgt_alpha - src_alpha)
            sp += rev - bud
        profits[sim] = sp
    return profits


def _simulate_det_policy(arm_counts, arms_df, df_holdout, n_sims=N_SIMS, seed=42,
                         alpha_studio_map=None, target_studio=None):
    """Simulate a deterministic arm-count policy against holdout films.

    If `alpha_studio_map` (dict: studio_name -> posterior-mean alpha_studio) and
    `target_studio` are provided, sampled revenues are rescaled by
    exp(alpha[target] - alpha[source]) to re-attribute each film from the
    studio that actually produced it to the studio adopting the policy.
    """
    rng   = np.random.default_rng(seed=seed)
    pools = {arm_id: df_holdout[(df_holdout["primary_genre"] == arm_id.split("|")[0]) &
                                 (df_holdout["budget_tier"]   == arm_id.split("|")[1]) &
                                 (df_holdout["season"]        == arm_id.split("|")[2])]
             for arm_id in arms_df.index}
    apply_alpha = alpha_studio_map is not None and target_studio is not None
    tgt_alpha   = float(alpha_studio_map.get(target_studio, 0.0)) if apply_alpha else 0.0
    profits = np.zeros(n_sims)
    for sim in range(n_sims):
        sp = 0.0
        for arm_id, count in arm_counts.items():
            if count <= 0:
                continue
            pool = pools[arm_id]
            if len(pool) == 0:
                sp -= arms_df.loc[arm_id, "budget_mid"] * count
                continue
            sampled = pool.sample(n=count, replace=(count > len(pool)),
                                  random_state=int(rng.integers(10**8)))
            rev = sampled["revenue_adj"].to_numpy(dtype=float)
            bud = sampled["budget_adj"].to_numpy(dtype=float)
            if apply_alpha:
                src = sampled["studio_group"].to_numpy()
                src_alpha = np.array([float(alpha_studio_map.get(s, 0.0)) for s in src])
                rev = rev * np.exp(tgt_alpha - src_alpha)
            sp += float((rev - bud).sum())
        profits[sim] = sp
    return profits


def _perf(profits, label=""):
    return {"label": label, "mean_profit_M": float(profits.mean() / 1e6),
            "std_profit_M": float(profits.std() / 1e6),
            "median_profit_M": float(np.median(profits) / 1e6),
            "p5_profit_M":  float(np.percentile(profits,  5) / 1e6),
            "p95_profit_M": float(np.percentile(profits, 95) / 1e6),
            "downside_rate": float((profits < 0).mean()),
            "sharpe": float(profits.mean() / (profits.std() + 1e-8)),
            "n_sims": len(profits)}


def run_validate():
    print("\n[Step 6] Studio comparison")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)
    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()

    arms_df = build_arms(df_train)
    n_films, total_budget = compute_portfolio_constraints(df_train)

    with open(out("model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    training_studios = meta["studio_groups"]

    trace_path = out("trace_m3.nc") if os.path.exists(out("trace_m3.nc")) else out("trace_m2.nc")
    trace_full = az.from_netcdf(trace_path)
    post_full  = flatten_posterior(trace_full)
    arm_bud    = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])

    # Studio historical policies
    policies = {s: _extract_studio_policy(s, df_train, arms_df) for s in training_studios}
    policy_df = pd.DataFrame(policies).T
    policy_df.index.name = "studio"
    policy_df.to_csv(out("studio_policies.csv"))

    # Bayesian optimal
    def bayes_counts(lam=0.0):
        mu_all  = predict_log_mu(arms_df, post_full, meta["studio_groups"].index("Warner Bros."), year_val=2013)
        profits = mu_to_profit(mu_all, arm_bud, post_full["sigma"])
        scores  = profits.mean(axis=0) - lam * profits.std(axis=0)
        counts  = exact_knapsack(scores, arm_bud, total_budget, n_films)
        return dict(zip(arms_df.index, counts))

    bayes_c      = bayes_counts(0.0)
    bayes_risk_c = bayes_counts(2.0)

    # Posterior-mean alpha_studio per studio: used to rescale sampled holdout
    # revenues so each studio's simulation reflects its own quality effect.
    alpha_mean = post_full["alpha_studio"].mean(axis=0)
    alpha_studio_map = {s: float(alpha_mean[i]) for i, s in enumerate(meta["studio_groups"])}

    all_results = []
    for label, counts in [("bayes_optimal", bayes_c), ("bayes_risk_adj", bayes_risk_c)]:
        print(f"  Simulating {label}...")
        p = _simulate_det_policy(counts, arms_df, df_holdout)
        row = _perf(p, label); row["studio"] = "Bayesian"
        all_results.append(row)

    for studio in training_studios:
        print(f"  Simulating historical: {studio}...")
        p = _simulate_policy(policies[studio], arms_df, df_holdout, n_films, total_budget,
                             alpha_studio_map=alpha_studio_map, target_studio=studio)
        row = _perf(p, f"historical_{studio}"); row["studio"] = studio
        all_results.append(row)

    comp_df = pd.DataFrame(all_results)
    comp_df.to_csv(out("simulation_comparison.csv"), index=False)

    bayes_mean = comp_df.loc[comp_df["label"] == "bayes_optimal", "mean_profit_M"].iloc[0]
    bayes_sharpe = comp_df.loc[comp_df["label"] == "bayes_optimal", "sharpe"].iloc[0]
    bayes_down  = comp_df.loc[comp_df["label"] == "bayes_optimal", "downside_rate"].iloc[0]
    h2h = []
    for studio in training_studios:
        row = comp_df[comp_df["label"] == f"historical_{studio}"].iloc[0]
        h2h.append({"studio": studio,
                    "hist_mean_profit_M":  row["mean_profit_M"],
                    "bayes_mean_profit_M": bayes_mean,
                    "improvement_M":       bayes_mean - row["mean_profit_M"],
                    "hist_sharpe":         row["sharpe"],
                    "bayes_sharpe":        bayes_sharpe,
                    "hist_downside":       row["downside_rate"],
                    "bayes_downside":      bayes_down})
    pd.DataFrame(h2h).sort_values("improvement_M", ascending=False).to_csv(
        out("policy_vs_bayes.csv"), index=False)

    # Studio-conditioned Bayesian optimal
    cond_rows = []
    for studio in training_studios:
        feasible   = studio_feasible_arms(studio, df_train, arms_df, min_genre_frac=0.15)
        arms_feas  = arms_df.loc[arms_df.index.isin(feasible)]
        arm_bud_f  = np.array([arms_feas.loc[a, "budget_mid"] for a in arms_feas.index])
        sidx       = meta["studio_groups"].index(studio)
        mu_f       = predict_log_mu(arms_feas, post_full, sidx, year_val=2013)
        profits_f  = mu_to_profit(mu_f, arm_bud_f, post_full["sigma"])
        counts_f   = exact_knapsack(profits_f.mean(axis=0), arm_bud_f, total_budget, n_films)
        cond_counts = {a: int(counts_f[i]) for i, a in enumerate(arms_feas.index)}
        cond_full   = {a: cond_counts.get(a, 0) for a in arms_df.index}
        top_arms    = [a for a, c in cond_counts.items() if c > 0]
        feasible_genres = sorted({arms_feas.loc[b, "primary_genre"] for b in arms_feas.index})
        p = _simulate_det_policy(cond_full, arms_df, df_holdout,
                                 alpha_studio_map=alpha_studio_map,
                                 target_studio=studio)
        row = _perf(p, f"conditioned_{studio}")
        row["studio"] = studio
        row["feasible_genres"] = "|".join(feasible_genres)
        row["selected_arms"]   = "|".join(top_arms)
        row["selected_counts"] = ";".join(f"{a}:{cond_counts[a]}" for a in top_arms)
        cond_rows.append(row)

    pd.DataFrame(cond_rows).to_csv(out("studio_conditioned_comparison.csv"), index=False)
    print("  Saved studio_policies.csv, simulation_comparison.csv, "
          "policy_vs_bayes.csv, studio_conditioned_comparison.csv")


# ── Step 7: Genre sensitivity ─────────────────────────────────────────────────

BASELINE_HIERARCHY = [
    ("Animation",        ["genre_animation", "genre_family"]),
    ("Horror",           ["genre_horror"]),
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]
SPEC_A_HIERARCHY = [
    ("Animation",        ["genre_animation"]),
    ("Horror",           ["genre_horror"]),
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]
SPEC_B_HIERARCHY = [
    ("Animation",        ["genre_animation"]),
    ("Horror",           ["genre_horror"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]
SPECS = {"Baseline": BASELINE_HIERARCHY, "Spec A": SPEC_A_HIERARCHY, "Spec B": SPEC_B_HIERARCHY}


def _assign_genre(row, hierarchy):
    for genre_name, cols in hierarchy:
        if any(row.get(col, 0) == 1 for col in cols):
            return genre_name
    return "Other"


def _primary_genres_list(hierarchy):
    return [g for g, _ in hierarchy] + ["Other"]


def _load_data_custom(hierarchy, train_cutoff=2012):
    import pymc  # noqa: F401 — imported lazily (heavy dependency)
    df = pd.read_csv(DATA_PATH)
    df = df[df["studio_group"] != "Independent"].copy()
    df = df[df["year"] <= train_cutoff].copy().reset_index(drop=True)
    primary_genres = _primary_genres_list(hierarchy)
    df["primary_genre"] = df.apply(lambda r: _assign_genre(r, hierarchy), axis=1)
    df["budget_tier"]   = df["budget_tier"].apply(recode_budget_tier)
    log_revenue = np.log(df["revenue_adj"].values).astype(float)
    log_budget  = np.log(df["budget_adj"].values).astype(float)
    genre_cat   = pd.Categorical(df["primary_genre"], categories=primary_genres)
    X_genre     = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)
    season_cat  = pd.Categorical(df["season"], categories=SEASON_ORDER)
    X_season    = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)
    X_ip        = (df["ip_type"] == "Franchise").values.astype(float)
    year_scaled = ((df["year"].values - 1990) / 10).astype(float)
    studio_groups = sorted(df["studio_group"].unique())
    studio_map    = {s: i for i, s in enumerate(studio_groups)}
    studio_idx    = df["studio_group"].map(studio_map).values.astype(int)
    return {"log_revenue": log_revenue, "log_budget": log_budget,
            "X_genre": X_genre, "X_season": X_season, "X_ip": X_ip,
            "year_scaled": year_scaled, "studio_idx": studio_idx,
            "n_studios": len(studio_groups), "studio_groups": studio_groups,
            "primary_genres": primary_genres, "df": df}


def _fit_m3(data, random_seed=42):
    import pymc as pm
    import pytensor.tensor as pt
    n_genres, n_seasons, n_studios = (data["X_genre"].shape[1],
                                      data["X_season"].shape[1], data["n_studios"])
    with pm.Model() as m3:
        alpha             = pm.Normal("alpha",             mu=0, sigma=1)
        beta_budget       = pm.Normal("beta_budget",       mu=0, sigma=1)
        beta_genre        = pm.Normal("beta_genre",        mu=0, sigma=1,   shape=n_genres)
        beta_budget_genre = pm.Normal("beta_budget_genre", mu=0, sigma=0.5, shape=n_genres)
        beta_season       = pm.Normal("beta_season",       mu=0, sigma=1,   shape=n_seasons)
        beta_ip           = pm.Normal("beta_ip",           mu=0, sigma=1)
        beta_year         = pm.Normal("beta_year",         mu=0, sigma=1)
        tau          = pm.HalfNormal("tau", sigma=0.5)
        z_studio     = pm.Normal("z_studio", mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * tau)
        sigma        = pm.HalfNormal("sigma", sigma=1)
        slope = beta_budget + pt.dot(data["X_genre"], beta_budget_genre)
        mu    = (alpha + slope * data["log_budget"]
                 + pt.dot(data["X_genre"],  beta_genre)
                 + pt.dot(data["X_season"], beta_season)
                 + beta_ip * data["X_ip"] + beta_year * data["year_scaled"]
                 + alpha_studio[data["studio_idx"]])
        pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=data["log_revenue"])
        trace = pm.sample(draws=1000, tune=1500, chains=4, target_accept=0.92,
                          return_inferencedata=True, random_seed=random_seed)
    return trace


def _build_arms_custom(df, primary_genres):
    rows = []
    for genre in primary_genres[:-1]:
        for tier in TIER_ORDER:
            for season in SEASON_ORDER:
                subset = df[(df["primary_genre"] == genre) &
                             (df["budget_tier"]   == tier) &
                             (df["season"]        == season)]
                if len(subset) < 10:
                    continue
                arm_id = f"{genre}|{tier}|{season}"
                row = {"arm_id": arm_id, "primary_genre": genre, "budget_tier": tier,
                       "season": season, "n_films": len(subset),
                       "budget_mid": TIER_BUDGETS[tier],
                       "is_franchise": float((subset["ip_type"] == "Franchise").mean()),
                       "hist_roi": float(((subset["revenue_adj"] - subset["budget_adj"])
                                          / subset["budget_adj"]).mean())}
                for col in GENRE_COLS:
                    row[col] = float(subset[col].mean())
                rows.append(row)
    return pd.DataFrame(rows).set_index("arm_id")


def _predict_mu_custom(arms_df, post, studio_idx, primary_genres, year_val=2013):
    def cov(arm):
        go = np.zeros(len(primary_genres))
        if arm["primary_genre"] in primary_genres:
            go[primary_genres.index(arm["primary_genre"])] = 1.0
        so = np.zeros(len(SEASON_ORDER))
        if arm["season"] in SEASON_ORDER:
            so[SEASON_ORDER.index(arm["season"])] = 1.0
        return (np.log(float(arm["budget_mid"])), go[:-1], so[1:],
                float(arm["is_franchise"]), (year_val - 1990) / 10.0)

    covs = [cov(arms_df.iloc[i]) for i in range(len(arms_df))]
    lb   = np.array([c[0] for c in covs])
    Xg   = np.array([c[1] for c in covs])
    Xs   = np.array([c[2] for c in covs])
    Xi   = np.array([c[3] for c in covs])
    yr   = covs[0][4]

    if "beta_budget_genre" in post:
        slope = post["beta_budget"][:, None] + post["beta_budget_genre"] @ Xg.T
    else:
        slope = post["beta_budget"][:, None]

    return (post["alpha"][:, None] + slope * lb[None, :]
            + post["beta_genre"]  @ Xg.T + post["beta_season"] @ Xs.T
            + post["beta_ip"][:, None] * Xi[None, :]
            + post["beta_year"][:, None] * yr
            + post["alpha_studio"][:, studio_idx, None])


def run_genre_sensitivity():
    print("\n[Step 7] Genre sensitivity (Spec A / B)")
    with open(out("model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    studio_name = "Warner Bros."
    studio_idx  = meta["studio_groups"].index(studio_name)

    df_raw = pd.read_csv(DATA_PATH)
    df_raw = df_raw[df_raw["studio_group"] != "Independent"].copy()

    # Reclassification audit
    df_audit = df_raw[df_raw["year"] <= 2012].copy()
    df_audit["budget_tier"]    = df_audit["budget_tier"].apply(recode_budget_tier)
    df_audit["genre_baseline"] = df_audit.apply(lambda r: _assign_genre(r, BASELINE_HIERARCHY), axis=1)
    df_audit["genre_specA"]    = df_audit.apply(lambda r: _assign_genre(r, SPEC_A_HIERARCHY),   axis=1)
    df_audit["genre_specB"]    = df_audit.apply(lambda r: _assign_genre(r, SPEC_B_HIERARCHY),   axis=1)
    reclassified = df_audit[(df_audit["genre_baseline"] != df_audit["genre_specA"]) |
                             (df_audit["genre_baseline"] != df_audit["genre_specB"])].copy()
    print(f"  Films reclassified: {len(reclassified)}")
    reclassified[["title","year","budget_tier","genre_baseline","genre_specA","genre_specB"]].to_csv(
        out("sensitivity_reclassified.csv"), index=False)

    # Load / fit traces
    traces = {"Baseline": az.from_netcdf(out("trace_m3.nc"))}
    for spec_name, hierarchy in [("Spec A", SPEC_A_HIERARCHY), ("Spec B", SPEC_B_HIERARCHY)]:
        trace_path = out(f"trace_m3_{spec_name.replace(' ', '')}.nc")
        if os.path.exists(trace_path):
            print(f"  Loading cached {spec_name} trace...")
            traces[spec_name] = az.from_netcdf(trace_path)
        else:
            print(f"  Fitting M3 for {spec_name}...")
            data  = _load_data_custom(hierarchy, train_cutoff=2012)
            trace = _fit_m3(data, random_seed=42)
            trace.to_netcdf(trace_path)
            traces[spec_name] = trace
            print(f"  Saved {trace_path}")

    # Elasticities
    elast_rows = []
    for spec_name, hierarchy in SPECS.items():
        primary_genres = _primary_genres_list(hierarchy)
        genre_labels   = primary_genres[:-1]
        post = flatten_posterior(traces[spec_name])
        bb   = post["beta_budget"]
        bbg  = post["beta_budget_genre"]
        for i, g in enumerate(genre_labels):
            eff = bb + bbg[:, i]
            elast_rows.append({"spec": spec_name, "genre": g, "genre_rank": i + 1,
                               "elast_mean":  round(float(eff.mean()), 3),
                               "elast_sd":    round(float(eff.std()),  3),
                               "elast_hdi3":  round(float(np.percentile(eff,  3)), 3),
                               "elast_hdi97": round(float(np.percentile(eff, 97)), 3),
                               "p_above_global": round(float((bbg[:, i] > 0).mean()), 2)})
    pd.DataFrame(elast_rows).to_csv(out("sensitivity_elasticities.csv"), index=False)

    # Portfolio optimization + backtest per spec
    portfolio_rows, cap3_comp_rows = [], []
    for spec_name, hierarchy in SPECS.items():
        df_tmp = df_raw.copy()
        df_tmp["primary_genre"] = df_tmp.apply(lambda r: _assign_genre(r, hierarchy), axis=1)
        df_tmp["budget_tier"]   = df_tmp["budget_tier"].apply(recode_budget_tier)
        df_train = df_tmp[df_tmp["year"] <= 2012].copy()
        df_hold  = df_tmp[df_tmp["year"] >= 2013].copy()
        primary_genres = _primary_genres_list(hierarchy)

        n_films, total_budget = compute_portfolio_constraints(df_train)
        arms_df = _build_arms_custom(df_train, primary_genres)
        arms_df = arms_df[~arms_df.index.str.startswith("Animation|Low|")].copy()

        post        = flatten_posterior(traces[spec_name])
        arm_budgets = arms_df["budget_mid"].values
        arm_genres  = arms_df["primary_genre"].values
        mu_all      = _predict_mu_custom(arms_df, post, studio_idx, primary_genres)
        profits_all = mu_to_profit(mu_all, arm_budgets, post["sigma"])
        mean_profits = profits_all.mean(axis=0)

        print(f"\n  [{spec_name}] {len(arms_df)} arms")
        for cap in [None, 4, 3]:
            label = "Unconstrained" if cap is None else f"Max {cap}/genre"
            alloc_arr, exp_profit = constrained_knapsack(
                mean_profits, arm_budgets, arm_genres, total_budget, n_films, max_per_genre=cap)
            alloc_counts = {arm_id: int(alloc_arr[i])
                            for i, arm_id in enumerate(arms_df.index) if alloc_arr[i] > 0}
            genre_alloc = {}
            bud_used = 0.0
            for arm_id, cnt in alloc_counts.items():
                g = arm_id.split("|")[0]
                genre_alloc[g] = genre_alloc.get(g, 0) + cnt
                bud_used += arms_df.loc[arm_id, "budget_mid"] * cnt

            exp_M = exp_profit / 1e6
            bt    = evaluate_strategy(alloc_counts, arms_df, df_hold, n_sims=500)
            print(f"    {label}: E[π]=${exp_M:.1f}M  realized=${bt['mean_profit_M']:.1f}M  "
                  f"Sharpe={bt['sharpe']:.2f}")

            portfolio_rows.append({"spec": spec_name, "cap": label,
                                   "n_genres": len(genre_alloc),
                                   "expected_profit_M": round(exp_M, 1),
                                   "realized_profit_M": round(bt["mean_profit_M"], 1),
                                   "realized_std_M":    round(bt["std_profit_M"], 1),
                                   "sharpe":            round(bt["sharpe"], 2),
                                   "p5_profit_M":       round(bt["p5_profit_M"], 1),
                                   "downside_rate":     round(bt["downside_rate"], 3),
                                   "budget_used_M":     round(bud_used / 1e6, 1)})
            if cap == 3:
                for arm_id, cnt in alloc_counts.items():
                    g, t, s = arm_id.split("|")
                    cap3_comp_rows.append({"spec": spec_name, "arm_id": arm_id,
                                           "genre": g, "tier": t, "season": s, "count": cnt})

    pd.DataFrame(portfolio_rows).to_csv(out("sensitivity_portfolios.csv"), index=False)
    pd.DataFrame(cap3_comp_rows).to_csv(out("sensitivity_cap3_compositions.csv"), index=False)
    print("  Saved sensitivity_elasticities.csv, sensitivity_portfolios.csv, "
          "sensitivity_cap3_compositions.csv, sensitivity_reclassified.csv")


# ── Pipeline definition ───────────────────────────────────────────────────────

STEPS = [
    {
        "name":    "Model fitting (M1 / M2 / M3)",
        "script":  "fit_models.py",        # subprocess
        "guard":   ["trace_m1.nc", "trace_m2.nc", "trace_m3.nc", "model_meta.pkl"],
        "outputs": ["trace_m1.nc", "trace_m2.nc", "trace_m3.nc",
                    "loo_comparison.csv", "m2_summary.csv", "model_meta.pkl"],
        "fn":      None,
    },
    {
        "name":    "MSE / posterior summary",
        "script":  None,
        "guard":   ["mse_comparison.csv"],
        "outputs": ["mse_comparison.csv", "log_revenue_dist.csv", "m3_summary.csv",
                    "genre_elasticities.csv", "elasticity_pairwise.csv"],
        "fn":      run_compute_mse,
    },
    {
        "name":    "Portfolio optimization & backtesting",
        "script":  "optimize_portfolio.py",     # subprocess
        "guard":   ["backtest_results.csv"],
        "outputs": ["slate_bayes.csv", "slate_comparison.csv", "backtest_results.csv",
                    "risk_frontier.csv", "bayesian_update_results.csv"],
        "fn":      None,
    },
    {
        "name":    "Diversification frontier",
        "script":  None,
        "guard":   ["diversification_frontier.csv"],
        "outputs": ["diversification_frontier.csv", "diversification_compositions.csv"],
        "fn":      run_diversification,
    },
    {
        "name":    "Arm diagnostics",
        "script":  None,
        "guard":   ["arm_ranking.csv"],
        "outputs": ["arm_ranking.csv", "arm_standardized.csv",
                    "diversification_sensitivity.csv"],
        "fn":      run_arm_diagnostics,
    },
    {
        "name":    "Studio comparison",
        "script":  None,
        "guard":   ["policy_vs_bayes.csv"],
        "outputs": ["studio_policies.csv", "simulation_comparison.csv",
                    "policy_vs_bayes.csv", "studio_conditioned_comparison.csv"],
        "fn":      run_validate,
    },
    {
        "name":    "Genre sensitivity (Spec A / B)",
        "script":  None,
        "guard":   ["sensitivity_elasticities.csv"],
        "outputs": ["trace_m3_SpecA.nc", "trace_m3_SpecB.nc",
                    "sensitivity_elasticities.csv", "sensitivity_portfolios.csv",
                    "sensitivity_cap3_compositions.csv", "sensitivity_reclassified.csv"],
        "fn":      run_genre_sensitivity,
    },
]


def run_step(step, force=False):
    name = step["name"]
    if not force and all(exists(f) for f in step["guard"]):
        print(f"  [skip]  {name}  (outputs present)")
        return True

    t0 = time.time()
    if step["script"] is not None:
        # fit_models.py / optimize_portfolio.py still run as subprocesses
        print(f"\n  [run]   {name}")
        result = subprocess.run(
            [sys.executable, os.path.join(PRIMARY_DIR, step["script"])],
            cwd=PROJECT, capture_output=False,
        )
        ok = result.returncode == 0
    else:
        try:
            step["fn"]()
            ok = True
        except Exception as e:
            print(f"\n  [FAIL]  {name}: {e}")
            ok = False

    elapsed = time.time() - t0
    if ok:
        missing = [f for f in step["outputs"] if not exists(f)]
        print(f"  [done]  {name}  ({elapsed:.0f}s)")
        if missing:
            print(f"          Missing outputs: {missing}")
    else:
        print(f"\n  [FAIL]  {name}  (exit after {elapsed:.0f}s)")
    return ok


def print_summary():
    print("\n" + "=" * 70)
    print("Output files in data/model_output/")
    print("=" * 70)
    all_outputs = [f for step in STEPS for f in step["outputs"]]
    for f in sorted(set(all_outputs)):
        print(f"  {'v' if exists(f) else 'x'}  {f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Refit all models even if outputs exist")
    parser.add_argument("--step", type=int, default=None,
                        help="Run only this step number (1-based)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("run_pipeline.py")
    print(f"Output dir: {OUT_DIR}")
    print(f"Force refit: {args.force}")
    print("=" * 70)

    steps = STEPS if args.step is None else [STEPS[args.step - 1]]
    for i, step in enumerate(steps, start=1 if args.step is None else args.step):
        ok = run_step(step, force=args.force)
        if not ok:
            print(f"\nAborted at step {i}.")
            sys.exit(1)

    print_summary()
    print("\nDone.")
