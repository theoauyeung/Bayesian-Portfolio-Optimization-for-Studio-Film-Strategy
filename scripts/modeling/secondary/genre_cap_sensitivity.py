"""
Diversification sensitivity analysis.

For genre caps in {unconstrained, 6, 5, 4, 3}:
  1. Solve constrained knapsack (max <cap> films per genre).
  2. Report expected profit (posterior mean, $M).
  3. Backtest on 2013-2017 holdout: realized mean profit, SD, Sharpe, 5th pct.

Uses same constraints as main optimize_portfolio.py:
  - Studio: Warner Bros. (consistent with backtest_results.csv)
  - 9 films/year, $607M budget ceiling

Outputs:
  data/model_output/diversification_frontier.csv
  data/model_output/diversification_compositions.csv

Run:  python scripts/modeling/genre_cap_sensitivity.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import arviz as az
from itertools import product as iproduct

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'primary'))
from fit_models import DATA_PATH, OUT_DIR, assign_primary_genre, recode_budget_tier
from optimize_portfolio import (
    build_arms, flatten_posterior, predict_log_mu, mu_to_profit,
    compute_portfolio_constraints, evaluate_strategy,
)


# ── Constrained knapsack ──────────────────────────────────────────────────────

def constrained_knapsack(scores, arm_costs, arm_genres, total_budget, n_films, max_per_genre=None):
    """
    Integer knapsack with optional per-genre cap (max_per_genre).
    Enumerates tier-count triples; within each tier picks best arms
    respecting the per-genre cap via greedy descent.
    Returns np.ndarray (n_arms,) of non-negative integer counts.
    """
    costs_m  = np.round(arm_costs / 1e6).astype(int)
    budget_m = int(round(total_budget / 1e6))
    n        = int(n_films)
    unique_costs = sorted(set(costs_m))
    n_tiers      = len(unique_costs)
    tier_groups  = {c: np.where(costs_m == c)[0] for c in unique_costs}

    best_profit = -np.inf
    best_alloc  = np.zeros(len(scores), dtype=int)

    tier_counts_range = [range(n + 1)] * n_tiers
    for counts in iproduct(*tier_counts_range):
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
            idxs        = tier_groups[c]
            sorted_idxs = idxs[np.argsort(-scores[idxs])]
            remaining   = k

            for idx in sorted_idxs:
                if remaining == 0:
                    break
                g       = arm_genres[idx]
                cap     = max_per_genre if max_per_genre is not None else n
                already = genre_used.get(g, 0)
                can_take = min(remaining, cap - already)
                if can_take <= 0:
                    continue
                alloc[idx]     += can_take
                genre_used[g]   = already + can_take
                total_p        += can_take * float(scores[idx])
                remaining      -= can_take

            if remaining > 0:          # tier could not be filled under cap
                feasible = False
                break

        if feasible and total_p > best_profit:
            best_profit = total_p
            best_alloc  = alloc.copy()

    return best_alloc, best_profit


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("Loading data...")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)

    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()

    n_films, total_budget = compute_portfolio_constraints(df_train)
    arms_df    = build_arms(df_train)

    # Exclude Animation|Low: 79% of those arms are live-action family films
    # (genre taxonomy maps genre_family=1 → Animation), not studio animated features.
    # Major studios do not produce animated features at a $20M representative budget.
    arms_df = arms_df[~arms_df.index.str.startswith("Animation|Low|")].copy()

    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    # Consistent with main optimize_portfolio.py
    studio_name = "Warner Bros."
    studio_idx  = meta["studio_groups"].index(studio_name)

    trace    = az.from_netcdf(os.path.join(OUT_DIR, "trace_m3.nc"))
    post     = flatten_posterior(trace)

    arm_budgets = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])
    arm_genres  = arms_df["primary_genre"].values
    mu_all      = predict_log_mu(arms_df, post, studio_idx)
    profits_all = mu_to_profit(mu_all, arm_budgets, post["sigma"])
    mean_profits = profits_all.mean(axis=0)
    std_profits  = profits_all.std(axis=0)

    print(f"  {len(arms_df)} arms | studio={studio_name} | "
          f"{n_films} films | ${total_budget/1e6:.0f}M budget")

    caps = [None, 6, 5, 4, 3]
    frontier_rows = []
    composition_rows = []

    for cap in caps:
        label = "Unconstrained" if cap is None else f"Max {cap}/genre"
        print(f"\n[{label}] Solving knapsack...", end=" ", flush=True)

        alloc_arr, exp_profit = constrained_knapsack(
            mean_profits, arm_budgets, arm_genres,
            total_budget, n_films, max_per_genre=cap,
        )
        alloc_counts = {
            arm_id: int(alloc_arr[i])
            for i, arm_id in enumerate(arms_df.index)
            if alloc_arr[i] > 0
        }

        # Genre composition
        genre_alloc = {}
        total_budget_used = 0.0
        for arm_id, cnt in alloc_counts.items():
            g = arm_id.split("|")[0]
            genre_alloc[g] = genre_alloc.get(g, 0) + cnt
            total_budget_used += arms_df.loc[arm_id, "budget_mid"] * cnt

        n_genres = len(genre_alloc)
        exp_profit_M = exp_profit / 1e6
        print(f"E[profit]=${exp_profit_M:.1f}M | {n_genres} genres | {genre_alloc}")

        # Backtest
        print(f"  Backtesting (500 sims)...", end=" ", flush=True)
        bt = evaluate_strategy(alloc_counts, arms_df, df_holdout, n_sims=500)
        print(f"realized=${bt['mean_profit_M']:.1f}M  SD=${bt['std_profit_M']:.1f}M  Sharpe={bt['sharpe']:.1f}")

        frontier_rows.append({
            "cap":                label,
            "max_per_genre":      cap if cap is not None else 9,
            "n_genres":           n_genres,
            "expected_profit_M":  round(exp_profit_M, 1),
            "realized_profit_M":  round(bt["mean_profit_M"], 1),
            "realized_std_M":     round(bt["std_profit_M"], 1),
            "sharpe":             round(bt["sharpe"], 2),
            "p5_profit_M":        round(bt["p5_profit_M"], 1),
            "p95_profit_M":       round(bt["p95_profit_M"], 1),
            "downside_rate":      round(bt["downside_rate"], 3),
            "budget_used_M":      round(total_budget_used / 1e6, 1),
            "profit_loss_vs_unconstrained_M": None,  # fill below
        })

        for arm_id, cnt in alloc_counts.items():
            g, t, s = arm_id.split("|")
            composition_rows.append({
                "cap":    label,
                "arm_id": arm_id,
                "genre":  g,
                "tier":   t,
                "season": s,
                "count":  cnt,
            })

    # Fill profit loss column
    unconstrained_realized = frontier_rows[0]["realized_profit_M"]
    unconstrained_expected = frontier_rows[0]["expected_profit_M"]
    for r in frontier_rows:
        r["profit_loss_vs_unconstrained_M"] = round(
            unconstrained_realized - r["realized_profit_M"], 1
        )
        r["expected_loss_vs_unconstrained_M"] = round(
            unconstrained_expected - r["expected_profit_M"], 1
        )

    frontier_df     = pd.DataFrame(frontier_rows)
    composition_df  = pd.DataFrame(composition_rows)

    frontier_df.to_csv(os.path.join(OUT_DIR, "diversification_frontier.csv"), index=False)
    composition_df.to_csv(os.path.join(OUT_DIR, "diversification_compositions.csv"), index=False)

    print("\n" + "="*70)
    print(frontier_df[["cap","n_genres","expected_profit_M","realized_profit_M",
                        "realized_std_M","sharpe","expected_loss_vs_unconstrained_M"]].to_string(index=False))
    print(f"\nSaved diversification_frontier.csv and diversification_compositions.csv")
