"""
Studio historical policy simulation and comparison to Bayesian optimal.

Validation approach
-------------------
Each major studio's historical allocation pattern (1990-2012 training data)
defines their "policy" — a probability distribution over (genre × budget × season)
arms.  We then simulate N=1000 portfolio realizations under two regimes:

  Historical policy:  sample n_films arm-draws from the studio's empirical
                      distribution, then draw one actual film from the holdout
                      pool for each selected arm.

  Bayesian optimal:   allocate deterministically to the arms chosen by the
                      M2 posterior greedy knapsack, then draw from the holdout
                      pool in the same way.

Both regimes use ACTUAL 2013-2017 holdout outcomes as the "world" — no synthetic
data.  This answers: "Among real films that were released, would our Bayesian
allocation have outperformed each studio's historical pattern?"

Comparison to lineups-style policy evaluation
----------------------------------------------
Analogous to the Lineups D2K framework (compare expected lineup policies vs
the POMDP-optimal lineup): here, the "state" is the studio's budget and slate
composition, the "action" is picking a genre×budget×season arm, and the
"reward" is portfolio profit.  We compare greedy historical policies (choose
arms in proportion to past frequencies) to our Bayesian Q-value-maximising policy.

Outputs written to data/model_output/
  studio_policies.csv       Empirical arm distributions per studio
  simulation_comparison.csv  Performance comparison: historical vs Bayesian policy
  policy_vs_bayes.csv        Per-studio head-to-head: E[profit], Sharpe, downside

Run:  python scripts/modeling/validate.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import arviz as az

from fit_models import (
    DATA_PATH, OUT_DIR,
    assign_primary_genre, recode_budget_tier,
)
from optimize_portfolio import (
    build_arms, compute_portfolio_constraints,
    exact_knapsack, greedy_knapsack, predict_log_mu, mu_to_profit, flatten_posterior,
    studio_feasible_arms,
)

N_SIMS = 1000


# ── Studio policy extraction ──────────────────────────────────────────────────

def extract_studio_policy(studio, df_train, arms_df):
    """
    Compute empirical arm allocation proportions for a studio from training data.

    Returns pd.Series indexed by arm_id, values sum to 1.0.
    Arms with zero films in training get a small Laplace smoothing weight (1/N).
    """
    studio_df = df_train[df_train["studio_group"] == studio]
    epsilon   = 1.0 / max(len(studio_df), 1)   # Laplace smoothing weight

    counts = {}
    for arm_id in arms_df.index:
        g, t, s = arm_id.split("|")
        n = len(studio_df[
            (studio_df["primary_genre"] == g) &
            (studio_df["budget_tier"]   == t) &
            (studio_df["season"]        == s)
        ])
        counts[arm_id] = float(n) + epsilon

    total = sum(counts.values())
    return pd.Series({a: c / total for a, c in counts.items()})


# ── Portfolio simulation ───────────────────────────────────────────────────────

def simulate_policy(arm_probs, arms_df, df_holdout, n_films, total_budget,
                    n_sims=N_SIMS, seed=42):
    """
    Simulate n_sims portfolio realizations under a stochastic arm allocation policy.

    For each simulation:
      - Sample n_films arm indices from arm_probs (categorical, with replacement)
      - For each sampled arm, draw 1 film from the holdout pool for that arm
      - Record total portfolio profit = Σ (revenue_adj − budget_adj)

    Arms with no holdout films contribute −budget_mid (worst-case penalty).

    Returns np.ndarray of shape (n_sims,) of total profits.
    """
    rng     = np.random.default_rng(seed=seed)
    arm_ids = list(arms_df.index)
    prob_arr = np.array([arm_probs.get(a, 0.0) for a in arm_ids], dtype=float)
    prob_arr = prob_arr / prob_arr.sum()

    # Pre-index holdout by arm
    pools = {}
    for arm_id in arm_ids:
        g, t, s = arm_id.split("|")
        pools[arm_id] = df_holdout[
            (df_holdout["primary_genre"] == g) &
            (df_holdout["budget_tier"]   == t) &
            (df_holdout["season"]        == s)
        ]

    profits = np.zeros(n_sims)
    for sim in range(n_sims):
        # Soft budget guard: reject slates more than 50% over budget
        for _ in range(20):
            arm_indices = rng.choice(len(arm_ids), size=n_films, p=prob_arr)
            slate_cost  = sum(arms_df.iloc[i]["budget_mid"] for i in arm_indices)
            if slate_cost <= total_budget * 1.5:
                break

        sim_profit = 0.0
        for arm_idx in arm_indices:
            arm_id = arm_ids[arm_idx]
            pool   = pools[arm_id]
            if len(pool) == 0:
                sim_profit -= arms_df.iloc[arm_idx]["budget_mid"]
                continue
            film = pool.sample(n=1, random_state=int(rng.integers(10**8)))
            sim_profit += float(film["revenue_adj"].iloc[0]) - float(film["budget_adj"].iloc[0])

        profits[sim] = sim_profit

    return profits


def simulate_deterministic_policy(arm_counts, arms_df, df_holdout,
                                   n_sims=N_SIMS, seed=42):
    """
    Simulate n_sims realizations of a FIXED arm allocation (deterministic policy).

    arm_counts: dict mapping arm_id → number of films to greenlight from that arm.
    For each arm with count > 0, draw count films from the holdout pool (with replacement).
    """
    rng  = np.random.default_rng(seed=seed)

    pools = {}
    for arm_id in arms_df.index:
        g, t, s = arm_id.split("|")
        pools[arm_id] = df_holdout[
            (df_holdout["primary_genre"] == g) &
            (df_holdout["budget_tier"]   == t) &
            (df_holdout["season"]        == s)
        ]

    profits = np.zeros(n_sims)
    for sim in range(n_sims):
        sim_profit = 0.0
        for arm_id, count in arm_counts.items():
            if count <= 0:
                continue
            pool = pools[arm_id]
            if len(pool) == 0:
                sim_profit -= arms_df.loc[arm_id, "budget_mid"] * count
                continue
            sampled = pool.sample(
                n=count,
                replace=(count > len(pool)),
                random_state=int(rng.integers(10**8)),
            )
            sim_profit += float((sampled["revenue_adj"] - sampled["budget_adj"]).sum())
        profits[sim] = sim_profit

    return profits


def summarise(profits, label=""):
    """Return a dict of portfolio performance metrics for a profit array."""
    return {
        "label":          label,
        "mean_profit_M":  float(profits.mean() / 1e6),
        "std_profit_M":   float(profits.std()  / 1e6),
        "median_profit_M": float(np.median(profits) / 1e6),
        "p5_profit_M":    float(np.percentile(profits,  5) / 1e6),
        "p95_profit_M":   float(np.percentile(profits, 95) / 1e6),
        "downside_rate":  float((profits < 0).mean()),
        "sharpe":         float(profits.mean() / (profits.std() + 1e-8)),
        "n_sims":         len(profits),
    }


# ── Bayesian optimal policy extraction ───────────────────────────────────────

def bayes_optimal_counts(arms_df, trace_path, meta, n_films, total_budget,
                          studio="Warner Bros.", lam=0.0):
    """
    Derive Bayesian optimal arm allocation from M2 posterior.
    Returns arm_counts dict (arm_id → number of films).
    """
    studio_idx  = meta["studio_groups"].index(studio)
    trace       = az.from_netcdf(trace_path)
    posterior   = flatten_posterior(trace)
    arm_budgets = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])

    mu_all      = predict_log_mu(arms_df, posterior, studio_idx, year_val=2013)
    profits_all = mu_to_profit(mu_all, arm_budgets, posterior["sigma"])

    scores = profits_all.mean(axis=0) - lam * profits_all.std(axis=0)
    counts = exact_knapsack(scores, arm_budgets, total_budget, n_films)
    return dict(zip(arms_df.index, counts))


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Load data
    print("Loading data...")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)

    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()

    # Build arms and constraints
    arms_df      = build_arms(df_train)
    n_films, total_budget = compute_portfolio_constraints(df_train)

    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    m3_path = os.path.join(OUT_DIR, "trace_m3.nc")
    trace_path = m3_path if os.path.exists(m3_path) else os.path.join(OUT_DIR, "trace_m2.nc")
    print(f"  Using trace: {os.path.basename(trace_path)}")
    training_studios = meta["studio_groups"]   # studios present in training data

    # ── Studio historical policies ────────────────────────────────────────────
    print("\nExtracting studio historical policies...")
    policies = {}
    for studio in training_studios:
        policies[studio] = extract_studio_policy(studio, df_train, arms_df)
        top_arm = policies[studio].idxmax()
        print(f"  {studio:15s}  top arm: {top_arm}  ({policies[studio].max():.1%})")

    policy_df = pd.DataFrame(policies).T
    policy_df.index.name = "studio"
    policy_df.to_csv(os.path.join(OUT_DIR, "studio_policies.csv"))

    # ── Bayesian optimal policies ─────────────────────────────────────────────
    print("\nComputing Bayesian optimal allocations...")
    bayes_counts      = bayes_optimal_counts(arms_df, trace_path, meta,
                                              n_films, total_budget, lam=0.0)
    bayes_risk_counts = bayes_optimal_counts(arms_df, trace_path, meta,
                                              n_films, total_budget, lam=2.0)

    selected_bayes      = {a: c for a, c in bayes_counts.items()      if c > 0}
    selected_bayes_risk = {a: c for a, c in bayes_risk_counts.items() if c > 0}
    print(f"  Bayes optimal arms:      {list(selected_bayes.keys())}")
    print(f"  Bayes risk-adj arms:     {list(selected_bayes_risk.keys())}")

    # ── Run simulations ───────────────────────────────────────────────────────
    print(f"\nSimulating {N_SIMS} portfolio draws per policy...")
    all_results = []

    # Bayesian policies (deterministic selection, stochastic film draw)
    for label, counts in [("bayes_optimal",  bayes_counts),
                           ("bayes_risk_adj", bayes_risk_counts)]:
        print(f"  Simulating {label}...")
        p = simulate_deterministic_policy(counts, arms_df, df_holdout)
        row = summarise(p, label)
        row["studio"] = "Bayesian"
        all_results.append(row)

    # Historical studio policies (stochastic selection + stochastic film draw)
    for studio in training_studios:
        print(f"  Simulating historical policy: {studio}...")
        p = simulate_policy(policies[studio], arms_df, df_holdout,
                            n_films, total_budget)
        row = summarise(p, f"historical_{studio}")
        row["studio"] = studio
        all_results.append(row)

    comp_df = pd.DataFrame(all_results)
    comp_df.to_csv(os.path.join(OUT_DIR, "simulation_comparison.csv"), index=False)

    # ── Per-studio head-to-head vs Bayesian ───────────────────────────────────
    bayes_mean = comp_df.loc[comp_df["label"] == "bayes_optimal", "mean_profit_M"].iloc[0]

    head2head = []
    for studio in training_studios:
        row = comp_df[comp_df["label"] == f"historical_{studio}"].iloc[0]
        head2head.append({
            "studio":              studio,
            "hist_mean_profit_M":  row["mean_profit_M"],
            "bayes_mean_profit_M": bayes_mean,
            "improvement_M":       bayes_mean - row["mean_profit_M"],
            "hist_sharpe":         row["sharpe"],
            "bayes_sharpe":        comp_df.loc[comp_df["label"] == "bayes_optimal", "sharpe"].iloc[0],
            "hist_downside":       row["downside_rate"],
            "bayes_downside":      comp_df.loc[comp_df["label"] == "bayes_optimal", "downside_rate"].iloc[0],
        })

    h2h_df = pd.DataFrame(head2head).sort_values("improvement_M", ascending=False)
    h2h_df.to_csv(os.path.join(OUT_DIR, "policy_vs_bayes.csv"), index=False)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'Policy':30s} {'Studio':15s} {'E[π]M':>8s} {'σM':>6s} "
          f"{'Sharpe':>8s} {'Downside':>10s}")
    print("-" * 82)

    sorted_results = comp_df.sort_values("mean_profit_M", ascending=False)
    for _, row in sorted_results.iterrows():
        print(f"  {row['label']:28s} {row['studio']:15s} "
              f"{row['mean_profit_M']:>8.1f} "
              f"{row['std_profit_M']:>6.1f} "
              f"{row['sharpe']:>8.3f} "
              f"{row['downside_rate']:>10.3f}")

    print(f"\nBayesian policy improves on average historical policy by "
          f"${h2h_df['improvement_M'].mean():.1f}M per portfolio (mean across studios).")

    # ── Studio-conditioned Bayesian optimal ───────────────────────────────────
    # For each studio, restrict arms to genres where they have >= 15% historical
    # presence, then optimize within that feasible set.  Answers: "what's the
    # best allocation Lionsgate could realistically make, given that they don't
    # have an animation studio?"
    print("\nComputing studio-conditioned Bayesian optimal allocations...")

    trace_full  = az.from_netcdf(trace_path)
    post_full   = flatten_posterior(trace_full)

    cond_rows = []
    for studio in training_studios:
        feasible    = studio_feasible_arms(studio, df_train, arms_df, min_genre_frac=0.15)
        arms_feas   = arms_df.loc[arms_df.index.isin(feasible)]
        arm_bud_f   = np.array([arms_feas.loc[a, "budget_mid"] for a in arms_feas.index])
        studio_idx  = meta["studio_groups"].index(studio)

        mu_f        = predict_log_mu(arms_feas, post_full, studio_idx, year_val=2013)
        profits_f   = mu_to_profit(mu_f, arm_bud_f, post_full["sigma"])
        counts_f    = exact_knapsack(profits_f.mean(axis=0), arm_bud_f, total_budget, n_films)

        cond_counts = {a: int(counts_f[i]) for i, a in enumerate(arms_feas.index)}
        cond_full   = {a: cond_counts.get(a, 0) for a in arms_df.index}

        feasible_genres = sorted({arms_df.loc[a, "primary_genre"]
                                   for a in arms_df.index
                                   if arms_df.loc[a, "primary_genre"] in
                                   {arms_feas.loc[b, "primary_genre"] for b in arms_feas.index}})
        top_arms = [a for a, c in cond_counts.items() if c > 0]
        print(f"  {studio:15s}  feasible genres: {feasible_genres}")
        print(f"              -> optimal arms: {top_arms}")

        p = simulate_deterministic_policy(cond_full, arms_df, df_holdout)
        row = summarise(p, f"conditioned_{studio}")
        row["studio"]           = studio
        row["feasible_genres"]  = "|".join(feasible_genres)
        row["selected_arms"]    = "|".join(top_arms)
        cond_rows.append(row)

    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(os.path.join(OUT_DIR, "studio_conditioned_comparison.csv"), index=False)

    # Head-to-head: conditioned vs historical
    print("\n  Studio-conditioned Bayesian vs historical policy:")
    print(f"  {'Studio':15s} {'Hist E[π]M':>12s} {'Cond-Bayes E[π]M':>18s} {'Gain M':>8s}")
    print("  " + "-" * 60)
    for studio in training_studios:
        hist_row = comp_df[comp_df["label"] == f"historical_{studio}"].iloc[0]
        cond_row = cond_df[cond_df["studio"] == studio].iloc[0]
        gain     = cond_row["mean_profit_M"] - hist_row["mean_profit_M"]
        print(f"  {studio:15s} {hist_row['mean_profit_M']:>12.1f} "
              f"{cond_row['mean_profit_M']:>18.1f} {gain:>+8.1f}")

    print(f"\nDone — outputs in {OUT_DIR}")
