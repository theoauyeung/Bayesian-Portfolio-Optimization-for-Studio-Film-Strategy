"""
Bayesian posterior predictive portfolio optimization and backtesting.

Requires model.py and run_m3.py to have been run first.
Primary model: M3 (genre x budget interaction). Falls back to M2 if trace_m3.nc absent.

Pipeline
--------
1. Build arms: (primary_genre, budget_tier, season) cells with >= MIN_SUPPORT films.

2. Compute data-derived portfolio constraints: median annual film count and total
   production spend per studio-year in the training data.

3. For each of S=2000 posterior draws, generate expected profit per arm
   (with lognormal correction), then solve the exact integer knapsack.

4. Run four allocation strategies for backtesting comparison:
     (a) Equal / cheapest-first  — exact knapsack on -cost (fills slots cheaply)
     (b) Historical average ROI  — exact knapsack on in-sample mean ROI
     (c) Bayesian expected profit — exact knapsack on posterior mean E[profit]
     (d) Bayesian risk-adjusted   — exact knapsack on E[profit] - lambda * std(profit)

5. Evaluate each strategy against actual 2013-2017 film outcomes via Monte Carlo
   sampling from the holdout pool.

6. Bayesian updating: approximate posterior update via importance sampling after
   observing Year 1 (2013) outcomes; show how the Year 2 optimal slate shifts.

Outputs written to data/model_output/
  slate_bayes.csv            Arm selection frequencies across 2000 posterior draws
  slate_comparison.csv       All four strategy slates + posterior mean profit per arm
  backtest_results.csv       Realized performance of each strategy on 2013-2017 holdout
  risk_frontier.csv          Risk-adjusted slate compositions across lambda values
  bayesian_update_results.csv  Year 1 -> Year 2 optimal slate shift after importance update

Run:  python scripts/modeling/allocate.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import arviz as az

from fit_models import (
    DATA_PATH, OUT_DIR,
    GENRE_COLS, PRIMARY_GENRES,
    TIER_ORDER, TIER_BUDGETS, SEASON_ORDER,
    assign_primary_genre, recode_budget_tier,
)

MIN_SUPPORT = 10
N_DRAWS     = 2000
LAMBDA_VALS = [0.0, 0.5, 1.0, 2.0, 5.0]


# ── 1. Portfolio constraints ──────────────────────────────────────────────────

def compute_portfolio_constraints(df):
    """
    Compute median annual film count and total production budget per studio-year.
    Returns (n_films: int, total_budget: float).
    """
    grp   = df.groupby(["studio_group", "year"])
    stats = grp.agg(n_films=("revenue_adj", "count"),
                    total_budget=("budget_adj", "sum")).reset_index()
    n_films      = int(np.round(stats["n_films"].median()))
    total_budget = float(stats["total_budget"].median())
    print(f"  Constraints: {n_films} films/year, ${total_budget / 1e6:.0f}M total budget")
    return n_films, total_budget


# ── 2. Arm set ────────────────────────────────────────────────────────────────

def build_arms(df):
    """
    Enumerate all (primary_genre, budget_tier, season) combinations with
    >= MIN_SUPPORT films.  Returns a DataFrame indexed by arm_id.
    """
    rows = []
    for genre in PRIMARY_GENRES[:-1]:          # exclude 'Other'
        for tier in TIER_ORDER:
            for season in SEASON_ORDER:
                subset = df[
                    (df["primary_genre"] == genre) &
                    (df["budget_tier"]   == tier)  &
                    (df["season"]        == season)
                ]
                if len(subset) < MIN_SUPPORT:
                    continue
                arm_id      = f"{genre}|{tier}|{season}"
                is_franchise = float((subset["ip_type"] == "Franchise").mean())
                mean_roi     = float(
                    ((subset["revenue_adj"] - subset["budget_adj"]) / subset["budget_adj"]).mean()
                )
                row = {
                    "arm_id":        arm_id,
                    "primary_genre": genre,
                    "budget_tier":   tier,
                    "season":        season,
                    "n_films":       len(subset),
                    "budget_mid":    TIER_BUDGETS[tier],
                    "is_franchise":  is_franchise,
                    "hist_roi":      mean_roi,
                }
                for col in GENRE_COLS:
                    row[col] = float(subset[col].mean())
                rows.append(row)

    arms_df = pd.DataFrame(rows).set_index("arm_id")
    return arms_df


# ── 3. Arm covariate vectors ──────────────────────────────────────────────────

def arm_covariates(arm_row, year_val=2013):
    """
    Build the covariate arrays for a single arm row.
    Encoding matches load_model_data() in model.py exactly.
    """
    # X_genre: one-hot over PRIMARY_GENRES, drop 'Other' (last element)
    genre_onehot = np.zeros(len(PRIMARY_GENRES))
    if arm_row["primary_genre"] in PRIMARY_GENRES:
        genre_onehot[PRIMARY_GENRES.index(arm_row["primary_genre"])] = 1.0
    X_genre = genre_onehot[:-1]                           # (6,)

    # X_season: one-hot over SEASON_ORDER, drop 'Summer' (first element)
    season_onehot = np.zeros(len(SEASON_ORDER))
    if arm_row["season"] in SEASON_ORDER:
        season_onehot[SEASON_ORDER.index(arm_row["season"])] = 1.0
    X_season = season_onehot[1:]                          # (4,)

    return {
        "log_budget":  np.log(float(arm_row["budget_mid"])),
        "X_genre":     X_genre,
        "X_season":    X_season,
        "X_ip":        float(arm_row["is_franchise"]),
        "year_scaled": (year_val - 1990) / 10.0,
    }


# ── 4. Flatten posterior draws ────────────────────────────────────────────────

def flatten_posterior(trace):
    """
    Reshape M2 or M3 posterior arrays from (chain, draw, ...) to (S, ...).
    Automatically includes beta_budget_genre if present (M3).
    Returns a dict of numpy arrays.
    """
    post = trace.posterior
    result = {
        "alpha":        post["alpha"].values.reshape(-1),
        "beta_budget":  post["beta_budget"].values.reshape(-1),
        "beta_genre":   post["beta_genre"].values.reshape(-1, post["beta_genre"].shape[-1]),
        "beta_season":  post["beta_season"].values.reshape(-1, post["beta_season"].shape[-1]),
        "beta_ip":      post["beta_ip"].values.reshape(-1),
        "beta_year":    post["beta_year"].values.reshape(-1),
        "sigma":        post["sigma"].values.reshape(-1),
        "alpha_studio": post["alpha_studio"].values.reshape(-1, post["alpha_studio"].shape[-1]),
    }
    if "beta_budget_genre" in post:
        result["beta_budget_genre"] = post["beta_budget_genre"].values.reshape(
            -1, post["beta_budget_genre"].shape[-1]
        )
    return result


# ── 5. Expected log-revenue per arm per draw ──────────────────────────────────

def predict_log_mu(arms_df, posterior, studio_idx, year_val=2013):
    """
    Compute linear predictor mu (= E[log revenue]) for each posterior draw
    and each arm.  Returns np.ndarray of shape (S, n_arms).
    """
    covs = [arm_covariates(arms_df.iloc[i], year_val) for i in range(len(arms_df))]

    log_budgets = np.array([c["log_budget"] for c in covs])   # (n_arms,)
    X_genres    = np.array([c["X_genre"]    for c in covs])   # (n_arms, 6)
    X_seasons   = np.array([c["X_season"]   for c in covs])   # (n_arms, 4)
    X_ips       = np.array([c["X_ip"]       for c in covs])   # (n_arms,)
    year_sc     = covs[0]["year_scaled"]                       # scalar

    # Budget slope: M2 uses global slope; M3 uses genre-specific slope (S, n_arms)
    if "beta_budget_genre" in posterior:
        budget_slope = (
            posterior["beta_budget"][:, None]
            + posterior["beta_budget_genre"] @ X_genres.T   # (S, n_arms)
        )
    else:
        budget_slope = posterior["beta_budget"][:, None]     # (S, 1) broadcast

    # (S, n_arms)
    mu = (
        posterior["alpha"][:, None]
        + budget_slope * log_budgets[None, :]
        + posterior["beta_genre"]  @ X_genres.T
        + posterior["beta_season"] @ X_seasons.T
        + posterior["beta_ip"][:, None]   * X_ips[None, :]
        + posterior["beta_year"][:, None] * year_sc
        + posterior["alpha_studio"][:, studio_idx, None]      # (S, 1)
    )
    return mu


# ── 6. Expected profit per arm ────────────────────────────────────────────────

def mu_to_profit(mu_draws, arm_budgets, sigma_draws):
    """
    Convert linear predictor mu to expected profit using the lognormal mean
    correction: E[exp(X)] = exp(μ + σ²/2).

    mu_draws    (S, n_arms)
    arm_budgets (n_arms,)
    sigma_draws (S,)

    Returns (S, n_arms) expected profit per arm per draw.
    """
    sigma2 = sigma_draws[:, None] ** 2                        # (S, 1)
    expected_revenue = np.exp(mu_draws + 0.5 * sigma2)        # lognormal mean
    return expected_revenue - arm_budgets[None, :]


# ── 7. Exact integer knapsack ─────────────────────────────────────────────────

def exact_knapsack(scores, arm_costs, total_budget, n_films, max_per_arm=3):
    """
    Exactly maximize sum(scores * x) subject to:
      sum(arm_costs * x) <= total_budget
      sum(x) = n_films
      x_j >= 0 integers
      x_j <= max_per_arm            (diversification cap; set None to disable)

    Returns np.ndarray (n_arms,) of non-negative integer counts.
    """
    costs_m  = np.round(arm_costs / 1e6).astype(int)
    budget_m = int(round(total_budget / 1e6))
    n        = int(n_films)

    tiers    = sorted(set(costs_m))
    t_idx    = {c: np.where(costs_m == c)[0] for c in tiers}

    # Sort arm indices within each tier by descending score
    t_sorted = {c: idx[np.argsort(-scores[idx])] for c, idx in t_idx.items()}
    t_scores = {c: scores[t_sorted[c]].astype(float) for c in tiers}

    cap = n + 1 if max_per_arm is None else int(max_per_arm)

    def tier_best(c, k):
        """Max achievable score and per-arm allocation when placing k films in tier c
        with per-arm cap `cap`. Returns (score, {arm_idx: count}) or (None, None)
        if infeasible (not enough arms in tier to absorb k slots)."""
        if k <= 0:
            return 0.0, {}
        arm_scores = t_scores[c]
        arms       = t_sorted[c]
        max_capacity = cap * len(arms)
        if k > max_capacity:
            return None, None
        total  = 0.0
        alloc  = {}
        remain = k
        for a, s in zip(arms, arm_scores):
            take = min(remain, cap)
            if take > 0:
                total += take * s
                alloc[int(a)] = int(take)
                remain -= take
            if remain == 0:
                break
        return total, alloc

    best_profit = -np.inf
    best_alloc  = {}

    tier_list = list(tiers)
    # Enumerate films-per-tier allocations (<=3 tiers -> O(n^2) at worst)
    if len(tier_list) == 1:
        c0 = tier_list[0]
        if n * c0 <= budget_m:
            s, a = tier_best(c0, n)
            if s is not None:
                best_profit, best_alloc = s, a
    elif len(tier_list) == 2:
        c0, c1 = tier_list
        for k0 in range(n + 1):
            k1 = n - k0
            if k0 * c0 + k1 * c1 > budget_m:
                continue
            s0, a0 = tier_best(c0, k0)
            s1, a1 = tier_best(c1, k1)
            if s0 is None or s1 is None:
                continue
            p = s0 + s1
            if p > best_profit:
                best_profit = p
                best_alloc  = {**a0, **a1}
    else:
        for k2 in range(n + 1):
            if k2 * tier_list[-1] > budget_m:
                break
            for k1 in range(n - k2 + 1):
                k0 = n - k2 - k1
                if k0 * tier_list[0] + k1 * tier_list[1] + k2 * tier_list[-1] > budget_m:
                    continue
                s0, a0 = tier_best(tier_list[0],  k0)
                s1, a1 = tier_best(tier_list[1],  k1)
                s2, a2 = tier_best(tier_list[-1], k2)
                if s0 is None or s1 is None or s2 is None:
                    continue
                p = s0 + s1 + s2
                if p > best_profit:
                    best_profit = p
                    best_alloc  = {**a0, **a1, **a2}

    counts = np.zeros(len(scores), dtype=int)
    for arm_idx, k in best_alloc.items():
        counts[arm_idx] = k
    return counts


def greedy_knapsack(scores, arm_costs, total_budget, n_films):
    """Kept for backward compatibility. Prefer exact_knapsack."""
    counts           = np.zeros(len(scores), dtype=int)
    remaining_budget = float(total_budget)
    remaining_films  = int(n_films)
    for idx in np.argsort(scores)[::-1]:
        if remaining_films <= 0:
            break
        if arm_costs[idx] <= remaining_budget:
            counts[idx]       = 1
            remaining_budget -= arm_costs[idx]
            remaining_films  -= 1
    return counts


# ── 8. Run Bayesian allocation (draw-by-draw) ─────────────────────────────────

def run_bayesian_allocation(arms_df, trace_path, total_budget, n_films,
                            studio="Warner Bros.", lam=0.0):
    """
    Draw N_DRAWS samples from the M2 posterior. For each draw, compute
    expected profit per arm and solve a greedy knapsack.

    lam > 0: maximise E[profit] - lam * Var[profit] using the cross-draw
    variance as the risk estimate.

    Returns DataFrame (N_DRAWS, n_arms) with knapsack allocation counts.
    """
    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    studio_idx = meta["studio_groups"].index(studio)
    trace      = az.from_netcdf(trace_path)
    posterior  = flatten_posterior(trace)

    S            = min(N_DRAWS, len(posterior["alpha"]))
    arm_budgets  = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])

    mu_all      = predict_log_mu(arms_df, posterior, studio_idx)[:S]    # (S, n_arms)
    profits_all = mu_to_profit(mu_all, arm_budgets, posterior["sigma"][:S])

    if lam > 0.0:
        arm_var    = profits_all.var(axis=0)                             # (n_arms,)
        scores_all = profits_all - lam * arm_var[None, :]
    else:
        scores_all = profits_all

    results = [
        exact_knapsack(scores_all[s], arm_budgets, total_budget, n_films)
        for s in range(S)
    ]
    return pd.DataFrame(results, columns=arms_df.index)


# ── 9. Baseline strategies ────────────────────────────────────────────────────

def equal_allocation(arms_df, total_budget, n_films):
    """
    Cheapest-first greedy allocation (scores = -cost).  Maximises film count
    per dollar spent — the most naive diversification baseline.
    """
    arm_costs = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])
    counts    = exact_knapsack(-arm_costs, arm_costs, total_budget, n_films)
    return dict(zip(arms_df.index, counts))


def historical_roi_allocation(arms_df, total_budget, n_films):
    """
    Greedy knapsack using in-sample mean ROI as the per-arm score.
    """
    arm_costs  = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])
    roi_scores = np.array([arms_df.loc[a, "hist_roi"]   for a in arms_df.index])
    counts     = exact_knapsack(roi_scores, arm_costs, total_budget, n_films)
    return dict(zip(arms_df.index, counts))


# ── 10. Backtesting evaluation ────────────────────────────────────────────────

def evaluate_strategy(allocation_counts, arms_df, df_holdout, n_sims=500):
    """
    Sample n_sims portfolio realizations from the holdout pool.

    For each arm j with count > 0, draw count films at random from the holdout
    subset matching (primary_genre, budget_tier, season).  Films without a
    holdout match are penalized: revenue = 0, cost = budget_mid.

    Returns dict with: mean_profit, std_profit, mean_roi, downside_rate,
                       p5_profit, sharpe.
    """
    rng = np.random.default_rng(seed=42)

    # Pre-filter holdout by arm for speed
    pools = {}
    for arm_id in arms_df.index:
        g, t, s = arm_id.split("|")
        pools[arm_id] = df_holdout[
            (df_holdout["primary_genre"] == g) &
            (df_holdout["budget_tier"]   == t) &
            (df_holdout["season"]        == s)
        ]

    profits = np.zeros(n_sims)
    rois    = np.zeros(n_sims)

    for sim in range(n_sims):
        total_profit = 0.0
        total_cost   = 0.0

        for arm_id, count in allocation_counts.items():
            if count <= 0:
                continue
            pool = pools[arm_id]
            cost_mid = arms_df.loc[arm_id, "budget_mid"]

            if len(pool) == 0:
                total_cost   += cost_mid * count
                continue

            sampled = pool.sample(
                n=count,
                replace=(count > len(pool)),
                random_state=int(rng.integers(10**8)),
            )
            total_profit += float((sampled["revenue_adj"] - sampled["budget_adj"]).sum())
            total_cost   += float(sampled["budget_adj"].sum())

        profits[sim] = total_profit
        rois[sim]    = total_profit / max(total_cost, 1.0)

    return {
        "mean_profit_M":  float(profits.mean() / 1e6),
        "std_profit_M":   float(profits.std()  / 1e6),
        "mean_roi":       float(rois.mean()),
        "downside_rate":  float((profits < 0).mean()),
        "p5_profit_M":    float(np.percentile(profits, 5)  / 1e6),
        "p95_profit_M":   float(np.percentile(profits, 95) / 1e6),
        "sharpe":         float(profits.mean() / (profits.std() + 1e-8)),
    }


# ── 11. Bayesian updating via importance sampling ─────────────────────────────

def importance_sample_update(posterior, year1_df, meta):
    """
    Approximate Bayesian update on M2 posterior draws given Year 1 observations.

    Uses importance resampling: each draw s gets weight proportional to
    p(Y_1 | X_1, θ_s).  The resampled draw set approximates the updated posterior
    p(θ | D_train, Y_1).

    year1_df must be filtered to studios present in the training studio_groups.

    Returns: (updated_posterior, normalized_weights, effective_sample_size)
    """
    studio_groups = meta["studio_groups"]
    studio_map    = {s: i for i, s in enumerate(studio_groups)}

    year1_df = year1_df[year1_df["studio_group"].isin(studio_groups)].copy()

    if len(year1_df) == 0:
        raise ValueError("No Year 1 films from known studios — cannot update.")

    log_rev_obs    = np.log(year1_df["revenue_adj"].values)
    log_budget_obs = np.log(year1_df["budget_adj"].values)

    PRIMARY_GENRES_LOCAL = meta["primary_genres"]
    genre_cat   = pd.Categorical(year1_df["primary_genre"], categories=PRIMARY_GENRES_LOCAL)
    X_genre_obs = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)

    season_cat   = pd.Categorical(year1_df["season"], categories=meta["season_order"])
    X_season_obs = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)

    X_ip_obs        = (year1_df["ip_type"] == "Franchise").values.astype(float)
    year_scaled_obs = ((year1_df["year"].values - 1990) / 10.0)
    studio_idx_obs  = year1_df["studio_group"].map(studio_map).values.astype(int)

    S = len(posterior["alpha"])

    # Budget slope: M3 uses genre-specific elasticity; M2 uses global slope
    if "beta_budget_genre" in posterior:
        budget_slope = (
            posterior["beta_budget"][:, None]
            + posterior["beta_budget_genre"] @ X_genre_obs.T   # (S, N_obs)
        )
    else:
        budget_slope = posterior["beta_budget"][:, None]        # (S, 1) broadcast

    # mu: (S, N_obs)
    mu = (
        posterior["alpha"][:, None]
        + budget_slope * log_budget_obs[None, :]
        + posterior["beta_genre"]  @ X_genre_obs.T
        + posterior["beta_season"] @ X_season_obs.T
        + posterior["beta_ip"][:, None]   * X_ip_obs[None, :]
        + posterior["beta_year"][:, None] * year_scaled_obs[None, :]
        + posterior["alpha_studio"][np.arange(S)[:, None],
                                    studio_idx_obs[None, :]]
    )

    sigma = posterior["sigma"][:, None]   # (S, 1)

    # Normal log-likelihood (on log-revenue scale)
    log_lik = (
        -0.5 * ((log_rev_obs[None, :] - mu) / sigma) ** 2
        - np.log(sigma)
        - 0.5 * np.log(2 * np.pi)
    )                                    # (S, N_obs)
    log_lik_total = log_lik.sum(axis=1)  # (S,)

    # Numerical stabilisation before exp
    log_w = log_lik_total - log_lik_total.max()
    w     = np.exp(log_w)
    w    /= w.sum()

    ess = float(1.0 / (w ** 2).sum())
    print(f"    IS ESS: {ess:.0f} / {S} ({100 * ess / S:.1f}%)")

    resample_idx      = np.random.choice(S, size=S, replace=True, p=w)
    updated_posterior = {k: v[resample_idx] for k, v in posterior.items()}

    return updated_posterior, w, ess


# ── 12. Studio-conditioned feasibility ───────────────────────────────────────

def studio_feasible_arms(studio, df_train, arms_df, min_genre_frac=0.05):
    """
    Return arm_ids in genres where the studio has >= min_genre_frac of their
    historical films.  Genre-level feasibility: a studio capable of Animation
    (>= 5% of films) can access all Animation arms regardless of tier/season.

    Falls back to all arms if fewer than 5 feasible arms would result.
    """
    studio_df = df_train[df_train["studio_group"] == studio]
    total     = len(studio_df)
    if total == 0:
        return set(arms_df.index)

    genre_fracs    = studio_df["primary_genre"].value_counts() / total
    feasible_genres = set(genre_fracs[genre_fracs >= min_genre_frac].index)

    feasible = {a for a in arms_df.index
                if arms_df.loc[a, "primary_genre"] in feasible_genres}

    return feasible if len(feasible) >= 5 else set(arms_df.index)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Load & prepare data ───────────────────────────────────────────────────
    print("Loading data...")
    df_full = pd.read_csv(DATA_PATH)
    df_full = df_full[df_full["studio_group"] != "Independent"].copy()
    df_full["primary_genre"] = df_full.apply(assign_primary_genre, axis=1)
    df_full["budget_tier"]   = df_full["budget_tier"].apply(recode_budget_tier)

    df_train   = df_full[df_full["year"] <= 2012].copy()
    df_holdout = df_full[df_full["year"] >= 2013].copy()
    print(f"  Training: {len(df_train)}  |  Holdout: {len(df_holdout)}")

    # ── Constraints & arms ───────────────────────────────────────────────────
    n_films, total_budget = compute_portfolio_constraints(df_train)

    arms_df = build_arms(df_train)
    # Exclude Animation|Low: 79% of those arms are live-action family films
    # (genre_family=1 → Animation in taxonomy); $20M budget is unrepresentative.
    arms_df = arms_df[~arms_df.index.str.startswith("Animation|Low|")].copy()
    print(f"  {len(arms_df)} arms (genre × tier × season, min_support={MIN_SUPPORT}, Animation|Low excluded)")

    # ── Load posterior — prefer M3; fall back to M2 ───────────────────────────
    m3_path = os.path.join(OUT_DIR, "trace_m3.nc")
    m2_path = os.path.join(OUT_DIR, "trace_m2.nc")
    trace_path = m3_path if os.path.exists(m3_path) else m2_path
    print(f"  Using trace: {os.path.basename(trace_path)}")
    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    studio_name = "Warner Bros."
    studio_idx  = meta["studio_groups"].index(studio_name)

    trace     = az.from_netcdf(trace_path)
    posterior = flatten_posterior(trace)
    S         = len(posterior["alpha"])

    # Pre-compute arm-level posterior mean / std profit (point estimates)
    arm_budgets = np.array([arms_df.loc[a, "budget_mid"] for a in arms_df.index])
    mu_all      = predict_log_mu(arms_df, posterior, studio_idx)         # (S, n_arms)
    profits_all = mu_to_profit(mu_all, arm_budgets, posterior["sigma"])  # (S, n_arms)
    mean_profits = profits_all.mean(axis=0)   # (n_arms,)
    std_profits  = profits_all.std(axis=0)    # (n_arms,)

    # ── Four strategies ───────────────────────────────────────────────────────
    print("\nBuilding allocation strategies...")

    eq_counts_arr   = exact_knapsack(-arm_budgets, arm_budgets, total_budget, n_films)
    eq_counts       = dict(zip(arms_df.index, eq_counts_arr))

    hist_counts_arr = exact_knapsack(
        np.array([arms_df.loc[a, "hist_roi"] for a in arms_df.index]),
        arm_budgets, total_budget, n_films,
    )
    hist_counts     = dict(zip(arms_df.index, hist_counts_arr))

    bayes_counts_arr = exact_knapsack(mean_profits, arm_budgets, total_budget, n_films)
    bayes_counts     = dict(zip(arms_df.index, bayes_counts_arr))

    LAM              = 2.0
    risk_counts_arr  = exact_knapsack(
        mean_profits - LAM * std_profits, arm_budgets, total_budget, n_films
    )
    risk_counts      = dict(zip(arms_df.index, risk_counts_arr))

    for name, counts in [("equal", eq_counts), ("hist_roi", hist_counts),
                          ("bayes", bayes_counts), ("bayes_risk", risk_counts)]:
        total_cost = sum(arms_df.loc[a, "budget_mid"] * c for a, c in counts.items())
        print(f"  {name:15s} {sum(counts.values())} films  ${total_cost/1e6:.0f}M")

    # ── Backtest ──────────────────────────────────────────────────────────────
    print("\nBacktesting on 2013-2017 holdout (500 sims each)...")
    strategies = {
        "equal":      eq_counts,
        "hist_roi":   hist_counts,
        "bayes":      bayes_counts,
        "bayes_risk": risk_counts,
    }
    backtest_rows = []
    for name, counts in strategies.items():
        m = evaluate_strategy(counts, arms_df, df_holdout)
        m["strategy"] = name
        backtest_rows.append(m)
        print(f"  {name:15s}  E[profit]=${m['mean_profit_M']:+.1f}M  "
              f"std=${m['std_profit_M']:.1f}M  sharpe={m['sharpe']:.3f}  "
              f"downside={m['downside_rate']:.2f}")

    backtest_df = pd.DataFrame(backtest_rows).set_index("strategy")
    backtest_df.to_csv(os.path.join(OUT_DIR, "backtest_results.csv"))

    # ── Bayesian draw-by-draw allocation & slate frequencies ─────────────────
    print(f"\nRunning Bayesian allocation ({N_DRAWS} posterior draws)...")
    bayes_draws_df = run_bayesian_allocation(
        arms_df, trace_path, total_budget, n_films, studio=studio_name, lam=0.0
    )
    slate_freq = bayes_draws_df.mean(axis=0).sort_values(ascending=False)
    slate_bayes = slate_freq.reset_index()
    slate_bayes.columns = ["arm_id", "selection_freq"]
    slate_bayes.to_csv(os.path.join(OUT_DIR, "slate_bayes.csv"), index=False)
    print("  Top 10 arms by selection frequency:")
    print(slate_bayes.head(10).to_string(index=False))

    # ── Risk frontier ─────────────────────────────────────────────────────────
    print("\nBuilding risk frontier (λ sweep)...")
    frontier_rows = []
    for lam in LAMBDA_VALS:
        sc  = mean_profits - lam * std_profits
        cnt = exact_knapsack(sc, arm_budgets, total_budget, n_films)

        port_profits = (profits_all * cnt[None, :]).sum(axis=1)   # (S,)
        top_arm      = arms_df.index[cnt.argmax()] if cnt.sum() else ""
        frontier_rows.append({
            "lambda":          lam,
            "n_films":         int(cnt.sum()),
            "total_budget_M":  float((arm_budgets * cnt).sum() / 1e6),
            "mean_profit_M":   float(port_profits.mean() / 1e6),
            "std_profit_M":    float(port_profits.std()  / 1e6),
            "sharpe":          float(port_profits.mean() / (port_profits.std() + 1e-8)),
            "top_arm":         top_arm,
        })
        print(f"  λ={lam:.1f}  E[profit]=${frontier_rows[-1]['mean_profit_M']:.1f}M  "
              f"std=${frontier_rows[-1]['std_profit_M']:.1f}M  sharpe={frontier_rows[-1]['sharpe']:.3f}")

    risk_frontier_df = pd.DataFrame(frontier_rows)
    risk_frontier_df.to_csv(os.path.join(OUT_DIR, "risk_frontier.csv"), index=False)

    # ── Slate comparison table ─────────────────────────────────────────────────
    slate_comp_rows = []
    for i, a in enumerate(arms_df.index):
        slate_comp_rows.append({
            "arm_id":          a,
            "primary_genre":   arms_df.loc[a, "primary_genre"],
            "budget_tier":     arms_df.loc[a, "budget_tier"],
            "season":          arms_df.loc[a, "season"],
            "hist_roi":        round(float(arms_df.loc[a, "hist_roi"]), 3),
            "mean_profit_M":   round(float(mean_profits[i] / 1e6), 1),
            "std_profit_M":    round(float(std_profits[i]  / 1e6), 1),
            "selection_freq":  round(float(slate_freq.get(a, 0.0)), 3),
            "equal":           eq_counts.get(a, 0),
            "hist_roi_alloc":  hist_counts.get(a, 0),
            "bayes":           bayes_counts.get(a, 0),
            "bayes_risk":      risk_counts.get(a, 0),
        })

    slate_comp_df = (pd.DataFrame(slate_comp_rows)
                     .sort_values("mean_profit_M", ascending=False))
    slate_comp_df.to_csv(os.path.join(OUT_DIR, "slate_comparison.csv"), index=False)

    # ── Bayesian updating: Year 1 → Year 2 ────────────────────────────────────
    print("\nBayesian updating: observing 2013 → revising 2014 slate...")
    year1_df = df_holdout[df_holdout["year"] == 2013].copy()
    year2_df = df_holdout[df_holdout["year"] == 2014].copy()

    known_studios = set(meta["studio_groups"])
    year1_df = year1_df[year1_df["studio_group"].isin(known_studios)].copy()
    print(f"  Year 1 films from known studios: {len(year1_df)}")

    updated_post, is_weights, ess = importance_sample_update(posterior, year1_df, meta)

    # Year 2 optimal slate under original vs updated posterior
    mu_y2_orig    = predict_log_mu(arms_df, posterior,     studio_idx, year_val=2014)
    mu_y2_upd     = predict_log_mu(arms_df, updated_post,  studio_idx, year_val=2014)

    profits_y2_orig = mu_to_profit(mu_y2_orig, arm_budgets, posterior["sigma"])
    profits_y2_upd  = mu_to_profit(mu_y2_upd,  arm_budgets, updated_post["sigma"])

    mean_y2_orig = profits_y2_orig.mean(axis=0)
    mean_y2_upd  = profits_y2_upd.mean(axis=0)

    cnt_y2_orig = exact_knapsack(mean_y2_orig, arm_budgets, total_budget, n_films)
    cnt_y2_upd  = exact_knapsack(mean_y2_upd,  arm_budgets, total_budget, n_films)

    update_rows = []
    for i, a in enumerate(arms_df.index):
        update_rows.append({
            "arm_id":           a,
            "y1_optimal":       int(bayes_counts_arr[i]),
            "y2_orig_optimal":  int(cnt_y2_orig[i]),
            "y2_upd_optimal":   int(cnt_y2_upd[i]),
            "mean_profit_y1_M": round(float(mean_profits[i]  / 1e6), 1),
            "mean_profit_y2_M": round(float(mean_y2_upd[i]   / 1e6), 1),
            "delta_M":          round(float((mean_y2_upd[i] - mean_profits[i]) / 1e6), 1),
        })

    update_df = pd.DataFrame(update_rows)
    update_df.to_csv(os.path.join(OUT_DIR, "bayesian_update_results.csv"), index=False)

    changed = update_df[update_df["y1_optimal"] != update_df["y2_upd_optimal"]]
    if len(changed):
        print("\n  Slate changes after observing Year 1:")
        print(changed[["arm_id", "y1_optimal", "y2_upd_optimal", "delta_M"]].to_string(index=False))
    else:
        print("  Posterior update left the optimal slate unchanged (high IS ESS → "
              "prior already well-calibrated).")

    print(f"\nDone — outputs in {OUT_DIR}")
