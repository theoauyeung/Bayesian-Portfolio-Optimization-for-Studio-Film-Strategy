"""
Genre classification sensitivity analysis.

Compares M3 results under two alternative genre hierarchies:

  Baseline : Animation = genre_animation | genre_family (current)
             Sci-Fi/Fantasy before Action/Adventure
  Spec A   : Animation = genre_animation only (live-action family films re-classified)
             Sci-Fi/Fantasy still before Action/Adventure
  Spec B   : Animation = genre_animation only
             Action/Adventure before Sci-Fi/Fantasy

For each spec:
  1. Re-assign primary genres; count reclassified films
  2. Refit M3 (genre x budget interaction, same priors and structure as fit_models.py)
  3. Extract genre-specific budget elasticities (beta_budget + beta_budget_genre[i])
  4. Build arms, exclude Animation|Low, run constrained knapsack (caps: unconstrained, 4, 3)
  5. Backtest cap=3 portfolio on 2013-2017 holdout (500 sims)

Outputs (data/model_output/):
  trace_m3_specA.nc             M3 posterior — Spec A
  trace_m3_specB.nc             M3 posterior — Spec B
  sensitivity_elasticities.csv  Genre elasticities: Baseline vs Spec A vs Spec B
  sensitivity_portfolios.csv    Cap=3 compositions and backtest profit: all three specs
  sensitivity_reclassified.csv  Films whose primary genre changed under Spec A / Spec B

Run:  python scripts/modeling/genre_classification_sensitivity.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from itertools import product as iproduct

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'primary'))
from fit_models import (
    DATA_PATH, OUT_DIR, GENRE_COLS, TIER_ORDER, TIER_BUDGETS, SEASON_ORDER,
    recode_budget_tier,
)
from optimize_portfolio import (
    flatten_posterior, mu_to_profit, compute_portfolio_constraints,
    evaluate_strategy,
)

MIN_SUPPORT = 10

# ── Genre hierarchies ─────────────────────────────────────────────────────────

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
    ("Animation",        ["genre_animation"]),            # genre_family excluded
    ("Horror",           ["genre_horror"]),
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]

SPEC_B_HIERARCHY = [
    ("Animation",        ["genre_animation"]),            # genre_family excluded
    ("Horror",           ["genre_horror"]),
    ("Action/Adventure", ["genre_action", "genre_adventure"]),  # before Sci-Fi
    ("Sci-Fi/Fantasy",   ["genre_sci_fi", "genre_fantasy"]),
    ("Comedy",           ["genre_comedy"]),
    ("Drama/Thriller",   ["genre_drama", "genre_thriller", "genre_crime",
                          "genre_mystery", "genre_romance", "genre_history",
                          "genre_war", "genre_music", "genre_western"]),
]

SPECS = {
    "Baseline": BASELINE_HIERARCHY,
    "Spec A":   SPEC_A_HIERARCHY,
    "Spec B":   SPEC_B_HIERARCHY,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def assign_genre(row, hierarchy):
    for genre_name, cols in hierarchy:
        if any(row.get(col, 0) == 1 for col in cols):
            return genre_name
    return "Other"


def primary_genres_list(hierarchy):
    return [g for g, _ in hierarchy] + ["Other"]


def load_data_custom(hierarchy, train_cutoff=2012):
    """Load and encode training data using the given genre hierarchy."""
    df = pd.read_csv(DATA_PATH)
    df = df[df["studio_group"] != "Independent"].copy()
    df = df[df["year"] <= train_cutoff].copy().reset_index(drop=True)

    primary_genres = primary_genres_list(hierarchy)
    df["primary_genre"] = df.apply(lambda r: assign_genre(r, hierarchy), axis=1)
    df["budget_tier"]   = df["budget_tier"].apply(recode_budget_tier)

    log_revenue = np.log(df["revenue_adj"].values).astype(float)
    log_budget  = np.log(df["budget_adj"].values).astype(float)

    genre_cat = pd.Categorical(df["primary_genre"], categories=primary_genres)
    X_genre   = pd.get_dummies(genre_cat).drop(columns=["Other"]).values.astype(float)

    season_cat = pd.Categorical(df["season"], categories=SEASON_ORDER)
    X_season   = pd.get_dummies(season_cat).drop(columns=["Summer"]).values.astype(float)

    X_ip        = (df["ip_type"] == "Franchise").values.astype(float)
    year_scaled = ((df["year"].values - 1990) / 10).astype(float)

    studio_groups = sorted(df["studio_group"].unique())
    studio_map    = {s: i for i, s in enumerate(studio_groups)}
    studio_idx    = df["studio_group"].map(studio_map).values.astype(int)

    return {
        "log_revenue":   log_revenue,
        "log_budget":    log_budget,
        "X_genre":       X_genre,
        "X_season":      X_season,
        "X_ip":          X_ip,
        "year_scaled":   year_scaled,
        "studio_idx":    studio_idx,
        "n_studios":     len(studio_groups),
        "studio_groups": studio_groups,
        "primary_genres": primary_genres,
        "df":            df,
    }


def fit_m3(data, random_seed=42):
    """Fit M3 (genre x budget interaction) on encoded data dict."""
    n_genres  = data["X_genre"].shape[1]
    n_seasons = data["X_season"].shape[1]
    n_studios = data["n_studios"]

    with pm.Model() as m3:
        alpha             = pm.Normal("alpha",             mu=0, sigma=1)
        beta_budget       = pm.Normal("beta_budget",       mu=0, sigma=1)
        beta_genre        = pm.Normal("beta_genre",        mu=0, sigma=1,   shape=n_genres)
        beta_budget_genre = pm.Normal("beta_budget_genre", mu=0, sigma=0.5, shape=n_genres)
        beta_season       = pm.Normal("beta_season",       mu=0, sigma=1,   shape=n_seasons)
        beta_ip           = pm.Normal("beta_ip",           mu=0, sigma=1)
        beta_year         = pm.Normal("beta_year",         mu=0, sigma=1)

        tau          = pm.HalfNormal("tau",      sigma=0.5)
        z_studio     = pm.Normal("z_studio",     mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * tau)

        sigma = pm.HalfNormal("sigma", sigma=1)

        genre_budget_slope = beta_budget + pt.dot(data["X_genre"], beta_budget_genre)

        mu = (alpha
              + genre_budget_slope * data["log_budget"]
              + pt.dot(data["X_genre"],  beta_genre)
              + pt.dot(data["X_season"], beta_season)
              + beta_ip   * data["X_ip"]
              + beta_year * data["year_scaled"]
              + alpha_studio[data["studio_idx"]])

        pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=data["log_revenue"])

        trace = pm.sample(
            draws=1000, tune=1500, chains=4, target_accept=0.92,
            return_inferencedata=True,
            random_seed=random_seed,
        )

    return trace


def build_arms_custom(df, primary_genres):
    """Build arm DataFrame using the given primary_genres ordering."""
    rows = []
    for genre in primary_genres[:-1]:       # exclude Other
        for tier in TIER_ORDER:
            for season in SEASON_ORDER:
                subset = df[
                    (df["primary_genre"] == genre) &
                    (df["budget_tier"]   == tier)  &
                    (df["season"]        == season)
                ]
                if len(subset) < MIN_SUPPORT:
                    continue
                arm_id = f"{genre}|{tier}|{season}"
                row = {
                    "arm_id":        arm_id,
                    "primary_genre": genre,
                    "budget_tier":   tier,
                    "season":        season,
                    "n_films":       len(subset),
                    "budget_mid":    TIER_BUDGETS[tier],
                    "is_franchise":  float((subset["ip_type"] == "Franchise").mean()),
                    "hist_roi":      float(
                        ((subset["revenue_adj"] - subset["budget_adj"]) / subset["budget_adj"]).mean()
                    ),
                }
                for col in GENRE_COLS:
                    row[col] = float(subset[col].mean())
                rows.append(row)
    return pd.DataFrame(rows).set_index("arm_id")


def arm_cov_custom(arm_row, primary_genres, year_val=2013):
    """Build arm covariate arrays under the given genre ordering."""
    genre_onehot = np.zeros(len(primary_genres))
    if arm_row["primary_genre"] in primary_genres:
        genre_onehot[primary_genres.index(arm_row["primary_genre"])] = 1.0
    X_genre = genre_onehot[:-1]

    season_onehot = np.zeros(len(SEASON_ORDER))
    if arm_row["season"] in SEASON_ORDER:
        season_onehot[SEASON_ORDER.index(arm_row["season"])] = 1.0
    X_season = season_onehot[1:]

    return {
        "log_budget":  np.log(float(arm_row["budget_mid"])),
        "X_genre":     X_genre,
        "X_season":    X_season,
        "X_ip":        float(arm_row["is_franchise"]),
        "year_scaled": (year_val - 1990) / 10.0,
    }


def predict_mu_custom(arms_df, post, studio_idx, primary_genres, year_val=2013):
    """Compute (S, n_arms) posterior linear predictor for a custom genre encoding."""
    covs = [arm_cov_custom(arms_df.iloc[i], primary_genres, year_val)
            for i in range(len(arms_df))]

    log_budgets = np.array([c["log_budget"] for c in covs])
    X_genres    = np.array([c["X_genre"]    for c in covs])
    X_seasons   = np.array([c["X_season"]   for c in covs])
    X_ips       = np.array([c["X_ip"]       for c in covs])
    year_sc     = covs[0]["year_scaled"]

    if "beta_budget_genre" in post:
        budget_slope = (post["beta_budget"][:, None]
                        + post["beta_budget_genre"] @ X_genres.T)
    else:
        budget_slope = post["beta_budget"][:, None]

    mu = (
        post["alpha"][:, None]
        + budget_slope * log_budgets[None, :]
        + post["beta_genre"]  @ X_genres.T
        + post["beta_season"] @ X_seasons.T
        + post["beta_ip"][:, None]   * X_ips[None, :]
        + post["beta_year"][:, None] * year_sc
        + post["alpha_studio"][:, studio_idx, None]
    )
    return mu


def constrained_knapsack(scores, arm_costs, arm_genres, total_budget, n_films,
                          max_per_genre=None):
    """Integer knapsack with optional per-genre cap."""
    costs_m  = np.round(arm_costs / 1e6).astype(int)
    budget_m = int(round(total_budget / 1e6))
    n        = int(n_films)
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


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Load baseline meta for studio index ──────────────────────────────────
    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    studio_name = "Warner Bros."
    studio_idx  = meta["studio_groups"].index(studio_name)

    # ── Load full dataset once for holdout and reclassification comparison ────
    df_raw = pd.read_csv(DATA_PATH)
    df_raw = df_raw[df_raw["studio_group"] != "Independent"].copy()

    # ── Reclassification audit ────────────────────────────────────────────────
    print("Reclassification audit (training data, 1990-2012)...")
    df_audit = df_raw[df_raw["year"] <= 2012].copy()
    df_audit["budget_tier"] = df_audit["budget_tier"].apply(recode_budget_tier)

    df_audit["genre_baseline"] = df_audit.apply(
        lambda r: assign_genre(r, BASELINE_HIERARCHY), axis=1)
    df_audit["genre_specA"] = df_audit.apply(
        lambda r: assign_genre(r, SPEC_A_HIERARCHY), axis=1)
    df_audit["genre_specB"] = df_audit.apply(
        lambda r: assign_genre(r, SPEC_B_HIERARCHY), axis=1)

    reclassified = df_audit[
        (df_audit["genre_baseline"] != df_audit["genre_specA"]) |
        (df_audit["genre_baseline"] != df_audit["genre_specB"])
    ].copy()

    print(f"  Films reclassified between specs: {len(reclassified)}")

    # Animation baseline composition breakdown
    anim_baseline = df_audit[df_audit["genre_baseline"] == "Animation"]
    anim_animonly = anim_baseline[anim_baseline["genre_animation"] == 1]
    anim_familyonly = anim_baseline[
        (anim_baseline["genre_animation"] == 0) & (anim_baseline["genre_family"] == 1)
    ]
    print(f"  Baseline Animation: {len(anim_baseline)} total "
          f"({len(anim_animonly)} genre_animation=1, "
          f"{len(anim_familyonly)} family-only live-action)")

    # Where do family-only films land under Spec A?
    if len(anim_familyonly):
        landing = anim_familyonly["genre_specA"].value_counts()
        print(f"  Family-only films re-land as: {dict(landing)}")

    # Spec A vs Spec B differences (Action vs Sci-Fi reclassifications)
    ab_diff = df_audit[df_audit["genre_specA"] != df_audit["genre_specB"]]
    if len(ab_diff):
        print(f"  Spec A → Spec B reclassifications: {len(ab_diff)}")
        from_counts = ab_diff["genre_specA"].value_counts().to_dict()
        to_counts   = ab_diff["genre_specB"].value_counts().to_dict()
        print(f"    From: {from_counts}  →  To: {to_counts}")

    reclassified[["title", "year", "budget_tier", "genre_baseline",
                  "genre_specA", "genre_specB"]].to_csv(
        os.path.join(OUT_DIR, "sensitivity_reclassified.csv"), index=False
    )
    print(f"  Saved sensitivity_reclassified.csv")

    # ── Fit M3 for Spec A and Spec B ──────────────────────────────────────────
    traces = {}

    # Load baseline trace (already fitted)
    baseline_trace_path = os.path.join(OUT_DIR, "trace_m3.nc")
    print(f"\nLoading baseline trace from {baseline_trace_path}...")
    traces["Baseline"] = az.from_netcdf(baseline_trace_path)

    for spec_name, hierarchy in [("Spec A", SPEC_A_HIERARCHY), ("Spec B", SPEC_B_HIERARCHY)]:
        trace_path = os.path.join(OUT_DIR, f"trace_m3_{spec_name.replace(' ', '')}.nc")

        if os.path.exists(trace_path):
            print(f"\nLoading cached {spec_name} trace from {trace_path}...")
            traces[spec_name] = az.from_netcdf(trace_path)
        else:
            print(f"\nFitting M3 for {spec_name}...")
            data = load_data_custom(hierarchy, train_cutoff=2012)
            primary_genres = primary_genres_list(hierarchy)
            print(f"  Primary genre counts under {spec_name}:")
            print(data["df"]["primary_genre"].value_counts().to_string())

            trace = fit_m3(data, random_seed=42)
            trace.to_netcdf(trace_path)
            traces[spec_name] = trace
            print(f"  Saved {trace_path}")

    # ── Extract genre elasticities ────────────────────────────────────────────
    print("\nExtracting genre-specific budget elasticities...")
    elasticity_rows = []

    for spec_name, hierarchy in SPECS.items():
        primary_genres = primary_genres_list(hierarchy)
        genre_labels   = primary_genres[:-1]   # drop Other
        post = flatten_posterior(traces[spec_name])

        bb  = post["beta_budget"]                # (S,)
        bbg = post["beta_budget_genre"]          # (S, n_genres)

        for i, g in enumerate(genre_labels):
            eff = bb + bbg[:, i]
            elasticity_rows.append({
                "spec":        spec_name,
                "genre":       g,
                "genre_rank":  i + 1,
                "elast_mean":  round(float(eff.mean()), 3),
                "elast_sd":    round(float(eff.std()),  3),
                "elast_hdi3":  round(float(np.percentile(eff,  3)), 3),
                "elast_hdi97": round(float(np.percentile(eff, 97)), 3),
                "p_above_global": round(float((bbg[:, i] > 0).mean()), 2),
            })

    elast_df = pd.DataFrame(elasticity_rows)
    elast_df.to_csv(os.path.join(OUT_DIR, "sensitivity_elasticities.csv"), index=False)

    # Print comparison table
    print("\n  Genre elasticities (mean [HDI 94%]) by spec:")
    pivot = elast_df.pivot(index="genre", columns="spec", values="elast_mean")
    all_genres = sorted(elast_df["genre"].unique())
    for g in all_genres:
        row_parts = []
        for spec in ["Baseline", "Spec A", "Spec B"]:
            if spec in pivot.columns and g in pivot.index:
                row_parts.append(f"{spec}={pivot.loc[g, spec]:+.3f}")
        print(f"  {g:22s}  " + "  ".join(row_parts))

    # ── Portfolio optimization and backtest under each spec ───────────────────
    print("\nRunning portfolio optimization under each spec...")

    df_full_all = {spec: None for spec in SPECS}
    for spec_name, hierarchy in SPECS.items():
        df_tmp = df_raw.copy()
        df_tmp["primary_genre"] = df_tmp.apply(lambda r: assign_genre(r, hierarchy), axis=1)
        df_tmp["budget_tier"]   = df_tmp["budget_tier"].apply(recode_budget_tier)
        df_full_all[spec_name] = df_tmp

    portfolio_rows = []
    cap3_composition_rows = []

    for spec_name, hierarchy in SPECS.items():
        print(f"\n[{spec_name}]")
        df_all   = df_full_all[spec_name]
        df_train = df_all[df_all["year"] <= 2012].copy()
        df_hold  = df_all[df_all["year"] >= 2013].copy()
        primary_genres = primary_genres_list(hierarchy)

        n_films, total_budget = compute_portfolio_constraints(df_train)

        arms_df = build_arms_custom(df_train, primary_genres)
        arms_df = arms_df[~arms_df.index.str.startswith("Animation|Low|")].copy()
        print(f"  {len(arms_df)} arms (Animation|Low excluded)")

        post = flatten_posterior(traces[spec_name])
        arm_budgets = arms_df["budget_mid"].values
        arm_genres  = arms_df["primary_genre"].values

        mu_all      = predict_mu_custom(arms_df, post, studio_idx, primary_genres)
        profits_all = mu_to_profit(mu_all, arm_budgets, post["sigma"])
        mean_profits = profits_all.mean(axis=0)

        caps = [None, 4, 3]
        for cap in caps:
            label = "Unconstrained" if cap is None else f"Max {cap}/genre"
            alloc_arr, exp_profit = constrained_knapsack(
                mean_profits, arm_budgets, arm_genres,
                total_budget, n_films, max_per_genre=cap,
            )
            alloc_counts = {
                arm_id: int(alloc_arr[i])
                for i, arm_id in enumerate(arms_df.index)
                if alloc_arr[i] > 0
            }
            genre_alloc = {}
            total_bud_used = 0.0
            for arm_id, cnt in alloc_counts.items():
                g = arm_id.split("|")[0]
                genre_alloc[g] = genre_alloc.get(g, 0) + cnt
                total_bud_used += arms_df.loc[arm_id, "budget_mid"] * cnt

            n_genres_used = len(genre_alloc)
            exp_M = exp_profit / 1e6
            print(f"  {label}: E[profit]=${exp_M:.1f}M | {n_genres_used} genres | {genre_alloc}")

            bt = evaluate_strategy(alloc_counts, arms_df, df_hold, n_sims=500)
            print(f"    Backtest: realized=${bt['mean_profit_M']:.1f}M  "
                  f"SD=${bt['std_profit_M']:.1f}M  Sharpe={bt['sharpe']:.2f}")

            portfolio_rows.append({
                "spec":               spec_name,
                "cap":                label,
                "n_genres":           n_genres_used,
                "expected_profit_M":  round(exp_M, 1),
                "realized_profit_M":  round(bt["mean_profit_M"], 1),
                "realized_std_M":     round(bt["std_profit_M"], 1),
                "sharpe":             round(bt["sharpe"], 2),
                "p5_profit_M":        round(bt["p5_profit_M"], 1),
                "downside_rate":      round(bt["downside_rate"], 3),
                "budget_used_M":      round(total_bud_used / 1e6, 1),
            })

            if cap == 3:
                for arm_id, cnt in alloc_counts.items():
                    g, t, s = arm_id.split("|")
                    cap3_composition_rows.append({
                        "spec": spec_name, "arm_id": arm_id,
                        "genre": g, "tier": t, "season": s, "count": cnt,
                    })

    port_df = pd.DataFrame(portfolio_rows)
    port_df.to_csv(os.path.join(OUT_DIR, "sensitivity_portfolios.csv"), index=False)
    cap3_df = pd.DataFrame(cap3_composition_rows)
    cap3_df.to_csv(os.path.join(OUT_DIR, "sensitivity_cap3_compositions.csv"), index=False)

    # ── Summary comparison ────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("SUMMARY: Cap=3 portfolio under each genre classification specification")
    print("=" * 80)
    cap3_summary = port_df[port_df["cap"] == "Max 3/genre"][
        ["spec", "n_genres", "expected_profit_M", "realized_profit_M",
         "realized_std_M", "sharpe", "downside_rate"]
    ]
    print(cap3_summary.to_string(index=False))

    print("\nCap=3 compositions by spec:")
    for spec_name in SPECS:
        sub = cap3_df[cap3_df["spec"] == spec_name]
        print(f"\n  {spec_name}:")
        for _, r in sub.iterrows():
            print(f"    {r['count']}x {r['arm_id']}")

    print(f"\nSaved sensitivity_elasticities.csv, sensitivity_portfolios.csv, "
          f"sensitivity_cap3_compositions.csv, sensitivity_reclassified.csv")
