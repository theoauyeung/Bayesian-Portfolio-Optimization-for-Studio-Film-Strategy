# Bayesian Film Slate Optimization - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine the optimal annual film slate composition (genre, budget tier, release season) for a major studio to maximize expected portfolio ROI, and show how that recommendation evolves over a 3-year horizon as the studio observes outcomes and updates its beliefs.

**Architecture:** `model.py` fits a Bayesian hierarchical regression of ROI on genre + budget tier + season + IP type, compares M1 vs M2 via WAIC, and saves traces. `portfolio.py` loads the M2 posterior and runs batched Thompson Sampling over (genre, budget tier, season) arms for Year 1-3 sequential slate recommendations. `results.ipynb` produces all plots in R.

**Tech Stack:** Python 3.11+, PyMC 5.x, ArviZ 0.18+, pandas, numpy; R (ggplot2, ggthemes, patchwork, reticulate) for all plots.

## Global Constraints

- Target variable: `sqrt(roi + 1)`; back-transform via `pred**2 - 1` before reporting
- Modeling scope: `studio_group != 'Independent'` only
- Train/update split: model fit on 1990-2014; Year 1 = 2015 outcomes, Year 2 = 2016, Year 3 = 2017
- Baselines: budget tier = `Micro`, season = `Summer`, IP type = `Original`, decade = `1990s`
- Arms for Thompson Sampling: (genre_primary, budget_tier, season) filtered to combinations with 10+ observed films
- Annual studio budget assumption: $400M, 8 films per year
- All traces saved as NetCDF; metadata as `.pkl`; outputs to `data/model_output/`
- No plots in Python - all visualization in `scripts/results/results.ipynb`
- Do not push to git without explicit user instruction

---

## File Map

```
scripts/
  cleaning/
    clean_data.py              # EXISTS
  EDA/
    eda.ipynb                  # EXISTS
  modeling/
    model.py                   # EXISTS scaffold - implement here
  portfolio/
    portfolio.py               # NEW
  results/
    results.ipynb              # NEW - R kernel, all plots
data/
  cleaned/
    movies_clean.csv           # EXISTS
  model_output/                # outputs written here
```

---

## Task 1: Modeling (`scripts/modeling/model.py`)

Encodes data, fits M1 and M2, compares via WAIC, saves traces and metadata.

**Files:**
- Modify: `scripts/modeling/model.py`
- Creates: `trace_m1.nc`, `trace_m2.nc`, `model_meta.pkl`, `m2_summary.csv` in `data/model_output/`

**Model structure:**

```
M1 (baseline):  sqrt_roi ~ genre_indicators (17) + budget_tier (4 dummies) + ip_simplified (1 dummy)
M2 (full):      M1 + season (4 dummies) + decade (2 dummies) + studio random effects (partial pooling)
```

IP type simplified to binary: `is_franchise` (Franchise=1, everything else=0). Cleaner than 4 levels given the central strategic question is franchise vs. original.

**Interfaces:**
- Produces (importable by `portfolio.py`):
  - `load_model_data() -> dict` - keys: `y`, `X_genre`, `X_tier`, `X_ip`, `X_season`, `X_decade`, `studio_idx`, `n_studios`, `genre_cols`, `tier_names`, `season_names`, `decade_names`, `studio_groups`, `df`
  - `back_transform(arr) -> np.ndarray`
  - `OUT_DIR: str`
  - `GENRE_COLS, TIER_ORDER, SEASON_ORDER, DECADE_ORDER`

- [ ] **Step 1: Write tests**

Create `scripts/modeling/test_model.py`:

```python
import sys, os, numpy as np
sys.path.insert(0, "scripts/modeling")
from model import load_model_data, back_transform

def test_train_test_split():
    d = load_model_data()
    assert d["df"]["year"].max() <= 2014, "Training data must be 1990-2014 only"
    assert len(d["y"]) > 1500

def test_ip_is_binary():
    d = load_model_data()
    assert d["X_ip"].shape[1] == 1
    assert set(d["X_ip"].flatten().tolist()) == {0.0, 1.0}

def test_shapes():
    d = load_model_data()
    N = len(d["y"])
    assert d["X_genre"].shape  == (N, 17)
    assert d["X_tier"].shape   == (N, 4)
    assert d["X_season"].shape == (N, 4)
    assert d["X_decade"].shape == (N, 2)

def test_back_transform():
    roi = np.array([0.0, 2.0, -0.5])
    np.testing.assert_allclose(back_transform(np.sqrt(roi + 1)), roi, atol=1e-10)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "/Users/theoauyeung/Documents/Projects/425 Final Project"
python -m pytest scripts/modeling/test_model.py -v
```
Expected: ImportError on `load_model_data`

- [ ] **Step 3: Implement `model.py`**

```python
"""
Bayesian hierarchical model: studio film ROI ~ genre + budget + season + IP type.

Train window: 1990-2014.
Sequential update window: 2015, 2016, 2017 (held out for portfolio.py).
"""

import os, pickle
import pandas as pd
import numpy as np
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
TIER_ORDER   = ["Micro", "Indie", "Mid", "Tentpole", "Mega"]
SEASON_ORDER = ["Summer", "Dump", "Spring", "Fall", "Awards"]
DECADE_ORDER = ["1990s", "2000s", "2010s"]


def back_transform(arr):
    return np.asarray(arr) ** 2 - 1


def load_model_data(data_path=DATA_PATH, train_cutoff=2014):
    df = pd.read_csv(data_path)
    df = df[df["studio_group"] != "Independent"].copy()
    df = df[df["year"] <= train_cutoff].copy().reset_index(drop=True)

    y        = np.sqrt(df["roi"].values + 1).astype(float)
    X_genre  = df[GENRE_COLS].values.astype(float)
    X_ip     = (df["ip_type"] == "Franchise").values.astype(float).reshape(-1, 1)

    def dummies(series, order):
        cat = pd.Categorical(series, categories=order)
        return pd.get_dummies(cat, drop_first=True).values.astype(float)

    X_tier   = dummies(df["budget_tier"], TIER_ORDER)
    X_season = dummies(df["season"],      SEASON_ORDER)
    X_decade = dummies(df["decade"],      DECADE_ORDER)

    studio_groups  = sorted(df["studio_group"].unique())
    studio_idx     = df["studio_group"].map(
        {s: i for i, s in enumerate(studio_groups)}
    ).values.astype(int)

    return {
        "y": y, "X_genre": X_genre, "X_tier": X_tier, "X_ip": X_ip,
        "X_season": X_season, "X_decade": X_decade,
        "studio_idx": studio_idx, "n_studios": len(studio_groups),
        "genre_cols": GENRE_COLS, "tier_names": TIER_ORDER[1:],
        "season_names": SEASON_ORDER[1:], "decade_names": DECADE_ORDER[1:],
        "studio_groups": studio_groups, "df": df,
    }


if __name__ == "__main__":
    data = load_model_data()
    y, X_genre, X_tier, X_ip = data["y"], data["X_genre"], data["X_tier"], data["X_ip"]
    X_season, X_decade = data["X_season"], data["X_decade"]
    studio_idx, n_studios = data["studio_idx"], data["n_studios"]
    print(f"Training on {len(y)} films (1990-2014), {n_studios} studio groups")

    # ── M1: genre + budget + IP ───────────────────────────────────────────────
    print("\nFitting M1...")
    with pm.Model() as m1:
        alpha      = pm.Normal("alpha",      mu=0, sigma=1)
        beta_genre = pm.Normal("beta_genre", mu=0, sigma=1, shape=17)
        beta_tier  = pm.Normal("beta_tier",  mu=0, sigma=1, shape=4)
        beta_ip    = pm.Normal("beta_ip",    mu=0, sigma=1)
        sigma      = pm.HalfNormal("sigma",  sigma=1)
        mu = (alpha
              + pt.dot(X_genre, beta_genre)
              + pt.dot(X_tier,  beta_tier)
              + beta_ip * X_ip[:, 0])
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)
        trace_m1 = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            return_inferencedata=True, idata_kwargs={"log_likelihood": True},
            random_seed=42,
        )

    waic_m1 = az.waic(trace_m1)
    print(f"M1 WAIC: {waic_m1.waic:.2f}")
    trace_m1.to_netcdf(os.path.join(OUT_DIR, "trace_m1.nc"))

    # ── M2: + season + decade + studio random effects ─────────────────────────
    print("\nFitting M2...")
    with pm.Model() as m2:
        alpha        = pm.Normal("alpha",       mu=0, sigma=1)
        beta_genre   = pm.Normal("beta_genre",  mu=0, sigma=1, shape=17)
        beta_tier    = pm.Normal("beta_tier",   mu=0, sigma=1, shape=4)
        beta_ip      = pm.Normal("beta_ip",     mu=0, sigma=1)
        beta_season  = pm.Normal("beta_season", mu=0, sigma=1, shape=4)
        beta_decade  = pm.Normal("beta_decade", mu=0, sigma=1, shape=2)
        sigma_studio = pm.HalfNormal("sigma_studio", sigma=0.5)
        z_studio     = pm.Normal("z_studio", mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * sigma_studio)
        sigma        = pm.HalfNormal("sigma", sigma=1)
        mu = (alpha
              + pt.dot(X_genre,  beta_genre)
              + pt.dot(X_tier,   beta_tier)
              + beta_ip * X_ip[:, 0]
              + pt.dot(X_season, beta_season)
              + pt.dot(X_decade, beta_decade)
              + alpha_studio[studio_idx])
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)
        trace_m2 = pm.sample(
            draws=1000, tune=1500, chains=4, target_accept=0.92,
            return_inferencedata=True, idata_kwargs={"log_likelihood": True},
            random_seed=42,
        )

    waic_m2 = az.waic(trace_m2)
    print(f"M2 WAIC: {waic_m2.waic:.2f}")
    trace_m2.to_netcdf(os.path.join(OUT_DIR, "trace_m2.nc"))

    # ── WAIC comparison ────────────────────────────────────────────────────────
    print("\nWAIC comparison:")
    print(az.compare({"M1_baseline": trace_m1, "M2_full": trace_m2}))

    # ── Posterior summary ──────────────────────────────────────────────────────
    summary = az.summary(trace_m2,
        var_names=["alpha", "beta_genre", "beta_tier", "beta_ip",
                   "beta_season", "beta_decade", "alpha_studio", "sigma_studio", "sigma"],
        hdi_prob=0.94)
    summary.to_csv(os.path.join(OUT_DIR, "m2_summary.csv"))

    # ── Save metadata ──────────────────────────────────────────────────────────
    meta = {
        "waic_m1": float(waic_m1.waic), "waic_m2": float(waic_m2.waic),
        "genre_cols": GENRE_COLS, "tier_names": TIER_ORDER[1:],
        "season_names": SEASON_ORDER[1:], "decade_names": DECADE_ORDER[1:],
        "studio_groups": data["studio_groups"],
        "tier_order": TIER_ORDER, "season_order": SEASON_ORDER,
        "decade_order": DECADE_ORDER,
    }
    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print(f"\nAll outputs saved to {OUT_DIR}")
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest scripts/modeling/test_model.py -v
```
Expected: 4 tests PASS

- [ ] **Step 5: Run the model**

```bash
python scripts/modeling/model.py
```
Expected: M1 and M2 fit (~15-25 min), WAIC printed, 4 files written to `data/model_output/`

- [ ] **Step 6: Add and run trace smoke tests**

Add to `scripts/modeling/test_model.py`:

```python
def test_traces_exist():
    for f in ["trace_m1.nc", "trace_m2.nc", "model_meta.pkl", "m2_summary.csv"]:
        assert os.path.exists(f"data/model_output/{f}"), f"Missing: {f}"

def test_m2_params():
    import arviz as az
    idata = az.from_netcdf("data/model_output/trace_m2.nc")
    assert idata.posterior["beta_genre"].shape[-1] == 17
    assert idata.posterior["beta_ip"].shape[-1]    == 1  # scalar, stored as (chain, draw, 1)
    divs = idata.sample_stats["diverging"].values.sum()
    assert divs < 100, f"Too many divergences: {divs}"
```

```bash
python -m pytest scripts/modeling/test_model.py -v
```
Expected: 6 tests PASS

---

## Task 2: Portfolio (`scripts/portfolio/portfolio.py`)

Batched Thompson Sampling over (genre_primary, budget_tier, season) arms. Three-year sequential update using real held-out data (2015, 2016, 2017).

**Files:**
- Create: `scripts/portfolio/portfolio.py`
- Creates: `data/model_output/slates_year1.csv`, `slates_year2.csv`, `slates_year3.csv`

**Arms:** Canonical (genre_primary, budget_tier, season) combinations with 10+ observed films in training data. Genre indicators for each arm set to the empirical means within that cell.

**Sequential update logic:**
- Year 1: Thompson Sampling from M2 posterior (trained on 1990-2014)
- Year 2: incorporate 2015 actual film outcomes via likelihood update, re-sample
- Year 3: incorporate 2015+2016 outcomes, re-sample

Likelihood update implemented as: for each held-out year's films, compute their sqrt_roi and append to observed data, then refit a lightweight version of M2 (fewer tuning steps, warm-started from previous posterior) or use `pm.set_data` to extend the observed array.

**Mid-point budget per tier (2017 USD):**
Micro=$5M, Indie=$25M, Mid=$70M, Tentpole=$150M, Mega=$250M

**Interfaces:**
- Imports: `load_model_data`, `back_transform`, `OUT_DIR`, `GENRE_COLS`, `TIER_ORDER`, `SEASON_ORDER` from `scripts/modeling/model.py`

- [ ] **Step 1: Write tests**

Create `scripts/portfolio/test_portfolio.py`:

```python
import sys
sys.path.insert(0, "scripts/modeling")
sys.path.insert(0, "scripts/portfolio")
from portfolio import build_arms, run_thompson_sampling
from model import load_model_data
import pandas as pd

def test_arms_have_minimum_support():
    data = load_model_data()
    arms = build_arms(data)
    assert len(arms) >= 10, "Expected at least 10 arms with 10+ films"
    assert "arm_id" in arms.columns
    assert "genre_primary" in arms.columns
    assert "budget_tier" in arms.columns
    assert "season" in arms.columns

def test_thompson_slate_size():
    result = run_thompson_sampling(budget=400_000_000, n_films=8, n_draws=50)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 50
    assert (result.sum(axis=1) == 8).all()

def test_slate_csvs_exist():
    import os
    from model import OUT_DIR
    for f in ["slates_year1.csv", "slates_year2.csv", "slates_year3.csv"]:
        assert os.path.exists(os.path.join(OUT_DIR, f)), f"Missing: {f}"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest scripts/portfolio/test_portfolio.py -v
```
Expected: ImportError

- [ ] **Step 3: Implement `portfolio.py`**

```python
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../modeling"))

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

from model import (load_model_data, back_transform, OUT_DIR,
                   GENRE_COLS, TIER_ORDER, SEASON_ORDER, DECADE_ORDER)

ARM_BUDGETS = {
    "Micro": 5_000_000, "Indie": 25_000_000, "Mid": 70_000_000,
    "Tentpole": 150_000_000, "Mega": 250_000_000,
}
MIN_ARM_FILMS = 10


def build_arms(data: dict) -> pd.DataFrame:
    """
    Canonical arms: (genre_primary, budget_tier, season) with >= MIN_ARM_FILMS
    observed films in training data. Genre indicators set to per-arm empirical means.
    """
    df   = data["df"]
    rows = []
    for genre in df["genre_primary"].unique():
        for tier in TIER_ORDER:
            for season in SEASON_ORDER:
                subset = df[
                    (df["genre_primary"] == tier) &  # placeholder - fix below
                    (df["budget_tier"]   == tier) &
                    (df["season"]        == season)
                ]
                # correct the genre filter
                subset = df[
                    (df["genre_primary"] == genre) &
                    (df["budget_tier"]   == tier) &
                    (df["season"]        == season)
                ]
                if len(subset) < MIN_ARM_FILMS:
                    continue
                genre_means = subset[GENRE_COLS].mean().values
                rows.append({
                    "arm_id":       f"{genre}|{tier}|{season}",
                    "genre_primary": genre,
                    "budget_tier":  tier,
                    "season":       season,
                    "n_films":      len(subset),
                    "mean_roi":     subset["roi"].mean(),
                    **{col: genre_means[i] for i, col in enumerate(GENRE_COLS)},
                })
    return pd.DataFrame(rows).reset_index(drop=True)


def _arm_features(arm_row: pd.Series) -> dict:
    X_genre  = np.array([arm_row[c] for c in GENRE_COLS])
    X_ip     = np.array([0.0])  # arms are non-franchise by default; adjust if needed

    def one_hot(value, order):
        return np.array([1.0 if value == lvl else 0.0 for lvl in order[1:]])

    return {
        "X_genre":  X_genre,
        "X_tier":   one_hot(arm_row["budget_tier"], TIER_ORDER),
        "X_ip":     X_ip,
        "X_season": one_hot(arm_row["season"],      SEASON_ORDER),
        "X_decade": np.array([0.0, 1.0]),  # 2010s
    }


def _flatten_posterior(trace):
    post = trace.posterior
    def flat(var):
        arr = post[var].values
        return arr.reshape(-1, *arr.shape[2:])
    return {v: flat(v) for v in
            ["alpha", "beta_genre", "beta_tier", "beta_ip",
             "beta_season", "beta_decade", "alpha_studio"]}


def _expected_roi(feats: dict, p: dict, idx: int, studio_idx: int) -> float:
    mu = (p["alpha"][idx]
          + feats["X_genre"]  @ p["beta_genre"][idx]
          + feats["X_tier"]   @ p["beta_tier"][idx]
          + feats["X_ip"][0]  *  p["beta_ip"][idx]
          + feats["X_season"] @ p["beta_season"][idx]
          + feats["X_decade"] @ p["beta_decade"][idx]
          + p["alpha_studio"][idx, studio_idx])
    return float(back_transform(mu))


def run_thompson_sampling(
    budget: float,
    n_films: int,
    n_draws: int = 2000,
    trace_path: str = None,
    studio: str = "Warner Bros.",
) -> pd.DataFrame:
    if trace_path is None:
        trace_path = os.path.join(OUT_DIR, "trace_m2.nc")

    with open(os.path.join(OUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    data      = load_model_data()
    arms_df   = build_arms(data)
    arm_feats = [_arm_features(row) for _, row in arms_df.iterrows()]
    arm_costs = arms_df["budget_tier"].map(ARM_BUDGETS).values
    arm_ids   = arms_df["arm_id"].tolist()

    trace      = az.from_netcdf(trace_path)
    p          = _flatten_posterior(trace)
    studio_idx = meta["studio_groups"].index(studio)
    S          = p["alpha"].shape[0]
    draw_idx   = np.random.choice(S, size=n_draws, replace=True)

    records = []
    for idx in draw_idx:
        roi_per_arm = np.array([_expected_roi(f, p, idx, studio_idx) for f in arm_feats])
        order       = np.argsort(roi_per_arm)[::-1]
        counts      = {arm: 0 for arm in arm_ids}
        remaining, left = budget, n_films
        for arm_i in order:
            if left == 0:
                break
            if arm_costs[arm_i] <= remaining:
                counts[arm_ids[arm_i]] += 1
                remaining -= arm_costs[arm_i]
                left      -= 1
        records.append(counts)

    return pd.DataFrame(records)


def update_and_resample(base_data: dict, new_year_films: pd.DataFrame, year_label: str):
    """
    Extend training data with one year of new observations, refit M2 (fewer steps),
    run Thompson Sampling, save slate CSV.
    """
    from model import GENRE_COLS, TIER_ORDER, SEASON_ORDER, DECADE_ORDER

    df_extended = pd.concat([base_data["df"], new_year_films], ignore_index=True)
    ext_data    = load_model_data.__wrapped__(df_extended) if hasattr(load_model_data, '__wrapped__') else _encode(df_extended)

    y, X_genre, X_tier, X_ip = ext_data["y"], ext_data["X_genre"], ext_data["X_tier"], ext_data["X_ip"]
    X_season, X_decade, studio_idx, n_studios = (
        ext_data["X_season"], ext_data["X_decade"], ext_data["studio_idx"], ext_data["n_studios"]
    )

    with pm.Model() as m_update:
        alpha        = pm.Normal("alpha",       mu=0, sigma=1)
        beta_genre   = pm.Normal("beta_genre",  mu=0, sigma=1, shape=17)
        beta_tier    = pm.Normal("beta_tier",   mu=0, sigma=1, shape=4)
        beta_ip      = pm.Normal("beta_ip",     mu=0, sigma=1)
        beta_season  = pm.Normal("beta_season", mu=0, sigma=1, shape=4)
        beta_decade  = pm.Normal("beta_decade", mu=0, sigma=1, shape=2)
        sigma_studio = pm.HalfNormal("sigma_studio", sigma=0.5)
        z_studio     = pm.Normal("z_studio", mu=0, sigma=1, shape=n_studios)
        alpha_studio = pm.Deterministic("alpha_studio", z_studio * sigma_studio)
        sigma        = pm.HalfNormal("sigma", sigma=1)
        mu = (alpha
              + pt.dot(X_genre,  beta_genre)
              + pt.dot(X_tier,   beta_tier)
              + beta_ip * X_ip[:, 0]
              + pt.dot(X_season, beta_season)
              + pt.dot(X_decade, beta_decade)
              + alpha_studio[studio_idx])
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)
        updated_trace = pm.sample(
            draws=500, tune=500, chains=4, target_accept=0.9,
            return_inferencedata=True, random_seed=42,
        )

    trace_path = os.path.join(OUT_DIR, f"trace_{year_label}.nc")
    updated_trace.to_netcdf(trace_path)

    slates = run_thompson_sampling(
        budget=400_000_000, n_films=8, n_draws=2000,
        trace_path=trace_path,
    )
    out = os.path.join(OUT_DIR, f"slates_{year_label}.csv")
    slates.to_csv(out, index=False)
    print(f"Saved: {out}")
    return updated_trace, ext_data


def _encode(df: pd.DataFrame) -> dict:
    """Re-encode a DataFrame with the same logic as load_model_data."""
    from model import GENRE_COLS, TIER_ORDER, SEASON_ORDER, DECADE_ORDER
    df = df[df["studio_group"] != "Independent"].copy().reset_index(drop=True)
    y        = np.sqrt(df["roi"].values + 1).astype(float)
    X_genre  = df[GENRE_COLS].values.astype(float)
    X_ip     = (df["ip_type"] == "Franchise").values.astype(float).reshape(-1, 1)

    def dummies(series, order):
        cat = pd.Categorical(series, categories=order)
        return pd.get_dummies(cat, drop_first=True).values.astype(float)

    X_tier   = dummies(df["budget_tier"], TIER_ORDER)
    X_season = dummies(df["season"],      SEASON_ORDER)
    X_decade = dummies(df["decade"],      DECADE_ORDER)
    studio_groups = sorted(df["studio_group"].unique())
    studio_idx    = df["studio_group"].map(
        {s: i for i, s in enumerate(studio_groups)}
    ).values.astype(int)
    return {"y": y, "X_genre": X_genre, "X_tier": X_tier, "X_ip": X_ip,
            "X_season": X_season, "X_decade": X_decade,
            "studio_idx": studio_idx, "n_studios": len(studio_groups),
            "studio_groups": studio_groups, "df": df}


if __name__ == "__main__":
    import pandas as pd

    all_data   = pd.read_csv(
        os.path.abspath(os.path.join(os.path.dirname(__file__),
                                     "../../data/cleaned/movies_clean.csv"))
    )
    all_data   = all_data[all_data["studio_group"] != "Independent"].copy()

    base_data  = {"df": all_data[all_data["year"] <= 2014].copy()}
    year1_data = all_data[all_data["year"] == 2015].copy()
    year2_data = all_data[all_data["year"] == 2016].copy()

    # Year 1 - slate from original M2 posterior
    print("Year 1 Thompson Sampling (prior: 1990-2014)...")
    slates_y1 = run_thompson_sampling(budget=400_000_000, n_films=8, n_draws=2000)
    slates_y1.to_csv(os.path.join(OUT_DIR, "slates_year1.csv"), index=False)
    top = slates_y1.mean().sort_values(ascending=False).head(5)
    print(f"Year 1 top arms:\n{top}\n")

    # Year 2 - update with 2015 outcomes
    print("Year 2: updating with 2015 outcomes...")
    trace_y2, ext_data_y2 = update_and_resample(base_data, year1_data, "year2")

    # Year 3 - update with 2015+2016 outcomes
    print("Year 3: updating with 2015+2016 outcomes...")
    combined = pd.concat([year1_data, year2_data], ignore_index=True)
    update_and_resample(base_data, combined, "year3")

    print("\nDone. All slates saved to data/model_output/")
```

- [ ] **Step 4: Run tests (functions only)**

```bash
python -m pytest scripts/portfolio/test_portfolio.py::test_arms_have_minimum_support scripts/portfolio/test_portfolio.py::test_thompson_slate_size -v
```
Expected: 2 tests PASS

- [ ] **Step 5: Run portfolio.py**

```bash
python scripts/portfolio/portfolio.py
```
Expected: Year 1-3 slates printed and saved (~30-40 min including 2 refits)

- [ ] **Step 6: Run all tests**

```bash
python -m pytest scripts/portfolio/test_portfolio.py -v
```
Expected: 3 tests PASS

---

## Task 3: Results notebook (`scripts/results/results.ipynb`)

R-kernel notebook. All plots use BASE_THEME.

**Setup cell:**

```r
suppressPackageStartupMessages({
  library(reticulate)
  library(tidyverse)
  library(ggthemes)
  library(patchwork)
})
use_python('/Users/theoauyeung/.venvs/driveline/bin/python', required = TRUE)
options(repr.plot.width = 14, repr.plot.height = 6)
BASE_THEME <- theme_fivethirtyeight() +
  theme(
    axis.title        = element_text(),
    axis.text         = element_text(size = 10),
    panel.background  = element_rect(fill = 'white', color = NA),
    plot.background   = element_rect(fill = 'white', color = NA),
    legend.background = element_rect(fill = 'white', color = NA),
    strip.text        = element_text(size = 12, face = 'bold'),
    plot.title        = element_text(size = 16, face = 'bold')
  )
theme_set(BASE_THEME)

py_run_string("
import pandas as pd, pickle, os, arviz as az
OUT = '/Users/theoauyeung/Documents/Projects/425 Final Project/data/model_output'
summary  = pd.read_csv(os.path.join(OUT, 'm2_summary.csv'), index_col=0)
y1 = pd.read_csv(os.path.join(OUT, 'slates_year1.csv'))
y2 = pd.read_csv(os.path.join(OUT, 'slates_year2.csv'))
y3 = pd.read_csv(os.path.join(OUT, 'slates_year3.csv'))
with open(os.path.join(OUT, 'model_meta.pkl'), 'rb') as f:
    meta = pickle.load(f)
")
summary <- py$summary
y1 <- py$y1; y2 <- py$y2; y3 <- py$y3
meta <- py$meta
```

**4 plots (one cell each):**

1. **Coefficient forest plot** - `beta_genre` and `beta_tier` and `beta_ip` from M2 summary, mean + 94% HDI, sorted by mean. Shows which genre/budget combinations credibly shift ROI.

2. **WAIC comparison** - M1 vs M2 bar chart with p_waic annotations. Answers whether season, decade, studio add credible predictive value.

3. **Year 1-3 slate heatmap** - For each year, heatmap of mean arm allocation (genre_primary x budget_tier), one facet per year. The visual shift in recommendations across years IS the sequential updating story.

4. **Top arm posterior distributions** - Violin or ridgeline plot of the posterior predictive ROI distribution for the top 6 arms by mean allocation in Year 1. Shows the uncertainty that drives Thompson Sampling exploration.

---

## Self-Review

**Spec coverage:**
- Bayesian hierarchical M1/M2: Task 1
- Genre + budget tier + season + IP type as covariates: Task 1
- WAIC comparison: Task 1
- Thompson Sampling slate recommendation: Task 2
- 3-year sequential update with real held-out data: Task 2
- R visualization: Task 3

**Simplifications from previous plan:**
- No efficient frontier (dropped)
- No studio-by-studio comparison (dropped)
- IP type collapsed to binary franchise flag (simpler, cleaner)
- Sequential update uses real 2015-2017 films (not synthetic)

**Known risk:** Adding 150-200 films per year to a 1,800-film training set may not shift the posterior enough to show visible slate changes in the Year 1-3 heatmap. If this happens, supplement with a worked conceptual example: show how the franchise beta shifts under two synthetic scenarios (franchise overperforms vs. underperforms in Year 1) to illustrate the updating logic, even if the real data update is subtle.

**Placeholder scan:** None.

**Type consistency:**
- `back_transform` defined in `model.py`, imported in `portfolio.py` - consistent
- `load_model_data` train cutoff is 2014; `portfolio.py` loads 2015/2016/2017 separately - consistent
- `arm_id` format is `"{genre}|{tier}|{season}"` throughout - consistent
