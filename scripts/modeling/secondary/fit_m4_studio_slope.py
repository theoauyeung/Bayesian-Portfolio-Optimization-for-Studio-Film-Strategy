"""Fit M4 = M3 + studio-varying budget slope; LOO vs M3.

M4 adds beta_budget_studio[s] ~ Normal(0, tau_b) so each studio has its own
budget-revenue slope deviation from the global elasticity.

Output: data/model_output/trace_m4.nc + a LOO table in stdout.
"""
import os, sys, pickle, numpy as np, pandas as pd, pymc as pm, pytensor.tensor as pt, arviz as az

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "..", "..", "data", "model_output")

sys.path.insert(0, os.path.join(HERE, "..", "primary"))
from fit_models import load_model_data  # type: ignore

data = load_model_data(train_cutoff=2012)
df            = data["df"]
studio_groups = data["studio_groups"]
log_revenue   = data["log_revenue"]
log_budget    = data["log_budget"]
X_genre       = data["X_genre"]
X_season      = data["X_season"]
X_ip          = data["X_ip"]
year_scaled   = data["year_scaled"]
studio_idx    = data["studio_idx"]
n_studios     = data["n_studios"]
n_genres      = X_genre.shape[1]
n_seasons     = X_season.shape[1]

print(f"N={len(df)}, studios={n_studios}, genres={n_genres}, seasons={n_seasons}")

with pm.Model() as m4:
    alpha       = pm.Normal("alpha",       mu=0, sigma=1)
    beta_budget = pm.Normal("beta_budget", mu=0, sigma=1)

    beta_genre        = pm.Normal("beta_genre",        mu=0, sigma=1,   shape=n_genres)
    beta_budget_genre = pm.Normal("beta_budget_genre", mu=0, sigma=0.5, shape=n_genres)

    beta_season = pm.Normal("beta_season", mu=0, sigma=1, shape=n_seasons)
    beta_ip     = pm.Normal("beta_ip",     mu=0, sigma=1)
    beta_year   = pm.Normal("beta_year",   mu=0, sigma=1)

    # Studio intercept random effect (same as M3)
    tau      = pm.HalfNormal("tau",    sigma=0.5)
    z_studio = pm.Normal("z_studio",   mu=0, sigma=1, shape=n_studios)
    alpha_studio = pm.Deterministic("alpha_studio", z_studio * tau)

    # NEW: studio-varying budget slope
    tau_b    = pm.HalfNormal("tau_b", sigma=0.3)
    z_bud_s  = pm.Normal("z_budget_studio", mu=0, sigma=1, shape=n_studios)
    beta_budget_studio = pm.Deterministic("beta_budget_studio", z_bud_s * tau_b)

    sigma = pm.HalfNormal("sigma", sigma=1)

    # Per-observation slope: global + genre deviation + studio deviation
    genre_budget_slope = beta_budget + pt.dot(X_genre, beta_budget_genre)
    obs_slope = genre_budget_slope + beta_budget_studio[studio_idx]

    mu = (alpha
          + obs_slope * log_budget
          + pt.dot(X_genre,  beta_genre)
          + pt.dot(X_season, beta_season)
          + beta_ip   * X_ip
          + beta_year * year_scaled
          + alpha_studio[studio_idx])

    pm.Normal("log_revenue_obs", mu=mu, sigma=sigma, observed=log_revenue)

    trace_m4 = pm.sample(
        draws=1000, tune=1500, chains=4, target_accept=0.95,
        return_inferencedata=True, random_seed=42,
    )

pm.compute_log_likelihood(trace_m4, model=m4)
trace_m4.to_netcdf(os.path.join(OUT, "trace_m4.nc"))
print("\nSaved trace_m4.nc")

# Convergence
print("\nR-hat / ESS (worst 5):")
summ = az.summary(trace_m4, var_names=["beta_budget", "beta_budget_genre",
                                        "beta_budget_studio", "tau", "tau_b"])
worst = summ.sort_values("r_hat", ascending=False).head(5)
print(worst[["mean", "sd", "r_hat", "ess_bulk"]].to_string())

# Per-studio budget slope deviations
post = trace_m4.posterior
bs   = post["beta_budget_studio"].values.reshape(-1, n_studios)
tau_b_post = post["tau_b"].values.flatten()
print(f"\n tau_b posterior mean = {tau_b_post.mean():.3f}  (prior HN(0.3))")
print("\n Studio budget slope deviations (mean, [HDI 94%]):")
for i, s in enumerate(studio_groups):
    m, lo, hi = bs[:, i].mean(), np.percentile(bs[:, i], 3), np.percentile(bs[:, i], 97)
    print(f"  {s:14s}  {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  "
          f"n={int((df.studio_group == s).sum()):4d}")

# LOO vs M3
trace_m3 = az.from_netcdf(os.path.join(OUT, "trace_m3.nc"))
loo_cmp  = az.compare({"M3": trace_m3, "M4_varying_slope": trace_m4})
print("\n=== LOO comparison ===")
print(loo_cmp.to_string())
loo_cmp.to_csv(os.path.join(OUT, "loo_m3_vs_m4.csv"))
print("\nSaved loo_m3_vs_m4.csv")
