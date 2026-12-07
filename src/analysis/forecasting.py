"""Weekly revenue forecasting (Chapter 8): baselines vs models, rolling origin, Diebold-Mariano (H4a).

Design (Chapter 3, Section 3.6.4):
  * 104 complete weeks. Model variants are tuned on weeks 1-78 only (rolling origins inside that window).
  * Test: rolling origin from the end of week 78 to the end of week 100, horizon 4 weeks, models refitted
    at every origin. The test therefore covers weeks 79-104 (6 Jun - 4 Dec 2011).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src import config, db
from src.analysis import utils

H = config.FORECAST_HORIZON
TUNE_FIRST_ORIGIN = 52          # first origin inside the tuning window (needs one full seasonal lag)


# --- data ---------------------------------------------------------------------
def load_series() -> tuple[pd.DataFrame, np.ndarray]:
    weekly = db.query_df("SELECT week_no, week_start, sales_revenue FROM analytics.v_weekly_revenue ORDER BY week_no")
    weekly["sales_revenue"] = weekly["sales_revenue"].astype(float)
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    daily = db.query_df(
        """SELECT day, sales_revenue FROM analytics.v_daily_revenue
           WHERE day >= DATE '{{week_origin}}' AND day < DATE '{{week_origin}}' + {{n_weeks}} * 7 ORDER BY day""")
    d = daily["sales_revenue"].astype(float).to_numpy()
    assert len(d) == 7 * len(weekly), "daily and weekly series are not aligned"
    return weekly, d


def calendar_design(weekly: pd.DataFrame, trend: bool) -> np.ndarray:
    """Trend, month groups (Sep-Nov share one peak-season indicator) and Christmas-closure weeks."""
    mid = weekly["week_start"] + pd.Timedelta(days=3)
    month = mid.dt.month
    group = month.where(~month.isin([9, 10, 11]), other=0)       # 0 = peak season (Sep-Nov)
    dummies = pd.get_dummies(group, prefix="m", drop_first=True).astype(float)
    md = weekly["week_start"].dt.strftime("%m-%d")
    closure = ((md >= "12-20") | (md <= "01-03")).astype(float).rename("closure")
    cols = [pd.Series(1.0, index=weekly.index, name="const"), dummies, closure]
    if trend:
        cols.append(pd.Series(np.arange(len(weekly), dtype=float), index=weekly.index, name="trend"))
    return pd.concat(cols, axis=1).to_numpy()


# --- forecasting methods (each returns H forecasts for weeks k+1..k+H) ------------
def make_models(weekly: pd.DataFrame, y: np.ndarray, d: np.ndarray) -> dict:
    X_trend, X_flat = calendar_design(weekly, True), calendar_design(weekly, False)

    def naive(k):
        return np.repeat(y[k - 1], H)

    def moving_average(k):
        return np.repeat(y[k - 4:k].mean(), H)

    def seasonal_naive(k):
        return np.array([y[k + h - config.SEASONAL_LAG] for h in range(H)])    # same week one year earlier

    def regression(X):
        def f(k):
            beta = np.linalg.lstsq(X[:k], y[:k], rcond=None)[0]
            return np.clip(X[k:k + H] @ beta, 0, None)
        return f

    def holt_winters_daily(trend):
        def f(k):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(d[:7 * k], trend="add" if trend else None, damped_trend=bool(trend),
                                           seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
                daily_fc = np.clip(fit.forecast(7 * H), 0, None)
            return daily_fc.reshape(H, 7).sum(axis=1)
        return f

    def holt_winters_weekly_annual(k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(y[:k], trend=None, seasonal="add", seasonal_periods=config.SEASONAL_LAG,
                                       initialization_method="estimated").fit()
            return np.clip(fit.forecast(H), 0, None)

    return {
        "naive": naive, "moving_average_4w": moving_average, "seasonal_naive": seasonal_naive,
        "calendar_regression_trend": regression(X_trend), "calendar_regression_flat": regression(X_flat),
        "holt_winters_daily_damped": holt_winters_daily(True), "holt_winters_daily_flat": holt_winters_daily(False),
        "holt_winters_weekly_annual_sensitivity": holt_winters_weekly_annual,
    }


def rolling_origin(models: dict, names: list[str], first: int, last: int, weekly: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in range(first, last + 1):
        for name in names:
            try:
                fc = models[name](k)
            except Exception:  # noqa: BLE001 - a failed fit is recorded, not hidden
                fc = np.full(H, np.nan)
            for h in range(1, H + 1):
                w = k + h                                           # week number being forecast
                rows.append({"model": name, "origin_week": k, "horizon": h, "week_no": w,
                             "week_start": weekly.loc[w - 1, "week_start"], "actual": y[w - 1], "forecast": fc[h - 1]})
    out = pd.DataFrame(rows)
    out["error"] = out["actual"] - out["forecast"]
    return out


# --- metrics --------------------------------------------------------------------
def metrics(df: pd.DataFrame, scale: float) -> dict:
    e = df["error"].to_numpy(); a = df["actual"].to_numpy()
    ok = ~np.isnan(e)
    e, a = e[ok], a[ok]
    if len(e) == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "mape_pct": np.nan, "mase": np.nan, "failed_fits": int((~ok).sum())}
    nz = a > 0
    return {"n": int(len(e)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "mape_pct": float(np.mean(np.abs(e[nz] / a[nz])) * 100), "mase": float(np.mean(np.abs(e)) / scale),
            "failed_fits": int((~ok).sum())}


def diebold_mariano(e_model: np.ndarray, e_base: np.ndarray, h: int) -> dict:
    """DM test on squared-error loss with the Harvey-Leybourne-Newbold small-sample correction."""
    dvec = e_model ** 2 - e_base ** 2
    n = len(dvec)
    if n < h + 2:
        return {"dm_stat": np.nan, "p_two_sided": np.nan, "p_one_sided_model_better": np.nan, "n": int(n)}
    dbar = dvec.mean()
    gamma = [np.sum((dvec[j:] - dbar) * (dvec[:n - j] - dbar)) / n for j in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return {"dm_stat": np.nan, "p_two_sided": np.nan, "p_one_sided_model_better": np.nan, "n": n}
    dm = dbar / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_star = dm * corr
    return {"dm_stat": float(dm_star), "p_two_sided": float(2 * stats.t.sf(abs(dm_star), n - 1)),
            "p_one_sided_model_better": float(stats.t.cdf(dm_star, n - 1)), "n": int(n)}


def run() -> dict:
    utils.setup_style()
    weekly, d = load_series()
    y = weekly["sales_revenue"].to_numpy()
    models = make_models(weekly, y, d)
    scale = float(np.mean(np.abs(np.diff(y[:config.TRAIN_WEEKS]))))   # in-sample naive one-step MAE (weeks 1-78)
    res: dict = {"weeks": len(y), "tuning_weeks": config.TRAIN_WEEKS, "test_weeks": [config.TRAIN_WEEKS + 1, len(y)],
                 "horizon_weeks": H, "origins_test": [config.TRAIN_WEEKS, len(y) - H]}

    # --- 1. tuning on weeks 1-78 only -----------------------------------------------
    tune_names = ["seasonal_naive", "calendar_regression_trend", "calendar_regression_flat",
                  "holt_winters_daily_damped", "holt_winters_daily_flat"]
    tune = rolling_origin(models, tune_names, TUNE_FIRST_ORIGIN, config.TRAIN_WEEKS - H, weekly, y)
    tune_rows = [{"model": n, **metrics(g, scale)} for n, g in tune.groupby("model")]
    tune_tbl = pd.DataFrame(tune_rows).sort_values("rmse")
    utils.save_table(tune_tbl, "forecast_tuning_weeks_1_78")
    reg_pick = tune_tbl[tune_tbl["model"].str.startswith("calendar_regression")].iloc[0]["model"]
    hw_pick = tune_tbl[tune_tbl["model"].str.startswith("holt_winters_daily")].iloc[0]["model"]
    selected = tune_tbl[tune_tbl["model"].isin([reg_pick, hw_pick])].iloc[0]["model"]
    res["tuning"] = {"regression_variant": reg_pick, "holt_winters_variant": hw_pick,
                     "selected_model_on_tuning_rmse": selected,
                     "table": tune_tbl.round(2).to_dict(orient="records")}

    # --- sensitivity: weekly Holt-Winters with an annual cycle (needs two full cycles of data) ---------
    annual_name = "holt_winters_weekly_annual_sensitivity"
    try:
        models[annual_name](config.TRAIN_WEEKS)
        annual_ok, annual_msg = True, None
    except Exception as exc:  # noqa: BLE001
        annual_ok, annual_msg = False, str(exc)
    res["annual_weekly_holt_winters"] = {
        "estimable": annual_ok, "message": annual_msg,
        "note": "statsmodels needs two full seasonal cycles (104 weeks); the training window at the test origins is 78-100 weeks"}

    # --- 2. rolling-origin test --------------------------------------------------------
    test_names = ["naive", "moving_average_4w", "seasonal_naive", reg_pick, hw_pick] + ([annual_name] if annual_ok else [])
    test = rolling_origin(models, test_names, config.TRAIN_WEEKS, len(y) - H, weekly, y)
    utils.save_table(test, "forecast_rolling_origin_errors")

    rows = []
    for (name, h), g in list(test.groupby(["model", "horizon"])) + [((n, 0), g) for n, g in test.groupby("model")]:
        rows.append({"model": name, "horizon": "all (1-4)" if h == 0 else h, **metrics(g, scale)})
    mt = pd.DataFrame(rows)
    mt["model_order"] = mt["model"].map({n: i for i, n in enumerate(test_names)})
    mt = mt.sort_values(["horizon", "model_order"], key=lambda s: s.astype(str)).drop(columns="model_order")
    utils.save_table(mt, "forecast_metrics")

    # --- 3. Diebold-Mariano against the seasonal-naive baseline ---------------------------
    dm_rows = []
    for name in [reg_pick, hw_pick, "moving_average_4w", "naive"] + ([annual_name] if annual_ok else []):
        for h in (1, 4):
            m_ = test[(test["model"] == name) & (test["horizon"] == h)].sort_values("origin_week")
            b_ = test[(test["model"] == "seasonal_naive") & (test["horizon"] == h)].sort_values("origin_week")
            ok = ~(m_["error"].isna().to_numpy() | b_["error"].isna().to_numpy())
            dm = diebold_mariano(m_["error"].to_numpy()[ok], b_["error"].to_numpy()[ok], h)
            rmse_m = float(np.sqrt(np.mean(m_["error"].to_numpy()[ok] ** 2))); rmse_b = float(np.sqrt(np.mean(b_["error"].to_numpy()[ok] ** 2)))
            dm_rows.append({"model": name, "horizon": h, "rmse_model": rmse_m, "rmse_seasonal_naive": rmse_b,
                            "rmse_change_pct": (rmse_m / rmse_b - 1) * 100, **dm})
    dmt = pd.DataFrame(dm_rows)
    utils.save_table(dmt, "forecast_diebold_mariano")

    sel_row = dmt[(dmt["model"] == selected) & (dmt["horizon"] == 4)].iloc[0]
    res["h4a"] = {
        "selected_model": selected, "horizon": 4, "n_origins": int(sel_row["n"]),
        "rmse_selected": float(sel_row["rmse_model"]), "rmse_seasonal_naive": float(sel_row["rmse_seasonal_naive"]),
        "rmse_change_pct": float(sel_row["rmse_change_pct"]),
        "dm_statistic": float(sel_row["dm_stat"]), "p_two_sided": float(sel_row["p_two_sided"]),
        "p_one_sided": float(sel_row["p_one_sided_model_better"]),
        "supported": bool(sel_row["rmse_model"] < sel_row["rmse_seasonal_naive"] and sel_row["p_two_sided"] < 0.05),
        "rule": "supported if the model selected on weeks 1-78 has lower 4-week-ahead RMSE than seasonal naive and the Diebold-Mariano p-value (two-sided) is below 0.05",
    }
    allm = mt[mt["horizon"].astype(str) == "all (1-4)"].set_index("model")
    res["metrics_all_horizons"] = allm[["rmse", "mae", "mape_pct", "mase"]].round(2).to_dict(orient="index")
    res["test_period_revenue"] = float(y[config.TRAIN_WEEKS:].sum())

    # --- figures ----------------------------------------------------------------------
    fmt = FuncFormatter(utils.gbp)
    t4 = test[test["horizon"] == 4]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    act = weekly[weekly["week_no"] > config.TRAIN_WEEKS]
    ax.plot(act["week_start"], act["sales_revenue"], color="black", lw=2, label="Actual")
    for i, name in enumerate(["seasonal_naive", "moving_average_4w", reg_pick, hw_pick]):
        g = t4[t4["model"] == name]
        ax.plot(g["week_start"], g["forecast"], lw=1.3, color=utils.PALETTE[i], label=name.replace("_", " "))
    ax.yaxis.set_major_formatter(fmt); ax.set_ylabel("Weekly sales revenue")
    ax.set_title("Four-week-ahead forecasts against actual revenue, test weeks 79-104"); ax.legend(ncol=3, fontsize=8)
    utils.save_fig(fig, "fig_forecast_vs_actual")

    sub = mt[mt["horizon"].astype(str) == "all (1-4)"].set_index("model").loc[test_names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([n.replace("_", " ") for n in sub.index][::-1], sub["rmse"][::-1], color=utils.PALETTE[0])
    ax.xaxis.set_major_formatter(fmt); ax.set_xlabel("RMSE, horizons 1-4 pooled"); ax.set_title("Forecast error by method")
    utils.save_fig(fig, "fig_forecast_rmse")

    utils.save_json(res, "forecasting")
    return res
