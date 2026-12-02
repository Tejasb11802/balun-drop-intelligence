import numpy as np
import pandas as pd


def daily_counts(clean):
    s = clean.set_index("signup_ts").resample("D").size()
    return s.rename("signups")


def _design(dates, t0, events, tau):
    t = (dates - t0).days.to_numpy().astype(float)
    dow = np.zeros((len(dates), 6))
    for i, d in enumerate(dates.dayofweek):
        if d < 6:
            dow[i, d] = 1
    pulse = np.zeros(len(dates))
    for e in events:
        lag = (dates - e).days.to_numpy().astype(float)
        pulse += np.where(lag >= 0, np.exp(-lag / tau), 0.0)
    return np.column_stack([np.ones(len(dates)), t / 30.0, dow, pulse])


def fit(daily, events, taus=(0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)):
    """Log-linear model: trend + day of week + decaying spike after each post."""
    events = pd.to_datetime(list(events))
    dates = daily.index
    y = np.log1p(daily.to_numpy().astype(float))
    best = None
    for tau in taus:
        X = _design(dates, dates[0], events, tau)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ beta - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, tau, beta)
    sse, tau, beta = best
    resid_sd = float(np.sqrt(sse / max(len(y) - len(beta), 1)))
    fitted = np.expm1(_design(dates, dates[0], events, tau) @ beta)
    return {"tau": tau, "beta": beta, "t0": dates[0], "events": events,
            "resid_sd": resid_sd, "fitted": pd.Series(fitted, index=dates)}


def predict(model, start, days, planned_posts=()):
    dates = pd.date_range(start, periods=days, freq="D")
    events = list(model["events"]) + list(pd.to_datetime(list(planned_posts)))
    X = _design(dates, model["t0"], events, model["tau"])
    mean_log = X @ model["beta"]
    sd = model["resid_sd"]
    return pd.DataFrame({
        "date": dates,
        "forecast": np.expm1(mean_log),
        "low": np.expm1(mean_log - 1.28 * sd),
        "high": np.expm1(mean_log + 1.28 * sd),
    })


def post_lift(model, start, days=14):
    """Extra signups from one post on day one of the window."""
    base = predict(model, start, days)["forecast"].sum()
    with_post = predict(model, start, days, planned_posts=[start])["forecast"].sum()
    return float(with_post - base)
