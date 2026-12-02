import numpy as np
import pandas as pd

from .markets import haversine_miles, metro_table

DEFAULT_WEIGHTS = {"density": 0.40, "volume": 0.25, "momentum": 0.20, "distance": 0.15}


def _z(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0


def rank_markets(clean, fc_latlon, weights=None, wave_sizes=(5, 10)):
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    metros = metro_table()
    end = clean["signup_ts"].max().normalize()
    last14 = clean["signup_ts"] >= end - pd.Timedelta(days=13)
    prior14 = (clean["signup_ts"] >= end - pd.Timedelta(days=27)) & ~last14

    g = clean.groupby("metro")
    stats = pd.DataFrame({
        "signups": g.size(),
        "last_14d": clean[last14].groupby("metro").size(),
        "prior_14d": clean[prior14].groupby("metro").size(),
    }).fillna(0)
    top_color = clean.groupby(["metro", "colorway"]).size().reset_index(name="n")
    top_color = top_color.sort_values("n", ascending=False).drop_duplicates("metro")
    stats["top_colorway"] = top_color.set_index("metro")["colorway"]

    df = metros.merge(stats, left_on="metro", right_index=True, how="left")
    df[["signups", "last_14d", "prior_14d"]] = df[["signups", "last_14d", "prior_14d"]].fillna(0)
    df["top_colorway"] = df["top_colorway"].fillna("n/a")
    df["per_100k"] = df["signups"] / (df["pop_m"] * 10)
    df["momentum"] = (df["last_14d"] + 1) / (df["prior_14d"] + 1) - 1
    df["miles_to_fc"] = [haversine_miles(fc_latlon[0], fc_latlon[1], a, b)
                         for a, b in zip(df["lat"], df["lon"])]

    df["score"] = (w["density"] * _z(df["per_100k"])
                   + w["volume"] * _z(np.log1p(df["signups"]))
                   + w["momentum"] * _z(df["momentum"])
                   - w["distance"] * _z(df["miles_to_fc"]))
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    cut1, cut2 = wave_sizes[0], wave_sizes[0] + wave_sizes[1]
    df["wave"] = np.where(df["rank"] <= cut1, "Wave 1",
                          np.where(df["rank"] <= cut2, "Wave 2", "Wave 3"))
    df["per_100k"] = df["per_100k"].round(1)
    df["momentum"] = (df["momentum"] * 100).round(1)
    df["miles_to_fc"] = df["miles_to_fc"].round(0).astype(int)
    df["score"] = df["score"].round(2)
    df["signups"] = df["signups"].astype(int)
    return df[["rank", "wave", "metro", "state", "signups", "per_100k", "momentum",
               "miles_to_fc", "top_colorway", "score", "pop_m", "lat", "lon"]]
