import string

import numpy as np
import pandas as pd

from .markets import COLORWAYS, SIZES, metro_table

REQUIRED_COLUMNS = ["signup_ts", "email", "ip", "metro", "colorway", "size_us_men", "source"]

SOURCES = ["instagram", "tiktok", "youtube", "x", "direct"]
EMAIL_DOMAINS = ["gmail.com", "icloud.com", "yahoo.com", "outlook.com", "hotmail.com"]
DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "10minutemail.com", "tempmail.dev",
    "trashmail.com", "yopmail.com", "sharklasers.com", "getnada.com",
}

# Dates of big posts from Speed in the simulated window
DEFAULT_EVENTS = ["2026-10-24", "2026-11-07", "2026-11-19", "2026-11-28"]

BASE_COLOR_SHARE = np.array([0.16, 0.06, 0.07, 0.07, 0.12, 0.17, 0.08, 0.08, 0.06, 0.06, 0.07])
SIZE_SHARE = np.array([0.01, 0.015, 0.03, 0.06, 0.10, 0.15, 0.19, 0.18, 0.13, 0.09, 0.045])


def _fan_index(metros, rng):
    idx = rng.lognormal(mean=0.0, sigma=0.35, size=len(metros))
    boosts = {"Cincinnati": 3.2, "Atlanta": 1.5, "New York": 1.3, "Houston": 1.3,
              "Miami": 1.25, "Detroit": 1.2, "Columbus": 1.6, "Cleveland": 1.4}
    for i, m in enumerate(metros["metro"]):
        idx[i] *= boosts.get(m, 1.0)
    return idx


def _human_email(rng, n):
    first = ["jay", "mike", "ana", "sam", "kev", "maria", "dre", "tay", "chris", "nia",
             "luis", "jordan", "alex", "kai", "zoe", "ty", "mo", "sofia", "eli", "jaden"]
    last = ["smith", "j", "w", "lopez", "kim", "brown", "b", "reyes", "jones", "m",
            "davis", "nguyen", "lee", "hall", "p", "carter", "ali", "g", "white", "ruiz"]
    f = rng.choice(first, n)
    l = rng.choice(last, n)
    num = rng.integers(1, 10000, n)
    year = rng.integers(1996, 2013, n)
    use_year = rng.random(n) < 0.35
    sep = rng.choice([".", "_", ""], n)
    dom = rng.choice(EMAIL_DOMAINS, n, p=[0.55, 0.2, 0.1, 0.08, 0.07])
    out = []
    for i in range(n):
        tail = f"{year[i]}{num[i] % 10}" if use_year[i] else str(num[i])
        out.append(f"{f[i]}{sep[i]}{l[i]}{tail}@{dom[i]}")
    return out


def _random_ip(rng, n):
    a = rng.integers(24, 223, n)
    b = rng.integers(0, 256, n)
    c = rng.integers(0, 256, n)
    d = rng.integers(1, 255, n)
    return [f"{a[i]}.{b[i]}.{c[i]}.{d[i]}" for i in range(n)]


def generate_sample(seed=7, start="2026-10-15", end="2026-12-01", events=None, bot_share=0.05):
    """Simulated waitlist. Returns (df, is_bot) so tests can score the bot screen."""
    rng = np.random.default_rng(seed)
    events = pd.to_datetime(events or DEFAULT_EVENTS)
    days = pd.date_range(start, end, freq="D")
    metros = metro_table()
    weights = metros["pop_m"].to_numpy() * _fan_index(metros, rng)
    weights = weights / weights.sum()

    # each metro leans a little toward different colorways
    tilt = rng.dirichlet(BASE_COLOR_SHARE * 120, size=len(metros))

    rows = []
    for i, day in enumerate(days):
        base = 380 * (1 + 0.012 * i)
        if day.dayofweek >= 5:
            base *= 1.15
        bump = 0.0
        for e in events:
            lag = (day - e).days
            if lag >= 0:
                bump += 2600 * np.exp(-lag / 1.8)
        n = rng.poisson(base + bump)
        on_event = any((day - e).days in (0, 1) for e in events)
        src_p = [0.42, 0.28, 0.12, 0.08, 0.10] if on_event else [0.30, 0.30, 0.15, 0.08, 0.17]
        m_idx = rng.choice(len(metros), n, p=weights)
        secs = np.sort(rng.integers(0, 86400, n))
        sizes = rng.choice(SIZES, n, p=SIZE_SHARE)
        sources = rng.choice(SOURCES, n, p=src_p)
        colors = [COLORWAYS[rng.choice(len(COLORWAYS), p=tilt[m])] for m in m_idx]
        emails = _human_email(rng, n)
        ips = _random_ip(rng, n)
        for k in range(n):
            rows.append((day + pd.Timedelta(seconds=int(secs[k])), emails[k], ips[k],
                         metros.at[m_idx[k], "metro"], colors[k], int(sizes[k]),
                         sources[k], False))

    n_bots = int(len(rows) * bot_share / (1 - bot_share))
    rows.extend(_bot_rows(rng, n_bots, days, metros))

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS + ["_bot"])
    df = df.sort_values("signup_ts").reset_index(drop=True)
    is_bot = df.pop("_bot").to_numpy()
    df.insert(0, "signup_id", np.arange(1, len(df) + 1))
    return df, is_bot


def _bot_rows(rng, n, days, metros):
    rows = []
    alphabet = list(string.ascii_lowercase + string.digits)
    disposable = sorted(DISPOSABLE_DOMAINS)
    hot_sizes = [9, 10, 11]
    hot_colors = ["Red", "Black/Black", "White/White"]
    made = 0
    while made < n:
        # bots arrive in bursts from one subnet
        burst = int(min(n - made, rng.integers(40, 160)))
        day = days[rng.integers(0, len(days))]
        t0 = day + pd.Timedelta(seconds=int(rng.integers(0, 86000)))
        subnet = f"{rng.integers(45, 210)}.{rng.integers(0, 256)}.{rng.integers(0, 256)}"
        metro = metros.at[rng.integers(0, len(metros)), "metro"]
        offsets = np.sort(rng.integers(0, 600, burst))
        for k in range(burst):
            local = "".join(rng.choice(alphabet, rng.integers(9, 15)))
            dom = rng.choice(disposable) if rng.random() < 0.6 else rng.choice(EMAIL_DOMAINS)
            rows.append((t0 + pd.Timedelta(seconds=int(offsets[k])), f"{local}@{dom}",
                         f"{subnet}.{rng.integers(1, 255)}", metro,
                         hot_colors[rng.integers(0, 3)], int(rng.choice(hot_sizes)),
                         "direct", True))
        made += burst
    return rows


def load_waitlist(file_or_path):
    df = pd.read_csv(file_or_path)
    return clean_waitlist(df)


def clean_waitlist(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df["signup_ts"] = pd.to_datetime(df["signup_ts"], errors="coerce")
    df["size_us_men"] = pd.to_numeric(df["size_us_men"], errors="coerce")
    df = df.dropna(subset=["signup_ts", "metro", "colorway", "size_us_men"])
    df["size_us_men"] = df["size_us_men"].astype(int)
    df["email"] = df["email"].astype(str).str.strip().str.lower()
    df["ip"] = df["ip"].astype(str).str.strip()
    df["source"] = df["source"].fillna("unknown").astype(str).str.lower()
    df = df.drop_duplicates(subset=["email"], keep="first")
    if "signup_id" not in df.columns:
        df.insert(0, "signup_id", np.arange(1, len(df) + 1))
    return df.sort_values("signup_ts").reset_index(drop=True)
