import math
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .data import DISPOSABLE_DOMAINS


def _entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def build_features(df):
    local = df["email"].str.split("@").str[0].fillna("")
    domain = df["email"].str.split("@").str[-1].fillna("")
    subnet = df["ip"].str.rsplit(".", n=1).str[0]

    feats = pd.DataFrame(index=df.index)
    feats["local_len"] = local.str.len()
    feats["digit_ratio"] = local.str.count(r"\d") / feats["local_len"].clip(lower=1)
    feats["entropy"] = local.map(_entropy)
    feats["has_separator"] = local.str.contains(r"[._]").astype(int)
    feats["disposable"] = domain.isin(DISPOSABLE_DOMAINS).astype(int)
    feats["subnet_total"] = subnet.map(subnet.value_counts())

    # signups from the same /24 inside a rolling 10 minute window
    ts = (df["signup_ts"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    tmp = pd.DataFrame({"subnet": subnet, "ts": ts}).sort_values(["subnet", "ts"])
    burst = np.zeros(len(tmp), dtype=int)
    for _, g in tmp.groupby("subnet", sort=False):
        if len(g) == 1:
            continue
        t = g["ts"].to_numpy()
        left = np.searchsorted(t, t - 600, side="left")
        right = np.searchsorted(t, t + 600, side="right")
        burst[tmp.index.get_indexer(g.index)] = right - left - 1
    feats["subnet_burst"] = pd.Series(burst, index=tmp.index).reindex(df.index)
    feats["subnet"] = subnet
    return feats


def screen(df, contamination="auto", seed=0):
    feats = build_features(df)
    cols = ["local_len", "digit_ratio", "entropy", "has_separator", "disposable",
            "subnet_total", "subnet_burst"]
    X = feats[cols].astype(float).copy()
    X["subnet_total"] = np.log1p(X["subnet_total"])
    X["subnet_burst"] = np.log1p(X["subnet_burst"])
    X = (X - X.mean()) / X.std().replace(0, 1)

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    model.fit(X)
    raw = -model.score_samples(X)
    score = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)

    burst_rule = feats["subnet_burst"] >= 8
    disposable_rule = (feats["disposable"] == 1) & (feats["subnet_total"] >= 3)
    model_rule = score >= np.quantile(score, 0.97)
    # the model alone is noisy on real people, so it needs a second signal
    flagged = burst_rule | disposable_rule | (model_rule & (feats["subnet_total"] >= 3))

    reasons = []
    for b, d, m in zip(burst_rule, disposable_rule, model_rule):
        r = []
        if b:
            r.append("burst from one subnet")
        if d:
            r.append("disposable email")
        if m:
            r.append("unusual pattern")
        reasons.append(", ".join(r))

    out = df.copy()
    out["bot_score"] = np.round(score, 3)
    out["flagged"] = flagged.to_numpy()
    out["flag_reason"] = np.where(out["flagged"], reasons, "")
    out["subnet"] = feats["subnet"]
    return out


def summary(screened):
    flagged = screened[screened["flagged"]]
    top_subnets = (flagged.groupby("subnet").size().sort_values(ascending=False)
                   .head(10).rename("signups").reset_index())
    reason_counts = Counter()
    for r in flagged["flag_reason"]:
        for part in r.split(", "):
            if part:
                reason_counts[part] += 1
    return {
        "total": len(screened),
        "flagged": len(flagged),
        "share": len(flagged) / max(len(screened), 1),
        "top_subnets": top_subnets,
        "reasons": pd.DataFrame(reason_counts.most_common(), columns=["reason", "signups"]),
    }
