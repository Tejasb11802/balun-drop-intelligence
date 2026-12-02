from statistics import NormalDist

import numpy as np
import pandas as pd

from .markets import COLORWAYS, SIZES

N = NormalDist()


def _loss(z):
    # standard normal loss function, expected shortfall above z
    return N.pdf(z) - z * (1 - N.cdf(z))


def build_plan(clean, conversion=0.18, price=80.0, unit_cost=22.0, salvage=12.0,
               demand_cv=0.30, shrink=150, budget=None):
    """Pairs to make for each colorway and size.

    Size curves inside a colorway are noisy, so each one is pulled toward the
    overall size curve. Quantities come from the newsvendor critical ratio.
    """
    counts = (clean.groupby(["colorway", "size_us_men"]).size()
              .unstack(fill_value=0)
              .reindex(index=COLORWAYS, columns=SIZES, fill_value=0))
    global_curve = counts.sum(axis=0) / max(counts.values.sum(), 1)
    color_tot = counts.sum(axis=1)

    shares = (counts.add(shrink * global_curve, axis=1)).div(color_tot + shrink, axis=0)
    mu = shares.mul(color_tot * conversion, axis=0)

    sigma = np.sqrt(mu + (demand_cv * mu) ** 2)
    ratio = (price - unit_cost) / max(price - salvage, 1e-9)
    ratio = min(max(ratio, 0.01), 0.99)
    z = N.inv_cdf(ratio)
    qty = np.ceil(mu + z * sigma).clip(lower=0)

    if budget and qty.values.sum() > budget:
        qty = _scale_to_budget(qty, budget)

    rows = []
    for c in COLORWAYS:
        for s in SIZES:
            m, sd, q = float(mu.at[c, s]), float(sigma.at[c, s]), float(qty.at[c, s])
            if sd > 0:
                zq = (q - m) / sd
                exp_sales = m - sd * _loss(zq)
                stockout = 1 - N.cdf(zq)
            else:
                exp_sales, stockout = 0.0, 0.0
            rows.append((c, s, int(counts.at[c, s]), round(m, 1), int(q),
                         round(exp_sales, 1), round(stockout, 3)))
    plan = pd.DataFrame(rows, columns=["colorway", "size", "waitlist", "expected_demand",
                                       "make", "expected_sales", "stockout_risk"])

    made = plan["make"].sum()
    sales = plan["expected_sales"].sum()
    summary = {
        "pairs": int(made),
        "expected_sales": float(sales),
        "sell_through": float(sales / made) if made else 0.0,
        "revenue": float(sales * price),
        "profit": float(sales * price + (made - sales) * salvage - made * unit_cost),
        "critical_ratio": ratio,
    }
    return plan, summary


def _scale_to_budget(qty, budget):
    raw = qty * (budget / qty.values.sum())
    floor = np.floor(raw)
    left = int(budget - floor.values.sum())
    rem = (raw - floor).stack().sort_values(ascending=False)
    for idx in rem.index[:left]:
        floor.at[idx] += 1
    return floor


def plan_matrix(plan, value="make"):
    return plan.pivot(index="colorway", columns="size", values=value).reindex(COLORWAYS)
