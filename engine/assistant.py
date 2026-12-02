"""Plain English questions answered straight from the computed tables."""
import re

from .markets import ALIASES, COLORWAYS, METROS

EXAMPLES = [
    "Which cities should we launch in first?",
    "How many Red size 10 should we make?",
    "What's the most popular colorway in Chicago?",
    "How many signups look like bots?",
    "What do signups look like next week?",
    "What sizes do people want?",
    "How is Cincinnati doing?",
]

COLOR_WORDS = {c.lower(): c for c in COLORWAYS}
COLOR_WORDS.update({"black": "Black/Black", "all black": "Black/Black", "triple black": "Black/Black",
                    "white": "White/White", "all white": "White/White", "blue": "Slate Blue",
                    "slate": "Slate Blue", "ice": "Ice Blue", "green": "Mint"})

METRO_WORDS = {m[0].lower(): m[0] for m in METROS}
METRO_WORDS.update(ALIASES)


def _find(text, table):
    hits = []
    for key in sorted(table, key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(key) + r"(?![a-z])"
        if re.search(pattern, text):
            hits.append(table[key])
            text = re.sub(pattern, " ", text)
    return list(dict.fromkeys(hits))


def _size(text):
    m = re.search(r"size\s*(\d{1,2})|(?<!\d)(\d{1,2})s(?![a-z])", text)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _has(text, *words):
    return any(re.search(r"(?<![a-z])" + w, text) for w in words)


def answer(question, ctx):
    q = question.lower().strip()
    colors = _find(q, COLOR_WORDS)
    metros = _find(q, METRO_WORDS)
    size = _size(q)

    if _has(q, "bot", "fake", "fraud", "spam", "reseller"):
        return _bots(ctx)
    if _has(q, "make", "produce", "order", "pairs", "stock", "inventory", "manufactur", "buy plan"):
        return _quantity(ctx, colors, size)
    if _has(q, "launch", "first", "rollout", "roll out", "open", "wave", "where should", "which cit", "which market"):
        return _rollout(ctx)
    if _has(q, "forecast", "next week", "next month", "expect", "predict", "post"):
        return _forecast(ctx)
    if _has(q, "size curve", "sizes", "what size", "most common size"):
        return _sizes(ctx, colors)
    if metros and _has(q, "colorway", "color", "popular", "favorite", "top"):
        return _metro_colors(ctx, metros[0])
    if _has(q, "colorway", "color", "popular", "favorite", "best"):
        return _colors(ctx)
    if metros:
        return _metro(ctx, metros[0])
    if colors:
        return _quantity(ctx, colors, size)
    return "I can answer questions about launch markets, how many pairs to make, colorways, sizes, bots and signup forecasts. Try: " + "; ".join(EXAMPLES[:4])


def _bots(ctx):
    b = ctx["bot_summary"]
    lines = [f"{b['flagged']:,} of {b['total']:,} signups ({b['share']:.1%}) look automated."]
    if len(b["reasons"]):
        top = b["reasons"].iloc[0]
        lines.append(f"Most common signal: {top['reason']} ({int(top['signups']):,} signups).")
    if len(b["top_subnets"]):
        s = b["top_subnets"].iloc[0]
        lines.append(f"Busiest flagged subnet is {s['subnet']}.x with {int(s['signups']):,} signups.")
    lines.append("All other numbers in this tool already exclude them.")
    return " ".join(lines)


def _quantity(ctx, colors, size):
    plan = ctx["plan"]
    if colors and size:
        row = plan[(plan["colorway"] == colors[0]) & (plan["size"] == size)]
        if row.empty:
            return f"Size {size} is outside the run (sizes 4 to 14)."
        r = row.iloc[0]
        n = int(r["make"])
        return (f"Make {n:,} pair{'' if n == 1 else 's'} of {colors[0]} in size {size}. "
                f"Expected demand is about {r['expected_demand']:,.0f} with a "
                f"{r['stockout_risk']:.0%} chance of selling out.")
    if colors:
        sub = plan[plan["colorway"] == colors[0]]
        top = sub.sort_values("make", ascending=False).head(3)
        sizes = ", ".join(f"{int(s)} ({int(m):,})" for s, m in zip(top["size"], top["make"]))
        return f"Make {int(sub['make'].sum()):,} pairs of {colors[0]}. Biggest sizes: {sizes}."
    s = ctx["plan_summary"]
    by_color = plan.groupby("colorway")["make"].sum().sort_values(ascending=False)
    top = ", ".join(f"{c} ({int(v):,})" for c, v in by_color.head(3).items())
    return (f"The plan makes {s['pairs']:,} pairs with an expected sell through of "
            f"{s['sell_through']:.0%}. Largest colorways: {top}.")


def _rollout(ctx):
    r = ctx["rollout"]
    w1 = r[r["wave"] == "Wave 1"]
    names = ", ".join(w1["metro"])
    lead = w1.iloc[0]
    return (f"Wave 1: {names}. {lead['metro']} leads with {lead['per_100k']:.0f} signups "
            f"per 100k people and {lead['momentum']:+.0f}% growth over the last two weeks.")


def _forecast(ctx):
    f = ctx["forecast"]
    week = f.head(7)
    return (f"Without a new post, expect about {week['forecast'].sum():,.0f} clean signups "
            f"over the next 7 days (range {week['low'].sum():,.0f} to {week['high'].sum():,.0f}). "
            f"One post from Speed adds roughly {ctx['lift']:,.0f} signups over two weeks.")


def _sizes(ctx, colors):
    df = ctx["clean"]
    if colors:
        df = df[df["colorway"] == colors[0]]
    share = df["size_us_men"].value_counts(normalize=True).sort_index()
    top = share.sort_values(ascending=False).head(3)
    label = f" for {colors[0]}" if colors else ""
    return f"Top sizes{label}: " + ", ".join(f"{s} ({v:.0%})" for s, v in top.items()) + "."


def _colors(ctx):
    share = ctx["clean"]["colorway"].value_counts(normalize=True).head(3)
    return "Most requested colorways: " + ", ".join(f"{c} ({v:.0%})" for c, v in share.items()) + "."


def _metro_colors(ctx, metro):
    df = ctx["clean"]
    sub = df[df["metro"] == metro]
    if sub.empty:
        return f"No signups from {metro} yet."
    share = sub["colorway"].value_counts(normalize=True).head(3)
    return f"In {metro}: " + ", ".join(f"{c} ({v:.0%})" for c, v in share.items()) + "."


def _metro(ctx, metro):
    r = ctx["rollout"]
    row = r[r["metro"] == metro]
    if row.empty:
        return f"{metro} isn't in the market list."
    x = row.iloc[0]
    return (f"{metro} ranks #{int(x['rank'])} ({x['wave']}) with {int(x['signups']):,} signups, "
            f"{x['per_100k']:.0f} per 100k people, {x['momentum']:+.0f}% two week growth. "
            f"Top colorway there is {x['top_colorway']}.")
