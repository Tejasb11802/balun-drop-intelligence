import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import assistant, bots, buyplan, data, forecast, rollout
from engine.markets import COLORWAYS, FULFILLMENT_CENTERS

st.set_page_config(page_title="Balun Drop Intelligence", page_icon="👟", layout="wide")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WAVE_COLORS = {"Wave 1": BLUE, "Wave 2": ORANGE, "Wave 3": AQUA}
GRID = "rgba(128,128,128,0.15)"


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=80, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                      title=dict(y=0.97, yanchor="top"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def sample_data():
    df, _ = data.generate_sample()
    return data.clean_waitlist(df)


@st.cache_data(show_spinner=False)
def run_screen(df):
    return bots.screen(df)


@st.cache_data(show_spinner=False)
def run_forecast(daily, events, horizon, planned):
    model = forecast.fit(daily, events)
    start = daily.index[-1] + pd.Timedelta(days=1)
    fc = forecast.predict(model, start, horizon, planned)
    base = forecast.predict(model, start, horizon)
    return model, fc, base, forecast.post_lift(model, start)


with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Waitlist CSV", type="csv",
                              help="Columns: signup_ts, email, ip, metro, colorway, size_us_men, source")
    events_text = st.text_input("Dates Speed posted about Balun (comma separated)",
                                ", ".join(data.DEFAULT_EVENTS))

    st.header("Launch settings")
    fc_name = st.selectbox("Fulfillment center", list(FULFILLMENT_CENTERS))
    conversion = st.slider("Waitlist to buyer conversion", 0.05, 0.60, 0.18, 0.01)
    price = st.number_input("Retail price ($)", 20.0, 400.0, 80.0, 5.0)
    unit_cost = st.number_input("Landed cost per pair ($)", 5.0, 200.0, 22.0, 1.0)
    salvage = st.number_input("Markdown value of leftovers ($)", 0.0, 200.0, 12.0, 1.0)
    budget = st.number_input("Max pairs for this drop (0 = no cap)", 0, 2_000_000, 0, 500)

    with st.expander("Market scoring weights"):
        w_density = st.slider("Signups per capita", 0.0, 1.0, 0.40, 0.05)
        w_volume = st.slider("Total signups", 0.0, 1.0, 0.25, 0.05)
        w_momentum = st.slider("Two week growth", 0.0, 1.0, 0.20, 0.05)
        w_distance = st.slider("Distance penalty", 0.0, 1.0, 0.15, 0.05)
        wave1 = st.number_input("Markets in Wave 1", 1, 15, 5)
        wave2 = st.number_input("Markets in Wave 2", 1, 20, 10)

if upload is not None:
    try:
        raw = data.load_waitlist(upload)
        source_label = f"Uploaded file: {upload.name}"
    except ValueError as e:
        st.error(str(e))
        st.stop()
else:
    raw = sample_data()
    source_label = "Simulated sample waitlist. Upload a real CSV in the sidebar to replace it."

try:
    events = [pd.Timestamp(x.strip()) for x in events_text.split(",") if x.strip()]
except ValueError:
    st.sidebar.error("Use YYYY-MM-DD dates.")
    events = []

screened = run_screen(raw)
clean = screened[~screened["flagged"]].copy()
bot_info = bots.summary(screened)

markets = rollout.rank_markets(
    clean, FULFILLMENT_CENTERS[fc_name],
    weights={"density": w_density, "volume": w_volume, "momentum": w_momentum, "distance": w_distance},
    wave_sizes=(int(wave1), int(wave2)),
)

daily = forecast.daily_counts(clean)

st.title("Balun Drop Intelligence")
st.caption(f"Launch planning for the Speedy 01. {source_label}")

tabs = st.tabs(["Overview", "Rollout", "Buy plan", "Demand", "Bot screen", "Ask"])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Waitlist signups", f"{len(raw):,}")
    c2.metric("Real fans", f"{len(clean):,}")
    c3.metric("Flagged as bots", f"{bot_info['share']:.1%}")
    c4.metric("Top colorway", clean["colorway"].value_counts().idxmax())

    fig = go.Figure(go.Scatter(x=daily.index, y=daily.values, mode="lines",
                               line=dict(color=BLUE, width=2), name="Daily signups",
                               hovertemplate="%{x|%b %d}: %{y:,} signups<extra></extra>"))
    for e in events:
        if daily.index.min() <= e <= daily.index.max():
            fig.add_vline(x=e, line=dict(color="gray", dash="dot", width=1))
    fig.update_layout(title="Daily clean signups (dotted lines are Speed posts)", hovermode="x unified")
    st.plotly_chart(style(fig), width="stretch")

    left, right = st.columns(2)
    share = clean["colorway"].value_counts().reindex(COLORWAYS).fillna(0).sort_values()
    fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_layout(title="Signups by colorway")
    left.plotly_chart(style(fig, 420), width="stretch")

    src = clean["source"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=src.values, y=src.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_layout(title="Where signups came from")
    right.plotly_chart(style(fig, 420), width="stretch")

with tabs[1]:
    st.subheader("Which markets open first")
    st.write("Markets are scored on signups per capita, total signups, two week growth and "
             f"shipping distance from {fc_name}. Tune the weights in the sidebar.")
    top = markets.head(20).iloc[::-1]
    fig = go.Figure()
    for wave, color in WAVE_COLORS.items():
        part = top[top["wave"] == wave]
        if part.empty:
            continue
        fig.add_trace(go.Bar(
            x=part["score"], y=part["metro"], orientation="h", name=wave, marker_color=color,
            customdata=part[["signups", "per_100k", "momentum", "miles_to_fc"]],
            hovertemplate=("%{y}<br>Score %{x:.2f}<br>%{customdata[0]:,} signups"
                           "<br>%{customdata[1]} per 100k<br>%{customdata[2]:+}% two week growth"
                           "<br>%{customdata[3]:,} miles to FC<extra></extra>")))
    fig.update_layout(title="Top 20 markets by launch score", barmode="overlay", bargap=0.25)
    fig.update_yaxes(categoryorder="array", categoryarray=list(top["metro"]))
    st.plotly_chart(style(fig, 560), width="stretch")

    show = markets.drop(columns=["lat", "lon"]).rename(columns={
        "per_100k": "per 100k", "momentum": "2wk growth %", "miles_to_fc": "miles to FC",
        "top_colorway": "top colorway", "pop_m": "pop (M)"})
    st.dataframe(show, hide_index=True, width="stretch")
    st.download_button("Download rollout plan", markets.to_csv(index=False), "balun_rollout.csv", "text/csv")

with tabs[2]:
    st.subheader("How many pairs of each colorway and size")
    scope = st.radio("Plan for", ["All markets", "Wave 1 only", "Waves 1 and 2"], horizontal=True)
    waves = {"All markets": ["Wave 1", "Wave 2", "Wave 3"], "Wave 1 only": ["Wave 1"],
             "Waves 1 and 2": ["Wave 1", "Wave 2"]}[scope]
    in_scope = clean[clean["metro"].isin(markets.loc[markets["wave"].isin(waves), "metro"])]

    plan, summ = buyplan.build_plan(in_scope, conversion, price, unit_cost, salvage,
                                    budget=budget or None)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pairs to make", f"{summ['pairs']:,}")
    c2.metric("Expected sell through", f"{summ['sell_through']:.0%}")
    c3.metric("Expected revenue", f"${summ['revenue']:,.0f}")
    c4.metric("Expected profit", f"${summ['profit']:,.0f}")
    st.caption(f"Each size is stocked to a {summ['critical_ratio']:.0%} service level, set by price, "
               "cost and markdown value. Thin size curves are pulled toward the overall curve.")

    mat = buyplan.plan_matrix(plan)
    fig = go.Figure(go.Heatmap(z=mat.values, x=[str(s) for s in mat.columns], y=mat.index,
                               colorscale=[[0, "#eaf2fc"], [1, "#0b3d7a"]], xgap=2, ygap=2,
                               hovertemplate="%{y}, size %{x}: %{z:,} pairs<extra></extra>",
                               colorbar=dict(title="Pairs")))
    fig.update_layout(title="Pairs to make (US men's sizes)")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(type="category", title="Size")
    st.plotly_chart(style(fig, 460), width="stretch")
    st.dataframe(plan, hide_index=True, width="stretch")
    st.download_button("Download buy plan", plan.to_csv(index=False), "balun_buy_plan.csv", "text/csv")

with tabs[3]:
    st.subheader("Signup forecast")
    horizon = st.slider("Days ahead", 7, 60, 30)
    last_day = daily.index[-1]
    planned = st.date_input("Planned post date (optional)", value=None,
                            min_value=last_day + pd.Timedelta(days=1),
                            max_value=last_day + pd.Timedelta(days=horizon))
    planned_list = (pd.Timestamp(planned),) if planned else ()
    model, fc, base, lift = run_forecast(daily, tuple(events), horizon, planned_list)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Next {horizon} days", f"{fc['forecast'].sum():,.0f}")
    c2.metric("Signups from one post", f"{lift:,.0f}", help="Extra signups over 14 days from one post")
    c3.metric("Post effect half life", f"{model['tau'] * 0.693:.1f} days")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Actual",
                             line=dict(color="gray", width=2)))
    fig.add_trace(go.Scatter(x=model["fitted"].index, y=model["fitted"].values, name="Model fit",
                             line=dict(color=BLUE, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=list(fc["date"]) + list(fc["date"][::-1]),
                             y=list(fc["high"]) + list(fc["low"][::-1]), fill="toself",
                             fillcolor="rgba(37,125,224,0.15)", line=dict(width=0),
                             name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name="Forecast",
                             line=dict(color=BLUE, width=2)))
    if planned_list:
        fig.add_trace(go.Scatter(x=base["date"], y=base["forecast"], name="Without the post",
                                 line=dict(color=ORANGE, width=2, dash="dash")))
    fig.update_layout(title="Daily clean signups", hovermode="x unified")
    st.plotly_chart(style(fig, 440), width="stretch")

with tabs[4]:
    st.subheader("Bot and reseller screen")
    st.write("Each signup is scored with an Isolation Forest on email shape, disposable domains and "
             "how many signups hit from the same /24 subnet within ten minutes. Flagged rows are "
             "removed from every other tab.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged signups", f"{bot_info['flagged']:,}")
    c2.metric("Share of waitlist", f"{bot_info['share']:.1%}")
    c3.metric("Flagged subnets", f"{screened.loc[screened['flagged'], 'subnet'].nunique():,}")

    left, right = st.columns(2)
    left.write("Why rows were flagged")
    left.dataframe(bot_info["reasons"], hide_index=True, width="stretch")
    right.write("Busiest flagged subnets")
    right.dataframe(bot_info["top_subnets"].assign(subnet=lambda d: d["subnet"] + ".x"),
                    hide_index=True, width="stretch")

    st.write("Sample of flagged signups")
    st.dataframe(screened[screened["flagged"]].head(200)[
        ["signup_ts", "email", "ip", "metro", "colorway", "size_us_men", "bot_score", "flag_reason"]],
        hide_index=True, width="stretch")
    st.download_button("Download clean waitlist", clean.drop(columns=["subnet"]).to_csv(index=False),
                       "balun_clean_waitlist.csv", "text/csv")

with tabs[5]:
    st.subheader("Ask the data")
    full_plan, full_summary = buyplan.build_plan(clean, conversion, price, unit_cost, salvage,
                                                 budget=budget or None)
    ctx = {"clean": clean, "rollout": markets, "plan": full_plan, "plan_summary": full_summary,
           "bot_summary": bot_info, "forecast": fc, "lift": lift}

    if "chat" not in st.session_state:
        st.session_state.chat = []

    cols = st.columns(3)
    picked = None
    for i, ex in enumerate(assistant.EXAMPLES[:6]):
        if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
            picked = ex

    typed = st.chat_input("Ask about markets, pairs, colorways, sizes, bots or forecasts")
    question = typed or picked
    if question:
        st.session_state.chat.append(("user", question))
        st.session_state.chat.append(("assistant", assistant.answer(question, ctx)))

    for role, text in st.session_state.chat:
        with st.chat_message(role):
            st.write(text)
