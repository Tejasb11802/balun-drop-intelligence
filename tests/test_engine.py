import pandas as pd
import pytest

from engine import assistant, bots, buyplan, data, forecast, rollout


@pytest.fixture(scope="module")
def sample():
    df, is_bot = data.generate_sample(seed=11)
    return df, is_bot


@pytest.fixture(scope="module")
def screened(sample):
    return bots.screen(sample[0])


@pytest.fixture(scope="module")
def clean(screened):
    return screened[~screened["flagged"]]


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError):
        data.clean_waitlist(pd.DataFrame({"email": ["a@b.com"]}))


def test_bot_screen_catches_bursts(sample, screened):
    _, is_bot = sample
    flagged = screened["flagged"].to_numpy()
    precision = (flagged & is_bot).sum() / flagged.sum()
    recall = (flagged & is_bot).sum() / is_bot.sum()
    assert precision > 0.9
    assert recall > 0.9


def test_rollout_waves(clean):
    r = rollout.rank_markets(clean, (39.96, -83.0), wave_sizes=(5, 10))
    assert (r["wave"] == "Wave 1").sum() == 5
    assert (r["wave"] == "Wave 2").sum() == 10
    assert r["score"].is_monotonic_decreasing


def test_buy_plan_respects_budget(clean):
    plan, summary = buyplan.build_plan(clean, budget=4000)
    assert plan["make"].sum() == 4000
    assert summary["pairs"] == 4000
    assert 0 < summary["sell_through"] <= 1


def test_higher_margin_means_more_stock(clean):
    _, low = buyplan.build_plan(clean, price=40, unit_cost=30, salvage=5)
    _, high = buyplan.build_plan(clean, price=120, unit_cost=20, salvage=5)
    assert high["pairs"] > low["pairs"]


def test_forecast_and_lift(clean):
    daily = forecast.daily_counts(clean)
    model = forecast.fit(daily, data.DEFAULT_EVENTS)
    start = daily.index[-1] + pd.Timedelta(days=1)
    fc = forecast.predict(model, start, 14)
    assert len(fc) == 14
    assert (fc["low"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["high"]).all()
    assert forecast.post_lift(model, start) > 0


def test_assistant_answers(clean, screened):
    daily = forecast.daily_counts(clean)
    model = forecast.fit(daily, data.DEFAULT_EVENTS)
    start = daily.index[-1] + pd.Timedelta(days=1)
    plan, summ = buyplan.build_plan(clean)
    ctx = {"clean": clean, "rollout": rollout.rank_markets(clean, (39.96, -83.0)),
           "plan": plan, "plan_summary": summ, "bot_summary": bots.summary(screened),
           "forecast": forecast.predict(model, start, 30),
           "lift": forecast.post_lift(model, start)}
    assert "Wave 1" in assistant.answer("Which cities should we launch in first?", ctx)
    assert "Red in size 10" in assistant.answer("How many Red size 10 should we make?", ctx)
    assert "Chicago" in assistant.answer("most popular colorway in chi-town?", ctx)
    assert "automated" in assistant.answer("any bots?", ctx)
    assert "7 days" in assistant.answer("what do signups look like next week", ctx)
    assert "Cincinnati ranks" in assistant.answer("how is cincy doing", ctx)


def test_burst_window_is_in_seconds(sample):
    df, is_bot = sample
    feats = bots.build_features(df)
    assert feats.loc[is_bot, "subnet_burst"].min() >= 8
    assert feats.loc[~is_bot, "subnet_burst"].max() < 8
