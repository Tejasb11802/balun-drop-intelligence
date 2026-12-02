# Balun Drop Intelligence

Launch planning for the Balun Speedy 01. Drop in the waitlist export and it tells you
which markets to open first, how many pairs of each colorway and size to make, how many
signups are bots, and what each post from Speed is worth in new signups.

Built by Tejas Bhanushali as a working pitch for the Balun team.

## What it does

| Tab | Question it answers |
|---|---|
| Overview | How big is the waitlist, what colorways lead, which platforms drive signups |
| Rollout | Which metros go in Wave 1, 2 and 3, scored on signups per capita, volume, two week growth and distance from the fulfillment center |
| Buy plan | Pairs to make for all 11 colorways across sizes 4 to 14, sized with the newsvendor model so the stock level matches price, cost and markdown value |
| Demand | Daily signup forecast with an 80% range, the lift from a single post, and a what if for a planned post date |
| Bot screen | Isolation Forest plus rules on email shape, disposable domains and subnet bursts, so resellers don't skew the plan |
| Ask | Type a question like "How many Red size 10 should we make?" and get the answer from the live numbers |

## Data

The app ships with a simulated waitlist (about 50k signups, 4 post spikes, 5% bot traffic)
so it runs out of the box. Metro populations are rounded 2023 Census MSA estimates.
Everything else in the sample is simulated.

To use real data, upload a CSV with these columns (see `data/waitlist_template.csv`):

```
signup_ts, email, ip, metro, colorway, size_us_men, source
```

Duplicate emails are dropped and flagged bots are removed before any planning.

## Run it

Needs Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Tests:

```
pytest -q
```

## Project layout

```
app.py              Streamlit app
engine/data.py      sample generator, CSV loading and cleaning
engine/bots.py      bot and reseller screen
engine/rollout.py   market scoring and launch waves
engine/buyplan.py   colorway and size buy plan
engine/forecast.py  signup forecast and post lift
engine/assistant.py question answering over the computed tables
engine/markets.py   metros, colorways, sizes, fulfillment centers
tests/              pytest suite
```

## Contact

Tejas Bhanushali | MS Data Science, Arizona State University
https://www.linkedin.com/in/tejas-bhanushali-6a28aa263/ | github.com/Tejasb11802 | (480) 953-6495
