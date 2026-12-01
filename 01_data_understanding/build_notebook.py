"""
Builds and executes 01_data_understanding.ipynb (template sections 1-4 for all three datasets).

    <venv python> 01_data_understanding/build_notebook.py

The headings follow AlmaBetter's ML submission template (1. Know Your Data, 2. Understanding Your
Variables, 3. Data Wrangling, 4. Data Visualization), so cells can be reused in the three
submission notebooks in Phase 12. All loading and joining is done by the shared package
src/voyage/data.py, the same code the API, Airflow and the tests use.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
from nbtools import Notebook  # noqa: E402

nb = Notebook()

# ════════════════════════════════════════════════════════════════════ intro
nb.md(r"""
# Part 1: Data Understanding (users, flights, hotels)
**Project:** Voyage Analytics: Integrating MLOps in Travel
**Template sections covered:** 1. Know Your Data · 2. Understanding Your Variables · 3. Data Wrangling ·
4. Data Visualization

### What this notebook does
Before any model, we need to know exactly what the three files contain, how they connect, and which file can
answer which business question. This notebook loads them with the project's shared code (`src/voyage/data.py`),
checks them against a written **data contract**, joins them into one row per trip, and explores them with
14 charts. Every claim below is backed by a number printed in this notebook.

### Why this matters for MLOps
A model in production is only as reliable as the data feeding it. The checks written here (`validate()`) are
not a one-off: the Airflow pipeline runs the **same function** before every retraining, and Jenkins runs the
same tests on every code change.
""")

# ════════════════════════════════════════════════════════════════════ 1. Know your data
nb.md("## ***1. Know Your Data***")
nb.md("### Import Libraries")
nb.code(r"""
# Import Libraries
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", "{:,.2f}".format)
print("pandas", pd.__version__, "| numpy", np.__version__)
""")

nb.md(r"""
### Dataset Loading
The data is AlmaBetter's `travel_capstone.zip` (users, flights, hotels), downloaded and fingerprinted by
`setup/01_get_data.py` (in Colab, the setup cell below runs that script itself).

Loading is done by `voyage.data`, never by ad-hoc `read_csv` calls, so every part of the project reads the data
with the same rules: fixed column types, and dates parsed with the explicit **month/day/year** format
(`09/26/2019`), never guessed.
""")
nb.setup()
nb.style()
nb.code(r"""
# Load Dataset (with the project's shared loader)
from voyage import data

users, flights, hotels = data.load_all(ROOT / "data" / "raw")
TABLES = {"users": users, "flights": flights, "hotels": hotels}
print("Loaded:", {name: df.shape for name, df in TABLES.items()})
""")

nb.md("### Dataset First View")
nb.code(r"""
# Dataset First Look: the first rows of each table
for name, df in TABLES.items():
    print(f"\n── {name} ──")
    print(df.head(3).to_string(index=False))
""")

nb.md("### Dataset Rows & Columns count")
nb.code(r"""
# Dataset Rows & Columns count
for name, df in TABLES.items():
    print(f"{name:<8} {df.shape[0]:>8,} rows × {df.shape[1]} columns")
""")

nb.md("### Dataset Information")
nb.code(r"""
# Dataset Info: column types after loading (text = 'string', dates = 'datetime64')
for name, df in TABLES.items():
    print(f"\n── {name} ──")
    print(df.dtypes.astype(str).to_string())
""")

nb.md("#### Duplicate Values")
nb.code(r"""
# Dataset Duplicate Value Count
for name, df in TABLES.items():
    print(f"{name:<8} exact duplicate rows: {int(df.duplicated().sum())}")
""")

nb.md("#### Missing Values/Null Values")
nb.code(r"""
# Missing Values/Null Values Count
for name, df in TABLES.items():
    print(f"{name:<8} missing values: {int(df.isna().sum().sum())}  {df.isna().sum()[df.isna().sum() > 0].to_dict()}")
""")
nb.md(r"""
No table has a single missing value or duplicate row, so there is nothing to impute and nothing to draw in a
missing-value chart. (A chart of all-zero bars would add nothing.)

### What did you know about your dataset?
- **users** (1,340 rows): one row per traveller: id `code`, employer `company`, `name`, `gender`, `age`.
- **flights** (271,888 rows): one row per **flight leg**: who flew (`userCode`), which trip (`travelCode`),
  `from` → `to`, class (`flightType`), `price`, duration (`time`), `distance`, `agency`, `date`.
- **hotels** (40,552 rows): one row per hotel booking: trip, user, hotel `name`, `place`, nights (`days`),
  nightly `price`, `total`, check-in `date`.
- The data is complete (no blanks, no duplicates). Completeness is not correctness, so section 3 checks the
  **meaning** of the values and how the tables join.
""")

# ════════════════════════════════════════════════════════════════════ 2. Understanding variables
nb.md("## ***2. Understanding Your Variables***")
nb.code(r"""
# Dataset Columns
for name, df in TABLES.items():
    print(f"{name:<8} {list(df.columns)}")
""")
nb.code(r"""
# Dataset Describe: numeric columns
for name, df in TABLES.items():
    print(f"\n── {name} ──")
    print(df.describe().T[["mean", "std", "min", "50%", "max"]].to_string())
""")

nb.md(r"""
### Variables Description
| Table | Column | Meaning | Notes from the data |
|---|---|---|---|
| users | `code` | user id | unique, 0–1339; the key other tables use as `userCode` |
| users | `company` | employer | 5 companies |
| users | `name` | full name | **not an id**: 2 full names are shared by different people |
| users | `gender` | label: male / female / none | ~⅓ each; the meaning of "none" is not documented |
| users | `age` | age in years | 21–65 |
| flights | `travelCode` | trip id | every trip has exactly 2 legs (out and back) |
| flights | `from`, `to` | cities (with state code) | 9 cities |
| flights | `flightType` | cabin class | economic < premium < firstClass |
| flights | `price` | ticket price | currency not stated (Brazilian cities; we say "price units") |
| flights | `time`, `distance` | duration (hours), distance (km) | fixed per route |
| flights | `agency` | seller | CloudFy, FlyingDrops, Rainbow |
| hotels | `name`, `place` | hotel and its city | 9 hotels |
| hotels | `days`, `price`, `total` | nights, price per night, total | `total = price × days` |
""")
nb.code(r"""
# Check Unique Values for each variable.
for name, df in TABLES.items():
    print(f"\n── {name} ──")
    for col in df.columns:
        values = df[col].unique()
        sample = ", ".join(map(str, values[:4])) + (" …" if len(values) > 4 else "")
        print(f"  {col:<11} {df[col].nunique():>7,} unique   e.g. {sample}")
""")

# ════════════════════════════════════════════════════════════════════ 3. Data wrangling
nb.md("## ***3. Data Wrangling***")
nb.md(r"""
### 3.1 Check the data contract
`data.validate()` checks column names and types, allowed category values, positive prices, `total = price × days`,
and that every key joins (users ↔ flights ↔ hotels, exactly 2 legs per trip, at most one hotel per trip).
It returns a list of problems; an empty list means the data meets the contract.
""")
nb.code(r"""
# Validate the three tables against the data contract
problems = data.validate(users, flights, hotels)
print("Problems found:", problems if problems else "none: the data meets the contract")
assert not problems
""")

nb.md(r"""
### 3.2 How the three datasets connect
```
 users                      flights (2 rows per trip)               hotels (0 or 1 row per trip)
 ─────                      ─────────────────────────               ────────────────────────────
 code ──────────userCode──▶ userCode                     ┌───────▶ travelCode
 company                    travelCode ──────────────────┘          userCode
 name, gender, age          from → to, flightType, agency           name, place (= trip destination)
                            price, time, distance, date             days, price, total, date (= outbound date)
```
A trip (`travelCode`) is one user flying out and back. Joining hotels to flights **row by row** would count every
hotel twice (two legs). So `data.build_trips()` builds **one row per trip** first.
""")
nb.code(r"""
# Build the trip table: one row per trip (outbound + return leg + hotel if booked)
trips = data.build_trips(flights, hotels)
print(f"{len(trips):,} trips; {trips['has_hotel'].mean():.1%} include a hotel booking")
print("\nExample: trip 0 in full")
print(trips.iloc[0].to_string())
""")
nb.code(r"""
# Facts about the joins (each one is relied on later)
with_hotel = trips[trips["has_hotel"]]
print("Hotel city = trip destination:   ", f"{(with_hotel['hotel_place'] == with_hotel['destination']).mean():.0%}")
print("Hotel check-in = outbound date:  ", f"{(hotels.set_index('travelCode')['date'] == trips.set_index('travelCode').loc[hotels['travelCode'], 'outbound_date']).mean():.0%}")
print("Hotel nights = nights away:      ", f"{(with_hotel['hotel_days'] == with_hotel['nights_away']).mean():.0%}")
print("Trip origins:", trips["origin"].nunique(), "cities |", "destinations:", trips["destination"].nunique(), "cities")
print("Cities that are never a trip origin:", sorted(set(trips["destination"]) - set(trips["origin"])))
print("Outbound routes:", trips.groupby(["origin", "destination"]).ngroups,
      "| directed routes incl. return legs:", flights.groupby(["from", "to"]).ngroups)
""")

nb.md(r"""
### 3.3 What decides a flight price?
This is the most important fact for the regression model, so we test it directly: how many different prices does
each combination of (from, to, class, agency) have?
""")
nb.code(r"""
# How many distinct prices per (from, to, flightType, agency) combination?
KEYS = ["from", "to", "flightType", "agency"]
prices_per_combo = flights.groupby(KEYS)["price"].nunique()
print(f"{len(prices_per_combo)} combinations; distinct prices per combination: "
      f"{prices_per_combo.value_counts().to_dict()}")
print("Distinct prices in the whole file:", flights["price"].nunique())
per_route = flights.groupby(["from", "to"]).agg(times=("time", "nunique"), distances=("distance", "nunique"))
print("Distinct durations / distances per route (max):", per_route["times"].max(), "/", per_route["distances"].max())
print("Correlation time vs distance (per combination):",
      round(flights.drop_duplicates(KEYS)[["time", "distance"]].corr().iloc[0, 1], 4))
print("\nWhich agency sells which class (flight rows):")
print(pd.crosstab(flights["agency"], flights["flightType"])[["economic", "premium", "firstClass"]])
""")
nb.md(r"""
**Result:** every one of the 490 combinations has **exactly one price**; the date plays no part. Duration and
distance are fixed per route and almost perfectly correlated with each other (one restates the other).
FlyingDrops sells only first class.

**What this means for the regression model (Part 2):** the price is a deterministic lookup. A flexible model will
reach R² ≈ 1 on a random split simply by memorising 490 prices, so a high score alone proves little. The honest
tests are: beat simple baselines, and predict combinations the model has **not** seen in training.
""")

nb.md(r"""
### 3.4 Which dataset answers which business question?
| Use case (brief objective) | Main table | Target | Candidate inputs | How it is served |
|---|---|---|---|---|
| Flight price prediction (1–7) | flights | `price` | from, to, flightType, agency, distance, time | Flask REST API → Docker → Kubernetes; Airflow retrains; Jenkins deploys; MLflow tracks |
| Gender classification (8) | users | `gender` | first name (letters), company, age | API endpoint |
| Hotel recommendation (9) | trips + hotels + users | the hotel/destination a user books next | user's past trips and bookings, home city | Streamlit app (calls the API) |

### What all manipulations have you done and insights you found?
- **No cleaning was needed**: no missing values, no duplicates, every key joins (contract check passed).
- **Typed loading**: dates parsed month-first with an explicit format; text columns typed as `string`.
- **Trip table**: one row per trip (`build_trips`), so hotel totals are never double-counted.
- **Insights**: price is a fixed lookup of route, class and agency; trips start from only 7 of the 9 cities;
  the hotel is always in the destination city, for exactly the nights between the two flights.
""")

# ════════════════════════════════════════════════════════════════════ 4. Visualization
nb.md("## ***4. Data Visualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")
nb.md("We follow the **U-B-M** rule: univariate first, then bivariate, then multivariate.")

# ---------------------------------------------------------------- chart 1
nb.md("#### Chart - 1: Flight price distribution by class (univariate)")
nb.code(r"""
# Chart - 1 visualization code
# Small multiples: one panel per class on a shared price axis (overlaid outlines tangle,
# because prices take only 490 distinct values)
fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, sharey=True)
bins = np.linspace(flights["price"].min(), flights["price"].max(), 50)
medians = flights.groupby("flightType")["price"].median()
for ax, cls in zip(axes, CLASS_ORDER):
    ax.hist(flights.loc[flights["flightType"] == cls, "price"], bins=bins,
            color=CLASS_COLORS[cls], edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(medians[cls], color=INK2, linewidth=1, linestyle=":")
    ax.text(medians[cls], ax.get_ylim()[1] * 0.85, f" median {medians[cls]:,.0f}", fontsize=8, color=INK2)
    ax.set_title(cls, fontsize=10)
    ax.set_ylabel("Flight legs")
fig.suptitle("Flight price by class: three overlapping bands", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
axes[-1].set_xlabel("Price per flight leg (price units)")
save(fig, "p3_c01_price_by_class")
print("Median price by class:", medians.reindex(CLASS_ORDER).round(0).to_dict())
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A histogram shows the whole shape of the target variable. One panel per class on a shared price axis shows how
much the class alone explains (overlaid outlines tangled, because prices take only 490 distinct values).
##### 2. What is/are the insight(s) found from the chart?
Prices form three overlapping bands: median **675** (economic), **933** (premium), **1,191** (first class). Class
moves the price a lot, but the bands overlap, so class alone can't set the price: the route must matter too.
##### 3. Will the gained insights help creating a positive business impact?
Yes: the price model must use class *and* route. A customer-facing estimate quoting only "economic ≈ 675" would be
off by hundreds on long routes.
""")

# ---------------------------------------------------------------- chart 2
nb.md("#### Chart - 2: Price per km by class and agency (bivariate)")
nb.code(r"""
# Chart - 2 visualization code
combos = flights.drop_duplicates(KEYS).assign(per_km=lambda d: d["price"] / d["distance"])
per_km = combos.groupby(["agency", "flightType"])["per_km"].mean().unstack()[CLASS_ORDER]
fig, ax = plt.subplots(figsize=(9, 4))
agencies = list(per_km.index)
width = 0.26
for i, cls in enumerate(CLASS_ORDER):
    x = np.arange(len(agencies)) + (i - 1) * width
    vals = per_km[cls].values
    ax.bar(x, np.nan_to_num(vals), width=width - 0.02, color=CLASS_COLORS[cls], label=cls)
    for xi, v in zip(x, vals):
        ax.text(xi, (0 if np.isnan(v) else v) + 0.04, "not sold" if np.isnan(v) else f"{v:.2f}",
                ha="center", fontsize=8, color=INK2)
ax.set_xticks(np.arange(len(agencies)), agencies)
ax.set_title("Price per km: set by class, not by agency")
ax.set_ylabel("Average price per km")
ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "p3_c02_price_per_km")
print(per_km.round(2))
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
Price per km removes the effect of distance, so we can compare sellers and classes fairly. Grouped bars make the
comparison direct.
##### 2. What is/are the insight(s) found from the chart?
Price per km is about **1.37** economic, **1.90** premium, **2.43** first class, and almost identical across agencies
(e.g. 1.36 vs 1.37 for economic). **FlyingDrops sells only first class.**
##### 3. Will the gained insights help creating a positive business impact?
Yes: agencies don't compete on price here, so a "cheapest agency" feature would add nothing. The API must also
reject impossible requests such as FlyingDrops + economic, instead of inventing a price.
""")

# ---------------------------------------------------------------- chart 3
nb.md("#### Chart - 3: Price vs distance for the 490 route/class/agency combinations (bivariate)")
nb.code(r"""
# Chart - 3 visualization code
fig, ax = plt.subplots(figsize=(9, 4.5))
for cls in CLASS_ORDER:
    d = combos[combos["flightType"] == cls]
    ax.scatter(d["distance"], d["price"], s=22, color=CLASS_COLORS[cls], label=cls,
               edgecolor=SURFACE, linewidth=0.6)
ax.set_title("Longer flights cost more, but the same distance can price very differently")
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Price (price units)")
ax.legend(title="Class")
save(fig, "p3_c03_price_vs_distance")
print("Correlation price vs distance within each class:",
      {c: round(g["price"].corr(g["distance"]), 3) for c, g in combos.groupby("flightType")})
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A scatter of the 490 unique combinations (not 271,888 repeated rows) shows the real relationship without
overplotting.
##### 2. What is/are the insight(s) found from the chart?
Within each class, price rises with distance (correlation about **0.84**), but at the same distance prices still
spread widely. Something route-specific (which cities, which direction) adds to the price.
##### 3. Will the gained insights help creating a positive business impact?
Yes: a simple "price per km × distance" rule would be noticeably wrong; the model needs the cities themselves. This
also gives us a strong, explainable **baseline** to beat in Part 2.
""")

# ---------------------------------------------------------------- chart 4
nb.md("#### Chart - 4: Same route, opposite directions (bivariate)")
nb.code(r"""
# Chart - 4 visualization code
fwd = combos.set_index(KEYS)["price"]
rev = fwd.copy()
rev.index = rev.index.set_names(["to", "from", "flightType", "agency"])
rev = rev.reorder_levels(KEYS)
pair = pd.concat([fwd.rename("a_to_b"), rev.rename("b_to_a")], axis=1).dropna().reset_index()
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for cls in CLASS_ORDER:
    d = pair[pair["flightType"] == cls]
    ax.scatter(d["a_to_b"], d["b_to_a"], s=18, color=CLASS_COLORS[cls], label=cls,
               edgecolor=SURFACE, linewidth=0.6)
lim = [pair[["a_to_b", "b_to_a"]].min().min() * 0.95, pair[["a_to_b", "b_to_a"]].max().max() * 1.02]
ax.plot(lim, lim, color=MUTED, linewidth=1, linestyle="--")
ax.text(lim[1], lim[1], " same price", color=MUTED, fontsize=8, va="bottom", ha="right")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_title("A→B and B→A are priced differently")
ax.set_xlabel("Price A → B"); ax.set_ylabel("Price B → A")
ax.legend(title="Class", loc="upper left")
save(fig, "p3_c04_direction")
gap = (pair["a_to_b"] - pair["b_to_a"]).abs() / pair[["a_to_b", "b_to_a"]].mean(axis=1)
print(f"Pairs on the diagonal (same price): {np.isclose(pair['a_to_b'], pair['b_to_a']).mean():.0%}; "
      f"median gap {gap.median():.1%}, largest {gap.max():.1%}")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
Plotting each route's price against its reverse makes symmetry easy to judge: symmetric routes would sit on the
dashed line.
##### 2. What is/are the insight(s) found from the chart?
**No** pair sits on the line: the two directions differ by a median of **16.6%** and up to **84.7%**.
##### 3. Will the gained insights help creating a positive business impact?
Yes: `from` and `to` must be separate features. A model that treated "Recife–Natal" as one undirected route would
misprice half the tickets.
""")

# ---------------------------------------------------------------- chart 5
nb.md("#### Chart - 5: Economy price for every route (multivariate)")
nb.code(r"""
# Chart - 5 visualization code: one class and one agency, so each cell is exactly one price
grid = flights[(flights["flightType"] == "economic") & (flights["agency"] == "CloudFy")] \
    .drop_duplicates(["from", "to"]).pivot(index="from", columns="to", values="price")
cities = sorted(set(grid.index) | set(grid.columns))
grid = grid.reindex(index=cities, columns=cities)
short = [c.split(" (")[0] for c in cities]
fig, ax = plt.subplots(figsize=(8.5, 6.5))
im = ax.imshow(grid.values, cmap=SEQ_BLUE)
ax.set_xticks(range(len(cities)), short, rotation=40, ha="right")
ax.set_yticks(range(len(cities)), short)
ax.grid(False)
for i in range(len(cities)):
    for j in range(len(cities)):
        v = grid.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > np.nanpercentile(grid.values, 60) else INK)
ax.set_title("Economy price (CloudFy) from row city to column city")
ax.set_xlabel("To"); ax.set_ylabel("From")
fig.colorbar(im, ax=ax, shrink=0.8, label="Price")
save(fig, "p3_c05_route_matrix")
print("Routes with a price:", int(grid.notna().sum().sum()), "of", len(cities) * (len(cities) - 1), "possible")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A heatmap shows a whole table of routes at once. Fixing one class and one agency makes each cell a single price.
##### 2. What is/are the insight(s) found from the chart?
The matrix isn't symmetric (A→B ≠ B→A). Besides the diagonal, exactly two cells are empty: **Rio de Janeiro ↔
Salvador**. Neither city is ever a trip origin (they only appear as the start of a *return* leg), so no trip
connects the two. 70 of the 72 possible directed routes exist.
##### 3. Will the gained insights help creating a positive business impact?
Yes: the API can only quote routes that exist in the data. It must refuse unknown routes rather than guess.
""")

# ---------------------------------------------------------------- chart 6
nb.md("#### Chart - 6: Flight volume over time (univariate, time)")
nb.code(r"""
# Chart - 6 visualization code
monthly = flights.groupby(flights["date"].dt.to_period("M")).size()
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(monthly.index.to_timestamp(), monthly.values, color=BLUE)
peak = monthly.idxmax()
ax.annotate(f"peak {monthly.max():,} ({peak})", (peak.to_timestamp(), monthly.max()),
            xytext=(15, -5), textcoords="offset points", fontsize=8, color=INK2)
ax.annotate(f"{monthly.iloc[-1]:,} ({monthly.index[-1]})", (monthly.index[-1].to_timestamp(), monthly.iloc[-1]),
            xytext=(-95, 40), textcoords="offset points", fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
ax.set_title("Flight legs per month: volume shrinks steadily after 2020")
ax.set_ylabel("Flight legs per month")
save(fig, "p3_c06_monthly_volume")
print("Flight legs per year:", flights["date"].dt.year.value_counts().sort_index().to_dict())
print("Weekday of every outbound flight:", trips["outbound_date"].dt.day_name().value_counts().to_dict())
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A line chart is the natural form for change over time.
##### 2. What is/are the insight(s) found from the chart?
Volume peaks at **11,762** legs in Oct 2019 and falls to **129** in Jul 2023 (2020: 112,571 legs; 2023: 6,367).
Every outbound flight is on a **Thursday**: the data is synthetic (generated), and since prices don't depend on the
date (section 3.3), there is no seasonality to model.
##### 3. Will the gained insights help creating a positive business impact?
It prevents a false story: we will **not** claim seasonal pricing. It also matters for testing: a "train on the
past, test on the latest months" split would leave very few test rows.
""")

# ---------------------------------------------------------------- chart 7
nb.md("#### Chart - 7: Trips per user (univariate)")
nb.code(r"""
# Chart - 7 visualization code
per_user = trips.groupby("userCode").size()
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.hist(per_user, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
ax.axvline(per_user.median(), color=INK2, linewidth=1, linestyle=":")
ax.text(per_user.median(), ax.get_ylim()[1] * 0.92, f" median {per_user.median():.0f}", color=INK2, fontsize=8)
ax.set_title("Trips per user: frequent travellers, from 1 to 200 trips each")
ax.set_xlabel("Trips per user"); ax.set_ylabel("Users")
save(fig, "p3_c07_trips_per_user")
print("Trips per user:", per_user.describe()[["min", "25%", "50%", "75%", "max"]].round(0).to_dict())
print("Distinct destinations per user (median):", trips.groupby("userCode")["destination"].nunique().median())
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A histogram shows how activity is spread across users, which decides how much history a recommender has.
##### 2. What is/are the insight(s) found from the chart?
The median user has **100 trips** (range 1–200) and has visited a median of **8 of the 9** destinations.
##### 3. Will the gained insights help creating a positive business impact?
Rich histories help a recommender, but users who have already been almost everywhere make "suggest a new place"
less meaningful. The recommender must predict *where they go next*, and must be compared with simple popularity.
""")

# ---------------------------------------------------------------- chart 8
nb.md("#### Chart - 8: Trips by origin and by destination (univariate)")
nb.code(r"""
# Chart - 8 visualization code: two small panels, one measure each (no dual axis)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, col, title in [(axes[0], "origin", "Trips starting in each city"),
                       (axes[1], "destination", "Trips going to each city")]:
    counts = trips[col].value_counts().reindex(sorted(set(trips["destination"]))).fillna(0).sort_values()
    ax.barh([c.split(" (")[0] for c in counts.index], counts.values, color=BLUE, height=0.7)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8, color=INK2)
    ax.set_title(title)
    ax.set_xlabel("Trips")
save(fig, "p3_c08_origin_destination")
print("Origins:", trips["origin"].value_counts().to_dict())
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
Horizontal bars make city names readable; two panels compare "where people start" with "where they go" on the same
scale without a dual axis.
##### 2. What is/are the insight(s) found from the chart?
Origins are concentrated: **Florianopolis** starts 46,270 trips (34%), while Rio de Janeiro and Salvador start
none. Destinations are much more even (11,047–17,104 trips each).
##### 3. Will the gained insights help creating a positive business impact?
Yes: a user's home city is a strong context for recommendations, and destination demand is broad, so promotions can
target any of the nine cities.
""")

# ---------------------------------------------------------------- chart 9
nb.md("#### Chart - 9: Does a hotel's price affect how often it is booked? (bivariate)")
nb.code(r"""
# Chart - 9 visualization code
rate = trips.groupby("destination")["has_hotel"].mean()
nightly = hotels.groupby("place")["price"].first()
hotel_name = hotels.groupby("place")["name"].first()
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.scatter(nightly[rate.index], rate.values * 100, s=60, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
# Label offsets chosen by hand so the names of nearby points don't overlap
OFFSETS = {"Hotel BD": (-4, 18, "right"), "Hotel BP": (8, -13, "left"), "Hotel K": (8, 8, "left"),
           "Hotel Z": (-8, -14, "right"), "Hotel A": (8, 4, "left"), "Hotel AU": (8, -8, "left")}
ax.set_xlim(40, 400)   # room on the right for the two most expensive hotels' labels
for city in rate.index:
    dx, dy, ha = OFFSETS.get(hotel_name[city], (8, 5, "left"))
    ax.annotate(f"{hotel_name[city]} ({city.split(' (')[0]})", (nightly[city], rate[city] * 100),
                xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2, ha=ha)
ax.set_ylim(25, 35)
ax.set_title("Hotel booking rate is flat (~30%), whatever the nightly price")
ax.set_xlabel("Nightly price of the city's hotel"); ax.set_ylabel("Trips to the city that book the hotel (%)")
save(fig, "p3_c09_hotel_price_vs_rate")
print("Booking rate by destination (%):", (rate * 100).round(1).sort_values().to_dict())
print("Nightly price by hotel:", hotels.groupby("name")["price"].first().sort_values().to_dict())
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A scatter tests a business question directly: are cheaper hotels booked more often? Using the *booking rate* (not
raw counts) removes the effect of how many trips go to each city.
##### 2. What is/are the insight(s) found from the chart?
Nightly prices range from **60** (Hotel BW) to **313** (Hotel A), yet every city's booking rate sits between
**29.4% and 30.3%**. Price has no visible effect on whether a hotel is booked.
##### 3. Will the gained insights help creating a positive business impact?
It warns against a naive "recommend the cheapest hotel" rule. Since each city has exactly one hotel, recommending a
hotel means recommending a **destination**.
""")

# ---------------------------------------------------------------- chart 10
nb.md("#### Chart - 10: Length of stay (univariate)")
nb.code(r"""
# Chart - 10 visualization code
stay = hotels["days"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(stay.index.astype(str), stay.values, color=BLUE, width=0.6)
for x, v in zip(stay.index.astype(str), stay.values):
    ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_title("Hotel stays last 1–4 nights, almost exactly evenly")
ax.set_xlabel("Nights"); ax.set_ylabel("Bookings")
save(fig, "p3_c10_stay_length")
print("Hotel nights = nights between the flights:",
      f"{(with_hotel['hotel_days'] == with_hotel['nights_away']).mean():.0%}")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A bar chart of a small set of whole numbers (1–4 nights).
##### 2. What is/are the insight(s) found from the chart?
Each stay length has about **10,100–10,170** bookings: uniform, another sign of generated data. The stay always
equals the nights between the outbound and return flights (100%).
##### 3. Will the gained insights help creating a positive business impact?
The total hotel cost of a trip is fully known once the flights are booked (nights × nightly price), so the app can
show a complete trip cost (flights + hotel) without another model.
""")

# ---------------------------------------------------------------- chart 11
nb.md("#### Chart - 11: Gender label by company (bivariate)")
nb.code(r"""
# Chart - 11 visualization code
ct = pd.crosstab(users["company"], users["gender"])[GENDER_ORDER]
share = ct.div(ct.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(9, 4))
width = 0.26
for i, g in enumerate(GENDER_ORDER):
    x = np.arange(len(share)) + (i - 1) * width
    ax.bar(x, share[g].values, width=width - 0.02, color=GENDER_COLORS[g], label=g)
ax.set_xticks(np.arange(len(share)), share.index)
ax.axhline(100 / 3, color=MUTED, linewidth=1, linestyle="--")
ax.set_title("Each company has about one third of each gender label")
ax.set_ylabel("Share of the company's users (%)")
ax.legend(title="Gender label", ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
save(fig, "p3_c11_gender_by_company")
chi_p = stats.chi2_contingency(ct)[1]
print(ct)
print(f"Chi-square test of independence: p = {chi_p:.2f}")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
Shares within each company (not raw counts) make companies of different sizes comparable; the dashed line marks a
perfect one-third split.
##### 2. What is/are the insight(s) found from the chart?
Every company is close to one third of each label, and a chi-square test finds no relationship (**p = 0.37**).
##### 3. Will the gained insights help creating a positive business impact?
Company can't predict the gender label, so it would only add noise to the classifier.
""")

# ---------------------------------------------------------------- chart 12
nb.md("#### Chart - 12: Age by gender label (bivariate)")
nb.code(r"""
# Chart - 12 visualization code
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.arange(20, 67, 3)
for g in GENDER_ORDER:
    ax.hist(users.loc[users["gender"] == g, "age"], bins=bins, histtype="step", linewidth=2,
            color=GENDER_COLORS[g], label=g)
ax.set_title("Age has the same spread for every gender label")
ax.set_xlabel("Age"); ax.set_ylabel("Users")
ax.legend(title="Gender label", ncols=3)
save(fig, "p3_c12_age_by_gender")
anova_p = stats.f_oneway(*[d["age"] for _, d in users.groupby("gender")]).pvalue
print("Mean age:", users.groupby("gender")["age"].mean().round(1).to_dict(), f"| ANOVA p = {anova_p:.2f}")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
Overlaid outlines compare the three age distributions directly without stacking.
##### 2. What is/are the insight(s) found from the chart?
The outlines overlap almost completely; mean ages are **43.2 / 42.7 / 42.3** and an ANOVA finds no difference
(**p = 0.62**).
##### 3. Will the gained insights help creating a positive business impact?
Age can't predict the label either. Only one column is left that could: the name.
""")

# ---------------------------------------------------------------- chart 13
nb.md("#### Chart - 13: Which column really predicts the gender label? (memorising vs. predicting)")
nb.code(r"""
# Chart - 13 visualization code
def in_sample(key):
    '''Share of users whose label equals the most common label of their group, counting THEMSELVES.
    This is what a model scores if it memorises: an upper bound, not a real result.'''
    ct = pd.crosstab(pd.Series(key, index=users.index), users["gender"])
    return ct.max(axis=1).sum() / len(users)

def leave_one_out(key):
    '''Honest version: predict each user from the OTHER users in their group (most common label);
    if they are alone in their group (or there is a tie), predict the overall most common label of the others.'''
    key = pd.Series(key, index=users.index)
    counts = pd.crosstab(key, users["gender"])
    overall = users["gender"].value_counts()
    correct = 0
    for k, y in zip(key, users["gender"]):
        c = counts.loc[k].copy(); c[y] -= 1
        if c.max() > 0 and (c == c.max()).sum() == 1:
            pred = c.idxmax()
        else:
            o = overall.copy(); o[y] -= 1
            pred = o.idxmax()
        correct += pred == y
    return correct / len(users)

first_name = users["name"].str.split().str[0]
candidates = {
    "company": users["company"], "age": users["age"],
    "company + age": users["company"] + "_" + users["age"].astype(str),
    "first name": first_name, "full name": users["name"],
}
scores = pd.DataFrame({name: {"in-sample (memorised)": in_sample(k), "leave-one-out (honest)": leave_one_out(k)}
                       for name, k in candidates.items()}).T * 100
baseline = users["gender"].value_counts().max() / len(users) * 100

fig, ax = plt.subplots(figsize=(9, 4.2))
y = np.arange(len(scores))
ax.barh(y + 0.2, scores["in-sample (memorised)"], height=0.38, color=AXIS, label="in-sample (memorised)")
ax.barh(y - 0.2, scores["leave-one-out (honest)"], height=0.38, color=BLUE, label="leave-one-out (honest)")
for yi, (a, b) in enumerate(zip(scores["in-sample (memorised)"], scores["leave-one-out (honest)"])):
    ax.text(a, yi + 0.2, f" {a:.1f}%", va="center", fontsize=8, color=INK2)
    ax.text(b, yi - 0.2, f" {b:.1f}%", va="center", fontsize=8, color=INK)
ax.axvline(baseline, color=INK2, linewidth=1, linestyle="--")
ax.text(baseline, -0.85, f" always guess the most common label: {baseline:.1f}%", fontsize=8, color=INK2)
ax.set_ylim(-1.1, len(scores) - 0.4)
ax.set_yticks(y, scores.index)
ax.set_xlim(0, 110)
ax.set_title("Only the first name carries real signal about the gender label")
ax.set_xlabel("Users whose label is matched (%)")
ax.legend(loc="lower right")
save(fig, "p3_c13_gender_signal")
print(scores.round(1))

mf = users["gender"] != "none"
fn_mf = first_name[mf]
ct2 = pd.crosstab(fn_mf, users.loc[mf, "gender"])
print(f"\nMale/female only, in-sample first-name match: {ct2.max(axis=1).sum() / mf.sum():.1%}")
print(f"'none' users whose first name is also used by male/female users: "
      f"{first_name[~mf].isin(fn_mf).mean():.1%}")
print(f"First names used by only one person: {(first_name.value_counts() == 1).sum()} of {first_name.nunique()}")
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
It shows the most important trap in this dataset side by side: how good a column *looks* when the answer is
memorised (grey) versus how well it *predicts* someone it hasn't seen (blue).
##### 2. What is/are the insight(s) found from the chart?
- Memorising looks impressive: full name 99.9%, first name 80.0%, company + age 52.7%. But on unseen users,
  **age (33.9%), company + age (32.7%) and full name (33.7%)** fall to the 33.7% "always guess" level. Company
  reaches 36.3%, only slightly above it, and the chi-square test (Chart 11, p = 0.37) says a gap that small is
  consistent with chance.
- **First name is the only real signal: 47.4%** on unseen users (vs 33.7%). Among male/female users alone it is far
  stronger, but the "none" label is spread across the same first names (two thirds of "none" users share a first
  name with male/female users), so it can't be predicted.
##### 3. Will the gained insights help creating a positive business impact?
It sets honest expectations before any modelling: a gender classifier on this data can't be highly accurate on
three classes. It also shows **why we never score a model on the data it learned from**. In Part 4 the model will
learn from the letters of first names (most names appear only once), and we will discuss the ethics of inferring
gender from a name.
""")

# ---------------------------------------------------------------- chart 14
nb.md("#### Chart - 14: Correlation Heatmap (numeric flight and trip features)")
nb.code(r"""
# Correlation Heatmap visualization code
num = trips.assign(class_rank=trips["flightType"].map({c: i for i, c in enumerate(CLASS_ORDER)}),
                   time=trips["travelCode"].map(flights.groupby("travelCode")["time"].first()))
cols = ["outbound_price", "return_price", "distance", "time", "class_rank", "nights_away"]
corr = num[cols].corr()
fig, ax = plt.subplots(figsize=(7, 5.8))
im = ax.imshow(corr.values, cmap=mpl.colors.LinearSegmentedColormap.from_list(
    "div", ["#a32d2d", "#e34948", "#f7c1c1", "#f0efec", "#b7d3f6", "#3987e5", "#104281"]), vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right"); ax.set_yticks(range(len(cols)), cols)
ax.grid(False)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.values[i, j]) > 0.6 else INK)
ax.set_title("Correlations between trip features")
fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "p3_c14_correlation")
print(corr.round(2))
""")
nb.md(r"""
##### 1. Why did you pick the specific chart?
A correlation heatmap summarises every pair of numeric features at once (red = negative, blue = positive, grey =
none).
##### 2. What is/are the insight(s) found from the chart?
Distance and time are perfectly correlated (one restates the other). Price relates to distance and to class rank;
nights away relates to nothing (the date and stay length don't affect prices).
##### 3. Will the gained insights help creating a positive business impact?
Feature selection for Part 2: keep distance **or** time (not both, they are the same information), keep class and
cities, leave out dates and stay length.
""")

# ════════════════════════════════════════════════════════════════════ summary
nb.md("## ***Summary of Part 1***")
nb.code(r"""
# Save the key numbers of this part for the docs and later phases
summary = {
    "rows": {name: len(df) for name, df in TABLES.items()},
    "trips": len(trips), "trips_with_hotel": int(trips["has_hotel"].sum()),
    "contract_problems": problems,
    "price_combinations": int(len(prices_per_combo)),
    "price_combinations_with_more_than_one_price": int((prices_per_combo > 1).sum()),
    "median_price_by_class": medians.reindex(CLASS_ORDER).round(2).to_dict(),
    "price_per_km_by_class": combos.groupby("flightType")["per_km"].mean().round(2).to_dict(),
    "direction_gap_median_pct": round(float(gap.median() * 100), 1),
    "origins": int(trips["origin"].nunique()), "destinations": int(trips["destination"].nunique()),
    "hotel_booking_rate_by_destination_pct": (rate * 100).round(1).to_dict(),
    "gender_signal_pct": scores.round(1).to_dict(orient="index"),
    "gender_baseline_pct": round(baseline, 1),
    "company_gender_chi2_p": round(float(chi_p), 3), "age_gender_anova_p": round(float(anova_p), 3),
}
out = ROOT / "01_data_understanding" / "results"
out.mkdir(parents=True, exist_ok=True)
(out / "phase3_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(json.dumps(summary, indent=2, default=str)[:1500])
""")
nb.md(r"""
### What this part found, and what it changes
| Finding | Evidence | Consequence |
|---|---|---|
| The data meets its contract | `validate()` returned no problems; no blanks, no duplicates, all keys join | The same check guards every Airflow run |
| Flight price is a fixed lookup | 490 combinations, each with exactly one price; no date effect | Part 2 must beat baselines and test on **unseen** combinations; R² ≈ 1 alone proves nothing |
| Class and both cities set the price; agency barely matters | price/km ≈ 1.37 / 1.90 / 2.43 by class; directions differ by a median 16.6% | Features: from, to, class, distance (not time too), agency |
| Some requests are impossible | FlyingDrops sells only first class; Rio and Salvador are never origins | The API validates input and refuses impossible combinations |
| Hotel = destination | 9 hotels, one per city; booking rate flat at ~30% whatever the price | The recommender recommends destinations and must beat popularity |
| Only the first name relates to the gender label | Honest leave-one-out: first name 47.4% vs 33.7% baseline; company, age ≈ baseline | Modest classifier accuracy is expected; the "none" label can't be predicted |
| The data is synthetic | every trip starts on a Thursday; uniform stay lengths | We don't claim seasonality or real-world prices |

**Limits stated honestly:** the currency of prices is not given; the meaning of the "none" gender label is not
documented; the data is generated, so models describe this dataset, not real airline pricing.
""")

nb.build_and_run(HERE / "01_data_understanding.ipynb")
