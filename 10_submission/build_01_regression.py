"""
Builds and executes 10_submission/01_Flight_Price_Regression.ipynb (AlmaBetter ML template).

    <venv python> 10_submission/build_01_regression.py
"""
from common import HERE, Notebook, chart, header, hypothesis, know_your_data

nb = Notebook()

SUMMARY = r"""
**Voyage Analytics** asked for a model that predicts the price of a flight, served in real time and kept healthy by an
MLOps pipeline. This notebook is the modelling part of that system: it explores the data, tests hypotheses, engineers
features, compares three model families against baselines, and saves the chosen model.

**The data.** 271,888 flight legs (135,944 round trips) by 1,340 users between 9 Brazilian cities, September 2019 to
July 2023, sold by three agencies in three cabin classes. The files are complete (no missing values, no duplicates)
and every key joins. The currency is not stated, so prices are in "price units".

**The decisive finding.** Every combination of origin, destination, class and agency has exactly **one** price: the 271,888
rows are just **490 situations** repeated. Price does not depend on the date. That changes how a model must be judged:
on a random split, any flexible model would score R² ≈ 1 by remembering the 490 prices. So the models learn from the
490 combinations (weighted by how many legs were sold at each, so every metric is "per flight leg"), and they are
tested on **combinations they never saw**, the situation that matters in practice when, say, an agency starts
selling a class on a route.

**What drives the price.** Class sets the price per km (about 1.37 economy, 1.90 premium, 2.43 first class); the
agency makes no difference (ANOVA p ≥ 0.88 within every class); direction matters route by route (A→B and B→A differ
by a median of 147 price units, although neither direction is dearer on average: paired t-test p = 0.25); price per km falls with distance.

**Models.** Three models were tuned with group cross-validation (5 folds, whole combinations held out) and compared with
two baselines: the average price, and a "rate card" (class price per km × distance) that a travel agent could apply by
hand. ML Model 1, a linear regression on one-hot cities, class and agency plus distance, cuts the error well below the
rate card. ML Model 2, a **log-linear model** (price = base price of the directed route × class factor × agency factor),
is the most accurate: on the held-out test combinations its error is about 4% of the price (MAPE), against about 22% for
the rate card, with R² ≈ 0.98. ML Model 3, gradient boosting, gains most from tuning (RMSE 65 → 52) but comes second (about 5% error) and is
harder to explain. The log-linear model is also the easiest to explain: first class costs about 1.77 × the economy
price, premium 1.39 ×, and the agency factor is ≈ 1.00.

**From notebook to production.** In the repository the same code runs as a pipeline: MLflow records every candidate and
registers the champion; a Flask API serves it (about 10 ms per request); Docker packages it; Kubernetes runs 2–5 copies
with health checks and autoscaling; Airflow retrains it weekly behind a quality gate; Jenkins tests, builds and deploys
every change. This notebook ends by saving the model and reloading it to predict unseen combinations.

**Limits, stated plainly.** The data are synthetic (every outbound flight is on a Thursday); prices are fixed per
combination, so the model describes this catalogue, not real airline pricing; it cannot price a route it has never
seen (the API refuses such requests rather than guess).
"""

PROBLEM = r"""
Travellers and travel agents need an instant, reliable estimate of what a flight will cost before booking. Voyage
Analytics wants a **regression model that predicts the price of a flight** from its route, cabin class and agency,
accurate enough to quote, explainable to a customer, and ready to be **served in production** (REST API, container,
orchestration, CI/CD, tracking). The model must be judged honestly: in this data every route/class/agency combination
has one fixed price, so the real test is pricing a combination the model has not seen.
"""

header(nb, "Voyage Analytics: Flight Price Prediction (Regression)", "Regression", SUMMARY, PROBLEM)

know_your_data(nb, "flights", r"""
- **flights** (271,888 rows): one row per flight leg: `travelCode` (trip), `userCode`, `from` → `to`, `flightType`,
  `price`, `time` (hours), `distance` (km), `agency`, `date`. **users** (1,340) and **hotels** (40,552) complete the
  picture and are used for context.
- No missing values and no duplicate rows in any table; the data contract (types, allowed values, keys) passes.
- Every trip has exactly two legs (out and back). Section 3 checks what actually decides a price.
""")

# ════════════════════════════════════════════════════════════════════ 2. variables
nb.md("## ***2. Understanding Your Variables***")
nb.code("# Dataset Columns\nflights.columns.tolist()")
nb.code("# Dataset Describe\nflights.describe(include='all').T")
nb.md(r"""
### Variables Description
| Column | Meaning | Notes |
|---|---|---|
| `travelCode` | trip id | 2 legs per trip |
| `userCode` | traveller id | joins `users.code` |
| `from`, `to` | departure and arrival city (state code) | 9 cities; 70 directed routes |
| `flightType` | cabin class | economic < premium < firstClass |
| `price` | **target**: price of the leg | 301.51 – 1,754.17 price units; currency not stated |
| `time` | flight duration (hours) | fixed per route, same information as distance |
| `distance` | km | fixed per route |
| `agency` | seller | CloudFy, FlyingDrops (first class only), Rainbow |
| `date` | flight date (month/day/year) | 26 Sep 2019 – 24 Jul 2023 |
""")
nb.md("### Check Unique Values for each variable.")
nb.code("# Check Unique Values for each variable.\nflights.nunique().to_frame('unique values')")

# ════════════════════════════════════════════════════════════════════ 3. wrangling
nb.md("## 3. ***Data Wrangling***")
nb.md("### Data Wrangling Code")
nb.code(r"""
# Write your code to make your dataset analysis ready.
from voyage import features, regression

KEYS = ["from", "to", "flightType", "agency"]
# 1) Does each (from, to, class, agency) combination have one price?
prices_per_combo = flights.groupby(KEYS, observed=True)["price"].nunique()
print("combinations:", len(prices_per_combo), "| distinct prices per combination:", prices_per_combo.value_counts().to_dict())
# 2) Are time and distance fixed per route?
per_route = flights.groupby(["from", "to"]).agg(times=("time", "nunique"), distances=("distance", "nunique"))
print("max distinct durations / distances per route:", per_route["times"].max(), "/", per_route["distances"].max())
# 3) The modelling table: one row per combination, weighted by legs sold (n)
combos = features.combo_table(flights)
combos["per_km"] = combos["price"] / combos["distance"]
combos["class_rank"] = combos["flightType"].map({"economic": 0, "premium": 1, "firstClass": 2})
print(combos.shape, "| legs covered:", int(combos["n"].sum()))
combos.head()
""")
nb.md(r"""
### What all manipulations have you done and insights you found?
- **No cleaning needed** (no blanks, no duplicates, contract passes).
- **The key insight:** all 490 (from, to, class, agency) combinations have exactly one price, and time and distance are fixed
  per route. The 271,888 rows are 490 situations repeated, so the modelling table is the **490 combinations**, each
  weighted by the number of legs sold (`n`): every metric then counts each flight leg once, exactly as on the full rows.
- Added `per_km` (price per km) and `class_rank` (0/1/2) for the analysis.
""")

# ════════════════════════════════════════════════════════════════════ 4. charts
nb.md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")
nb.md("### Univariate analysis")

chart(nb, 1, "Flight price by class", "Univariate", r"""
fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, sharey=True)
bins = np.linspace(flights["price"].min(), flights["price"].max(), 50)
for ax, cls in zip(axes, CLASS_ORDER):
    s = flights.loc[flights["flightType"] == cls, "price"]
    ax.hist(s, bins=bins, color=CLASS_COLORS[cls], edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(s.median(), color=INK2, linewidth=1, linestyle=":")
    ax.text(s.median(), ax.get_ylim()[1] * 0.8, f" median {s.median():,.0f}", fontsize=8, color=INK2)
    ax.set_title(cls, fontsize=10); ax.set_ylabel("Legs")
fig.suptitle("Flight price by class", x=0.01, ha="left", fontweight="bold", fontsize=12)
axes[-1].set_xlabel("Price per leg (price units)")
save(fig, "nb1_c01_price_by_class")
""", "A histogram shows the whole distribution of the target; one panel per class on a shared axis shows how much the "
     "class alone explains.",
     "Three overlapping bands: median about 675 (economy), 933 (premium), 1,191 (first class). Class moves the price a lot, "
     "but the overlap shows the route matters too.",
     "Yes: a price model must use class and route together. Quoting a single 'economy price' would be off by hundreds on "
     "long routes, which would lose customers (too high) or margin (too low).")

chart(nb, 2, "Legs sold by class and agency", "Univariate (categories)", r"""
counts = pd.crosstab(flights["agency"], flights["flightType"])[CLASS_ORDER]
fig, ax = plt.subplots(figsize=(8, 3.8))
left = np.zeros(len(counts))
for cls in CLASS_ORDER:
    ax.barh(counts.index, counts[cls], left=left, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=1.5)
    left += counts[cls].to_numpy()
for y, total in enumerate(left):
    ax.text(total, y, f" {total:,.0f}", va="center", fontsize=8, color=INK2)
ax.set_title("Legs sold by agency, split by class"); ax.set_xlabel("Flight legs")
ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.08, 1))
save(fig, "nb1_c02_legs_by_agency_class")
print(counts)
""", "Stacked horizontal bars show each agency's volume and its class mix in one view.",
     "CloudFy and Rainbow sell all three classes evenly (~116,500 legs each); **FlyingDrops sells only first class** "
     "(38,758 legs). First class is therefore the most common class overall.",
     "The API must refuse impossible requests (FlyingDrops + economy) instead of inventing a price; marketing can treat "
     "FlyingDrops as a first-class specialist.")

chart(nb, 3, "Route distances", "Univariate", r"""
routes = flights.drop_duplicates(["from", "to"])
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(routes["distance"], bins=15, color=BLUE, edgecolor=SURFACE)
ax.set_title(f"Distance of the {len(routes)} directed routes"); ax.set_xlabel("km"); ax.set_ylabel("Routes")
save(fig, "nb1_c03_route_distance")
print(routes["distance"].describe().round(0).to_dict())
""", "A histogram of the 70 directed routes (not of 271,888 rows) shows the real spread of distances.",
     "Routes range from about 168 km to 938 km (median about 551 km): all are short- to medium-haul domestic flights.",
     "Distance is a key price driver; knowing the range tells us the model is only valid for domestic flights of this "
     "length, an important limit to state to the business.")

chart(nb, 4, "Flight volume over time", "Univariate (time)", r"""
monthly = flights.groupby(flights["date"].dt.to_period("M")).size()
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(monthly.index.to_timestamp(), monthly.values, color=BLUE)
ax.set_title("Flight legs per month"); ax.set_ylabel("Legs")
save(fig, "nb1_c04_monthly_volume")
print("peak", monthly.idxmax(), monthly.max(), "| last", monthly.index[-1], monthly.iloc[-1])
""", "A line chart is the natural form for volume over time.",
     "Volume peaks in late 2019 (11,762 legs in Oct 2019) and falls steadily to 129 legs in Jul 2023. Every outbound flight "
     "is on a Thursday: the data is synthetic.",
     "It prevents a false story: there is no real seasonality to model. A time-based test split would leave very few "
     "test rows, which is one more reason to test on unseen combinations instead.")

nb.md("### Bivariate analysis")
chart(nb, 5, "Price per km by class and agency", "Bivariate (numeric – categorical)", r"""
per_km = combos.groupby(["agency", "flightType"])["per_km"].mean().unstack()[CLASS_ORDER]
fig, ax = plt.subplots(figsize=(9, 3.9))
x = np.arange(len(per_km))
for i, cls in enumerate(CLASS_ORDER):
    vals = per_km[cls].to_numpy()
    ax.bar(x + (i - 1) * 0.26, np.nan_to_num(vals), width=0.24, color=CLASS_COLORS[cls], label=cls)
    for xi, v in zip(x + (i - 1) * 0.26, vals):
        ax.text(xi, 0.04 if np.isnan(v) else v + 0.04, "not sold" if np.isnan(v) else f"{v:.2f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks(x, per_km.index); ax.set_ylabel("Average price per km")
ax.set_title("Price per km: set by class, not by agency")
ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb1_c05_price_per_km")
""", "Price per km removes the effect of distance, so classes and agencies can be compared fairly.",
     "About 1.37 per km in economy, 1.90 premium, 2.43 first class, and almost identical across agencies (e.g. 1.36 vs 1.37).",
     "Agencies don't compete on price in this data, so 'cheapest agency' features add nothing; class is the lever that "
     "matters for revenue.")

chart(nb, 6, "Price vs distance for the 490 combinations", "Bivariate (numeric – numeric)", r"""
fig, ax = plt.subplots(figsize=(9, 4.4))
for cls in CLASS_ORDER:
    d = combos[combos["flightType"] == cls]
    ax.scatter(d["distance"], d["price"], s=22, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=0.6)
ax.set_title("Longer flights cost more, but the same distance can price very differently")
ax.set_xlabel("Distance (km)"); ax.set_ylabel("Price"); ax.legend(title="Class")
save(fig, "nb1_c06_price_vs_distance")
print({c: round(g["price"].corr(g["distance"]), 3) for c, g in combos.groupby("flightType")})
""", "A scatter of the 490 unique combinations shows the relationship without 271,888 overlapping points.",
     "Within each class price rises with distance (correlation about 0.84), but the vertical spread at one distance is "
     "large: the specific cities matter.",
     "A distance-only rule would misprice many routes, so the model needs the cities; this also defines a strong baseline.")

chart(nb, 7, "Same route, opposite directions", "Bivariate (numeric – numeric)", r"""
# Match every combination with its reverse (same class and agency, swapped cities)
rev = combos[KEYS + ["price"]].rename(columns={"from": "to", "to": "from", "price": "b_to_a"})
pair = combos[KEYS + ["price"]].rename(columns={"price": "a_to_b"}).merge(rev, on=KEYS)
pair = pair[pair["from"] < pair["to"]].reset_index(drop=True)   # keep each pair ONCE (A→B and B→A are one pair)
print("route pairs compared:", len(pair))
fig, ax = plt.subplots(figsize=(5.6, 5.4))
for cls in CLASS_ORDER:
    d = pair[pair["flightType"] == cls]
    ax.scatter(d["a_to_b"], d["b_to_a"], s=16, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=0.5)
lim = [pair[["a_to_b", "b_to_a"]].min().min() * 0.95, pair[["a_to_b", "b_to_a"]].max().max() * 1.02]
ax.plot(lim, lim, color=MUTED, linewidth=1, linestyle="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_title("A→B vs B→A"); ax.set_xlabel("Price A → B"); ax.set_ylabel("Price B → A"); ax.legend(title="Class", loc="upper left")
save(fig, "nb1_c07_direction")
print("pairs with equal price:", float(np.isclose(pair["a_to_b"], pair["b_to_a"]).mean()),
      "| median absolute difference:", round(float((pair["a_to_b"] - pair["b_to_a"]).abs().median()), 1))
""", "Plotting each route's price against its reverse shows symmetry at a glance (symmetric = on the dashed line).",
     "No pair is on the line: the two directions differ by a median of about 147 price units.",
     "`from` and `to` must be separate features; an undirected 'route' would misprice half the tickets.")

chart(nb, 8, "Price by departure city", "Bivariate (numeric – categorical)", r"""
order = flights.groupby("from")["price"].median().sort_values().index
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.boxplot([flights.loc[flights["from"] == c, "price"] for c in order], orientation="horizontal", widths=0.6, showfliers=False,
           patch_artist=True, boxprops=dict(facecolor="#cde2fb", color=BLUE), medianprops=dict(color=INK))
ax.set_yticks(range(1, len(order) + 1), [c.split(" (")[0] for c in order])
ax.set_title("Price by departure city (all classes)"); ax.set_xlabel("Price")
save(fig, "nb1_c08_price_by_origin")
""", "Box plots compare the price distribution of each departure city side by side.",
     "Medians are close (about 870–930) except Salvador (about 1,020): no departure city is dramatically cheaper; the mix "
     "of destinations and classes drives most of the spread.",
     "City-level averages are a weak pricing rule; the full route (origin and destination together) is needed.")

chart(nb, 9, "Price by destination city", "Bivariate (numeric – categorical)", r"""
order = flights.groupby("to")["price"].median().sort_values().index
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.boxplot([flights.loc[flights["to"] == c, "price"] for c in order], orientation="horizontal", widths=0.6, showfliers=False,
           patch_artist=True, boxprops=dict(facecolor="#cde2fb", color=BLUE), medianprops=dict(color=INK))
ax.set_yticks(range(1, len(order) + 1), [c.split(" (")[0] for c in order])
ax.set_title("Price by destination city (all classes)"); ax.set_xlabel("Price")
save(fig, "nb1_c09_price_by_destination")
print(flights.groupby("to")["price"].median().round(0).sort_values().to_dict())
""", "The same comparison from the arrival side completes the picture of chart 8.",
     "Destination medians differ far more than origin medians: from about 630 (São Paulo) to about 1,290 (Salvador).",
     "Destination-specific pricing exists; promotions per destination are possible, but the model must still see the full route.")

chart(nb, 10, "Does the month change the price?", "Bivariate (numeric – time)", r"""
f = flights.assign(month=flights["date"].dt.month)
med = f.groupby(["flightType", "month"])["price"].median().unstack().reindex(CLASS_ORDER)
fig, ax = plt.subplots(figsize=(9, 3.9))
for cls in CLASS_ORDER:
    ax.plot(med.columns, med.loc[cls], marker="o", markersize=4, color=CLASS_COLORS[cls], label=cls)
ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("Median price")
ax.set_title("Median price by month: flat for every class"); ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb1_c10_price_by_month")
print("range of monthly medians:", (med.max(axis=1) - med.min(axis=1)).round(1).to_dict())
""", "A line per class across months is the simplest test of seasonality.",
     "The monthly medians move by at most about 29 price units (on prices of 700–1,200): prices don't depend on the date.",
     "Date features would add nothing (and could add noise); the model ignores the date. Real-world pricing would need "
     "seasonal data, a limitation to state.")

nb.md("### Multivariate analysis")
chart(nb, 11, "Economy price for every route (CloudFy)", "Multivariate (origin × destination × price)", r"""
grid = combos[(combos["flightType"] == "economic") & (combos["agency"] == "CloudFy")].pivot(index="from", columns="to", values="price")
cities = sorted(set(grid.index) | set(grid.columns)); grid = grid.reindex(index=cities, columns=cities)
fig, ax = plt.subplots(figsize=(8.4, 6.4))
im = ax.imshow(grid.to_numpy(dtype=float), cmap=SEQ_BLUE); ax.grid(False)
short = [c.split(" (")[0] for c in cities]
ax.set_xticks(range(len(cities)), short, rotation=40, ha="right"); ax.set_yticks(range(len(cities)), short)
vals = grid.to_numpy(dtype=float)
for i in range(len(cities)):
    for j in range(len(cities)):
        if not np.isnan(vals[i, j]):
            ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if vals[i, j] > np.nanpercentile(vals, 60) else INK)
ax.set_title("Economy price from row city to column city"); ax.set_xlabel("To"); ax.set_ylabel("From")
fig.colorbar(im, ax=ax, shrink=0.8, label="Price")
save(fig, "nb1_c11_route_matrix")
""", "A heatmap shows a whole table of routes at once; fixing class and agency makes each cell one price.",
     "The matrix is not symmetric, and Rio de Janeiro ↔ Salvador is empty: neither city is ever a trip origin, so no trip "
     "connects them (70 of 72 directed routes exist).",
     "The API can only quote routes that exist and must refuse the rest rather than guess.")

chart(nb, 12, "How much more is first class, route by route?", "Multivariate (route × agency × class)", r"""
wide = combos.pivot_table(index=["from", "to", "agency"], columns="flightType", values="price")
ratios = pd.DataFrame({"premium / economy": wide["premium"] / wide["economic"],
                       "first / economy": wide["firstClass"] / wide["economic"]}).dropna()
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.hist(ratios["premium / economy"], bins=25, color=CLASS_COLORS["premium"], alpha=0.9, label="premium / economy")
ax.hist(ratios["first / economy"], bins=25, color=CLASS_COLORS["firstClass"], alpha=0.9, label="first / economy")
ax.set_title("Class multiplier on each route and agency"); ax.set_xlabel("Price ratio"); ax.set_ylabel("Route-agency pairs")
ax.legend()
save(fig, "nb1_c12_class_multiplier")
print(ratios.describe().round(2))
""", "If prices were built as route price × class factor, these ratios would be a single number; their spread tests that.",
     "First class costs about 1.78 × economy (range 1.45–2.22), premium about 1.40 ×. Mostly multiplicative, with route-"
     "specific variation.",
     "It suggests a model that multiplies a route base price by class and agency factors: the log-linear model of section 7, "
     "which turns out to be the most accurate and the easiest to explain.")

chart(nb, 13, "Price per km falls with distance", "Multivariate (distance × class × price per km)", r"""
fig, ax = plt.subplots(figsize=(9, 4.2))
for cls in CLASS_ORDER:
    d = combos[combos["flightType"] == cls]
    ax.scatter(d["distance"], d["per_km"], s=18, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=0.5)
ax.set_title("Short flights cost more per km"); ax.set_xlabel("Distance (km)"); ax.set_ylabel("Price per km")
ax.legend(title="Class")
save(fig, "nb1_c13_per_km_vs_distance")
print({c: round(g["per_km"].corr(g["distance"]), 3) for c, g in combos.groupby("flightType")})
""", "Plotting price per km against distance shows whether the per-km rate is constant.",
     "It is not: price per km falls with distance (correlation about −0.75 in every class), as if each flight had a fixed "
     "cost plus a per-km part.",
     "A single 'rate card' (price per km × distance) is structurally wrong; models that learn route-specific prices do better.")

chart(nb, 14, "Correlation Heatmap", "Multivariate", r"""
num = combos[["price", "distance", "class_rank", "per_km", "n"]].rename(columns={"n": "legs_sold"})
corr = num.corr()
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(corr.to_numpy(), cmap=DIV_RED_BLUE, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right"); ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else INK)
ax.set_title("Correlations (490 combinations)"); fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "nb1_c14_correlation")
""", "A correlation heatmap summarises every pair of numeric variables (blue positive, red negative, grey none).",
     "Price relates to distance and class; price per km relates negatively to distance; legs sold is unrelated to price "
     "(demand doesn't respond to price here).",
     "Distance and class are the numeric drivers to keep; demand-based pricing is not supported by this data.")

chart(nb, 15, "Pair Plot", "Multivariate", r"""
g = sns.pairplot(combos[["price", "distance", "per_km", "flightType"]], hue="flightType", hue_order=CLASS_ORDER,
                 palette=CLASS_COLORS, plot_kws=dict(s=14, edgecolor=SURFACE, linewidth=0.4), height=2.4)
sns.move_legend(g, "lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, title=None)   # legend above the grid, not over a panel
g.figure.suptitle("Pair plot of the 490 combinations", x=0.01, y=1.07, ha="left", fontweight="bold")
save(g.figure, "nb1_c15_pairplot")
""", "A pair plot shows every pairwise relationship and each variable's distribution, split by class.",
     "Classes separate clearly in price and price per km, overlap completely in distance (every class flies every route); "
     "the curved price-per-km pattern confirms chart 13.",
     "Class is the strongest single driver and distance the second; both go into every model.")

# ════════════════════════════════════════════════════════════════════ 5. hypotheses
nb.md("## ***5. Hypothesis Testing***")
nb.md("### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three "
      "questions, perform hypothesis testing to obtain final conclusion about the statements through your code and "
      "statistical testing.")
nb.md("1. Price per km differs between classes (chart 5).\n2. Within a class, the agency does not change the price per km "
      "(chart 5).\n3. On average, A→B and B→A cost the same, even though individual routes differ (chart 7).")
hypothesis(nb, 1, "**H0:** the median price per km is the same in all three classes. **H1:** at least one class differs.", r"""
groups = [g["per_km"].to_numpy() for _, g in combos.groupby("flightType")]
h, p = stats.kruskal(*groups)
print(f"Kruskal-Wallis H = {h:.1f}, p = {p:.2e}")
""", "Kruskal-Wallis H test.",
    "It compares three or more independent groups without assuming normal distributions (prices per km are skewed). "
    "**Result:** p ≈ 2e-45, far below 0.05: we reject H0; class strongly changes the price per km.")
hypothesis(nb, 2, "**H0:** within each class, the mean price per km is the same for every agency. **H1:** it differs between agencies.", r"""
for cls, g in combos.groupby("flightType"):
    if g["agency"].nunique() > 1:
        f_stat, p = stats.f_oneway(*[x["per_km"].to_numpy() for _, x in g.groupby("agency")])
        print(f"{cls:<11} one-way ANOVA F = {f_stat:.3f}, p = {p:.3f}")
""", "One-way ANOVA within each class (FlyingDrops sells only first class).",
    "It compares group means and is robust for groups of similar size (each agency sells the same routes). "
    "**Result:** p ≈ 0.88–1.00 in every class: we cannot reject H0; agencies charge the same per km.")
hypothesis(nb, 3, "**H0:** the mean price difference between A→B and B→A is zero. **H1:** it is not zero.", r"""
t, p = stats.ttest_rel(pair["a_to_b"], pair["b_to_a"])
diff = pair["a_to_b"] - pair["b_to_a"]
print(f"paired t-test t = {t:.3f}, p = {p:.3f} | mean difference {diff.mean():.2f} | median |difference| {diff.abs().median():.1f}")
""", "Paired t-test (each route compared with its own reverse).",
    "The two prices belong to the same route (each of the 245 pairs counted once), so a paired test is the right one. "
    "**Result:** p = 0.25, mean difference about −20: we cannot reject H0; no direction is systematically dearer. Yet the "
    "typical pair differs by about 147 price units. An average can hide large individual differences, which is why "
    "the model treats `from` and `to` separately.")

# ════════════════════════════════════════════════════════════════════ 6. feature engineering
nb.md("## ***6. Feature Engineering & Data Pre-processing***")
nb.md("### 1. Handling Missing Values")
nb.code("# Handling Missing Values & Missing Value Imputation\nprint('missing values in flights:', int(flights.isna().sum().sum()))")
nb.md("#### What all missing value imputation techniques have you used and why did you use those techniques?\n"
      "None were needed: the data has no missing values (checked by the data contract). The API also rejects requests "
      "with missing fields instead of imputing them.")
nb.md("### 2. Handling Outliers")
nb.code(r"""
# Handling Outliers & Outlier treatments
q1, q3 = combos["price"].quantile([0.25, 0.75]); iqr = q3 - q1
outliers = combos[(combos["price"] < q1 - 1.5 * iqr) | (combos["price"] > q3 + 1.5 * iqr)]
print("combinations outside 1.5 × IQR:", len(outliers))
""")
nb.md("##### What all outlier treatment techniques have you used and why did you use those techniques?\n"
      "Checked with the 1.5 × IQR rule: no combination is an outlier, and every price is a genuine catalogue price. "
      "Nothing was removed: dropping real prices would make the model wrong exactly where it is needed.")
nb.md("### 3. Categorical Encoding")
nb.code(r"""
# Encode your categorical columns: one-hot encoding (inside the model pipelines, fitted on training folds only)
from sklearn.preprocessing import OneHotEncoder
enc = OneHotEncoder(handle_unknown="ignore").fit(features.prepare(combos)[["from", "to", "flightType", "agency"]])
print({name: len(cats) for name, cats in zip(["from", "to", "flightType", "agency"], enc.categories_)})
""")
nb.md("#### What all categorical encoding techniques have you used & why did you use those techniques?\n"
      "**One-hot encoding**: cities, classes and agencies have no natural numeric order, so each value becomes its own 0/1 "
      "column. It lives inside each scikit-learn pipeline, so it is fitted on training data only (no leakage), and "
      "`handle_unknown='ignore'` keeps the API from crashing on a value never seen in training.")
nb.md("### 4. Textual Data Preprocessing\n(It's mandatory for textual dataset i.e., NLP, Sentiment Analysis, Text Clustering etc.)\n\n"
      "Not applicable: this dataset has no free text (city, class and agency are fixed categories). Text preprocessing is "
      "used in the classification notebook, where the first name is read letter by letter.")
nb.md("### 4. Feature Manipulation & Selection")
nb.md("#### 1. Feature Manipulation")
nb.code(r"""
# Manipulate Features to minimize feature correlation and create new features
X_all = features.prepare(combos)          # the SAME function the API uses: no training/serving skew
print(X_all.columns.tolist()); X_all.head(3)
""")
nb.md("`route` = `from` + ' > ' + `to` (the directed route as one category) is the new feature; it lets a model learn a "
      "base price per direction, which chart 7 showed is needed.")
nb.md("#### 2. Feature Selection")
nb.code(r"""
# Select your features wisely to avoid overfitting
route_rows = flights.drop_duplicates(["from", "to"])
print("time vs distance correlation (70 routes):", round(route_rows["time"].corr(route_rows["distance"]), 4))
SELECTED = features.FEATURES
print("selected:", SELECTED)
""")
nb.md("##### What all feature selection methods have you used  and why?\nCorrelation analysis and domain checks: `time` is "
      "perfectly correlated with `distance` (r = 1.00), so only distance is kept; `date` has no effect on price "
      "(chart 10, hypothesis checks), so it is dropped; identifiers (`travelCode`, `userCode`) carry no price "
      "information and would only let a model memorise.\n\n##### Which all features you found important and why?\n"
      "Class (sets price per km), the directed route (base price per direction), and distance (for routes or combinations "
      "not seen together). Agency is kept for completeness, but its effect is ≈ 0 (hypothesis 2).")
nb.md("### 5. Data Transformation")
nb.md("#### Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?\n"
      "Yes, for ML Model 2: the **log of price**. Chart 12 shows prices are close to multiplicative (route × class × agency); "
      "the log turns multiplications into additions, which a linear model fits directly. Predictions are converted back "
      "with exp. Tree models (Model 3) don't need it.")
nb.code("# Transform Your data\nprint('price skew:', round(combos['price'].skew(), 3), '| log(price) skew:', round(np.log(combos['price']).skew(), 3))")
nb.md("### 6. Data Scaling")
nb.code("# Scaling your data\n# Not needed: one-hot columns are 0/1; distance enters only the linear and tree models, which are not distance-based learners.")
nb.md("##### Which method have you used to scale you data and why?\nNo scaling: none of the models is distance-based (like "
      "k-NN or SVM) and Ridge's penalty acts mainly on the one-hot columns, which are already on the same 0/1 scale.")
nb.md("### 7. Dimesionality Reduction")
nb.md("##### Do you think that dimensionality reduction is needed? Explain Why?\nNo: there are only 5 inputs (about 100 "
      "one-hot columns) for 490 combinations, and every column has a business meaning we want to keep for explanation.")
nb.code("# DImensionality Reduction (If needed)\n# Not needed (see above).")
nb.md("##### Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)\nNone.")
nb.md("### 8. Data Splitting")
nb.code(r"""
# Split your data to train and test. Choose Splitting ratio wisely.
train, test = regression.train_test_split_combos(combos)        # 80/20 of COMBINATIONS, seed 42
Xtr, ytr, wtr = features.prepare(train), train["price"].to_numpy(), train["n"].to_numpy()
Xte, yte, wte = features.prepare(test), test["price"].to_numpy(), test["n"].to_numpy()
groups_tr = regression.combo_ids(train)
print(f"train {len(train)} combinations ({wtr.sum():,} legs) | test {len(test)} combinations ({wte.sum():,} legs)")
""")
nb.md("##### What data splitting ratio have you used and why?\n**80/20 by combination**: 20% of the 490 combinations are "
      "held out and used once at the end. Splitting rows instead would put the same combination (same price) in both "
      "sets and reward memorising. Inside the 80%, **5-fold GroupKFold** (whole combinations per fold) is used for "
      "model comparison and tuning.")
nb.md("### 9. Handling Imbalanced Dataset")
nb.md("##### Do you think the dataset is imbalanced? Explain Why.\nIt is a regression problem, so class imbalance doesn't "
      "apply. The combinations are sold in different volumes (`n`), which is handled by **weighting each combination by "
      "legs sold**, so the metrics represent every flight leg.")
nb.code("# Handling Imbalanced Dataset (If needed)\nprint(combos['n'].describe().round(0).to_dict())")
nb.md("##### What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)\nSample weights "
      "(`n`) in training and in every metric.")

# ════════════════════════════════════════════════════════════════════ 7. models
nb.md("## ***7. ML Model Implementation***")
nb.code(r"""
# Helpers used by all three models: weighted metrics, group cross-validation, baselines, score chart
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

def cv_score(pipe, X=Xtr, y=ytr, w=wtr, groups=groups_tr):
    '''5-fold GroupKFold (whole combinations held out); metrics weighted by legs sold.'''
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(5).split(X, y, groups):
        oof[te] = clone(pipe).fit(X.iloc[tr], y[tr], model__sample_weight=w[tr]).predict(X.iloc[te])
    return regression.metrics(y, oof, w)

def onehot(cols, numeric=(), dense=False):
    parts = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), list(cols))]
    if numeric:
        parts.append(("num", "passthrough", list(numeric)))
    return ColumnTransformer(parts)

def score_chart(results, title, name):
    '''Evaluation metric score chart: MAE and RMSE per setting (lower is better).'''
    d = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 * len(d) + 1.6))
    for ax, m in zip(axes, ["mae", "rmse"]):
        colors = [AXIS if "baseline" in i else ("#86b6ef" if "default" in i else BLUE) for i in d.index]
        ax.barh(d.index, d[m], color=colors, height=0.6)       # grey = baseline, light blue = default, blue = tuned
        for y, v in enumerate(d[m]):
            ax.text(v, y, f" {v:.1f}", va="center", fontsize=8, color=INK2)
        ax.set_title(m.upper(), fontsize=10); ax.invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    save(fig, name)

from sklearn.dummy import DummyRegressor
baselines = {name: cv_score(Pipeline([("model", est)])) for name, est in
             [("mean price (baseline)", DummyRegressor()),                      # always predicts the average price
              ("rate card (baseline)", regression.RateCardRegressor())]}       # class price per km × distance
pd.DataFrame(baselines).T.round(3)
""")

nb.md("### ML Model - 1")
nb.md("**Linear regression (Ridge)** on one-hot `from`, `to`, `flightType`, `agency` plus `distance`: price = sum of a value "
      "per city, class and agency, plus a value per km. Simple, fast and explainable.")
nb.code(r"""
# ML Model - 1 Implementation
model1 = Pipeline([("prep", onehot(["from", "to", "flightType", "agency"], numeric=["distance"])), ("model", Ridge(alpha=1.0))])
# Fit the Algorithm
m1_default = cv_score(model1)
# Predict on the model (inside cv_score: out-of-fold predictions)
print({k: round(v, 3) for k, v in m1_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, default": m1_default}, "ML Model 1 (linear) vs baselines: cross-validated error", "nb1_m1_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 1 Implementation with hyperparameter optimization techniques (GridSearch over alpha, GroupKFold CV)
grid1 = {a: cv_score(clone(model1).set_params(model__alpha=a)) for a in [0.01, 0.1, 1.0, 10.0]}
best_a1 = min(grid1, key=lambda a: grid1[a]["rmse"])
m1_tuned = grid1[best_a1]
print({a: round(r["rmse"], 2) for a, r in grid1.items()}, "→ best alpha", best_a1)
score_chart({"ML Model 1, default (alpha 1)": m1_default, f"ML Model 1, tuned (alpha {best_a1})": m1_tuned},
            "ML Model 1 before and after tuning", "nb1_m1_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\n**Grid search** over Ridge's `alpha` (0.01, "
      "0.1, 1, 10) with **5-fold GroupKFold**: the grid is small, so trying every value is cheap and exhaustive; grouping "
      "by combination keeps the validation honest. (A manual loop instead of GridSearchCV so the score is weighted by legs sold.)")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nSee the "
      "printed RMSE per alpha: **no improvement**: every alpha from 0.01 to 10 gives RMSE 111.5 (MAPE 11.3%). The model's "
      "limit is its additive form (it adds a value per city instead of learning each route), not its regularisation. It "
      "still beats the rate card by a wide margin (RMSE 261).")

nb.md("### ML Model - 2")
nb.md("**Log-linear route model**: Ridge regression on log(price) with one-hot `route`, `flightType` and `agency`. "
      "In plain words: price = base price of the directed route × class factor × agency factor (chart 12).")
nb.code(r"""
# ML Model - 2 Implementation
model2 = Pipeline([("prep", onehot(["route", "flightType", "agency"])),
                   ("model", TransformedTargetRegressor(regressor=Ridge(alpha=1.0), func=np.log, inverse_func=np.exp))])
m2_default = cv_score(model2)
print({k: round(v, 3) for k, v in m2_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, default": m2_default},
            "ML Model 2 (log-linear) vs Model 1 and baselines", "nb1_m2_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 2 Implementation with hyperparameter optimization techniques (GridSearch over alpha, GroupKFold CV)
grid2 = {a: cv_score(clone(model2).set_params(model__regressor__alpha=a)) for a in [0.001, 0.01, 0.1, 1.0]}
best_a2 = min(grid2, key=lambda a: grid2[a]["rmse"])
m2_tuned = grid2[best_a2]
print({a: round(r["rmse"], 2) for a, r in grid2.items()}, "→ best alpha", best_a2)
score_chart({"ML Model 2, default (alpha 1)": m2_default, f"ML Model 2, tuned (alpha {best_a2})": m2_tuned},
            "ML Model 2 before and after tuning", "nb1_m2_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGrid search over `alpha` with 5-fold "
      "GroupKFold, for the same reasons as Model 1.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nHardly: "
      "RMSE 41.13 → 41.12. The default was already near-optimal; this model's strength is its structure (log scale, one "
      "base price per directed route), not its settings. Even untuned it is the best model so far (MAPE 3.9%).")
nb.md("#### 3. Explain each evaluation metric's indication towards business and the business impact pf the ML model used.\n"
      "- **MAE**: the average size of a quote's error in price units: what a customer would notice on a typical quote.\n"
      "- **RMSE**: punishes big misses more; a few badly wrong quotes damage trust, so this is the metric used to choose.\n"
      "- **R²**: share of price differences explained; useful to compare with baselines, not meaningful alone here.\n"
      "- **MAPE**: average error as a percentage of the price: the easiest number for a manager (\"quotes are about 4% off\").\n\n"
      "Business impact: an estimate within a few percent supports instant quotes and budgeting; the rate card's ~22% error "
      "would make quotes unusable.")

nb.md("### ML Model - 3")
nb.md("**Gradient boosting** (HistGradientBoosting): many small decision trees added one after another, each correcting the "
      "previous ones; it can learn interactions without being told their form.")
nb.code(r"""
# ML Model - 3 Implementation
model3 = Pipeline([("prep", onehot(["from", "to", "route", "flightType", "agency"], numeric=["distance"], dense=True)),
                   ("model", HistGradientBoostingRegressor(random_state=42))])
m3_default = cv_score(model3)
print({k: round(v, 3) for k, v in m3_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, tuned": m2_tuned, "ML Model 3, default": m3_default},
            "ML Model 3 (gradient boosting) vs the others", "nb1_m3_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 3 Implementation with hyperparameter optimization techniques (GridSearch, GroupKFold CV)
grid3 = {}
for lr in [0.05, 0.1]:
    for leaves in [7, 31]:
        grid3[(lr, leaves)] = cv_score(clone(model3).set_params(model__learning_rate=lr, model__max_iter=1000,
                                                                 model__max_leaf_nodes=leaves))
best_g3 = min(grid3, key=lambda k: grid3[k]["rmse"])
m3_tuned = grid3[best_g3]
print({k: round(r["rmse"], 2) for k, r in grid3.items()}, "→ best (learning rate, leaves)", best_g3)
score_chart({"ML Model 3, default": m3_default, f"ML Model 3, tuned {best_g3}": m3_tuned},
            "ML Model 3 before and after tuning", "nb1_m3_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGrid search over learning rate (0.05, 0.1) "
      "× maximum leaves per tree (7, 31) with 1,000 trees and 5-fold GroupKFold: these two settings control how fast and how "
      "finely the model learns; a 2 × 2 grid covers the useful range at a reasonable cost.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nYes, the "
      "only model where tuning clearly helps: RMSE 65.3 → 52.4 (MAPE 6.2% → 5.0%) with a slower learning rate (0.05) and "
      "smaller trees (7 leaves). It still stays behind ML Model 2 (RMSE 41.1) on unseen combinations.")

nb.md("### 1. Which Evaluation metrics did you consider for a positive business impact and why?")
nb.md("**RMSE** to choose models (big misses hurt trust most), reported with **MAE** and **MAPE** for the business "
      "(average quote error in price units and in %). All metrics are weighted by legs sold, so they describe real tickets.")
nb.md("### 2. Which ML model did you choose from the above created models as your final prediction model and why?")
nb.code(r"""
# Final choice: lowest cross-validated RMSE, then ONE evaluation on the untouched test set
cv_table = pd.DataFrame({**baselines, "ML Model 1 (linear, tuned)": m1_tuned, "ML Model 2 (log-linear, tuned)": m2_tuned,
                         "ML Model 3 (gradient boosting, tuned)": m3_tuned}).T
print(cv_table.round(3))
final = clone(model2).set_params(model__regressor__alpha=best_a2).fit(Xtr, ytr, model__sample_weight=wtr)
pred_te = final.predict(Xte)
test_m = regression.metrics(yte, pred_te, wte)
rate = regression.RateCardRegressor().fit(Xtr, ytr, sample_weight=wtr)
print("TEST log-linear:", {k: round(v, 3) for k, v in test_m.items()})
print("TEST rate card :", {k: round(v, 3) for k, v in regression.metrics(yte, rate.predict(Xte), wte).items()})
fig, ax = plt.subplots(figsize=(5.6, 5.4))
for cls in CLASS_ORDER:
    m = (test["flightType"] == cls).to_numpy()
    ax.scatter(yte[m], pred_te[m], s=26, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=0.6)
lim = [min(yte.min(), pred_te.min()) * 0.95, max(yte.max(), pred_te.max()) * 1.03]
ax.plot(lim, lim, color=MUTED, linestyle="--", linewidth=1); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_title("Test set: predicted vs actual"); ax.set_xlabel("Actual price"); ax.set_ylabel("Predicted price"); ax.legend(title="Class")
save(fig, "nb1_final_pred_vs_actual")
""")
nb.md("**ML Model 2, the log-linear route model.** It has the lowest cross-validated RMSE, and on the held-out test "
      "combinations its MAPE is about 4% (printed above) against about 22% for the rate card. It is also the simplest to "
      "explain and the fastest to serve. Gradient boosting comes second (cross-validated MAPE 5.0%) and is harder to explain.")
nb.md("### 3. Explain the model which you have used and the feature importance using any model explainability tool?")
nb.code(r"""
# Explainability: the coefficients of a log-linear model ARE the explanation (exp(coefficient) = price factor)
names = final.named_steps["prep"].get_feature_names_out()
coef = pd.Series(final.named_steps["model"].regressor_.coef_, index=[n.split("__", 1)[1] for n in names])
factors = {}
for prefix, ref in [("flightType_", "economic"), ("agency_", "CloudFy")]:
    s = coef[coef.index.str.startswith(prefix)]; s.index = s.index.str.replace(prefix, "", regex=False)
    factors[prefix.rstrip("_")] = np.exp(s - s[ref])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, key, title in [(axes[0], "flightType", "Class factor (economy = 1)"), (axes[1], "agency", "Agency factor (CloudFy = 1)")]:
    s = factors[key].reindex(CLASS_ORDER) if key == "flightType" else factors[key]
    ax.bar(s.index, s.values, color=[CLASS_COLORS.get(i, BLUE) for i in s.index], width=0.6)
    for x, v in enumerate(s.values):
        ax.text(x, v, f"×{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1); ax.set_title(title, fontsize=11); ax.set_ylim(0, 2.1)
fig.suptitle("What the model learned: price = route base price × class factor × agency factor", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
save(fig, "nb1_final_factors")
route = np.exp(coef[coef.index.str.startswith("route_")]).sort_values()
print("route base factors (relative): cheapest", route.index[0].replace("route_", ""), "| dearest", route.index[-1].replace("route_", ""))
""")
nb.md("The model multiplies a **base price per directed route** by a **class factor** (first class ≈ ×1.77, premium ≈ ×1.39) "
      "and an **agency factor** (≈ ×1.00 for all three: agencies don't change prices). Every prediction can be explained "
      "in one sentence: \"this route's base price, times the first-class factor\". Feature importance: class and route "
      "matter, agency does not.")

# ════════════════════════════════════════════════════════════════════ 8. future work
nb.md("## ***8.*** ***Future Work (Optional)***")
nb.md("### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.")
nb.code(r"""
# Save the File (the final model is refitted on ALL 490 combinations first: more information, same recipe)
import joblib
final_all = clone(final).fit(features.prepare(combos), combos["price"].to_numpy(), model__sample_weight=combos["n"].to_numpy())
MODEL_FILE = ROOT / "data" / "processed" / "flight_price_model.joblib"   # data/processed is not committed to git
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_all, MODEL_FILE)
print("saved", MODEL_FILE.name, f"({MODEL_FILE.stat().st_size / 1024:.0f} KB)")
# (In the deployed system the model is saved with skops, a safer format, and registered in MLflow.)
""")
nb.md("### 2. Again Load the saved model file and try to predict unseen data for a sanity check.")
nb.code(r"""
# Load the File and predict unseen data.
loaded = joblib.load(MODEL_FILE)
unseen = test.head(5)[["from", "to", "flightType", "agency", "distance", "price"]]
unseen = unseen.assign(predicted=loaded.predict(features.prepare(unseen)).round(2))
print("identical to the in-memory model:", np.allclose(loaded.predict(Xte), final_all.predict(Xte)))
unseen
""")
nb.md("### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***")
nb.md(r"""
# **Conclusion**

- **The data decided the method.** Each route/class/agency combination has one fixed price, so the model learns from the 490
  combinations (weighted by legs sold) and is tested on combinations it never saw. A high R² on a random split would have
  proved nothing.
- **What drives the price:** cabin class (price per km 1.37 / 1.90 / 2.43), the directed route, and distance (with a falling
  per-km rate). The agency doesn't matter (ANOVA p ≥ 0.88) and the date doesn't either.
- **The chosen model** is the log-linear route model: about 4% average error on unseen combinations (rate card: about 22%),
  fully explainable (route × class × agency factors).
- **In production** this model is tracked and registered in MLflow, served by a Flask API in Docker, scaled on Kubernetes,
  retrained weekly by Airflow behind a quality gate, and deployed by Jenkins on every commit.
- **Limits:** synthetic data, an unstated currency, no seasonality, and no pricing of routes never seen.
""")
nb.md("### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***")

nb.build_and_run(HERE / "01_Flight_Price_Regression.ipynb")
