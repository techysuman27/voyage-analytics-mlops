"""
Builds and executes 10_submission/03_Hotel_Recommendation.ipynb (AlmaBetter ML template).

    <venv python> 10_submission/build_03_recommendation.py
"""
from common import HERE, Notebook, chart, header, hypothesis, know_your_data

nb = Notebook()

SUMMARY = r"""
Voyage Analytics asked for a **hotel recommendation model** inside a web app that shows travel insights. This notebook
builds and evaluates that recommender, with one rule throughout: a suggestion only has value if it beats what a
traveller would get anyway, so every model is compared with popularity **and** with a random pick.

**The data.** 40,552 hotel bookings by 1,310 travellers (median 30 each) from September 2019 to July 2023, joined to
their trips to know the departure city. There are only **9 hotels, one per city**, each with a fixed nightly price
(60 to 313), so recommending a hotel means recommending a destination. Nobody books a hotel in the city they fly from,
so every ranking chooses among 8 hotels, and a random pick puts the right one in a top 3 with probability 3/8 = 37.5%.

**What the analysis found.** About 30% of trips book a hotel, whatever the destination, class or agency (chi-square
p = 0.76). Price does not drive popularity (Spearman p = 0.77). Travellers do have preferences: a permutation test
shows their bookings are far less random than shuffled data (G = 15,498 against at most 11,654). But the preferences
are weak: most travellers have stayed at 8 of the 9 hotels, their favourite takes only about 20% of their bookings,
and from every departure city each hotel gets between 11% and 14% of the bookings.

**How it was evaluated.** Leave-last-out in time order: each traveller's second-to-last booking is used to choose and
tune models, and the last booking is the test, scored once. Training never sees the booking it predicts. Metrics:
hit@3 (was the booked hotel among the 3 shown?), NDCG@3, MRR, and paired bootstrap intervals for every difference.

**Models.** ML Model 1 ranks hotels by popularity among travellers from the same city. ML Model 2 (the deployed model)
blends the traveller's own booking history with that popularity; tuning picked the traveller's own history alone (w = 1).
ML Model 3 is collaborative filtering by matrix factorisation (truncated SVD); it did best when it kept all 8
dimensions, which simply rebuilds each traveller's own history, so patterns shared between travellers added nothing.

**Result, stated plainly.** On the test bookings Model 2 reaches **hit@3 39.6%**. It beats popularity (+4.1 points,
95% interval +0.7 to +7.6), but its gain over a **random pick is +2.1 points with an interval from −0.5 to +4.7, which
includes zero**. No model here predicts the next trip better than chance. So the model is deployed for what the
evidence supports: a **"your favourites" list**, ranked by the traveller's own stays, within their budget, never their
home city, with a reason for each suggestion ("you stayed here 7 times"). In the MLOps pipeline the automatic quality
gate failed for exactly this reason, and the promotion was a recorded human decision in MLflow, with this limitation
in the model card, the API's answers and the app.

**From notebook to production.** The model is a small set of counts saved as JSON, registered in MLflow, served by the
Flask API (`/api/v1/hotels/recommend`) on Kubernetes, and used by the **Streamlit app**, which turns three suggestions
into a full trip plan: hotel stay plus round-trip flight prices from the price model. This notebook ends by saving the
model, reloading it, and recommending for a known traveller with a budget and for a brand-new traveller.
"""

PROBLEM = r"""
Voyage Analytics wants to **suggest hotels** to travellers planning a trip, inside a web app that also shows insights
and travel costs. The task is to build a recommendation model from past bookings, measure honestly whether its
suggestions match what travellers actually book next (compared with simple baselines, including a random pick), and
deploy it in a way that promises only what the evidence supports.
"""

header(nb, "Voyage Analytics: Hotel Recommendation", "Recommendation (unsupervised / ranking)", SUMMARY, PROBLEM)

know_your_data(nb, "hotels", r"""
- **hotels** (40,552 bookings): `travelCode` (the trip), `userCode`, `name` (hotel), `place` (city), `days` (nights),
  `price` (per night), `total`, `date`. **flights** gives each trip's origin and destination; **users** has 1,340 users.
- No missing values and no duplicates; every booking joins a trip and a user.
- 29.8% of the 135,944 trips include a hotel booking. There are only 9 hotels, exactly one per city.
""")

# ════════════════════════════════════════════════════════════════════ 2. variables
nb.md("## ***2. Understanding Your Variables***")
nb.code("# Dataset Columns\nhotels.columns.tolist()")
nb.code("# Dataset Describe\nhotels.describe(include='all').T")
nb.md(r"""
### Variables Description
| Column | Meaning | Notes |
|---|---|---|
| `travelCode` | trip id | joins `flights.travelCode` (one hotel per trip at most) |
| `userCode` | traveller id | 1,310 of the 1,340 users booked a hotel |
| `name` | hotel | 9 hotels |
| `place` | hotel city | one hotel per city, so hotel = destination |
| `days` | nights booked | 1 – 4 |
| `price` | price per night | fixed per hotel (60.39 – 313.02) |
| `total` | `price` × `days` | checked: always equal |
| `date` | check-in date | same day as the outbound flight |
""")
nb.md("### Check Unique Values for each variable.")
nb.code("# Check Unique Values for each variable.\nhotels.nunique().to_frame('unique values')")

# ════════════════════════════════════════════════════════════════════ 3. wrangling
nb.md("## 3. ***Data Wrangling***")
nb.md("### Data Wrangling Code")
nb.code(r"""
# Write your code to make your dataset analysis ready.
from voyage.recommendation import Recommender, bookings_table, bootstrap_diff, evaluate, holdout, random_expectation

print("one price per hotel:", bool((hotels.groupby("name")["price"].nunique() == 1).all()),
      "| one hotel per city:", bool((hotels.groupby("place")["name"].nunique() == 1).all()),
      "| total = price × days:", bool(np.allclose(hotels["total"], hotels["price"] * hotels["days"])))
# Bookings in time order with the trip's origin (from the flights), one row per booking
b = bookings_table(trips)
catalog = (b.groupby("hotel").agg(city=("hotel_place", "first"), nightly_price=("hotel_price_per_day", "first"),
                                  bookings=("hotel", "size")).reset_index())
catalog["short"] = catalog["hotel"] + " · " + catalog["city"].str.split(" (", regex=False).str[0]
per_user = b.groupby("userCode").agg(bookings=("hotel", "size"), distinct_hotels=("hotel", "nunique"),
                                     avg_nightly_price=("hotel_price_per_day", "mean"), avg_nights=("hotel_days", "mean"))
counts = pd.crosstab(b["userCode"], b["hotel"])
per_user["favourite_share"] = counts.max(axis=1) / counts.sum(axis=1)
print("bookings with origin:", len(b), "| users:", b["userCode"].nunique(),
      "| origin = hotel city:", int((b["origin"] == b["hotel_place"]).sum()))
catalog
""")
nb.md(r"""
### What all manipulations have you done and insights you found?
- Joined each booking to its trip (from the flights) to know **where the traveller flew from**, and ordered bookings in
  time per user (needed for an honest "predict the next booking" test).
- Built a hotel catalogue (city, nightly price, bookings) and a per-user table (bookings, distinct hotels, favourite
  hotel's share, average price paid).
- **Insights:** one fixed price per hotel and one hotel per city, so recommending a hotel means recommending a
  **destination**. Nobody books a hotel in the city they fly from (0 of 40,552), so that hotel is never suggested and
  every ranking chooses among 8 hotels.
""")

# ════════════════════════════════════════════════════════════════════ 4. charts
nb.md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")
nb.md("### Univariate analysis")

chart(nb, 1, "Bookings per hotel", "Univariate", r"""
c = catalog.sort_values("bookings")
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh(c["short"], c["bookings"], color=BLUE, height=0.6)
for y, v in enumerate(c["bookings"]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=8, color=INK2)
ax.set_title("Bookings per hotel"); ax.set_xlabel("Bookings"); ax.set_xlim(0, c["bookings"].max() * 1.15)
save(fig, "nb3_c01_bookings_per_hotel")
""", "A sorted bar chart compares the popularity of the 9 hotels.",
     "Hotel K (Salvador) is the most booked (5,094), Hotel A (Florianópolis) the least (3,330); the rest are within "
     "4,200–5,030. Popularity is fairly even.",
     "With such even popularity, 'show the most popular hotels' cannot be a strong recommendation; personal history "
     "must add the value, if anything does.")

chart(nb, 2, "Nightly price per hotel", "Univariate", r"""
c = catalog.sort_values("nightly_price")
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh(c["short"], c["nightly_price"], color=BLUE, height=0.6)
for y, v in enumerate(c["nightly_price"]):
    ax.text(v, y, f" {v:,.2f}", va="center", fontsize=8, color=INK2)
ax.set_title("Nightly price per hotel (fixed)"); ax.set_xlabel("Price per night"); ax.set_xlim(0, c["nightly_price"].max() * 1.18)
save(fig, "nb3_c02_nightly_price")
""", "A sorted bar chart shows the price range of the catalogue.",
     "From 60.39 (Hotel BW, Campo Grande) to 313.02 (Hotel A, Florianópolis): a five-fold range, each price fixed.",
     "A budget filter is genuinely useful to travellers; the app offers one.")

chart(nb, 3, "Length of stay", "Univariate", r"""
d = hotels["days"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(d.index.astype(str), d.values, color=BLUE, width=0.6)
for x, v in enumerate(d.values):
    ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_title("Nights per booking: evenly 1 to 4"); ax.set_xlabel("Nights"); ax.set_ylabel("Bookings")
save(fig, "nb3_c03_nights")
""", "A bar per value shows the distribution of a small discrete variable.",
     "1, 2, 3 and 4 nights are equally common (about 10,100 each): a synthetic pattern.",
     "Stay length gives no preference signal; the app lets the traveller choose the nights and prices the stay.")

chart(nb, 4, "Bookings per traveller", "Univariate", r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(per_user["bookings"], bins=30, color=BLUE, edgecolor=SURFACE)
ax.axvline(per_user["bookings"].median(), color=INK2, linestyle=":", linewidth=1)
ax.text(per_user["bookings"].median(), ax.get_ylim()[1] * 0.9, f" median {per_user['bookings'].median():.0f}", fontsize=8, color=INK2)
ax.set_title("Hotel bookings per traveller"); ax.set_xlabel("Bookings"); ax.set_ylabel("Travellers")
save(fig, "nb3_c04_bookings_per_user")
print("travellers with at least 3 bookings:", int((per_user["bookings"] >= 3).sum()))
""", "A histogram shows how much history each traveller has.",
     "The median traveller has 30 bookings; almost everyone (1,268 of 1,310) has at least 3.",
     "Rich histories should favour personal recommendations, so if they fail, it is not for lack of data.")

chart(nb, 5, "Hotel bookings over time", "Univariate (time)", r"""
m = b.groupby(b["outbound_date"].dt.to_period("M")).size()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(m.index.to_timestamp(), m.values, color=BLUE)
ax.set_title("Hotel bookings per month"); ax.set_ylabel("Bookings")
save(fig, "nb3_c05_bookings_over_time")
""", "A line chart shows the volume over time.",
     "Same shape as the flights: a peak in 2019–2020 and a steady decline to mid-2023.",
     "The latest bookings are the fewest, which is why the evaluation uses each traveller's own last booking (whatever "
     "its date) rather than a single calendar cut-off.")

nb.md("### Bivariate analysis")
chart(nb, 6, "Share of trips with a hotel, by destination", "Bivariate (categorical – numeric)", r"""
rate = trips.groupby("destination")["has_hotel"].mean().sort_values()
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh([c.split(" (")[0] for c in rate.index], rate.values * 100, color=BLUE, height=0.6)
for y, v in enumerate(rate.values):
    ax.text(v * 100, y, f" {v:.1%}", va="center", fontsize=8, color=INK2)
ax.set_xlim(0, 40); ax.set_title("About 30% of trips book a hotel, whatever the destination"); ax.set_xlabel("Trips with a hotel (%)")
save(fig, "nb3_c06_booking_rate_by_destination")
""", "Comparing booking rates (not counts) removes the effect of how many trips go to each city.",
     "Every destination is between 29.4% and 30.3%.",
     "No destination converts travellers into hotel guests better than another; cross-selling a hotel is equally "
     "promising (or not) everywhere.")

chart(nb, 7, "Nightly price vs bookings", "Bivariate (numeric – numeric)", r"""
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.scatter(catalog["nightly_price"], catalog["bookings"], s=60, color=BLUE, edgecolor=SURFACE)
for r in catalog.itertuples():
    ax.annotate(r.short.split(" · ")[1], (r.nightly_price, r.bookings), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK2)
ax.set_title("A cheaper hotel is not booked more often"); ax.set_xlabel("Price per night"); ax.set_ylabel("Bookings")
ax.set_xlim(40, 360)
save(fig, "nb3_c07_price_vs_bookings")
""", "A labelled scatter of the 9 hotels relates price to demand.",
     "No pattern: the cheapest hotel (Campo Grande, 60) and a dear one (Recife, 313) have similar bookings.",
     "Price does not drive demand here, so discounts would likely not raise bookings; price is used only as a "
     "budget filter in the recommender.")

chart(nb, 8, "How many different hotels does a traveller use?", "Bivariate (traveller × hotel)", r"""
d = per_user["distinct_hotels"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(d.index.astype(str), d.values, color=BLUE, width=0.6)
ax.set_title("Most travellers have stayed at 8 or 9 of the 9 hotels"); ax.set_xlabel("Distinct hotels used"); ax.set_ylabel("Travellers")
save(fig, "nb3_c08_distinct_hotels")
""", "Counting distinct hotels per traveller shows whether travellers stick to a few places.",
     "The median traveller has stayed at 8 different hotels: almost every hotel.",
     "Recommending only 'new' hotels would leave almost nothing to suggest; repeat stays are normal and a favourites "
     "list is the sensible product.")

chart(nb, 9, "Booking rate by cabin class and agency", "Bivariate (categorical – numeric)", r"""
rate = trips.groupby(["flightType", "agency"])["has_hotel"].mean().unstack()
fig, ax = plt.subplots(figsize=(8.5, 3.6))
x = np.arange(len(rate.columns))
for i, cls in enumerate(CLASS_ORDER):
    vals = rate.loc[cls].reindex(rate.columns).to_numpy() * 100
    ax.bar(x + (i - 1) * 0.26, np.nan_to_num(vals), width=0.24, color=CLASS_COLORS[cls], label=cls)
ax.set_xticks(x, rate.columns); ax.set_ylim(0, 40); ax.set_ylabel("Trips with a hotel (%)")
ax.set_title("Class and agency don't change the hotel booking rate"); ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb3_c09_rate_by_class_agency")
print((rate * 100).round(1))
""", "Grouped bars compare booking rates across two trip attributes at once.",
     "About 30% everywhere (FlyingDrops sells only first class).",
     "First-class travellers are not more likely to book a hotel, so the app shows hotel suggestions to every traveller.")

chart(nb, 10, "Spend per booking by hotel", "Bivariate (numeric – categorical)", r"""
order = catalog.sort_values("nightly_price")["hotel"]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.boxplot([b.loc[b["hotel"] == h, "hotel_total"] for h in order], orientation="horizontal", widths=0.6, showfliers=False,
           patch_artist=True, boxprops=dict(facecolor="#cde2fb", color=BLUE), medianprops=dict(color=INK))
ax.set_yticks(range(1, len(order) + 1), catalog.set_index("hotel").loc[order, "short"])
ax.set_title("Spend per booking = nightly price × 1–4 nights"); ax.set_xlabel("Hotel total")
save(fig, "nb3_c10_spend_by_hotel")
print("hotel revenue share:", (b.groupby("hotel")["hotel_total"].sum() / b["hotel_total"].sum()).round(3).sort_values().to_dict())
""", "Box plots show the spend range per hotel.",
     "Each hotel's spend is its nightly price × 1 to 4 nights, so the dearest hotels earn the most per booking.",
     "Revenue per suggestion differs up to five-fold between hotels; a business could weight suggestions by margin, "
     "but that would serve the company, not the traveller, and should be disclosed.")

nb.md("### Multivariate analysis")
chart(nb, 11, "Where do travellers from each city stay?", "Multivariate (origin × hotel × share)", r"""
share = pd.crosstab(b["origin"], b["hotel_place"], normalize="index")
share = share.reindex(columns=sorted(share.columns))
fig, ax = plt.subplots(figsize=(9, 5))
vals = share.to_numpy(dtype=float, copy=True); vals[vals == 0] = np.nan   # copy: pandas 3 arrays can be read-only
im = ax.imshow(vals * 100, cmap=SEQ_BLUE, vmin=0, vmax=20); ax.grid(False)
ax.set_xticks(range(share.shape[1]), [c.split(" (")[0] for c in share.columns], rotation=35, ha="right")
ax.set_yticks(range(share.shape[0]), [c.split(" (")[0] for c in share.index])
for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        if not np.isnan(vals[i, j]):
            ax.text(j, i, f"{vals[i, j]:.0%}", ha="center", va="center", fontsize=8, color=INK)
ax.set_title("Hotel city chosen by travellers from each origin (row %)"); ax.set_xlabel("Hotel city"); ax.set_ylabel("Flying from")
fig.colorbar(im, ax=ax, shrink=0.8, label="% of the origin's bookings")
save(fig, "nb3_c11_origin_hotel")
""", "A row-normalised heatmap shows each origin city's destination mix at once.",
     "Blank diagonal (no hotel in your own city); every other cell is between 11% and 14%, close to an even 1/8 = 12.5%. Rio de Janeiro and Salvador are never trip origins, so they have no row.",
     "Popularity by departure city is barely better than an even spread, so it cannot make strong suggestions; it is "
     "used only to fill gaps (and for new travellers).")

chart(nb, 12, "How concentrated is each traveller's history?", "Multivariate (bookings × favourite share)", r"""
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.scatter(per_user["bookings"], per_user["favourite_share"], s=10, alpha=0.5, color=BLUE, linewidth=0)
ax.axhline(1 / 8, color=MUTED, linestyle="--", linewidth=1)
ax.text(per_user["bookings"].max(), 1 / 8, "1/8: an even spread", ha="right", va="top", fontsize=8, color=INK2)
ax.set_ylim(0, 1.02); ax.set_title("Share of a traveller's bookings at their favourite hotel")
ax.set_xlabel("Bookings by the traveller"); ax.set_ylabel("Favourite hotel's share")
save(fig, "nb3_c12_favourite_share")
""", "Plotting the favourite hotel's share against history length shows whether travellers have a clear favourite.",
     "With 20+ bookings the favourite holds only about 15–30%, not far above an even 12.5%; high shares occur only for "
     "travellers with few bookings (small numbers).",
     "Preferences exist but are weak; a 'favourites' list is honest, a confident 'your next trip' prediction is not.")

chart(nb, 13, "Is the next hotel one of the traveller's favourites?", "Multivariate (history × next booking)", r"""
train_t, last = holdout(b, 0)                               # each traveller's LAST booking vs everything before it
hist = pd.crosstab(train_t["userCode"], train_t["hotel"])
def history_rank(r):
    '''Rank (1 = most booked) of the next hotel in the traveller's past, among the 8 possible hotels.'''
    h = hist.loc[r.userCode].drop(labels=catalog.loc[catalog["city"] == r.origin, "hotel"], errors="ignore")
    return int((h > h[r.hotel]).sum()) + 1                  # ties count in the traveller's favour
ranks = last.apply(history_rank, axis=1)
d = ranks.value_counts(normalize=True).sort_index().reindex(range(1, 9), fill_value=0)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar(d.index.astype(str), d.values * 100, color=BLUE, width=0.6)
ax.axhline(12.5, color=MUTED, linestyle="--", linewidth=1); ax.text(7.6, 13, "even: 12.5%", fontsize=8, color=INK2, ha="right")
ax.set_title("Rank of the next hotel in the traveller's own history"); ax.set_xlabel("1 = their most-booked hotel")
ax.set_ylabel("Travellers (%)")
save(fig, "nb3_c13_next_hotel_rank")
print("next hotel is in the traveller's top 3:", round(float((ranks <= 3).mean()), 3))
""", "This chart asks the recommender's real question directly: does the past predict the next booking?",
     "The next hotel is a top-ranked favourite somewhat more often than an even spread would give, but the bars are "
     "far from concentrated: history helps only a little. (Ties in the history are counted in the traveller's favour, so "
     "the first bars are slightly flattering.)",
     "It sets the expectation for every model in section 7: modest gains at best over a random pick.")

chart(nb, 14, "Correlation Heatmap", "Multivariate", r"""
num = per_user.join(users.set_index("code")["age"]).join(
    flights.groupby("userCode").agg(flight_legs=("price", "size"),
                                    first_class_share=("flightType", lambda s: float((s == "firstClass").mean()))))
corr = num.corr()
fig, ax = plt.subplots(figsize=(8, 6.6))
im = ax.imshow(corr.to_numpy(), cmap=DIV_RED_BLUE, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right"); ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(corr.iloc[i, j]) > 0.6 else INK)
ax.set_title("Correlations between traveller features"); fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "nb3_c14_correlation")
""", "A correlation heatmap summarises every pair of per-traveller numbers at once.",
     "Bookings, distinct hotels and flight legs move together (more trips → more hotels); favourite share falls as "
     "bookings rise (more trips spread out). Age, class and price paid relate to nothing.",
     "Only activity level structures travellers; there is no price-sensitive or age-based segment to personalise for.")

chart(nb, 15, "Pair Plot", "Multivariate", r"""
g = sns.pairplot(per_user[["bookings", "distinct_hotels", "favourite_share", "avg_nightly_price"]],
                 plot_kws=dict(s=10, alpha=0.5, color=BLUE, linewidth=0), diag_kws=dict(color=BLUE), height=2.2)
g.figure.suptitle("Pair plot of traveller features", x=0.01, y=1.02, ha="left", fontweight="bold")
save(g.figure, "nb3_c15_pairplot")
""", "A pair plot shows every pairwise relationship and each distribution of the traveller features.",
     "Travellers form one continuous cloud; the average price paid is about 200 for almost everyone (they all mix "
     "cheap and dear hotels).",
     "No distinct traveller segments exist to target; recommendations must be per traveller or not at all.")

# ════════════════════════════════════════════════════════════════════ 5. hypotheses
nb.md("## ***5. Hypothesis Testing***")
nb.md("### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three "
      "questions, perform hypothesis testing to obtain final conclusion about the statements through your code and "
      "statistical testing.")
nb.md("1. Travellers have hotel preferences: bookings are not independent of the traveller (charts 12–13).\n"
      "2. A hotel's nightly price is related to how often it is booked (chart 7).\n"
      "3. The share of trips that book a hotel differs between destinations (chart 6).")
hypothesis(nb, 1, "**H0:** the hotel booked is independent of the traveller (any differences are chance). **H1:** "
              "travellers have preferences.", r"""
# G statistic of the traveller × hotel table, compared with 200 tables where hotels are shuffled between bookings
u_idx = b["userCode"].astype("category").cat.codes.to_numpy(); h_idx = b["hotel"].astype("category").cat.codes.to_numpy()
n_u, n_h = u_idx.max() + 1, h_idx.max() + 1
def g_stat(h):
    obs = np.bincount(u_idx * n_h + h, minlength=n_u * n_h).reshape(n_u, n_h).astype(float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    m = obs > 0
    return 2 * float((obs[m] * np.log(obs[m] / exp[m])).sum())
g_obs = g_stat(h_idx)
g_null = np.array([g_stat(RNG.permutation(h_idx)) for _ in range(200)])
p = (1 + (g_null >= g_obs).sum()) / (1 + len(g_null))
print(f"G observed = {g_obs:,.0f} | shuffled: {g_null.min():,.0f} – {g_null.max():,.0f} | permutation p = {p:.4f}")
""", "Permutation test of the G (log-likelihood) statistic.",
    "The traveller × hotel table has 1,310 rows and many small counts, so the usual chi-square approximation is not "
    "reliable; shuffling hotels between bookings builds the 'no preference' distribution from the data itself. "
    "**Result:** the observed G is far above every shuffled value (p = 1/201, the smallest possible with 200 shuffles): "
    "we reject H0. Preferences are real, but charts 12–13 show they are weak.")
hypothesis(nb, 2, "**H0:** nightly price and number of bookings are unrelated. **H1:** they are related.", r"""
rho, p = stats.spearmanr(catalog["nightly_price"], catalog["bookings"])
print(f"Spearman rho = {rho:.3f}, p = {p:.3f} (9 hotels)")
""", "Spearman rank correlation.",
    "With only 9 hotels, a rank correlation is safer than Pearson (no assumption of a straight line or normality). "
    "**Result:** p well above 0.05: we cannot reject H0; price and popularity are unrelated (with 9 points the test "
    "can only detect strong relationships, so this is 'no evidence', not proof of none).")
hypothesis(nb, 3, "**H0:** the share of trips with a hotel is the same for every destination. **H1:** it differs.", r"""
chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(trips["destination"], trips["has_hotel"]))
print(f"chi-square = {chi2:.2f}, dof = {dof}, p = {p:.3f}")
""", "Chi-square test of independence (destination × booked a hotel).",
    "Both variables are categorical and the counts are large (135,944 trips). **Result:** p above 0.05: we cannot reject "
    "H0; the booking rate is the same everywhere (29.4–30.3%).")

# ════════════════════════════════════════════════════════════════════ 6. feature engineering
nb.md("## ***6. Feature Engineering & Data Pre-processing***")
nb.md("### 1. Handling Missing Values")
nb.code("# Handling Missing Values & Missing Value Imputation\nprint('missing values in hotels:', int(hotels.isna().sum().sum()),\n"
        "      '| trips without a hotel (hotel columns empty by design):', int((~trips['has_hotel']).sum()))")
nb.md("#### What all missing value imputation techniques have you used and why did you use those techniques?\nNone. The "
      "hotels table is complete. Trips without a hotel have empty hotel columns because no hotel was booked: that is "
      "information, not missing data, so it is not imputed (the recommender learns only from real bookings).")
nb.md("### 2. Handling Outliers")
nb.code("# Handling Outliers & Outlier treatments\nprint('travellers with fewer than 3 bookings (left out of evaluation only):', int((per_user['bookings'] < 3).sum()))")
nb.md("##### What all outlier treatment techniques have you used and why did you use those techniques?\nPrices and nights "
      "are fixed or bounded, so there are no outlier values. The only unusual cases are travellers with very little "
      "history; they stay in training but are left out of the evaluation (at least 3 bookings are needed to hold out a "
      "validation and a test booking).")
nb.md("### 3. Categorical Encoding")
nb.code(r"""
# Encode your categorical columns: hotels and travellers become row/column positions of a traveller × hotel matrix
hotel_index = {h: i for i, h in enumerate(sorted(b["hotel"].unique()))}
print(hotel_index)
""")
nb.md("#### What all categorical encoding techniques have you used & why did you use those techniques?\n**Index "
      "encoding** of hotels and travellers into the columns and rows of a traveller × hotel count matrix (equivalent to "
      "one-hot encoding each booking and summing per traveller). This is the standard representation for recommenders.")
nb.md("### 4. Textual Data Preprocessing\n(It's mandatory for textual dataset i.e., NLP, Sentiment Analysis, Text Clustering etc.)\n\n"
      "Not applicable: there is no free text (hotel names and cities are fixed identifiers, and there are no reviews).")
nb.md("### 4. Feature Manipulation & Selection")
nb.md("#### 1. Feature Manipulation")
nb.code(r"""
# Manipulate Features to minimize feature correlation and create new features
shares = counts.div(counts.sum(axis=1), axis=0)          # each traveller's booking share per hotel (rows sum to 1)
shares.head(3).round(3)
""")
nb.md("Counts become **shares** per traveller, so a traveller with 60 bookings and one with 10 are on the same scale.")
nb.md("#### 2. Feature Selection")
nb.code("# Select your features wisely to avoid overfitting\nprint('signals used: traveller history (shares), departure-city popularity; filters: departure city, budget')")
nb.md("##### What all feature selection methods have you used  and why?\nSelection by evidence from the analysis: "
      "traveller history (hypothesis 1: real preferences) and departure city (to exclude the home city and fill gaps). "
      "Price, stay length, class, agency, age and date were left out of the ranking because charts 3, 7, 9 and 14 and "
      "hypotheses 2–3 show they don't relate to which hotel is chosen; price is used only as the traveller's budget "
      "filter.\n\n##### Which all features you found important and why?\nThe traveller's own booking shares, then "
      "the departure city.")
nb.md("### 5. Data Transformation")
nb.md("#### Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?\n"
      "Yes: counts → per-traveller shares (above), so heavy and light travellers are comparable, and for Model 3 a "
      "low-rank approximation of the share matrix (below).")
nb.code("# Transform Your data\nprint('share matrix:', shares.shape, '| each row sums to 1:', bool(np.allclose(shares.sum(axis=1), 1)))")
nb.md("### 6. Data Scaling")
nb.code("# Scaling your data\n# Row shares are already on a 0–1 scale; no further scaling is needed.")
nb.md("##### Which method have you used to scale you data and why?\nRow normalisation (shares). Column scaling would "
      "distort popularity, which is real information.")
nb.md("### 7. Dimesionality Reduction")
nb.md("##### Do you think that dimensionality reduction is needed? Explain Why?\nIt is the idea behind **ML Model 3**: "
      "matrix factorisation compresses the traveller × hotel matrix into a few 'taste' dimensions, hoping to find "
      "patterns shared by similar travellers (collaborative filtering).")
nb.code(r"""
# DImensionality Reduction (If needed): how much of the share matrix do k 'taste' dimensions explain?
from sklearn.decomposition import TruncatedSVD
svd_all = TruncatedSVD(n_components=8, random_state=42).fit(shares.to_numpy())
print("explained variance by component:", np.round(svd_all.explained_variance_ratio_, 3))
""")
nb.md("##### Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)\n"
      "**Truncated SVD** (matrix factorisation), the classic collaborative-filtering method for a user × item matrix; "
      "the number of dimensions is tuned in Model 3.")
nb.md("### 8. Data Splitting")
nb.code(r"""
# Split your data to train and test. Choose Splitting ratio wisely.
train_val, target_val = holdout(b, 1)     # validation: each traveller's SECOND-TO-LAST booking, trained on earlier ones
train_test, target_test = holdout(b, 0)   # test: each traveller's LAST booking, trained on everything before it
print(f"validation: {len(target_val)} travellers | test: {len(target_test)} travellers | random top-3 hit rate: {3 / 8:.1%}")
""")
nb.md("##### What data splitting ratio have you used and why?\n**Leave-last-out in time order** instead of a random "
      "percentage: for each traveller with at least 3 bookings, the second-to-last booking is the validation target "
      "(used to choose and tune models) and the last booking is the test target (scored once). Training data always "
      "stops before the booking being predicted, so no model ever sees the future. A random split would let a model "
      "learn from a traveller's later trips to 'predict' earlier ones.")
nb.md("### 9. Handling Imbalanced Dataset")
nb.md("##### Do you think the dataset is imbalanced? Explain Why.\nOnly mildly: hotel popularity ranges from 3,330 to "
      "5,094 bookings (chart 1).")
nb.code("# Handling Imbalanced Dataset (If needed)\nprint((catalog.set_index('hotel')['bookings'] / catalog['bookings'].sum()).round(3).to_dict())")
nb.md("##### What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)\nNo "
      "resampling: popularity is real and the models may use it. Fairness of comparison comes from the baselines "
      "instead: every model is compared with popularity **and** with the exact score of a random pick (3 of 8 = 37.5%).")

# ════════════════════════════════════════════════════════════════════ 7. models
nb.md("## ***7. ML Model Implementation***")
nb.code(r"""
# Helpers shared by all models: candidate scorers, evaluation, score chart
names = Recommender.fit(train_val).names                         # the 9 hotels, in a fixed order
city_of = dict(zip(catalog["hotel"], catalog["city"]))
RANDOM = random_expectation(8)                                   # exact scores of a random ranking of 8 hotels

def exclude_origin(s, origin):
    s = s.copy(); s[[i for i, n in enumerate(names) if city_of[n] == origin]] = -np.inf
    return s

def origin_popularity(train, m=0.0):
    '''ML Model 1: share of bookings per hotel among trips from the same city, shrunk towards overall popularity by m.'''
    overall = train["hotel"].value_counts().reindex(names, fill_value=0).to_numpy(float)
    p_all = overall / overall.sum()
    by_origin = {o: g["hotel"].value_counts().reindex(names, fill_value=0).to_numpy(float) for o, g in train.groupby("origin")}
    def scores(user, origin):
        c = by_origin.get(origin, np.zeros(len(names)))
        return exclude_origin((c + m * p_all) / (c.sum() + m) + 1e-6 * p_all, origin)
    return scores

def personal_blend(train, w=0.5):
    '''ML Model 2: w × the traveller's own booking shares + (1 − w) × origin popularity (the deployed Recommender).'''
    return Recommender.fit(train, weight=w).scores

def svd_model(train, k=3):
    '''ML Model 3: low-rank (k taste dimensions) reconstruction of the traveller × hotel share matrix.'''
    cnt = pd.crosstab(train["userCode"], train["hotel"]).reindex(columns=names, fill_value=0)
    sh = cnt.div(cnt.sum(axis=1), axis=0)
    svd = TruncatedSVD(n_components=k, random_state=42).fit(sh.to_numpy())
    recon = pd.DataFrame(svd.inverse_transform(svd.transform(sh.to_numpy())), index=sh.index, columns=names)
    fallback = origin_popularity(train)
    p_all = cnt.sum().to_numpy(float) / cnt.to_numpy().sum()
    def scores(user, origin):
        if user not in recon.index:
            return fallback(user, origin)
        return exclude_origin(recon.loc[user].to_numpy() + 1e-6 * p_all, origin)
    return scores

def global_popularity(train):
    p = train["hotel"].value_counts().reindex(names, fill_value=0).to_numpy(float)
    return lambda user, origin: exclude_origin(p / p.sum(), origin)

def run(make, split="val", **params):
    train, target = (train_val, target_val) if split == "val" else (train_test, target_test)
    metrics_, ranks_ = evaluate(make(train, **params), target, names)
    return metrics_, ranks_

def score_chart(results, title, name):
    '''Evaluation metric score chart: hit@3 and NDCG@3 (higher is better); dashed line = exact random pick.'''
    d = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 * len(d) + 1.6))
    for ax, m, label in zip(axes, ["hit_at_3", "ndcg_at_3"], ["HIT@3 (next hotel among the 3 shown)", "NDCG@3"]):
        colors = [AXIS if "baseline" in i else ("#86b6ef" if "default" in i else BLUE) for i in d.index]
        ax.barh(d.index, d[m], color=colors, height=0.6)
        ax.axvline(RANDOM[m], color=INK2, linestyle="--", linewidth=1)
        for y, (v, c) in enumerate(zip(d[m], colors)):
            ax.text(v, y, f"{v:.3f} ", va="center", ha="right", fontsize=8, color="white" if c == BLUE else INK)
        ax.set_xlim(0, max(d[m].max(), RANDOM[m]) * 1.15); ax.set_title(label, fontsize=10); ax.invert_yaxis()
    fig.suptitle(title + "  (dashed line: random pick)", x=0.01, ha="left", fontweight="bold", fontsize=12)
    save(fig, name)

KEEP = ["hit_at_1", "hit_at_3", "ndcg_at_3", "mrr", "hotels_shown"]
baselines = {"random pick (baseline, exact)": RANDOM, "global popularity (baseline)": run(global_popularity)[0]}
pd.DataFrame(baselines).T[KEEP].round(3)
""")

nb.md("### ML Model - 1")
nb.md("**Popularity from the departure city**: rank hotels by how often travellers flying from the same city booked "
      "them (never the home city). A simple, non-personal model that also serves new travellers.")
nb.code(r"""
# ML Model - 1 Implementation (fit = count bookings per departure city on the training data; predict = rank)
m1_default, _ = run(origin_popularity, m=0.0)
print({k: round(v, 3) for k, v in m1_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, default": m1_default}, "ML Model 1 (origin popularity), validation", "nb3_m1_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 1 Implementation with hyperparameter optimization techniques (grid search on the validation bookings)
grid1 = {m: run(origin_popularity, m=m)[0] for m in [0, 100, 1000, 10000]}
best_m = max(grid1, key=lambda m: (grid1[m]["hit_at_3"], grid1[m]["ndcg_at_3"]))
m1_tuned = grid1[best_m]
print({m: round(r["hit_at_3"], 4) for m, r in grid1.items()}, "→ best shrinkage m =", best_m)
score_chart({"ML Model 1, default (m = 0)": m1_default, f"ML Model 1, tuned (m = {best_m})": m1_tuned},
            "ML Model 1 before and after tuning", "nb3_m1_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\n**Grid search on a time-based "
      "validation set** (each traveller's second-to-last booking), the recommender equivalent of cross-validation: "
      "k-fold would mix past and future bookings. The parameter `m` shrinks each city's popularity towards overall "
      "popularity (m = 0: city only; large m: overall only).")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nNo: m = 0 (the departure city's own popularity) is already best (hit@3 38.6%). Shrinking towards overall popularity lowers it (36.8% at m = 10,000, close to global popularity's 35.2%). The default was the best setting.")

nb.md("### ML Model - 2")
nb.md("**Personal history blend** (the deployed model): score = w × the traveller's own share of bookings at each "
      "hotel + (1 − w) × popularity from the departure city. w = 1 means 'your favourites'; new travellers automatically "
      "get popularity only (cold start).")
nb.code(r"""
# ML Model - 2 Implementation
m2_default, _ = run(personal_blend, w=0.5)
print({k: round(v, 3) for k, v in m2_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, default": m2_default},
            "ML Model 2 (personal blend) vs Model 1 and baselines, validation", "nb3_m2_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 2 Implementation with hyperparameter optimization techniques (grid search on the validation bookings)
grid2 = {w: run(personal_blend, w=w)[0] for w in [0.3, 0.5, 0.7, 1.0]}
best_w = max(grid2, key=lambda w: (grid2[w]["hit_at_3"], grid2[w]["ndcg_at_3"]))
m2_tuned = grid2[best_w]
print({w: round(r["hit_at_3"], 4) for w, r in grid2.items()}, "→ best weight w =", best_w)
score_chart({"ML Model 2, default (w = 0.5)": m2_default, f"ML Model 2, tuned (w = {best_w})": m2_tuned},
            "ML Model 2 before and after tuning", "nb3_m2_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGrid search over the weight w (0.3, "
      "0.5, 0.7, 1.0) on the same time-based validation bookings.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nSlightly: hit@3 37.5% (w = 0.5) → 37.9% (w = 1.0, the traveller's own history only). More weight on personal history is better, but every setting is within half a point of the random pick (37.5%).")
nb.md("#### 3. Explain each evaluation metric's indication towards business and the business impact pf the ML model used.\n"
      "- **Hit@3**: share of travellers whose next booked hotel was among the 3 suggested: the chance a suggestion is "
      "relevant on the app's screen.\n"
      "- **Hit@1**: the top suggestion was the one booked.\n"
      "- **NDCG@3**: like hit@3, but rewards putting the right hotel higher (1st beats 3rd).\n"
      "- **MRR**: average of 1 / (position of the booked hotel): how far down a traveller must look.\n"
      "- **Hotels shown**: how many different hotels ever appear in a top 3: a model that shows only 4 hotels starves "
      "the others of visibility.\n\n"
      "Business impact: a recommender only creates value if it beats what travellers would find anyway. Here every "
      "model is close to the random pick, so the business value of 'predicting the next trip' is small; the honest "
      "value is convenience: quick access to a traveller's favourites within budget, with the full trip cost.")

nb.md("### ML Model - 3")
nb.md("**Matrix factorisation (truncated SVD) collaborative filtering**: the traveller × hotel share matrix is "
      "compressed into k 'taste' dimensions and rebuilt; a traveller's rebuilt row borrows patterns from similar "
      "travellers, so a hotel they never booked can still score well.")
nb.code(r"""
# ML Model - 3 Implementation
m3_default, _ = run(svd_model, k=3)
print({k: round(v, 3) for k, v in m3_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, tuned": m2_tuned, "ML Model 3, default": m3_default},
            "ML Model 3 (SVD collaborative filtering) vs the others, validation", "nb3_m3_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 3 Implementation with hyperparameter optimization techniques (grid search on the validation bookings)
grid3 = {k: run(svd_model, k=k)[0] for k in [1, 2, 3, 5, 8]}
best_k = max(grid3, key=lambda k: (grid3[k]["hit_at_3"], grid3[k]["ndcg_at_3"]))
m3_tuned = grid3[best_k]
print({k: round(r["hit_at_3"], 4) for k, r in grid3.items()}, "→ best number of dimensions k =", best_k)
score_chart({"ML Model 3, default (k = 3)": m3_default, f"ML Model 3, tuned (k = {best_k})": m3_tuned},
            "ML Model 3 before and after tuning", "nb3_m3_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGrid search over the number of taste "
      "dimensions k (1, 2, 3, 5, 8; k = 8 rebuilds the matrix almost exactly) on the time-based validation bookings.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nOn paper, yes: hit@3 34.7% (k = 3) → 37.9% (k = 8). But k = 8 rebuilds each traveller's history almost exactly, which is Model 2's ranking; every smaller k (fewer shared 'taste' dimensions) was worse. Collaborative patterns shared between travellers add nothing in this data.")

nb.md("### 1. Which Evaluation metrics did you consider for a positive business impact and why?")
nb.md("**Hit@3** to choose (the app shows 3 suggestions), with **NDCG@3** to break ties, always compared with the "
      "**exact random pick** (37.5%), the hardest simple baseline here, and with popularity. A **paired bootstrap** "
      "on the test travellers gives a 95% interval for each difference, so a gain is only claimed if the interval is "
      "above zero.")
nb.md("### 2. Which ML model did you choose from the above created models as your final prediction model and why?")
nb.code(r"""
# Final evaluation: each traveller's LAST booking, scored once, with paired bootstrap intervals
test_models = {"global popularity (baseline)": (global_popularity, {}),
               "ML Model 1 (origin popularity, tuned)": (origin_popularity, {"m": best_m}),
               "ML Model 2 (personal blend, tuned)": (personal_blend, {"w": best_w}),
               "ML Model 3 (SVD, tuned)": (svd_model, {"k": best_k})}
test_res, test_ranks, test_hits = {"random pick (baseline, exact)": RANDOM}, {}, {}
for label, (make, params) in test_models.items():
    m_, r_ = run(make, split="test", **params)
    test_res[label], test_ranks[label] = m_, r_
    test_hits[label] = r_ <= 3
print(pd.DataFrame(test_res).T[KEEP].round(3))
rows = []
for label in list(test_models)[1:]:
    d_r = bootstrap_diff(test_hits[label], 3 / 8)
    d_p = bootstrap_diff(test_hits[label], test_hits["global popularity (baseline)"])
    rows.append({"model": label, "vs random": f"{d_r[0]:+.1%} [{d_r[1]:+.1%}, {d_r[2]:+.1%}]",
                 "vs popularity": f"{d_p[0]:+.1%} [{d_p[1]:+.1%}, {d_p[2]:+.1%}]"})
print(pd.DataFrame(rows).to_string(index=False))

# Hit rate at k = 1..8 for every model: a curve on the random diagonal means 'no better than chance'
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ks = np.arange(1, 9)
ax.plot(ks, ks / 8 * 100, color=MUTED, linestyle="--", linewidth=1, label="random pick")
palette = {"global popularity (baseline)": AXIS, "ML Model 1 (origin popularity, tuned)": "#86b6ef",
           "ML Model 2 (personal blend, tuned)": DARK_BLUE, "ML Model 3 (SVD, tuned)": ORANGE}
for label, r_ in test_ranks.items():
    ax.plot(ks, [(r_ <= k).mean() * 100 for k in ks], marker="o", markersize=3.5, color=palette[label], label=label)
ax.set_xlabel("k (number of hotels shown)"); ax.set_ylabel("Next hotel among the k shown (%)")
ax.set_title("Test set: every model stays close to the random line"); ax.legend(fontsize=8)
save(fig, "nb3_final_hit_at_k")
""")
nb.md("**ML Model 2, the traveller's own history (w = 1), served as 'your favourites'.** It is the best on validation "
      "and test (test hit@3 39.6%, NDCG@3 0.279) and the only model that beats popularity with a 95% interval above zero "
      "(+4.1 points, [+0.7, +7.6]). Against a **random pick** its gain is +2.1 points with an interval of [−0.5, +4.7], "
      "which includes zero, and the hit@k chart shows every model on the random diagonal. So no model here predicts the "
      "next trip, which matches charts 11–13. Honestly, then, the model is deployed as a **ranking of the traveller's "
      "own favourites** (within budget, never the home city, with a reason), not as a prediction. In the MLOps "
      "pipeline the automatic quality gate failed for this reason, and the promotion was a recorded human decision in "
      "MLflow. ML Model 3 (SVD) adds nothing over it, and ML Model 1 is kept as the cold-start fallback for new travellers.")
nb.md("### 3. Explain the model which you have used and the feature importance using any model explainability tool?")
nb.code(r"""
# Explainability: the chosen model's score for one traveller is a readable mix of THEIR history and their city's popularity
final = Recommender.fit(b, weight=best_w)            # refit on all bookings, as deployed
user, origin = 0, "Recife (PE)"
personal = pd.Series(final._share(final.user_counts.get(str(user))),
                     index=[f"{n} · {city_of[n].split(' (')[0]}" for n in final.names])
personal = personal.drop(index=[i for i in personal.index if "Recife" in i]).sort_values()   # never the home city
top3 = personal.index[-3:]
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh(personal.index, personal.values, height=0.6, color=[DARK_BLUE if i in top3 else "#86b6ef" for i in personal.index])
stays = final.user_counts.get(str(user), {})
for y, (label, v) in enumerate(personal.items()):
    ax.text(v, y, f" stayed {stays.get(label.split(' · ')[0], 0)}×", va="center", fontsize=8, color=INK2)
ax.set_xlim(0, personal.max() * 1.3)
ax.set_title(f"Why traveller {user}, flying from Recife, gets these 3 suggestions (dark)")
ax.set_xlabel("Score = traveller's share of past stays (w = 1)")
save(fig, "nb3_final_explain")
pd.DataFrame(final.recommend(user, origin, k=3, nights=3))
""")
nb.md("The chosen model explains itself: with w = 1 a hotel's score **is** the traveller's own share of past stays "
      "there; the departure city removes one hotel (no hotel in your own city), popularity only breaks ties, and new "
      "travellers get popularity from their departure city instead. Traveller 0 flying from Recife gets Hotel K in "
      "Salvador (stayed there 7 times), then Natal and São Paulo (4 times each), and each suggestion carries that reason "
      "in the API and the app. Feature importance: the traveller's own history decides everything; budget and departure "
      "city act as filters.")

# ════════════════════════════════════════════════════════════════════ 8. future work
nb.md("## ***8.*** ***Future Work (Optional)***")
nb.md("### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.")
nb.code(r"""
# Save the File
import joblib
MODEL_FILE = ROOT / "data" / "processed" / "hotel_recommender.joblib"     # data/processed is not committed to git
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final, MODEL_FILE)
print("saved", MODEL_FILE.name, f"({MODEL_FILE.stat().st_size / 1024:.0f} KB)")
# (The deployed model is saved as plain JSON, readable and safe, and registered in MLflow as a "model from code".)
""")
nb.md("### 2. Again Load the saved model file and try to predict unseen data for a sanity check.")
nb.code(r"""
# Load the File and predict unseen data: a known traveller with a budget, and a brand-new traveller (cold start)
loaded = joblib.load(MODEL_FILE)
print("known traveller 0 from Recife, max 250 per night:")
print(pd.DataFrame(loaded.recommend(0, "Recife (PE)", k=3, max_nightly_price=250, nights=2)).to_string(index=False))
print("\nnew traveller (no history) from Sao Paulo:")
print(pd.DataFrame(loaded.recommend("new-user", "Sao Paulo (SP)", k=3, nights=2)).to_string(index=False))
""")
nb.md("### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***")
nb.md(r"""
# **Conclusion**

- **The data decided what can be promised.** 9 hotels, one per city; nobody stays in their own city; each departure
  city spreads its bookings almost evenly (11–14% per hotel); price, class and agency don't change bookings.
- **Preferences are real but weak.** The permutation test proves travellers aren't random (G = 15,498 vs ≤ 11,654), yet
  their next hotel is barely predictable: the best model's hit@3 is 39.6% against 37.5% for a random pick, and the gain
  is not significant (interval −0.5 to +4.7 points).
- **Honest deployment.** The chosen model (the traveller's own history) is served as **"your favourites"**: ranked by
  past stays, within budget, never the home city, with a reason for each suggestion, and not as a prediction of the next
  trip. The failed automatic gate and the human promotion decision are both recorded in MLflow.
- **In production** the model is plain JSON, served by the Flask API on Kubernetes and used by the Streamlit trip
  planner together with the flight price model.
- **To do better:** more context (season, trip purpose, group size), explicit feedback (ratings, clicks), more than one
  hotel per city, and online A/B tests of suggestions.
""")
nb.md("### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***")

nb.build_and_run(HERE / "03_Hotel_Recommendation.ipynb")
