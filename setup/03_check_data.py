"""
Phase 2, step 4: check the raw data BEFORE any modelling.

    <venv python> -I setup/03_check_data.py

Every model later depends on the data being what we think it is. This script checks it and
writes two files:
  setup/results/data_check.txt   the full report (readable)
  setup/results/data_facts.json  the key numbers, for later phases and the docs

Sections
  A. Basics: rows, columns, types, missing values, duplicate rows
  B. Keys and joins: how users, flights and hotels connect (userCode, travelCode)
  C. Dates: format, range, weekdays, volume over time
  D. Flight prices: what decides a price (this shapes the regression model)
  E. Hotels: the catalogue behind the recommender
  F. Users: the gender label and what could predict it (this shapes the classifier)
Each section ends with "→ meaning for the project".
"""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
OUT = REPO / "setup" / "results"
DATE_FORMAT = "%m/%d/%Y"  # the files use US month/day/year, e.g. 09/26/2019

facts: dict = {}
problems: list[str] = []


def ok(cond: bool, msg: str) -> None:
    """Print a ✅ / ⚠️ line and remember failures."""
    print(f"  {'✅' if cond else '⚠️ '} {msg}")
    if not cond:
        problems.append(msg)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def run() -> None:
    users = pd.read_csv(RAW / "users.csv")
    flights = pd.read_csv(RAW / "flights.csv")
    hotels = pd.read_csv(RAW / "hotels.csv")
    tables = {"users": users, "flights": flights, "hotels": hotels}

    # ------------------------------------------------------------------ A
    section("A. Basics")
    for name, df in tables.items():
        miss = int(df.isna().sum().sum())
        dups = int(df.duplicated().sum())
        print(f"\n{name}: {len(df):,} rows × {df.shape[1]} columns")
        for col in df.columns:
            kind = "number" if pd.api.types.is_numeric_dtype(df[col]) else "text"
            example = df[col].iloc[0]
            example = example.item() if hasattr(example, "item") else example  # numpy → plain
            print(f"    {col:<11} {kind:<6} {df[col].nunique():>7,} distinct  e.g. {example!r}")
        ok(miss == 0, f"{name}: {miss} missing values")
        ok(dups == 0, f"{name}: {dups} exact duplicate rows")
        facts[name] = {"rows": len(df), "columns": list(df.columns), "missing": miss, "duplicates": dups}
    print("\n→ meaning: no cleaning of blanks or duplicates is needed. That does not prove the values"
          "\n  make sense; sections B–F check that.")

    # ------------------------------------------------------------------ B
    section("B. Keys and joins")
    ok(users["code"].is_unique, "users.code is unique (one row per user)")
    ok(flights["userCode"].isin(users["code"]).all(), "every flight's userCode exists in users")
    ok(hotels["userCode"].isin(users["code"]).all(), "every hotel booking's userCode exists in users")
    legs = flights.groupby("travelCode").agg(n=("from", "size"), users=("userCode", "nunique"))
    ok((legs["n"] == 2).all(), f"every travelCode has exactly 2 flight rows ({len(legs):,} trips)")
    ok((legs["users"] == 1).all(), "both legs of a trip belong to the same user")

    f_sorted = flights.assign(d=pd.to_datetime(flights["date"], format=DATE_FORMAT)) \
                      .sort_values(["travelCode", "d"])
    first = f_sorted.groupby("travelCode").first()
    last = f_sorted.groupby("travelCode").last()
    is_return = (first["from"] == last["to"]) & (first["to"] == last["from"])
    ok(is_return.all(), "the 2nd leg always flies back (A→B then B→A): every trip is a round trip")

    ok(hotels["travelCode"].is_unique, "at most one hotel booking per trip")
    ok(hotels["travelCode"].isin(flights["travelCode"]).all(), "every hotel booking belongs to a known trip")
    trip = first.reset_index()[["travelCode", "to", "date"]].rename(columns={"to": "destination",
                                                                             "date": "outbound_date"})
    hj = hotels.merge(trip, on="travelCode", how="left")
    ok((hj["place"] == hj["destination"]).all(), "hotel place = the trip's destination city (100%)")
    ok((hj["date"] == hj["outbound_date"]).all(), "hotel check-in date = the outbound flight date (100%)")
    share_hotel = hotels["travelCode"].nunique() / len(legs)
    print(f"  ℹ️  {share_hotel:.1%} of trips include a hotel booking "
          f"({hotels['travelCode'].nunique():,} of {len(legs):,})")
    users_fl = users["code"].isin(flights["userCode"]).sum()
    users_ho = users["code"].isin(hotels["userCode"]).sum()
    print(f"  ℹ️  users with flights: {users_fl:,} of {len(users):,}; with hotel bookings: {users_ho:,}")
    trips_per_user = legs.join(flights.groupby("travelCode")["userCode"].first()) \
                         .groupby("userCode").size()
    print(f"  ℹ️  trips per user: min {trips_per_user.min()}, median {trips_per_user.median():.0f}, "
          f"max {trips_per_user.max()}")
    facts["joins"] = {"trips": len(legs), "trips_with_hotel": int(hotels["travelCode"].nunique()),
                      "share_trips_with_hotel": round(share_hotel, 4),
                      "users_with_flights": int(users_fl), "users_with_hotels": int(users_ho),
                      "trips_per_user_median": float(trips_per_user.median())}
    print("\n→ meaning: users ─(userCode)→ flights ─(travelCode)→ hotels. One trip = 2 flight rows"
          "\n  (out + back) + 0 or 1 hotel row. Joining hotels to flights row-by-row would count each"
          "\n  hotel twice; join on the trip (outbound leg) instead. The hotel city IS the destination,"
          "\n  so recommending a hotel is the same as recommending a destination.")

    # ------------------------------------------------------------------ C
    section("C. Dates")
    fd = pd.to_datetime(flights["date"], format=DATE_FORMAT, errors="coerce")
    hd = pd.to_datetime(hotels["date"], format=DATE_FORMAT, errors="coerce")
    ok(fd.notna().all() and hd.notna().all(), f"all dates parse with the explicit format {DATE_FORMAT}")
    print(f"  ℹ️  flights: {fd.min().date()} → {fd.max().date()}; hotels: {hd.min().date()} → {hd.max().date()}")
    out_wd = pd.to_datetime(first["date"], format=DATE_FORMAT).dt.day_name().value_counts()
    print(f"  ℹ️  outbound weekday: {out_wd.to_dict()}")
    print(f"  ℹ️  hotel check-in weekday: {hd.dt.day_name().value_counts().to_dict()}")
    per_year = fd.dt.year.value_counts().sort_index()
    print(f"  ℹ️  flight rows per year: {per_year.to_dict()}")
    per_month = fd.dt.to_period("M").value_counts().sort_index()
    print(f"  ℹ️  flight rows per month: busiest {per_month.max():,} ({per_month.idxmax()}), "
          f"last month {per_month.iloc[-1]:,} ({per_month.index[-1]})")
    facts["dates"] = {"flights_min": str(fd.min().date()), "flights_max": str(fd.max().date()),
                      "hotels_min": str(hd.min().date()), "hotels_max": str(hd.max().date()),
                      "outbound_weekdays": out_wd.to_dict(),
                      "flight_rows_per_year": {int(k): int(v) for k, v in per_year.items()}}
    print("\n→ meaning: every trip starts on a Thursday, a sign the data is synthetic (generated)."
          "\n  Volume falls steeply after 2022, so a time-based split leaves a thin final test period;"
          "\n  the split must be chosen with that in mind. Always parse dates with the explicit format.")

    # ------------------------------------------------------------------ D
    section("D. Flight prices (the regression target)")
    keys = ["from", "to", "flightType", "agency"]
    per_combo = flights.groupby(keys)["price"].nunique()
    ok(True, f"{len(per_combo)} (from, to, flightType, agency) combinations; "
             f"{int((per_combo > 1).sum())} of them have more than one price")
    route = flights.groupby(["from", "to"]).agg(t=("time", "nunique"), d=("distance", "nunique"))
    print(f"  ℹ️  {len(route)} routes between {flights['from'].nunique()} cities; time and distance are fixed "
          f"per route (max distinct per route: time {route['t'].max()}, distance {route['d'].max()})")
    print(f"  ℹ️  {flights['price'].nunique()} distinct prices in {len(flights):,} rows; "
          f"range {flights['price'].min():.2f} – {flights['price'].max():.2f}")
    avail = pd.crosstab(flights["agency"], flights["flightType"])
    print("  ℹ️  which agency sells which class (rows):")
    print("      " + avail.to_string().replace("\n", "\n      "))
    combos = flights.drop_duplicates(keys).set_index(keys)["price"]
    rev = combos.copy()
    rev.index = rev.index.set_names(["to", "from", "flightType", "agency"])
    rev = rev.reorder_levels(keys)
    both = pd.concat([combos.rename("ab"), rev.rename("ba")], axis=1).dropna()
    same_dir = float(np.isclose(both["ab"], both["ba"]).mean())
    print(f"  ℹ️  same price both directions (A→B vs B→A): {same_dir:.0%} of {len(both)} pairs")
    c = flights.drop_duplicates(keys).assign(per_km=lambda d: d["price"] / d["distance"])
    per_km = c.groupby("flightType")["per_km"].mean().round(2)
    print(f"  ℹ️  average price per km by class: {per_km.to_dict()}")
    facts["flights_price"] = {"combinations": len(per_combo),
                              "combinations_with_more_than_one_price": int((per_combo > 1).sum()),
                              "distinct_prices": int(flights["price"].nunique()), "routes": len(route),
                              "price_min": float(flights["price"].min()),
                              "price_max": float(flights["price"].max()),
                              "same_price_both_directions": same_dir,
                              "price_per_km_by_class": per_km.to_dict()}
    print("\n→ meaning: price is a fixed lookup of (from, to, class, agency). There is no noise, no"
          "\n  dependence on date, and time/distance just restate the route. Any flexible model will"
          "\n  score R² ≈ 1 on a random split, so a high score alone proves little. The honest tests are:"
          "\n  beat a simple lookup/linear baseline, and check combinations the model has NOT seen."
          "\n  Direction matters (A→B ≠ B→A), so 'from' and 'to' must both be features.")

    # ------------------------------------------------------------------ E
    section("E. Hotels (the recommendation catalogue)")
    ok(hotels.groupby("name")["place"].nunique().max() == 1
       and hotels.groupby("place")["name"].nunique().max() == 1,
       f"{hotels['name'].nunique()} hotels, exactly one per city (1:1)")
    ok(hotels.groupby("name")["price"].nunique().max() == 1, "each hotel has one fixed nightly price")
    ok(np.isclose(hotels["total"], hotels["price"] * hotels["days"]).all(), "total = price × days (100%)")
    print(f"  ℹ️  stay length: {hotels['days'].value_counts().sort_index().to_dict()} (days: bookings)")
    pop = hotels["name"].value_counts()
    print(f"  ℹ️  bookings per hotel: {pop.to_dict()}")
    facts["hotels"] = {"hotels": int(hotels["name"].nunique()),
                       "nightly_price": hotels.groupby("name")["price"].first().round(2).to_dict(),
                       "bookings_per_hotel": pop.to_dict()}
    print("\n→ meaning: only 9 items to recommend, one per city, with fixed prices. A recommender must"
          "\n  beat 'recommend the most popular hotel' to be worth anything, and filtering by city"
          "\n  leaves a single choice. It is really a destination recommender.")

    # ------------------------------------------------------------------ F
    section("F. Users and the gender label (the classification target)")
    g = users["gender"].value_counts()
    print(f"  ℹ️  gender labels: {g.to_dict()} (three almost equal classes)")
    chi_p = stats.chi2_contingency(pd.crosstab(users["company"], users["gender"]))[1]
    anova_p = stats.f_oneway(*[d["age"] for _, d in users.groupby("gender")]).pvalue
    print(f"  ℹ️  company vs gender: chi-square p = {chi_p:.2f}; age vs gender: ANOVA p = {anova_p:.2f}")
    first_name = users["name"].str.split().str[0]
    mf = users["gender"] != "none"
    t2 = pd.crosstab(first_name[mf], users.loc[mf, "gender"])
    purity2 = t2.max(axis=1).sum() / t2.values.sum()
    t3 = pd.crosstab(first_name, users["gender"])
    purity3 = t3.max(axis=1).sum() / t3.values.sum()
    once = int((t3.sum(axis=1) == 1).sum())
    print(f"  ℹ️  first names: {first_name.nunique()} distinct, {once} appear only once")
    print(f"  ℹ️  male/female only: a first name points to one gender {purity2:.1%} of the time "
          f"(only {int(((t2 > 0).sum(axis=1) > 1).sum())} of {len(t2)} names are shared)")
    print(f"  ℹ️  including 'none': best possible in-sample match from first name {purity3:.1%}")
    dup = users[users["name"].duplicated(keep=False)].sort_values("name")
    print(f"  ℹ️  {dup['name'].nunique()} full names are shared by different users:")
    print("      " + dup[["code", "name", "gender", "age", "company"]].to_string(index=False)
          .replace("\n", "\n      "))
    facts["users"] = {"gender_counts": g.to_dict(), "company_gender_chi2_p": round(float(chi_p), 4),
                      "age_gender_anova_p": round(float(anova_p), 4),
                      "first_names": int(first_name.nunique()), "first_names_seen_once": once,
                      "first_name_purity_male_female": round(float(purity2), 4),
                      "first_name_purity_3_class": round(float(purity3), 4)}
    print("\n→ meaning: company and age carry no information about gender (p-values far above 0.05)."
          "\n  The first name strongly separates male from female, but 'none' is spread across all"
          "\n  names, so it can't be predicted from anything here. Most first names appear only once,"
          "\n  so the model must learn from spelling (letters), not memorise names. Names are personal"
          "\n  data: Phase 10 must explain this choice and its ethics.")

    # ------------------------------------------------------------------ summary
    section("Summary")
    print(f"  {'✅ all checks passed' if not problems else f'⚠️  {len(problems)} check(s) failed'}")
    for p in problems:
        print(f"    - {p}")
    facts["checks_failed"] = problems


def main() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        run()
    report = buf.getvalue()
    print(report)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_check.txt").write_text(report, encoding="utf-8")
    (OUT / "data_facts.json").write_text(json.dumps(facts, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved: {(OUT / 'data_check.txt').relative_to(REPO)}, {(OUT / 'data_facts.json').relative_to(REPO)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
