"""
Features for the flight-price model, shared by training AND serving.

Why shared: if training built a feature one way and the API another way, the model would
quietly receive inputs it was never trained on ("training/serving skew"). Both call
`prepare()` from here, so that can't happen.

Key facts (from Phase 3):
  * the price is fixed per (from, to, flightType, agency): 490 combinations
  * direction matters (A→B ≠ B→A), so the directed route is a feature of its own
  * distance is fixed per route; time is the same information as distance, so it is left out
"""
from __future__ import annotations

import pandas as pd

KEYS = ["from", "to", "flightType", "agency"]
CATEGORICAL = ["from", "to", "route", "flightType", "agency"]
NUMERIC = ["distance"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "price"


def prepare(rows: pd.DataFrame | list[dict]) -> pd.DataFrame:
    """Turn raw request/flight columns into the model's input columns, in a fixed order.

    Accepts a DataFrame (training) or a list of dicts (API requests).
    Input needs: from, to, flightType, agency, distance.
    Adds `route` ("Recife (PE) > Natal (RN)"), the directed route as one category.

    Built from plain Python lists rather than pandas text operations: for a one-row API
    request this takes ~0.8 ms instead of ~3.5 ms (Phase 5 measurement), same result.
    """
    needed = ["from", "to", "flightType", "agency", "distance"]
    is_frame = isinstance(rows, pd.DataFrame)
    present = rows.columns if is_frame else (rows[0].keys() if rows else needed)
    missing = [c for c in needed if c not in present]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if is_frame:
        col = {c: rows[c].tolist() for c in needed}
        index = rows.index
    else:
        col = {c: [r[c] for r in rows] for c in needed}
        index = None
    data = {c: [str(v) for v in col[c]] for c in ["from", "to", "flightType", "agency"]}
    data["route"] = [f"{a} > {b}" for a, b in zip(data["from"], data["to"])]
    data["distance"] = [float(v) for v in col["distance"]]
    return pd.DataFrame(data, columns=FEATURES, index=index)


def combo_table(flights: pd.DataFrame) -> pd.DataFrame:
    """One row per (from, to, flightType, agency) combination: its price and how many
    flight legs were sold at it (`n`).

    271,888 rows are only 490 distinct situations repeated, so we learn from the 490 and
    weight each by `n`. Every metric is then "per flight leg", exactly as if we had used all
    rows, but training is ~500x faster.
    """
    combos = (flights.groupby(KEYS, observed=True)
              .agg(distance=("distance", "first"), price=("price", "first"), n=("price", "size"))
              .reset_index())
    if flights.groupby(KEYS, observed=True)["price"].nunique().max() > 1:
        raise ValueError("a combination has more than one price: combo_table assumes one")
    return combos


def catalog(flights: pd.DataFrame) -> dict:
    """What the API may be asked about: known routes (with their distance) and which classes
    each agency sells. Saved next to the model so the API can validate requests."""
    routes = flights.drop_duplicates(["from", "to"])[["from", "to", "distance", "time"]]
    return {
        "routes": [{"from": r["from"], "to": r["to"], "distance": float(r["distance"]),
                    "time": float(r["time"])} for _, r in routes.sort_values(["from", "to"]).iterrows()],
        "agency_classes": {a: sorted(g["flightType"].unique().tolist())
                           for a, g in flights.groupby("agency", observed=True)},
        "cities": sorted(set(flights["from"]) | set(flights["to"])),
    }
