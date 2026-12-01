"""
Loading, validating and joining the three travel datasets.

Why a module and not notebook code: the same loading rules must hold everywhere the data is
read: notebooks, training scripts, the Airflow DAG and the tests. Written once here, they
can't silently differ (e.g. one place parsing dates differently).

Facts this module relies on (all proved by setup/03_check_data.py):
  * dates are US month/day/year ("09/26/2019"), always parsed with an explicit format
  * one trip (travelCode) = exactly 2 flight rows, outbound then return, same user
  * a trip has 0 or 1 hotel booking; the hotel is in the destination city, checked in
    on the outbound date, for exactly the nights between the two flights
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATE_FORMAT = "%m/%d/%Y"

# Expected columns of each raw file, in order, with the type each must have after loading.
SCHEMAS: dict[str, dict[str, str]] = {
    "users": {"code": "int64", "company": "string", "name": "string", "gender": "string",
              "age": "int64"},
    "flights": {"travelCode": "int64", "userCode": "int64", "from": "string", "to": "string",
                "flightType": "string", "price": "float64", "time": "float64",
                "distance": "float64", "agency": "string", "date": "datetime"},
    "hotels": {"travelCode": "int64", "userCode": "int64", "name": "string", "place": "string",
               "days": "int64", "price": "float64", "total": "float64", "date": "datetime"},
}

# Allowed category values (used by validation now, and by the API's input checks later)
FLIGHT_TYPES = ["economic", "premium", "firstClass"]          # ordered: cheapest → dearest
AGENCIES = ["CloudFy", "FlyingDrops", "Rainbow"]
GENDERS = ["female", "male", "none"]


# ---------------------------------------------------------------------------- paths
def find_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: the current folder) to the repo root, the folder
    that holds pyproject.toml. Works from notebooks, scripts and tests alike."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").exists() and (folder / "src" / "voyage").exists():
            return folder
    raise FileNotFoundError(f"repo root (pyproject.toml) not found above {here}")


def raw_dir(root: Path | None = None) -> Path:
    return (root or find_root()) / "data" / "raw"


# ---------------------------------------------------------------------------- loading
def _read(name: str, raw: Path) -> pd.DataFrame:
    """Read one CSV with explicit types; dates parsed with the explicit format."""
    schema = SCHEMAS[name]
    text_and_numbers = {c: t for c, t in schema.items() if not t.startswith("datetime")}
    df = pd.read_csv(raw / f"{name}.csv", dtype=text_and_numbers)
    for col, kind in schema.items():
        if kind.startswith("datetime"):
            df[col] = pd.to_datetime(df[col], format=DATE_FORMAT)
    return df


def load_users(raw: Path | None = None) -> pd.DataFrame:
    return _read("users", raw or raw_dir())


def load_flights(raw: Path | None = None) -> pd.DataFrame:
    return _read("flights", raw or raw_dir())


def load_hotels(raw: Path | None = None) -> pd.DataFrame:
    return _read("hotels", raw or raw_dir())


def load_all(raw: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """users, flights, hotels."""
    raw = raw or raw_dir()
    return load_users(raw), load_flights(raw), load_hotels(raw)


# ---------------------------------------------------------------------------- validation
def validate(users: pd.DataFrame, flights: pd.DataFrame, hotels: pd.DataFrame) -> list[str]:
    """Check the data contract. Returns a list of problems (empty list = all good).

    This is the "validate the data" step of every pipeline run: the Airflow DAG calls it
    before training, so a broken or changed file stops the run instead of quietly
    producing a bad model.
    """
    problems: list[str] = []
    tables = {"users": users, "flights": flights, "hotels": hotels}

    # 1. Columns and types
    for name, df in tables.items():
        expected = list(SCHEMAS[name])
        if list(df.columns) != expected:
            problems.append(f"{name}: columns {list(df.columns)} != expected {expected}")
            continue
        for col, kind in SCHEMAS[name].items():
            if kind == "datetime":
                # any resolution is fine (pandas 3 loads dates as datetime64[us], pandas 2 as [ns])
                ok = pd.api.types.is_datetime64_any_dtype(df[col])
            else:
                ok = str(df[col].dtype) == kind
            if not ok:
                problems.append(f"{name}.{col}: type {df[col].dtype} != expected {kind}")
        if df.isna().any().any():
            problems.append(f"{name}: {int(df.isna().sum().sum())} missing values")
    if problems:  # the checks below assume the right columns exist
        return problems

    # 2. Values in range
    if not users["code"].is_unique:
        problems.append("users.code is not unique")
    if not users["gender"].isin(GENDERS).all():
        problems.append(f"users.gender has unknown values: {set(users['gender']) - set(GENDERS)}")
    if not users["age"].between(0, 120).all():
        problems.append("users.age outside 0–120")
    if not flights["flightType"].isin(FLIGHT_TYPES).all():
        problems.append(f"flights.flightType has unknown values: "
                        f"{set(flights['flightType']) - set(FLIGHT_TYPES)}")
    if not flights["agency"].isin(AGENCIES).all():
        problems.append(f"flights.agency has unknown values: {set(flights['agency']) - set(AGENCIES)}")
    for name, cols in {"flights": ["price", "time", "distance"], "hotels": ["price", "total"]}.items():
        for col in cols:
            if (tables[name][col] <= 0).any():
                problems.append(f"{name}.{col} has values <= 0")
    if (flights["from"] == flights["to"]).any():
        problems.append("flights: some rows fly from a city to itself")
    if not hotels["days"].between(1, 365).all():
        problems.append("hotels.days outside 1–365")
    if not ((hotels["total"] - hotels["price"] * hotels["days"]).abs() < 0.011).all():
        problems.append("hotels.total != price × days")

    # 3. Keys and joins
    if not flights["userCode"].isin(users["code"]).all():
        problems.append("flights.userCode not found in users")
    if not hotels["userCode"].isin(users["code"]).all():
        problems.append("hotels.userCode not found in users")
    legs = flights.groupby("travelCode")["userCode"].agg(["size", "nunique"])
    if not (legs["size"] == 2).all():
        problems.append("some trips don't have exactly 2 flight rows")
    if not (legs["nunique"] == 1).all():
        problems.append("some trips mix two users")
    if not hotels["travelCode"].is_unique:
        problems.append("a trip has more than one hotel booking")
    if not hotels["travelCode"].isin(flights["travelCode"]).all():
        problems.append("hotel bookings for unknown trips")
    return problems


# ---------------------------------------------------------------------------- trips
def build_trips(flights: pd.DataFrame, hotels: pd.DataFrame) -> pd.DataFrame:
    """One row per trip: outbound leg + return leg + the hotel booking (if any).

    Joining on the trip, not on flight rows, avoids counting each hotel twice
    (every trip has two flight rows).
    """
    legs = flights.sort_values(["travelCode", "date"])
    out = legs.groupby("travelCode").nth(0).set_index("travelCode")
    back = legs.groupby("travelCode").nth(1).set_index("travelCode")
    trips = pd.DataFrame({
        "userCode": out["userCode"],
        "origin": out["from"],
        "destination": out["to"],
        "flightType": out["flightType"],
        "agency": out["agency"],
        "outbound_date": out["date"],
        "return_date": back["date"],
        "nights_away": (back["date"] - out["date"]).dt.days,
        "outbound_price": out["price"],
        "return_price": back["price"],
        "distance": out["distance"],
    })
    trips["flight_total"] = trips["outbound_price"] + trips["return_price"]
    h = hotels.set_index("travelCode")[["name", "place", "days", "price", "total"]]
    h.columns = ["hotel", "hotel_place", "hotel_days", "hotel_price_per_day", "hotel_total"]
    trips = trips.join(h, how="left")
    trips["has_hotel"] = trips["hotel"].notna()
    return trips.reset_index()
