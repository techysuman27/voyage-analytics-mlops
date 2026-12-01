"""
Tests for src/voyage/data.py: the data contract every pipeline run relies on.

    <venv python> -m pytest -q

Two kinds of test:
  * on a tiny hand-made dataset (always runs, also in Jenkins): validate() accepts good data
    and CATCHES each kind of broken data; build_trips() joins correctly; dates parse month-first
  * on the real data (skipped if data/raw has not been downloaded)
"""
import pandas as pd
import pytest

from voyage import data

D = pd.Timestamp


def tiny():
    """2 users, 2 trips (4 flight rows), 1 hotel booking: a valid miniature of the real data."""
    users = pd.DataFrame({"code": [0, 1], "company": ["4You", "Acme Factory"],
                          "name": ["Ana Lima", "Rui Costa"], "gender": ["female", "male"], "age": [30, 41]})
    flights = pd.DataFrame({
        "travelCode": [10, 10, 11, 11], "userCode": [0, 0, 1, 1],
        "from": ["Recife (PE)", "Natal (RN)", "Natal (RN)", "Recife (PE)"],
        "to": ["Natal (RN)", "Recife (PE)", "Recife (PE)", "Natal (RN)"],
        "flightType": ["economic", "economic", "firstClass", "firstClass"],
        "price": [400.0, 380.0, 900.0, 950.0], "time": [0.5] * 4, "distance": [250.0] * 4,
        "agency": ["Rainbow", "Rainbow", "FlyingDrops", "FlyingDrops"],
        "date": [D("2020-01-02"), D("2020-01-05"), D("2020-02-06"), D("2020-02-07")],
    })
    hotels = pd.DataFrame({"travelCode": [10], "userCode": [0], "name": ["Hotel Z"], "place": ["Natal (RN)"],
                           "days": [3], "price": [100.0], "total": [300.0], "date": [D("2020-01-02")]})
    # give text columns the same type the loader gives them
    for df in (users, flights, hotels):
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "str":
                df[col] = df[col].astype("string")
    return users, flights, hotels


def test_tiny_dataset_is_valid():
    assert data.validate(*tiny()) == []


@pytest.mark.parametrize("breakage, expected", [
    (lambda u, f, h: f.loc.__setitem__((0, "flightType"), "business"), "flightType has unknown values"),
    (lambda u, f, h: f.loc.__setitem__((0, "agency"), "SkyHigh"), "agency has unknown values"),
    (lambda u, f, h: f.loc.__setitem__((0, "price"), -5.0), "flights.price has values <= 0"),
    (lambda u, f, h: f.loc.__setitem__((0, "userCode"), 99), "flights.userCode not found in users"),
    (lambda u, f, h: h.loc.__setitem__((0, "total"), 999.0), "hotels.total != price × days"),
    (lambda u, f, h: u.loc.__setitem__((1, "code"), 0), "users.code is not unique"),
    (lambda u, f, h: u.loc.__setitem__((0, "gender"), "unknown"), "users.gender has unknown values"),
])
def test_validate_catches_broken_values(breakage, expected):
    u, f, h = tiny()
    breakage(u, f, h)
    problems = data.validate(u, f, h)
    assert any(expected in p for p in problems), problems


def test_validate_catches_a_trip_with_three_legs():
    u, f, h = tiny()
    f = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    assert any("exactly 2 flight rows" in p for p in data.validate(u, f, h))


def test_validate_catches_a_missing_column():
    u, f, h = tiny()
    problems = data.validate(u, f.drop(columns="agency"), h)
    assert problems and "columns" in problems[0]


def test_dates_parse_month_first(tmp_path):
    """'01/02/2020' must mean 2 January (US format), never 1 February."""
    pd.DataFrame({"travelCode": [1], "userCode": [0], "name": ["Hotel Z"], "place": ["Natal (RN)"],
                  "days": [1], "price": [100.0], "total": [100.0], "date": ["01/02/2020"]}) \
        .to_csv(tmp_path / "hotels.csv", index=False)
    assert data.load_hotels(tmp_path)["date"].iloc[0] == D("2020-01-02")


def test_build_trips_one_row_per_trip_and_hotel_counted_once():
    u, f, h = tiny()
    trips = data.build_trips(f, h)
    assert len(trips) == 2
    t10 = trips.set_index("travelCode").loc[10]
    assert (t10["origin"], t10["destination"]) == ("Recife (PE)", "Natal (RN)")
    assert t10["flight_total"] == 780.0 and t10["nights_away"] == 3
    assert t10["has_hotel"] and t10["hotel_total"] == 300.0
    assert trips["hotel_total"].sum() == 300.0          # not doubled by the 2 flight rows
    assert not trips.set_index("travelCode").loc[11, "has_hotel"]


# ---------------------------------------------------------------- real data
REAL = data.raw_dir(data.find_root(__import__("pathlib").Path(__file__).parent))
needs_data = pytest.mark.skipif(not (REAL / "flights.csv").exists(),
                                reason="real data not downloaded (run setup/01_get_data.py)")


@needs_data
def test_real_data_meets_the_contract():
    assert data.validate(*data.load_all(REAL)) == []


@needs_data
def test_real_trips_table():
    u, f, h = data.load_all(REAL)
    trips = data.build_trips(f, h)
    assert len(trips) == f["travelCode"].nunique() == 135_944
    assert trips["has_hotel"].sum() == len(h) == 40_552
    with_hotel = trips[trips["has_hotel"]]
    assert (with_hotel["hotel_place"] == with_hotel["destination"]).all()
    assert (with_hotel["hotel_days"] == with_hotel["nights_away"]).all()
