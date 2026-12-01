"""
Hotel recommender (Phase 11): which hotels to suggest for a user's next trip.

Facts it is built on (Phase 3 and Phase 11 measurements):
  * 9 hotels, exactly one per city, fixed nightly prices: recommending a hotel = recommending a
    destination (with its hotel);
  * 40,552 bookings by 1,310 users (median 30 each); users visit most cities, so repeats are normal;
  * nobody books a hotel in the city they fly FROM (0% of bookings): that hotel is never suggested;
  * users DO have weak preferences (user × hotel association far above shuffled data), but where a
    user goes NEXT is close to random: the history-based ranking beats popularity, yet its gain over a
    random pick (+2 points of hit@3) is within noise. So this model is served as "your favourites"
    (ranked by your own history, within budget, from your departure city), NOT as a prediction of
    the next trip. That promotion was a documented human decision (Phase 11).

The model is a small set of COUNTS (per user, per origin city, overall) stored as plain JSON:
no pickle, readable by eye, loaded by the API in milliseconds.

Scoring for a user flying from `origin`:
    score(hotel) = w · (user's share of bookings at that hotel)
                 + (1 − w) · (share of bookings at that hotel among trips from `origin`)
then the origin city's hotel is removed and hotels over the budget are filtered out.
w = 1 is "personal frequency" (popularity only breaks ties); w = 0 is "popular from your city".
New users (no history) automatically get the origin-popularity part only (cold start).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TIE = 1e-6      # tiny popularity term so ties are broken by overall popularity, never randomly


@dataclass
class Recommender:
    weight: float = 1.0                                  # w above
    hotels: list[dict] = field(default_factory=list)     # name, city, nightly_price, bookings
    user_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    origin_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    total_counts: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ fit / save / load
    @classmethod
    def fit(cls, bookings: pd.DataFrame, weight: float = 1.0) -> "Recommender":
        """bookings: one row per hotel booking with userCode, origin, hotel, hotel_place, hotel_price_per_day
        (i.e. data.build_trips(...) filtered to has_hotel)."""
        cat = (bookings.groupby("hotel").agg(city=("hotel_place", "first"),
                                             nightly_price=("hotel_price_per_day", "first"),
                                             bookings=("hotel", "size")).reset_index())
        hotels = [{"name": r.hotel, "city": r.city, "nightly_price": float(r.nightly_price),
                   "bookings": int(r.bookings)} for r in cat.itertuples()]
        user_counts = {str(u): {str(k): int(v) for k, v in g["hotel"].value_counts().items()}
                       for u, g in bookings.groupby("userCode")}
        origin_counts = {str(o): {str(k): int(v) for k, v in g["hotel"].value_counts().items()}
                         for o, g in bookings.groupby("origin")}
        total = {str(k): int(v) for k, v in bookings["hotel"].value_counts().items()}
        return cls(weight=float(weight), hotels=hotels, user_counts=user_counts,
                   origin_counts=origin_counts, total_counts=total)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"weight": self.weight, "hotels": self.hotels,
                                          "user_counts": self.user_counts, "origin_counts": self.origin_counts,
                                          "total_counts": self.total_counts}), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "Recommender":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ scoring
    @property
    def names(self) -> list[str]:
        return [h["name"] for h in self.hotels]

    @property
    def cities(self) -> list[str]:
        return [h["city"] for h in self.hotels]

    def _share(self, counts: dict | None) -> np.ndarray:
        v = np.array([(counts or {}).get(n, 0) for n in self.names], float)
        return v / v.sum() if v.sum() > 0 else v

    def scores(self, user_code, origin: str) -> np.ndarray:
        personal = self._share(self.user_counts.get(str(user_code)))
        from_origin = self._share(self.origin_counts.get(origin) or self.total_counts)
        overall = self._share(self.total_counts)
        w = self.weight if personal.sum() > 0 else 0.0           # cold start: no personal history
        s = w * personal + (1 - w) * from_origin + TIE * overall
        s[[i for i, c in enumerate(self.cities) if c == origin]] = -np.inf   # never the origin city
        return s

    def recommend(self, user_code, origin: str, k: int = 3, max_nightly_price: float | None = None,
                  nights: int | None = None) -> list[dict]:
        s = self.scores(user_code, origin)
        if max_nightly_price is not None:
            s[[i for i, h in enumerate(self.hotels) if h["nightly_price"] > max_nightly_price]] = -np.inf
        history = self.user_counts.get(str(user_code), {})
        out = []
        for i in np.argsort(-s, kind="stable")[:k]:
            if not np.isfinite(s[i]):
                break
            h = self.hotels[i]
            n = history.get(h["name"], 0)
            reason = (f"you stayed here {n} time{'s' if n != 1 else ''}" if n else
                      f"popular with travellers from {origin.split(' (')[0]}")
            out.append({"hotel": h["name"], "city": h["city"], "nightly_price": h["nightly_price"],
                        "stay_total": round(h["nightly_price"] * nights, 2) if nights else None,
                        "score": round(float(s[i]), 4), "reason": reason})
        return out


# ---------------------------------------------------------------------------- evaluation
def bookings_table(trips: pd.DataFrame) -> pd.DataFrame:
    """Hotel bookings in time order (one row each)."""
    b = trips[trips["has_hotel"]].sort_values(["userCode", "outbound_date", "travelCode"]).reset_index(drop=True)
    b["rank_from_end"] = b.groupby("userCode").cumcount(ascending=False)
    b["n_user"] = b.groupby("userCode")["hotel"].transform("size")
    return b


def holdout(b: pd.DataFrame, position: int, min_bookings: int = 3):
    """Hold out each eligible user's booking at `position` from the end (0 = last).
    Train on everything strictly before it in that user's history, plus all other users' bookings
    except their own later ones (nobody's future is used)."""
    elig = b["n_user"] >= min_bookings
    target = b[elig & (b["rank_from_end"] == position)]
    train = b[b["rank_from_end"] > position]
    return train, target


def evaluate(rec_scores, target: pd.DataFrame, names: list[str]) -> tuple[dict, np.ndarray]:
    """rec_scores(user_code, origin) -> scores over `names`. Returns metrics and each user's rank."""
    idx = {n: i for i, n in enumerate(names)}
    ranks, shown = [], set()
    for r in target.itertuples():
        s = rec_scores(r.userCode, r.origin)
        order = np.argsort(-s, kind="stable")
        ranks.append(int(np.where(order == idx[r.hotel])[0][0]) + 1)
        shown.update(names[i] for i in order[:3])
    ranks = np.array(ranks)
    return ({"hit_at_1": float(np.mean(ranks == 1)), "hit_at_3": float(np.mean(ranks <= 3)),
             "ndcg_at_3": float(np.mean(np.where(ranks <= 3, 1 / np.log2(ranks + 1), 0))),
             "mrr": float(np.mean(1 / ranks)), "hotels_shown": len(shown)}, ranks)


def random_expectation(n_items: int = 8) -> dict:
    """Exact expected scores of a RANDOM ranking of n_items hotels (no noise from one random draw).
    With the origin city's hotel excluded there are always 8 possible hotels."""
    ranks = np.arange(1, n_items + 1)
    return {"hit_at_1": 1 / n_items, "hit_at_3": 3 / n_items,
            "ndcg_at_3": float(sum(1 / np.log2(r + 1) for r in ranks[:3]) / n_items),
            "mrr": float(np.mean(1 / ranks)), "hotels_shown": 9}


def bootstrap_diff(hits_a: np.ndarray, hits_b, n: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Difference in hit rate (a − b) on the SAME users, with a 95% bootstrap interval.
    b may be an array (another model on the same users) or a number (e.g. random's 3/8)."""
    rng = np.random.default_rng(seed)
    d = hits_a.astype(float) - (hits_b.astype(float) if isinstance(hits_b, np.ndarray) else float(hits_b))
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
