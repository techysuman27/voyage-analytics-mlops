"""
Voyage Analytics: the Streamlit web app (Phase 11).

    streamlit run 09_recommendation_streamlit/app.py           (API_URL defaults to http://localhost:8080)
    or in Docker: docker compose -f 09_recommendation_streamlit/compose.yml up -d --build  → http://localhost:8501

The app computes nothing itself: every suggestion, price and model fact comes from the deployed API
(Kubernetes Service), so the app always shows exactly what is in production.
Tabs: Plan a trip · Flight price · Insights · Models
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8080").rstrip("/")
IMAGES = Path(os.environ.get("IMAGES_DIR", Path(__file__).resolve().parent.parent / "docs" / "images"))
CLASS_LABELS = {"economic": "Economy", "premium": "Premium", "firstClass": "First class"}

st.set_page_config(page_title="Voyage Analytics", page_icon="✈️", layout="wide")


# ---------------------------------------------------------------------------- API helpers
def api_get(path: str):
    try:
        r = requests.get(API + path, timeout=15)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def api_post(path: str, body):
    try:
        r = requests.post(API + path, json=body, timeout=15)
        return r.status_code, r.json()
    except requests.RequestException as e:
        return 0, {"error": f"API not reachable at {API} ({type(e).__name__})"}


@st.cache_data(ttl=300)
def catalog():
    return api_get("/api/v1/catalog")


@st.cache_data(ttl=300)
def hotel_list():
    data = api_get("/api/v1/hotels")
    return data["hotels"] if data else []


def short(city: str) -> str:
    return city.split(" (")[0]


# ---------------------------------------------------------------------------- header + status
st.title("✈️ Voyage Analytics")
st.caption("Travel price estimates and hotel suggestions, served by the models in production.")
ready = api_get("/health/ready")
with st.sidebar:
    st.subheader("Service status")
    if ready:
        st.success(f"API {ready.get('api_version')} is ready")
        st.write(f"Price model **v{ready.get('model_version')}** · Hotel suggestions **v{ready.get('recommender_version')}**"
                 f" · Gender label **v{ready.get('gender_model_version')}**")
        st.caption(f"Answered by: {ready.get('served_by')}")
    else:
        st.error(f"API not reachable at {API}")
    st.caption(f"API: {API}")

cat = catalog()
if not cat:
    st.error("The API is not reachable, so the app has nothing to show. Start it (Kubernetes or Docker) and reload.")
    st.stop()
routes = pd.DataFrame(cat["routes"])
origins = sorted(routes["from"].unique())
agency_classes = cat["agency_classes"]

plan, price_tab, insights, models = st.tabs(["🧳 Plan a trip", "💲 Flight price", "📊 Insights", "🧠 Models"])

# ---------------------------------------------------------------------------- 1. plan a trip
with plan:
    st.subheader("Hotel suggestions and the full trip cost")
    c1, c2, c3 = st.columns(3)
    with c1:
        new = st.checkbox("New traveller (no booking history)", value=False)
        user = None if new else int(st.number_input("Traveller code (0–1339)", min_value=0, max_value=1339, value=0))
        origin = st.selectbox("Flying from", origins, index=origins.index("Recife (PE)") if "Recife (PE)" in origins else 0)
    with c2:
        nights = st.slider("Nights", 1, 4, 3)
        budget_on = st.checkbox("Limit the nightly price", value=False)
        budget = st.slider("Max nightly price", 50, 320, 250, step=10) if budget_on else None
    with c3:
        cls = st.selectbox("Class", list(CLASS_LABELS), format_func=CLASS_LABELS.get)
        agencies = sorted(a for a, cs in agency_classes.items() if cls in cs)
        agency = st.selectbox("Agency", agencies)

    if st.button("Suggest hotels", type="primary"):
        status, rec = api_post("/api/v1/hotels/recommend", {"origin": origin, "user_code": user, "k": 3,
                                                           "nights": nights, "max_nightly_price": budget})
        if status != 200:
            st.error(rec.get("error", "request failed"))
        elif not rec["recommendations"]:
            st.warning(rec.get("note") or "No hotel matches.")
        else:
            st.info(f"**How these are chosen:** {rec['basis']}. {rec['purpose']}")
            legs = []
            for r in rec["recommendations"]:
                legs += [{"from": origin, "to": r["city"], "flightType": cls, "agency": agency},
                         {"from": r["city"], "to": origin, "flightType": cls, "agency": agency}]
            fstatus, fl = api_post("/api/v1/flights/predict", legs)
            prices = [p["price"] for p in fl["predictions"]] if fstatus == 200 else [None] * len(legs)
            rows = []
            for i, r in enumerate(rec["recommendations"]):
                out_p, back_p = prices[2 * i], prices[2 * i + 1]
                flights = round(out_p + back_p, 2) if out_p is not None else None
                rows.append({"Hotel": r["hotel"], "City": short(r["city"]), "Why": r["reason"],
                             "Per night": r["nightly_price"], f"Hotel, {nights} nights": r["stay_total"],
                             "Flights (round trip)": flights,
                             "Trip total": round(flights + r["stay_total"], 2) if flights is not None else None})
            cols = st.columns(len(rows))
            for col, row in zip(cols, rows):
                with col:
                    st.metric(f"{row['Hotel']} · {row['City']}", f"{row['Trip total']:,.2f}" if row["Trip total"] else "n/a",
                              help="Round-trip flights (price model) + hotel stay")
                    st.caption(row["Why"])
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if fstatus != 200:
                st.warning(f"Flight prices unavailable: {fl.get('error')}")
            st.caption(f"Prices in the dataset's units (currency not stated). Suggestions: model "
                       f"v{rec['model']['version']}; flights: price model v{fl.get('model', {}).get('version', '?')}.")

# ---------------------------------------------------------------------------- 2. flight price
with price_tab:
    st.subheader("Estimate one flight")
    c1, c2 = st.columns(2)
    with c1:
        f_from = st.selectbox("From", origins, key="pf")
        dests = sorted(routes.loc[routes["from"] == f_from, "to"])
        f_to = st.selectbox("To", dests, key="pt")
    with c2:
        f_cls = st.selectbox("Class", list(CLASS_LABELS), format_func=CLASS_LABELS.get, key="pc")
        f_ag = st.selectbox("Agency", sorted(a for a, cs in agency_classes.items() if f_cls in cs), key="pa")
    if st.button("Estimate price"):
        status, p = api_post("/api/v1/flights/predict", {"from": f_from, "to": f_to, "flightType": f_cls, "agency": f_ag})
        if status == 200:
            st.metric("Estimated price", f"{p['price']:,.2f}",
                      help="Typical error on unseen combinations: about 3.9% (test MAPE)")
            st.caption(f"{p['route']['distance_km']} km · {p['route']['duration_h']} h · model "
                       f"{p['model']['name']} v{p['model']['version']} · request {p['request_id']}")
        else:
            st.error(p.get("error", "request failed"))

# ---------------------------------------------------------------------------- 3. insights
with insights:
    st.subheader("The hotels, live from the API")
    hotels = pd.DataFrame(hotel_list())
    if not hotels.empty:
        hotels["City"] = hotels["city"].map(short)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Bookings per hotel (all history)")
            st.bar_chart(hotels.set_index("City")["bookings"].sort_values(), horizontal=True, color="#2a78d6")
        with c2:
            st.caption("Nightly price per hotel")
            st.bar_chart(hotels.set_index("City")["nightly_price"].sort_values(), horizontal=True, color="#2a78d6")
    info = api_get("/api/v1/model-info") or {}
    rec_info = info.get("hotel_recommender")
    if rec_info:
        g = rec_info["gain_vs_random_hit_at_3"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Next hotel among the 3 shown", f"{rec_info['test_metrics']['hit_at_3']:.1%}")
        c2.metric("Random pick would score", "37.5%")
        c3.metric("Difference (95% interval)", f"{g['value']:+.1%}", f"{g['ci95'][0]:+.1%} to {g['ci95'][1]:+.1%}",
                  delta_color="off")
        st.warning("Where a traveller goes next is close to random in this data, so suggestions are a traveller's "
                   "**favourites**, not a prediction of their next trip.")
    for name, caption in [("p11_c02_hit_at_k.png", "Every recommender hugs the random-pick line: the honest picture."),
                          ("p3_c09_hotel_price_vs_rate.png", "Hotel price doesn't change how often a hotel is booked."),
                          ("p4_c05_price_factors.png", "What the price model learned: route × class × agency.")]:
        if (IMAGES / name).exists():
            st.image(str(IMAGES / name), caption=caption, use_container_width=True)

# ---------------------------------------------------------------------------- 4. models
with models:
    info = api_get("/api/v1/model-info") or {}
    st.subheader("Models in production")
    if info:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**Flight price** · `{info['name']}` v{info['version']}")
            st.write(f"Type: {info['type']}")
            st.write(f"Test MAPE: **{info['test_metrics']['mape_pct']:.2f}%** · R² {info['test_metrics']['r2']:.3f}")
        if info.get("hotel_recommender"):
            r = info["hotel_recommender"]
            with c2:
                st.markdown(f"**Hotel suggestions** · `{r['name']}` v{r['version']}")
                st.write(f"Promotion: **{r['promotion']}**" + (f" by {r['approval']['approved_by']}" if r.get("approval") else ""))
                st.caption(r["purpose"])
        if info.get("gender_classifier"):
            gc = info["gender_classifier"]
            with c3:
                st.markdown(f"**Gender label** · `{gc['name']}` v{gc['version']}")
                st.write(f"Test accuracy {gc['test_metrics']['accuracy']:.1%} (3 labels) · macro F1 {gc['test_metrics']['macro_f1']:.3f}")
                with st.expander("Limitations"):
                    for lim in gc["limitations"]:
                        st.write("• " + lim)
        st.divider()
        st.markdown("**Try the gender-label model** (aggregate analysis only; the name is not stored)")
        name = st.text_input("Full name", value="Maria Silva")
        if st.button("Predict label"):
            status, gl = api_post("/api/v1/users/gender/predict", {"name": name})
            if status == 200:
                st.write(f"Label: **{gl['label']}** · confident: {gl['confident']} · {gl['probabilities']}")
                st.caption(gl["note"])
            else:
                st.error(gl.get("error"))
