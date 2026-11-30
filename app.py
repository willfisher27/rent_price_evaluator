"""Brooklyn Rent Evaluator — Streamlit dashboard.

Run locally:  streamlit run app.py
Reads only files in data/app/ (never calls Rentcast).

Tabs:
  Evaluate an apartment — fair-rent range, drivers, comps and neighborhood context for one unit.
  Compare apartments    — score several units against their own fair estimates and rank the deals.
  Amenity premiums      — adjustable, sourced premiums applied on top of the model.
  About & methods       — accuracy, data, modelling choices and limitations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.common import APP
from src.features import CURRENT_YEAR, BuildingIndex, SubwayIndex, building_features, streeteasy_median
from src.geocode import geocode, matches_input
from src.ingest.streeteasy import to_area
from src.model import FairRentModel, find_comps
from src.pricing import (DEFAULT_LAUNDRY_PCT, DEFAULT_OUTDOOR_PCT, DEFAULT_PREMIUMS_PCT, LAUNDRY_OPTIONS,
                         OUTDOOR_OPTIONS, PREMIUM_SOURCES, CostInputs, amenity_adjustment, deal_score, net_effective, verdict)

st.set_page_config(page_title="Brooklyn Rent Evaluator", page_icon="🏠", layout="wide")

BLUE, ORANGE, RED, BAND = "#257de0", "#f47230", "#ec4647", "#b6d5f8"
PROPERTY_TYPES = ["Apartment", "Condo", "Multi-Family", "Townhouse", "Single Family"]
BED_OPTIONS = [0, 1, 2, 3, 4, 5]
BATH_OPTIONS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
BLDG_TYPES = {"A": "1-family", "B": "2-family", "C": "Walk-up", "D": "Elevator", "R": "Condo", "S": "Mixed-use"}


# ---------------------------------------------------------------- cached resources
@st.cache_resource
def load_model() -> FairRentModel:
    return FairRentModel.load()


@st.cache_resource
def load_indexes() -> tuple[BuildingIndex, SubwayIndex]:
    return (BuildingIndex(pd.read_parquet(APP / "buildings.parquet")),
            SubwayIndex(pd.read_parquet(APP / "subway.parquet")))


LISTINGS_PATH = APP / "listings.parquet"


@st.cache_data(show_spinner="Loading listings…")
def load_listings() -> pd.DataFrame | None:
    """Rentcast-derived listings, used for comparable listings.

    Kept out of the public repo. If the file isn't on disk (e.g. on Streamlit Cloud), it's fetched from a
    private GitHub repo using secrets DATA_REPO ("owner/name") and DATA_REPO_TOKEN (read-only token).
    Returns None if unavailable; the rest of the app still works.
    """
    if not LISTINGS_PATH.exists():
        try:
            repo, token = st.secrets["DATA_REPO"], st.secrets["DATA_REPO_TOKEN"]
        except (KeyError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
            return None
        import requests
        resp = requests.get(f"https://api.github.com/repos/{repo}/contents/listings.parquet",
                            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json"},
                            timeout=60)
        if resp.status_code != 200:
            return None
        LISTINGS_PATH.write_bytes(resp.content)
    return pd.read_parquet(LISTINGS_PATH)


@st.cache_data
def load_zori() -> pd.DataFrame:
    return pd.read_parquet(APP / "zori.parquet")


@st.cache_data
def load_streeteasy() -> pd.DataFrame:
    return pd.read_parquet(APP / "streeteasy.parquet")


@st.cache_data(show_spinner=False)
def lookup_address(text: str) -> dict | None:
    q = text if "brooklyn" in text.lower() else f"{text}, Brooklyn, NY"
    return geocode(q, use_cache=False)


def money(x: float) -> str:
    return f"${x:,.0f}"


def beds_label(b: float) -> str:
    return "Studio" if b == 0 else f"{b:g} bed"


model = load_model()
bidx, sidx = load_indexes()
listings = load_listings()
se = load_streeteasy()
SE_AREAS = set(se["area"])


def pct_label(value: float | None, col: str) -> str:
    """Count plus where it sits among Brooklyn residential buildings."""
    if value is None or pd.isna(value):
        return "Unknown"
    return f"{value:,.0f} (more than {(bidx.df[col] < value).mean():.0%} of Brooklyn buildings)"


# ---------------------------------------------------------------- core evaluation
@dataclass
class Unit:
    address: str
    bedrooms: float = 1
    bathrooms: float = 1.0
    sqft: float = 0
    property_type: str = "Apartment"
    asking: float = 0
    laundry: str = "No laundry"
    outdoor: str = "No private outdoor space"
    amenities: list[str] = field(default_factory=list)
    costs: CostInputs = field(default_factory=lambda: CostInputs(rent=0))
    label: str = ""


def evaluate(u: Unit, premiums: dict[str, float]) -> dict:
    """Everything the UI needs for one apartment, or {'error': message}."""
    geo = lookup_address(u.address)
    if not geo:
        return {"error": f"Couldn't find “{u.address}”. Include the house number and street, e.g. 384 S 5th St."}
    if not matches_input(u.address, geo.get("label")):
        return {"error": f"Couldn't confidently match “{u.address}” (closest: {geo.get('label', '?').split(',')[0].title()}). "
                         "Check the house number and street spelling."}
    if geo.get("borough") != "Brooklyn":
        return {"error": f"“{u.address}” resolves to {geo.get('label')}, outside Brooklyn."}

    bld = bidx.lookup(geo["lat"], geo["lon"], geo.get("bbl"))
    bfeat = building_features(bld)
    subway = sidx.features(np.array([geo["lat"]]), np.array([geo["lon"]])).iloc[0]
    is_new = bool(bld is not None and (bld["dob_new_building"]
                                       or (pd.notna(bld["year_built"]) and bld["year_built"] >= CURRENT_YEAR - 3)))
    area = to_area(geo.get("neighborhood"), SE_AREAS)
    row = pd.DataFrame([{
        **bfeat,
        "se_median": streeteasy_median(se, [area], [pd.Timestamp.today()])[0],
        "lat": geo["lat"], "lon": geo["lon"],
        "bedrooms": u.bedrooms, "bathrooms": u.bathrooms, "sqft": u.sqft or np.nan,
        "property_type": u.property_type, "new_construction": int(is_new),
        "subway_m": subway["subway_m"], "routes_800m": subway["routes_800m"],
    }])
    p25, p50, p75 = model.predict(row)[0]
    amen = amenity_adjustment(p50, [u.laundry, u.outdoor, *u.amenities], premiums)
    mult = 1 + sum(amen.values()) / p50
    lo, mid, hi = p25 * mult, p50 * mult, p75 * mult

    has_extras = any([u.costs.free_months, u.costs.broker_fee, u.costs.other_upfront,
                      u.costs.monthly_fees, u.costs.utilities])
    cost = net_effective(CostInputs(u.asking or mid, u.costs.lease_months, u.costs.free_months, u.costs.broker_fee,
                                    u.costs.other_upfront, u.costs.monthly_fees, u.costs.utilities))
    compare_cost = cost["effective_cost"] if u.asking else None
    return {
        "unit": u, "geo": geo, "bld": bld, "bfeat": bfeat, "subway": subway, "is_new": is_new,
        "area": area, "row": row, "lo": lo, "mid": mid, "hi": hi, "amen": amen,
        "has_extras": has_extras, "cost": cost, "compare_cost": compare_cost,
        "deal": deal_score(compare_cost, mid) if compare_cost else None,
        "verdict": verdict(compare_cost, lo, hi) if compare_cost else None,
    }


# ---------------------------------------------------------------- result rendering (shared)
def render_warnings(r: dict) -> None:
    bfeat = r["bfeat"]
    if r["geo"].get("zip") not in model.train_zips:
        st.warning(f"**Outside the model's training area** (ZIP {r['geo'].get('zip')}). Treat this estimate as rough.", icon="⚠️")
    if bfeat.get("stabilized") == 1:
        extra = (" The building also appears under the **421-a** tax program, which requires some units to be stabilized."
                 if bfeat.get("tax_421a") == 1 else "")
        st.warning("**This building is on the 2025 list of buildings with rent-stabilized units.** "
                   "If this apartment is stabilized, its legal rent is capped and may be below market — ask the landlord "
                   "for the unit's rent history, or request it from NYS HCR (DHCR)." + extra +
                   " Being on the list doesn't mean every unit is stabilized.", icon="⚠️")
    if r["bld"] is None:
        st.info("No matching building record found, so building age, size and violations are unknown for this estimate.")


def range_strip(lo: float, mid: float, hi: float, marker: float | None, marker_label: str) -> alt.Chart:
    strip = pd.DataFrame({"lo": [lo], "hi": [hi], "mid": [mid]})
    x_min, x_max = min(lo, marker or lo) * 0.85, max(hi, marker or hi) * 1.15
    # A hidden 0-1 y scale gives the strip real height, so the band sits clear of the x-axis labels
    # (with only pixel y-values, the chart collapses to a thin strip and the band covers the labels).
    y_pos = alt.Y("pos:Q", scale=alt.Scale(domain=[0, 1]), axis=None)
    strip["pos"] = 0.3  # low enough that the marker label above it fits inside the chart
    base = alt.Chart(strip).encode(y=y_pos)
    layers = [
        base.mark_rule(strokeWidth=14, color=BAND, strokeCap="round").encode(
            x=alt.X("lo:Q", scale=alt.Scale(domain=[x_min, x_max]), axis=alt.Axis(format="$,.0f", title=None, grid=False)),
            x2="hi:Q", tooltip=[alt.Tooltip("lo:Q", title="P25", format="$,.0f"), alt.Tooltip("hi:Q", title="P75", format="$,.0f")]),
        base.mark_tick(thickness=2, size=26, color=BLUE).encode(
            x="mid:Q", tooltip=[alt.Tooltip("mid:Q", title="Middle estimate", format="$,.0f")]),
    ]
    if marker:
        mk = alt.Chart(pd.DataFrame({"v": [marker], "label": [marker_label], "pos": [0.3]})).encode(x="v:Q", y=y_pos)
        layers += [mk.mark_point(shape="triangle-down", size=160, filled=True, color=RED, yOffset=-16).encode(
                       tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("v:Q", title="Amount", format="$,.0f")]),
                   mk.mark_text(dy=-32, fontSize=12).encode(text="label:N")]
    return alt.layer(*layers).properties(height=95)


def render_result(r: dict, key: str) -> None:
    """Full single-apartment view: headline, drivers, building facts, comps, neighborhood."""
    u, geo, bfeat, subway = r["unit"], r["geo"], r["bfeat"], r["subway"]
    lo, mid, hi = r["lo"], r["mid"], r["hi"]
    st.subheader(geo["label"])
    render_warnings(r)

    # Headline
    cols = st.columns(3 if u.asking else 2)
    cols[0].metric("Fair rent range (P25–P75)", f"{money(lo)} – {money(hi)}")
    cols[1].metric("Middle estimate", money(mid))
    marker_label = "Effective cost" if r["has_extras"] else "Asking"
    if u.asking:
        cols[2].metric(f"{marker_label}: {r['verdict']}", money(r["compare_cost"]),
                       f"{-r['deal']:+.0%} vs. middle estimate", delta_color="inverse",
                       help="Effective cost = rent after free months + broker/move-in fees spread over the lease + monthly fees."
                       if r["has_extras"] else None)
    st.altair_chart(range_strip(lo, mid, hi, r["compare_cost"], marker_label), width="stretch")
    if r["has_extras"]:
        c = r["cost"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Net-effective rent", money(c["net_effective_rent"]), help="Rent with free months spread over the lease.")
        c2.metric("Effective cost", money(c["effective_cost"]), help="Net-effective rent + broker/move-in fees spread over the lease + monthly fees.")
        c3.metric("All-in monthly cost", money(c["all_in_monthly"]), help="Effective cost + utilities you pay separately.")
        if not u.asking:
            st.caption("Based on the middle estimate (no asking rent entered).")

    # Drivers + building facts
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### What drives this estimate")
        avg, contrib = model.explain(r["row"])
        contrib = pd.concat([contrib, pd.DataFrame([{"factor": f"Amenity: {a}", "dollars": v} for a, v in r["amen"].items()])],
                            ignore_index=True)
        contrib["direction"] = np.where(contrib["dollars"] >= 0, "Raises rent", "Lowers rent")
        contrib["label"] = contrib["dollars"].map(lambda v: f"{'+' if v >= 0 else '−'}${abs(v):,.0f}")
        st.caption(f"Starting from the average listing in the data ({money(avg)}), each factor moves the estimate up or down.")
        # Explicit order (largest increase first): EncodingSortField is dropped when layers are combined.
        order = contrib.sort_values("dollars", ascending=False)["factor"].tolist()
        # Pad the x domain so value labels sit inside the plot instead of colliding with row names.
        lo_x, hi_x = min(contrib["dollars"].min(), 0), max(contrib["dollars"].max(), 0)
        pad = 0.35 * max(hi_x - lo_x, 1)
        bars = alt.Chart(contrib).encode(
            y=alt.Y("factor:N", sort=order, title=None, axis=alt.Axis(labelLimit=140)),
            x=alt.X("dollars:Q", title="Effect on monthly rent", axis=alt.Axis(format="$,.0f", tickCount=5),
                    scale=alt.Scale(domain=[lo_x - pad if lo_x < 0 else 0, hi_x + pad if hi_x > 0 else 0])),
            tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("dollars:Q", title="Effect", format="+$,.0f")],
        )
        chart = (bars.mark_bar(cornerRadiusEnd=4, height=14).encode(
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises rent", "Lowers rent"], range=[BLUE, RED]),
                                    legend=alt.Legend(title=None, orient="top")))
                 + bars.mark_text(align="left", dx=4).encode(text="label:N").transform_filter("datum.dollars >= 0")
                 + bars.mark_text(align="right", dx=-4).encode(text="label:N").transform_filter("datum.dollars < 0")
                 + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#999").encode(x="x:Q"))
        st.altair_chart(chart.properties(height=max(180, 30 * len(contrib))), width="stretch")
    with right:
        st.markdown("#### Building & location")
        facts = {
            "Year built": f"{bfeat['year_built']:.0f}" if pd.notna(bfeat.get("year_built")) else "Unknown",
            "Last major work": f"{CURRENT_YEAR - bfeat['years_since_work']:.0f}" if pd.notna(bfeat.get("years_since_work")) else "Unknown",
            "Residential units": f"{bfeat['units_res']:.0f}" if pd.notna(bfeat.get("units_res")) else "Unknown",
            "Floors": f"{bfeat['num_floors']:.0f}" if pd.notna(bfeat.get("num_floors")) else "Unknown",
            "Building type": BLDG_TYPES.get(bfeat.get("bldg_class"), bfeat.get("bldg_class") or "Unknown"),
            "HPD violations (B/C, 3 yrs) per unit": f"{bfeat['hpd_per_unit']:.1f}" if pd.notna(bfeat.get("hpd_per_unit")) else "Unknown",
            "Nearest subway": f"{subway['subway_m']:.0f} m",
            "Subway lines within 800 m": f"{subway['routes_800m']:.0f}",
            "New construction": "Yes" if r["is_new"] else "No",
            "Nearest park (3+ acres)": f"{bfeat['park_m']:.0f} m" if pd.notna(bfeat.get("park_m")) else "Unknown",
            "Noise complaints within 150 m (12 mo)": pct_label(bfeat.get("noise_150m"), "noise_150m"),
            "Felonies within 400 m (this year)": pct_label(bfeat.get("felony_400m"), "felony_400m"),
        }
        # Static table: wraps long values and shows every row (no inner scroll box on phones).
        st.table(pd.DataFrame(facts.items(), columns=["Fact", "Value"]).set_index("Fact"))

    # Comps
    st.markdown("#### Comparable listings")
    if listings is None:
        st.info("Comparable listings aren't available in this deployment (listing data not loaded).")
        comps = None
    else:
        comps = find_comps(listings, geo["lat"], geo["lon"], u.bedrooms, u.bathrooms, u.sqft or None)
    if comps is None:
        pass
    elif comps.empty:
        st.info("No listings with the same bedroom count within 1.2 km in the data so far.")
    else:
        st.caption(f"{len(comps)} most similar {beds_label(u.bedrooms).lower()} listings within 1.2 km "
                   f"(median {money(comps['price_adj'].median())}). Prices adjusted to today's market with the Zillow rent index.")
        table = comps.assign(
            distance=lambda d: d["distance_m"].round(0).astype(int).astype(str) + " m",
            when=lambda d: d["event_date"].dt.strftime("%b %Y"),
            status=lambda d: d["status"].map({"Active": "Listed now", "Inactive": "Off market"}),
            sqft=lambda d: d["sqft"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "—"),
        )[["address", "bedrooms", "bathrooms", "sqft", "price", "price_adj", "distance", "status", "when"]]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "address": "Address", "bedrooms": "Beds", "bathrooms": "Baths",
            "sqft": "Sq ft",
            "price": st.column_config.NumberColumn("Listed at", format="$%d"),
            "price_adj": st.column_config.NumberColumn("Today's $", format="$%d"),
            "distance": "Distance", "status": "Status", "when": "Last seen",
        })
        pts = comps.assign(color=[[37, 125, 224, 200]] * len(comps),
                           tip=comps["address"] + " — $" + comps["price"].map("{:,.0f}".format))
        me = pd.DataFrame([{"lat": geo["lat"], "lon": geo["lon"], "color": [236, 70, 71, 230], "tip": "This apartment"}])
        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=geo["lat"], longitude=geo["lon"], zoom=14.5),
            layers=[pdk.Layer("ScatterplotLayer", data=pd.concat([pts, me])[["lat", "lon", "color", "tip"]],
                              get_position="[lon, lat]", get_fill_color="color", get_radius=22, pickable=True,
                              stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2)],
            tooltip={"text": "{tip}"},
        ), key=f"{key}_map")
        st.caption("Red = this apartment, blue = comparable listings.")

    render_neighborhood(r["area"], geo.get("zip"))


def render_neighborhood(area: str, zip_code: str | None) -> None:
    se_a = se[se["area"] == area].sort_values("month")
    se_bk = se[se["area"] == "Brooklyn"].sort_values("month")
    area_label = area if area != "Brooklyn" else "Brooklyn (borough-wide)"
    st.markdown(f"#### Neighborhood: {area_label}")
    if not se_a.empty:
        last = se_a.iloc[-1]
        year_ago = se_a[se_a["month"] == last["month"] - pd.DateOffset(years=1)]
        c1, c2, c3 = st.columns(3)
        c1.metric(f"StreetEasy median asking rent ({last['month']:%b %Y})", money(last["median_rent"]),
                  f"{last['median_rent'] / year_ago['median_rent'].iloc[0] - 1:+.0%} vs. a year ago" if not year_ago.empty else None,
                  delta_color="off", help="All unit sizes combined, so it isn't directly comparable to the estimate for a specific bedroom count.")
        c2.metric("Listings with a price cut (last 3 months)", f"{se_a['discount_share'].tail(3).mean():.0%}",
                  f"Brooklyn: {se_bk['discount_share'].tail(3).mean():.0%}", delta_color="off",
                  help="A higher share means a softer market where landlords are negotiating.")
        if pd.notna(last["inventory"]):
            inv_ago = year_ago["inventory"].iloc[0] if not year_ago.empty else np.nan
            c3.metric("Rentals listed", f"{last['inventory']:,.0f}",
                      f"{last['inventory'] / inv_ago - 1:+.0%} vs. a year ago" if pd.notna(inv_ago) and inv_ago else None,
                      delta_color="off")

    zori = load_zori()
    since = max(zori["month"].max(), se["month"].max()) - pd.DateOffset(years=5)
    series = pd.concat([
        se_a[se_a["month"] >= since].assign(series=f"StreetEasy median, {area_label}")[["month", "series", "median_rent"]]
            .rename(columns={"median_rent": "rent"}),
        zori[(zori["zip"] == zip_code) & (zori["month"] >= since)].assign(series=f"Zillow rent index, ZIP {zip_code}")
            [["month", "series", "zori"]].rename(columns={"zori": "rent"}),
    ])
    if series.empty:
        return
    st.caption("Typical asking rent for all unit sizes over the last 5 years. The two sources measure slightly differently, so compare trends, not levels.")
    names = list(series["series"].unique())
    color = alt.Color("series:N", legend=alt.Legend(title=None, orient="top"), scale=alt.Scale(
        domain=names, range=[ORANGE if n.startswith("StreetEasy") else BLUE for n in names]))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(series).encode(x=alt.X("month:T", title=None),
                                    y=alt.Y("rent:Q", title=None, axis=alt.Axis(format="$,.0f"), scale=alt.Scale(zero=False)),
                                    color=color)
    trend = (base.mark_line(strokeWidth=2)
             + base.mark_point(size=60, filled=True).encode(
                   opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                   tooltip=[alt.Tooltip("series:N", title="Series"), alt.Tooltip("month:T", title="Month", format="%b %Y"),
                            alt.Tooltip("rent:Q", title="Rent", format="$,.0f")]).add_params(hover)
             + alt.Chart(series).mark_rule(color="#999").encode(x="month:T").transform_filter(hover))
    st.altair_chart(trend.properties(height=240), width="stretch")


# ---------------------------------------------------------------- tab 1: evaluate one apartment
def tab_single(premiums: dict[str, float]) -> None:
    c = st.columns([3.2, 0.9, 0.9, 1, 1.4, 1.2])
    address = c[0].text_input("Address", placeholder="e.g. 384 S 5th St", key="s_address")
    bedrooms = c[1].selectbox("Bedrooms", BED_OPTIONS, index=1, format_func=lambda b: "Studio" if b == 0 else str(b), key="s_beds")
    bathrooms = c[2].selectbox("Bathrooms", BATH_OPTIONS, key="s_baths")
    sqft = c[3].number_input("Sq ft (optional)", 0, 5000, 0, 25, key="s_sqft")
    property_type = c[4].selectbox("Property type", PROPERTY_TYPES, key="s_type",
                                   help="Condo = individually owned unit rented out; Multi-Family = unit in a 2–4 family house.")
    asking = c[5].number_input("Asking rent ($/mo)", 0, 30000, 0, 50, key="s_asking")

    c = st.columns([1.4, 1.4, 5])
    laundry = c[0].selectbox("Laundry", LAUNDRY_OPTIONS, key="s_laundry")
    outdoor = c[1].selectbox("Private outdoor space", OUTDOOR_OPTIONS, key="s_outdoor")
    amenities = c[2].pills("Other amenities", list(DEFAULT_PREMIUMS_PCT), selection_mode="multi", key="s_amen") or []

    with st.expander("Concessions & extra costs (optional)"):
        c = st.columns(6)
        costs = CostInputs(
            rent=0,
            lease_months=c[0].number_input("Lease (months)", 1, 36, 12, key="s_lease"),
            free_months=c[1].number_input("Free months", 0.0, 6.0, 0.0, 0.5, key="s_free"),
            broker_fee=c[2].number_input("Broker fee you pay ($)", 0, 50000, 0, 100, key="s_broker"),
            other_upfront=c[3].number_input("Other move-in fees ($)", 0, 10000, 0, 50, key="s_upfront"),
            monthly_fees=c[4].number_input("Monthly amenity/pet fees ($)", 0, 2000, 0, 25, key="s_fees"),
            utilities=c[5].number_input("Utilities not included ($/mo)", 0, 1000, 0, 25, key="s_util"),
        )

    if not address:
        st.info("Enter an address and the apartment details above to get a fair-rent estimate.")
        return
    r = evaluate(Unit(address, bedrooms, bathrooms, sqft, property_type, asking, laundry, outdoor, amenities, costs),
                 premiums)
    if "error" in r:
        st.error(r["error"])
        return
    st.divider()
    render_result(r, key="single")


# ---------------------------------------------------------------- tab 2: compare apartments
COMPARE_COLUMNS = (["Address", "Beds", "Baths", "Sq ft", "Type", "Asking rent", "Laundry", "Outdoor space"]
                   + list(DEFAULT_PREMIUMS_PCT) + ["Free months", "Broker fee", "Monthly fees", "Utilities"])


COMPARE_DTYPES = {"Address": "object", "Beds": "int64", "Baths": "float64", "Sq ft": "float64",
                  "Type": "object", "Asking rent": "float64", "Laundry": "object", "Outdoor space": "object",
                  **{a: "bool" for a in DEFAULT_PREMIUMS_PCT},
                  "Free months": "float64", "Broker fee": "float64", "Monthly fees": "float64", "Utilities": "float64"}


def _compare_rows(rows: list[dict]) -> pd.DataFrame:
    """Typed comparison table (typed even when empty, so the editor knows each column's kind)."""
    defaults = {"Address": "", "Beds": 1, "Baths": 1.0, "Sq ft": np.nan, "Type": "Apartment",
                "Asking rent": np.nan, "Laundry": "No laundry", "Outdoor space": "No private outdoor space",
                **{a: False for a in DEFAULT_PREMIUMS_PCT},
                "Free months": 0.0, "Broker fee": 0.0, "Monthly fees": 0.0, "Utilities": 0.0}
    return pd.DataFrame([defaults | r for r in rows], columns=COMPARE_COLUMNS).astype(COMPARE_DTYPES)


def _add_apartment_form(edited: pd.DataFrame) -> None:
    """Phone-friendly way to add a row; the table below stays editable."""
    with st.expander("➕ Add an apartment", expanded=edited.empty):
        with st.form("c_add", clear_on_submit=True, border=False):
            address = st.text_input("Address", placeholder="e.g. 200 Hart St")
            c = st.columns(4)
            beds = c[0].selectbox("Bedrooms", BED_OPTIONS, index=1, format_func=lambda b: "Studio" if b == 0 else str(b))
            baths = c[1].selectbox("Bathrooms", BATH_OPTIONS)
            asking = c[2].number_input("Asking rent ($/mo)", 0, 30000, 0, 50)
            ptype = c[3].selectbox("Property type", PROPERTY_TYPES)
            c = st.columns(2)
            laundry = c[0].selectbox("Laundry", LAUNDRY_OPTIONS)
            outdoor = c[1].selectbox("Private outdoor space", OUTDOOR_OPTIONS)
            amenities = st.pills("Other amenities", list(DEFAULT_PREMIUMS_PCT), selection_mode="multi") or []
            c = st.columns(4)
            sqft = c[0].number_input("Sq ft (optional)", 0, 5000, 0, 25)
            free = c[1].number_input("Free months", 0.0, 6.0, 0.0, 0.5)
            broker = c[2].number_input("Broker fee ($)", 0, 50000, 0, 100)
            fees = c[3].number_input("Monthly fees ($)", 0, 2000, 0, 25)
            submitted = st.form_submit_button("Add to comparison", type="primary", width="stretch")
    if submitted:
        if not address.strip() or not asking:
            st.warning("Enter at least an address and an asking rent.")
            return
        new = {"Address": address.strip(), "Beds": beds, "Baths": baths,
               "Sq ft": sqft or np.nan, "Type": ptype, "Asking rent": float(asking), "Laundry": laundry,
               "Outdoor space": outdoor, **{a: a in amenities for a in DEFAULT_PREMIUMS_PCT},
               "Free months": free, "Broker fee": float(broker), "Monthly fees": float(fees)}
        # Bake current table edits into the seed, append the new row, and reset the editor's edit state.
        st.session_state["c_seed"] = pd.concat([edited.astype(COMPARE_DTYPES), _compare_rows([new])], ignore_index=True)
        st.session_state.pop("c_table", None)
        st.rerun()


def _num(v, default=0.0) -> float:
    return default if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else float(v)


def tab_compare(premiums: dict[str, float]) -> None:
    st.caption("Add the apartments you're considering. Each is scored against **its own** fair-rent estimate, so a "
               "pricier apartment can still be the better deal. Rows without an address or asking rent are skipped.")
    form_area = st.container()
    c = st.columns([1, 3])
    lease = c[0].number_input("Lease length (months, all apartments)", 1, 36, 12, key="c_lease")
    if "c_seed" not in st.session_state:
        st.session_state["c_seed"] = _compare_rows([])
    st.caption("Your apartments: edit any cell, add rows with **+**, or select rows to delete them.")
    edited = st.data_editor(
        st.session_state["c_seed"], key="c_table", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "Address": st.column_config.TextColumn("Address", required=True, width="medium"),
            "Beds": st.column_config.SelectboxColumn("Beds", options=BED_OPTIONS, default=1),
            "Baths": st.column_config.SelectboxColumn("Baths", options=BATH_OPTIONS, default=1.0),
            "Sq ft": st.column_config.NumberColumn("Sq ft", min_value=0, max_value=5000, step=25),
            "Type": st.column_config.SelectboxColumn("Type", options=PROPERTY_TYPES, default="Apartment"),
            "Asking rent": st.column_config.NumberColumn("Asking rent", min_value=0, max_value=30000, step=50, format="$%d"),
            "Laundry": st.column_config.SelectboxColumn("Laundry", options=LAUNDRY_OPTIONS, default="No laundry", width="medium"),
            "Outdoor space": st.column_config.SelectboxColumn("Outdoor space", options=OUTDOOR_OPTIONS,
                                                              default="No private outdoor space", width="medium"),
            **{a: st.column_config.CheckboxColumn(a, default=False) for a in DEFAULT_PREMIUMS_PCT},
            "Free months": st.column_config.NumberColumn("Free months", min_value=0.0, max_value=6.0, step=0.5),
            "Broker fee": st.column_config.NumberColumn("Broker fee", min_value=0, step=100, format="$%d"),
            "Monthly fees": st.column_config.NumberColumn("Monthly fees", min_value=0, step=25, format="$%d",
                                                          help="Amenity/pet fees per month"),
            "Utilities": st.column_config.NumberColumn("Utilities", min_value=0, step=25, format="$%d",
                                                       help="Utilities you pay separately, per month (shown in all-in cost, not scored)"),
        },
    )

    with form_area:
        _add_apartment_form(edited)

    rows = edited[edited["Address"].fillna("").astype(str).str.strip().ne("") & (edited["Asking rent"].fillna(0) > 0)]
    if rows.empty:
        st.info("Add at least two apartments (an address and asking rent each) to compare them.")
        return

    results, problems = [], []
    with st.spinner("Scoring apartments…"):
        for i, row in rows.iterrows():
            u = Unit(
                address=str(row["Address"]).strip(), bedrooms=_num(row["Beds"], 1), bathrooms=_num(row["Baths"], 1.0),
                sqft=_num(row["Sq ft"]), property_type=row["Type"] or "Apartment", asking=_num(row["Asking rent"]),
                laundry=row["Laundry"] or "No laundry", outdoor=row.get("Outdoor space") or "No private outdoor space",
                amenities=[a for a in DEFAULT_PREMIUMS_PCT if bool(row.get(a))],
                costs=CostInputs(rent=0, lease_months=lease, free_months=_num(row["Free months"]),
                                 broker_fee=_num(row["Broker fee"]), monthly_fees=_num(row["Monthly fees"]),
                                 utilities=_num(row["Utilities"])),
                label=str(row["Address"]).strip(),
            )
            r = evaluate(u, premiums)
            (problems if "error" in r else results).append(r["error"] if "error" in r else r)
    for p in problems:
        st.warning(p)
    if not results:
        return

    results.sort(key=lambda r: r["deal"], reverse=True)
    # Disambiguate duplicate names so chart rows don't merge.
    seen: dict[str, int] = {}
    for r in results:
        n = r["unit"].label
        seen[n] = seen.get(n, 0) + 1
        r["name"] = n if seen[n] == 1 else f"{n} ({seen[n]})"

    best = results[0]
    # Typical model error is ~12%, so gaps of a few points between apartments aren't meaningful.
    close = [r["name"] for r in results[1:] if best["deal"] - r["deal"] < 0.05]
    close_note = (f" It's within 5 points of {', '.join(close)}, which is inside the model's margin of error, "
                  "so treat those as roughly tied and decide on other factors.") if close else ""
    if best["deal"] > 0:
        st.success(f"**Best deal: {best['name']}** — effective cost {money(best['compare_cost'])} is "
                   f"**{'slightly' if best['deal'] < 0.005 else format(best['deal'], '.0%')} below** its fair middle estimate of "
                   f"{money(best['mid'])}.{close_note}", icon="🏆")
    else:
        st.warning(f"**None of these is below its fair estimate.** The closest is **{best['name']}**, "
                   f"{-best['deal']:.0%} above its middle estimate of {money(best['mid'])}.", icon="⚠️")

    table = pd.DataFrame([{
        "Rank": i + 1, "Apartment": r["name"],
        "Unit": f"{beds_label(r['unit'].bedrooms)} / {r['unit'].bathrooms:g} bath",
        "Matched address": r["geo"]["label"].split(",")[0].title(),
        "Neighborhood": r["area"],
        "Asking": r["unit"].asking, "Effective cost": r["compare_cost"],
        "Fair range": f"{money(r['lo'])} – {money(r['hi'])}", "Middle estimate": r["mid"],
        "vs. fair": -r["deal"], "Verdict": r["verdict"],
        "All-in monthly": r["cost"]["all_in_monthly"],
        "Notes": ", ".join(n for n, flag in [
            ("stabilized building", r["bfeat"].get("stabilized") == 1),
            ("no building record", r["bld"] is None),
            ("outside training area", r["geo"].get("zip") not in model.train_zips)] if flag),
    } for i, r in enumerate(results)])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Asking": st.column_config.NumberColumn("Asking", format="$%d"),
        "Effective cost": st.column_config.NumberColumn("Effective cost", format="$%d",
                                                        help="Rent after free months + broker fee spread over the lease + monthly fees"),
        "Middle estimate": st.column_config.NumberColumn("Middle estimate", format="$%d"),
        "vs. fair": st.column_config.NumberColumn("vs. fair", format="percent",
                                                  help="Effective cost vs. the middle estimate. Negative = cheaper than fair."),
        "All-in monthly": st.column_config.NumberColumn("All-in monthly", format="$%d", help="Effective cost + utilities"),
    })

    # Range plot: each apartment's fair range, middle estimate and effective cost.
    plot = pd.DataFrame([{"name": r["name"], "lo": r["lo"], "mid": r["mid"], "hi": r["hi"], "cost": r["compare_cost"],
                          "verdict": r["verdict"], "deal": -r["deal"]} for r in results])
    order = plot["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None)
    tip = [alt.Tooltip("name:N", title="Apartment"), alt.Tooltip("lo:Q", title="P25", format="$,.0f"),
           alt.Tooltip("mid:Q", title="Middle", format="$,.0f"), alt.Tooltip("hi:Q", title="P75", format="$,.0f"),
           alt.Tooltip("cost:Q", title="Effective cost", format="$,.0f"), alt.Tooltip("deal:Q", title="vs. fair", format="+.0%")]
    base = alt.Chart(plot).encode(y=y, tooltip=tip)
    chart = (base.mark_rule(strokeWidth=14, color=BAND, strokeCap="round").encode(
                 x=alt.X("lo:Q", title="Monthly rent", axis=alt.Axis(format="$,.0f"), scale=alt.Scale(zero=False)), x2="hi:Q")
             + base.mark_tick(thickness=2, size=24, color=BLUE).encode(x="mid:Q")
             + base.mark_point(filled=True, size=110, color=RED, stroke="white", strokeWidth=2).encode(x="cost:Q"))
    st.markdown("#### Effective cost vs. fair range")
    st.caption("Light band = fair range (P25–P75) · blue tick = middle estimate · red dot = effective cost. "
               "Dots left of the band are below market.")
    st.altair_chart(chart.properties(height=max(120, 48 * len(plot))), width="stretch")

    # Map
    pts = pd.DataFrame([{"lat": r["geo"]["lat"], "lon": r["geo"]["lon"], "rank": str(i + 1),
                         "tip": f"#{i + 1} {r['name']} — {money(r['compare_cost'])} ({-r['deal']:+.0%} vs. fair)"}
                        for i, r in enumerate(results)])
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=pts["lat"].mean(), longitude=pts["lon"].mean(),
                                         zoom=13 if len(pts) == 1 else 12),
        layers=[pdk.Layer("ScatterplotLayer", data=pts, get_position="[lon, lat]", get_fill_color=[37, 125, 224, 230],
                          get_radius=60, radius_min_pixels=11, pickable=True, stroked=True,
                          get_line_color=[255, 255, 255], line_width_min_pixels=2),
                pdk.Layer("TextLayer", data=pts, get_position="[lon, lat]", get_text="rank", get_size=14,
                          get_color=[255, 255, 255], get_alignment_baseline="'center'")],
        tooltip={"text": "{tip}"},
    ), key="compare_map")

    # Drill-down
    st.markdown("#### Details")
    pick = st.selectbox("Show the full evaluation for", [r["name"] for r in results], key="c_pick")
    render_result(next(r for r in results if r["name"] == pick), key="compare_detail")


# ---------------------------------------------------------------- tab 3: amenity premiums
PREMIUM_GROUPS = {
    "Laundry (choose one per apartment)": [(o, DEFAULT_LAUNDRY_PCT[o]) for o in LAUNDRY_OPTIONS[1:]],
    "Private outdoor space (choose one per apartment)": [(o, DEFAULT_OUTDOOR_PCT[o]) for o in OUTDOOR_OPTIONS[1:]],
    "Other amenities": list(DEFAULT_PREMIUMS_PCT.items()),
}


def tab_premiums() -> dict[str, float]:
    """Sliders for every premium; returns {amenity: %}. Values persist across tabs via widget keys."""
    st.markdown(
        "The listing data has no amenity information, so the model's estimate reflects a **typical** comparable "
        "apartment. Amenities you select are added on top as a percentage of that estimate. These settings apply to "
        "both the Evaluate and Compare tabs.")
    st.caption("Where a published NYC estimate exists (in-unit laundry, dishwasher, doorman) it informs the default, "
               "discounted heavily because amenities come bundled and the model already accounts for building age, "
               "renovation and elevators. The rest are rules of thumb. Hover over the ⓘ on each slider for its source. "
               "Elevator vs. walk-up isn't listed because it's already in the model.")
    if st.button("Reset to defaults"):
        for items in PREMIUM_GROUPS.values():
            for name, default in items:
                st.session_state[f"prem_{name}"] = default
    premiums: dict[str, float] = {}
    for group, items in PREMIUM_GROUPS.items():
        st.markdown(f"**{group}**")
        # One st.columns row per 3 sliders, so they stack in reading order on phones.
        for row_start in range(0, len(items), 3):
            cols = st.columns(3)
            for col, (name, default) in zip(cols, items[row_start:row_start + 3]):
                st.session_state.setdefault(f"prem_{name}", default)
                premiums[name] = col.slider(name, 0.0, 15.0, step=0.5, format="%.1f%%",
                                            key=f"prem_{name}", help=PREMIUM_SOURCES.get(name))
    return premiums


# ---------------------------------------------------------------- tab 4: about & methods
def tab_about() -> None:
    m = model.metrics
    cv = m.get("cv5_grouped_calibrated", {})
    th = m.get("time_holdout_calibrated", {})
    st.markdown(f"""
#### What "fair" means here
The estimate is what comparable Brooklyn apartments are **asking**, not a legal rent and not a judgment of
what an apartment is "worth". The fair range is the middle 50% of likely asking rents for a unit like the one
you describe: about a quarter of similar apartments ask less, and a quarter ask more.

#### What the verdicts mean
Each evaluation compares the apartment's cost with its fair range:

| Verdict | Rule | What it means |
|---|---|---|
| **Below market** | Cost is under the bottom of the fair range | Cheaper than about 75% of comparable listings |
| **Within fair range** | Cost is inside the range | Typical: half of comparable listings fall in this band |
| **Above market** | Cost is over the top of the range | Pricier than about 75% of comparable listings |

- **What counts as the cost.** With only an asking rent entered, the verdict uses the asking rent ("Asking: …").
  If you add free months, a broker fee or monthly fees, it uses the **effective cost** ("Effective cost: …"): rent
  after free months, plus broker and move-in fees spread over the lease, plus monthly fees. Utilities appear in the
  all-in monthly cost but don't affect the verdict, because listings don't consistently say what's included.
- **The percentage under the verdict** (e.g. "−5% vs. middle estimate") compares the cost with the middle
  estimate, not with the range edges. Green means cheaper than the middle estimate.
- **"Above market" doesn't mean overpriced.** By design, a quarter of comparable listings are above the range,
  and the data can't see condition, light, views, layout or renovation quality. Treat it as a prompt to ask what
  makes this apartment cost more.
- **"Below market" deserves a second look too.** It may be a good deal, or it may reflect something the data
  misses: condition problems, a listing error, or a rent-stabilized unit. If the building has the stabilization
  warning, a low rent may be the legal rent rather than a bargain.
- **Near the edges, it's a coin flip.** The middle estimate's typical error is about 12%, so a cost just past a
  range edge isn't meaningfully different from one just inside it.
- **In the Compare tab**, apartments are ranked by how far their effective cost sits below **their own** middle
  estimate, so a "Within fair range" apartment 8% under its estimate ranks above one 2% under. Gaps of under 5
  points are flagged as roughly tied.

#### How the range affects the verdict
The fair range isn't a fixed band around the middle estimate. Its width and shape depend on how much comparable
listings vary, and that changes the verdict a given rent gets.

- **Width varies by apartment.** A typical range spans about 20% of the middle estimate, from about 10% to
  about 34%:
  - **Narrower:** studios, and units in new, elevator or condo buildings, which tend to be priced alike.
  - **Wider:** walk-ups and 1–2 family houses, where condition and renovation differ from unit to unit; very large
    apartments; and neighborhoods with mixed housing such as Cobble Hill and Red Hook.

  In a narrow range a small premium already reads as "Above market". In a wide one, the same premium can still
  be "Within fair range".
- **Ranges usually reach further up than down.** Asking rents spread out more on the high side, since renovated
  and luxury units pull the top up. For a typical apartment the range runs about 7–8% below the middle estimate
  and about 12% above it, and about 7 in 10 apartments have more room above than below. So a rent 10% above the
  middle estimate is often still "Within fair range", while 10% below is more likely "Below market".
- **The middle estimate isn't the center of the range.** That's why the percentage and the verdict can seem to
  disagree: "−3%" can be "Below market" when the lower part of the range is narrow, and "+10%" can be "Within fair
  range" when the upper part is wide.
- **Amenities shift the whole range.** Each amenity you select scales the bottom, middle and top of the range
  up together, so adding amenities can move a verdict from "Above market" to "Within fair range".
- **A wide range is a less decisive verdict.** If the range is wide relative to the rent, "Within fair range"
  tells you less. Look at where the cost sits in the band on the range chart, and check the comparable listings.

#### How accurate it is
Tested on listings from buildings the model never saw during training:

| Measure | Result |
|---|---|
| Typical error of the middle estimate | **{money(cv.get('mae', 0))}** ({cv.get('mape', 0):.0%}) |
| Real asking rents inside the fair range | **{cv.get('coverage_p25_p75', 0):.0%}** (target 50%) |
| Typical width of the fair range | {money(cv.get('median_range_width', 0))} |
| Error on the newest 20% of listings | {money(th.get('mae', 0))} ({th.get('mape', 0):.0%}) |
| For comparison: ZIP + bedroom median | {money(m.get('baseline_zip_bed_median_mae', 0))} error |

When comparing apartments, differences of a few percent are within this error, so treat close calls as ties.

#### How it was built
1. **Listings.** {model.n_train:,} Brooklyn rental listings (pulled {pd.Timestamp(model.date_range[1]):%B %Y}) from the
   [Rentcast](https://developers.rentcast.io) API, cleaned of room shares and implausible values.
2. **Buildings.** Each listing is matched to its tax lot with
   [NYC Planning GeoSearch](https://geosearch.planninglabs.nyc/) and joined to public data:
   - building age, size and type ([PLUTO](https://data.cityofnewyork.us/d/64uk-42ks))
   - major renovations ([DOB NOW filings](https://data.cityofnewyork.us/d/w9ak-ipjd))
   - housing-code violations ([HPD](https://data.cityofnewyork.us/d/wvxf-dwi5))
   - rent-stabilized buildings ([Rent Guidelines Board list](https://rentguidelinesboard.cityofnewyork.us/resources/rent-stabilized-building-lists/))
3. **Location.**
   - subway access ([MTA](https://data.ny.gov/d/39hk-dx4f))
   - distance to parks ([NYC Parks](https://data.cityofnewyork.us/d/enfh-gkve))
   - 311 noise complaints ([311](https://data.cityofnewyork.us/d/erm2-nwe9)) and felonies ([NYPD](https://data.cityofnewyork.us/d/5uac-w243)) nearby
   - distance to Manhattan
   - the neighborhood's median rent ([StreetEasy](https://streeteasy.com/blog/data-dashboard))
4. **Time.** Older listings are adjusted to today's prices with the
   [Zillow Observed Rent Index](https://www.zillow.com/research/data/) for their ZIP code.
5. **Model.** Gradient-boosted trees (scikit-learn) predict the 25th, 50th and 75th percentile of rent:
   - More bedrooms, bathrooms or space can never lower the estimate.
   - Listings are weighted so large new buildings with dozens of listings don't drown out brownstones and walk-ups.
   - The range is calibrated so about 25% of real prices fall on each side.
6. **Explanations.** SHAP values break each estimate into the dollar effect of each factor.
7. **Comparable listings.** The most similar nearby listings with the same bedroom count, ranked by distance,
   bathrooms and size.
8. **Deals.** In the Compare tab, each apartment's effective cost (rent after free months, plus broker fees
   spread over the lease and monthly fees) is compared with its own fair middle estimate.

#### What was tried and didn't make the cut
Every change was tested on buildings held out from training. Ideas that didn't improve accuracy were dropped:
- the median rent of nearby similar listings
- floor number
- assessed building value
- dropping stale listings
- fitting amenity premiums from the Census American Housing Survey: too few market-rate NYC renters, and
  confounded by location

More data in the same areas also showed diminishing returns. Most of the remaining error comes from things no
dataset records: condition, light, layout and renovation quality.

#### Limitations
- Asking rents, not signed leases. Concessions and negotiation aren't captured beyond what you enter.
- Amenity premiums are informed estimates, not fitted values.
- A building on the stabilized list doesn't mean every unit is stabilized. Only NYS HCR (DHCR) can confirm
  a unit's status.
- Estimates reflect the market when the data was last refreshed.

Source code: [github.com/willfisher27/rent_price_evaluator](https://github.com/willfisher27/rent_price_evaluator)
""")
    check = m.get("streeteasy_check") or []
    if check:
        st.markdown("#### Data check against StreetEasy")
        st.caption("Median of our last 3 months of listings (building-weighted) vs. StreetEasy's latest neighborhood "
                   "median, for neighborhoods with at least 30 listings. StreetEasy covers all unit sizes.")
        st.dataframe(pd.DataFrame(check).assign(diff=lambda d: d["diff_pct"].map("{:+.0%}".format))
                     [["area", "n", "our_median", "streeteasy_median", "diff"]],
                     hide_index=True, width="stretch", column_config={
                         "area": "Neighborhood", "n": "Our listings",
                         "our_median": st.column_config.NumberColumn("Our median", format="$%d"),
                         "streeteasy_median": st.column_config.NumberColumn("StreetEasy median", format="$%d"),
                         "diff": "Difference"})


# ---------------------------------------------------------------- page
def bridge_banner() -> str:
    """Simple line drawing of the Brooklyn Bridge (towers with pointed arches, cables, suspenders)."""
    brick, cable = "#A8432B", "#6B4A3A"
    deck, top = 118, 24
    towers = [(230, 286), (514, 570)]                  # x-extent of each tower
    tops = [(a + b) / 2 for a, b in towers]            # cable anchor x at each tower top
    parts = [f'<line x1="0" y1="{deck}" x2="800" y2="{deck}" stroke="{cable}" stroke-width="3"/>']
    # Main span: quadratic sag between tower tops (control x at the midpoint, so x is linear in t).
    x0, x1 = tops
    ctrl_y = 150
    parts.append(f'<path d="M{x0},{top} Q{(x0 + x1) / 2},{ctrl_y} {x1},{top}" fill="none" stroke="{cable}" stroke-width="2.5"/>')
    for i in range(1, 14):                             # vertical suspenders under the main span
        t = i / 14
        x = x0 + (x1 - x0) * t
        y = (1 - t) ** 2 * top + 2 * (1 - t) * t * ctrl_y + t ** 2 * top
        parts.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{deck}" stroke="{cable}" stroke-width="1" opacity="0.6"/>')
    # Side spans down to the shore, plus diagonal stays fanning from each tower.
    parts.append(f'<path d="M0,{deck - 8} Q{x0 * 0.6},{deck - 14} {x0},{top}" fill="none" stroke="{cable}" stroke-width="2.5"/>')
    parts.append(f'<path d="M{x1},{top} Q{x1 + (800 - x1) * 0.4},{deck - 14} 800,{deck - 8}" fill="none" stroke="{cable}" stroke-width="2.5"/>')
    for tx in tops:
        for dx in (-110, -70, 70, 110):
            parts.append(f'<line x1="{tx}" y1="{top + 4}" x2="{tx + dx}" y2="{deck}" stroke="{cable}" stroke-width="1" opacity="0.45"/>')
    # Towers: solid masonry with two pointed-arch openings and a cornice.
    for a, b in towers:
        w = b - a
        parts.append(f'<rect x="{a}" y="{top}" width="{w}" height="{deck - top}" fill="{brick}"/>')
        parts.append(f'<rect x="{a - 4}" y="{top - 6}" width="{w + 8}" height="8" fill="{brick}"/>')
        for ox in (a + 7, a + w / 2 + 3):
            ow = w / 2 - 10
            parts.append(f'<path d="M{ox},{deck} L{ox},62 Q{ox},48 {ox + ow / 2},40 Q{ox + ow},48 {ox + ow},62 L{ox + ow},{deck} Z" fill="#FFFCF7"/>')
    return (f'<svg viewBox="0 0 800 130" role="img" aria-label="Brooklyn Bridge" class="bk-bridge" '
            f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>')


# Brooklyn styling: faint brick pattern on the page, content on a paper panel, bridge banner.
# Colors come from .streamlit/config.toml; small-screen tweaks keep phones readable.
BRICK_TILE = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='60' height='30'%3E"
              "%3Cg fill='none' stroke='%23A8432B' stroke-opacity='0.13' stroke-width='1.5'%3E"
              "%3Cpath d='M0 .75H60M0 15.75H60M.75 0V15M30.75 15V30'/%3E%3C/g%3E%3C/svg%3E\")")
st.markdown(f"""
<style>
[data-testid="stApp"] {{ background-color: #F4EDE2; background-image: {BRICK_TILE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{
  background: #FFFCF7; border: 1px solid #DCCDB8; border-radius: 14px;
  box-shadow: 0 6px 24px rgba(74, 44, 30, 0.08);
  margin-top: 2.5rem; margin-bottom: 2.5rem; padding-top: 2rem;
}}
.bk-bridge {{ width: 100%; max-width: 560px; height: auto; display: block; margin: 0 0 -0.25rem -4px; }}
h1 {{ color: #8A3522 !important; letter-spacing: 0.01em; }}
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; padding-top: 1.25rem;
                                          margin-top: 3.25rem; border-radius: 10px; }}  /* toolbar sits on the brick */
  h1 {{ font-size: 2rem !important; }}
  h4 {{ font-size: 1.1rem !important; }}
  [data-testid="stMetricValue"] {{ font-size: 1.5rem !important; }}
}}
</style>
{bridge_banner()}
""", unsafe_allow_html=True)

st.title("Brooklyn Rent Evaluator")
st.markdown(f"""
**Find out how a Brooklyn apartment's asking rent compares.** Enter an address, the apartment's size and its
amenities. The evaluator estimates what comparable apartments rent for as a range, not a single number, and tells
you whether the asking rent is below, within or above it.

Estimates come from a model trained on {model.n_train:,} recent Brooklyn rental listings, combined with public data
on every building in the borough: age and renovations, housing-code violations, subway access, nearby parks, noise,
crime and neighborhood rent trends. Each estimate shows what drives it and the most similar nearby listings, and
warns you when a building likely contains rent-stabilized units.
""")
st.markdown("""
- **Evaluate:** a detailed look at one apartment.
- **Compare:** rank several apartments by how good a deal each is compared with its own fair price.
- **Amenities:** adjust how much amenities like in-unit laundry or a doorman add.
- **About & methods:** how accurate the estimates are and how they're made.
""")

tab_eval, tab_cmp, tab_prem, tab_info = st.tabs(
    ["Evaluate", "Compare", "Amenities", "About & methods"])
with tab_prem:  # rendered first so the other tabs can use the premiums
    premiums = tab_premiums()
with tab_eval:
    tab_single(premiums)
with tab_cmp:
    tab_compare(premiums)
with tab_info:
    tab_about()
