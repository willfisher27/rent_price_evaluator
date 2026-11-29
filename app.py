"""Brooklyn Fair-Rent Evaluator — Streamlit dashboard.

Run locally:  streamlit run app.py
Reads only files in data/app/ (never calls Rentcast).

Two tabs:
  Evaluate an apartment — fair-rent range, drivers, comps and neighborhood context for one unit.
  Compare apartments    — score several units against their own fair estimates and rank the deals.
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
                         OUTDOOR_OPTIONS, CostInputs, amenity_adjustment, deal_score, net_effective, verdict)

st.set_page_config(page_title="Brooklyn Fair Rent", page_icon="🏠", layout="wide")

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
    base = alt.Chart(strip).encode(y=alt.value(20))
    layers = [
        base.mark_rule(strokeWidth=14, color=BAND, strokeCap="round").encode(
            x=alt.X("lo:Q", scale=alt.Scale(domain=[x_min, x_max]), axis=alt.Axis(format="$,.0f", title=None, grid=False)),
            x2="hi:Q", tooltip=[alt.Tooltip("lo:Q", title="P25", format="$,.0f"), alt.Tooltip("hi:Q", title="P75", format="$,.0f")]),
        base.mark_tick(thickness=2, size=26, color=BLUE).encode(
            x="mid:Q", tooltip=[alt.Tooltip("mid:Q", title="Middle estimate", format="$,.0f")]),
    ]
    if marker:
        mk = alt.Chart(pd.DataFrame({"v": [marker], "label": [marker_label]})).encode(x="v:Q", y=alt.value(20))
        layers += [mk.mark_point(shape="triangle-down", size=160, filled=True, color=RED, yOffset=-16).encode(
                       tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("v:Q", title="Amount", format="$,.0f")]),
                   mk.mark_text(dy=-32, fontSize=12).encode(text="label:N")]
    return alt.layer(*layers).properties(height=60)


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
        bars = alt.Chart(contrib).encode(
            y=alt.Y("factor:N", sort=alt.EncodingSortField("dollars", op="sum", order="descending"), title=None),
            x=alt.X("dollars:Q", title="Effect on monthly rent", axis=alt.Axis(format="$,.0f")),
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
        st.dataframe(pd.DataFrame(facts.items(), columns=["", "Value"]), hide_index=True, width="stretch")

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
        )[["address", "bedrooms", "bathrooms", "sqft", "price", "price_adj", "distance", "status", "when"]]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "address": "Address", "bedrooms": "Beds", "bathrooms": "Baths",
            "sqft": st.column_config.NumberColumn("Sq ft", format="%d"),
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
COMPARE_COLUMNS = (["Name", "Address", "Beds", "Baths", "Sq ft", "Type", "Asking rent", "Laundry", "Outdoor space"]
                   + list(DEFAULT_PREMIUMS_PCT) + ["Free months", "Broker fee", "Monthly fees", "Utilities"])


def _blank_compare(n: int = 3) -> pd.DataFrame:
    row = {"Name": "", "Address": "", "Beds": 1, "Baths": 1.0, "Sq ft": None, "Type": "Apartment",
           "Asking rent": None, "Laundry": "No laundry", "Outdoor space": "No private outdoor space",
           **{a: False for a in DEFAULT_PREMIUMS_PCT},
           "Free months": 0.0, "Broker fee": 0, "Monthly fees": 0, "Utilities": 0}
    return pd.DataFrame([row] * n, columns=COMPARE_COLUMNS)


def _num(v, default=0.0) -> float:
    return default if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else float(v)


def tab_compare(premiums: dict[str, float]) -> None:
    st.caption("Add the apartments you're considering. Each is scored against **its own** fair-rent estimate, so a "
               "pricier apartment can still be the better deal. Rows without an address or asking rent are skipped.")
    c = st.columns([1, 5])
    lease = c[0].number_input("Lease length (months)", 1, 36, 12, key="c_lease")
    if "c_seed" not in st.session_state:
        st.session_state["c_seed"] = _blank_compare()
    edited = st.data_editor(
        st.session_state["c_seed"], key="c_table", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "Name": st.column_config.TextColumn("Name", help="Optional nickname, e.g. 'Hart St'"),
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

    rows = edited[edited["Address"].fillna("").str.strip().ne("") & (edited["Asking rent"].fillna(0) > 0)]
    if rows.empty:
        st.info("Fill in at least an address and asking rent for two or more apartments to compare them.")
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
                label=str(row["Name"]).strip() if isinstance(row["Name"], str) and row["Name"].strip() else str(row["Address"]).strip(),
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


# ---------------------------------------------------------------- page
st.title("Brooklyn Fair Rent")
st.caption(f"Market-rate estimates from {model.n_train:,} Brooklyn rental listings "
           f"({model.date_range[0]} to {model.date_range[1]}), plus NYC building, violation, subway, park, noise and crime data.")

with st.expander("Amenity premiums (apply to both tabs)"):
    st.caption("Rough rules of thumb, as % of the estimate — the listing data has no amenity info. "
               "Elevator vs. walk-up is already in the model.")
    # Laundry and outdoor choices first, then the other amenities, flowing across 5 columns.
    c = st.columns(5)
    sliders = ([(o, DEFAULT_LAUNDRY_PCT[o]) for o in LAUNDRY_OPTIONS[1:]]
               + [(o, DEFAULT_OUTDOOR_PCT[o]) for o in OUTDOOR_OPTIONS[1:]]
               + list(DEFAULT_PREMIUMS_PCT.items()))
    premiums = {name: c[i % 5].slider(name, 0.0, 15.0, default, 0.5, key=f"prem_{name}")
                for i, (name, default) in enumerate(sliders)}

tab1, tab2 = st.tabs(["Evaluate an apartment", "Compare apartments"])
with tab1:
    tab_single(premiums)
with tab2:
    tab_compare(premiums)

with st.expander("About these estimates"):
    m = model.metrics
    cv = m.get("cv5_grouped_calibrated", {})
    st.markdown(f"""
- **What "fair" means here:** what comparable Brooklyn apartments are *asking*, not a legal rent. The range is the
  middle 50% of likely asking rents for a unit like this.
- **Accuracy:** on listings the model never saw (from different buildings), the middle estimate is off by
  **{money(cv.get('mae', 0))}** on average (**{cv.get('mape', 0):.0%}**), and **{cv.get('coverage_p25_p75', 0):.0%}** of real
  prices fall inside the range. A simple ZIP + bedroom median is off by about {money(m.get('baseline_zip_bed_median_mae', 0))}.
- **Comparing apartments:** each is scored by how far its *effective cost* (rent after free months, plus broker fee
  spread over the lease and monthly fees) sits below its own fair middle estimate. Differences of a few percent are
  within the model's error, so treat close calls as ties.
- **Big buildings are down-weighted** (1/√listings per building), so new lease-up buildings with dozens of listings
  don't drown out brownstones and walk-ups.
- **Training data:** {model.n_train:,} listings across {len(model.train_zips)} Brooklyn ZIPs (Rentcast), joined to NYC PLUTO,
  HPD violations, DOB filings, the 2025 rent-stabilized building list, MTA subway stations, parks, 311 noise
  complaints and NYPD felony data. The StreetEasy neighborhood median is a model input; Zillow adjusts older
  listings to today's prices.
- **Not in the data:** amenities (applied as your adjustable premiums), unit condition, views, light, floor level.
- **Asking ≠ signed rent.** Concessions and negotiation can lower what tenants actually pay.
""")
    check = m.get("streeteasy_check") or []
    if check:
        st.markdown("**Data check vs. StreetEasy** — median of our last 3 months of listings vs. StreetEasy's latest neighborhood median (all unit sizes):")
        st.dataframe(pd.DataFrame(check).assign(diff=lambda d: d["diff_pct"].map("{:+.0%}".format))
                     [["area", "n", "our_median", "streeteasy_median", "diff"]],
                     hide_index=True, width="stretch", column_config={
                         "area": "Neighborhood", "n": "Our listings",
                         "our_median": st.column_config.NumberColumn("Our median", format="$%d"),
                         "streeteasy_median": st.column_config.NumberColumn("StreetEasy median", format="$%d"),
                         "diff": "Difference"})
