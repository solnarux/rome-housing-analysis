import json
import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pyproj import Transformer
from shapely.geometry import Point
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Rome Housing & Amenity Explorer",
    page_icon="🏛️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Design Tokens & Constants
# ---------------------------------------------------------------------------
TERRACOTTA = "#C85A32"   # Short-Term / Tourism accent
TIBER_BLUE = "#24527A"   # Long-Term / Residential accent
WARM_SLATE = "#5C6770"

ROME_EPSG = 32633
ROME_CENTER_LATLON = (41.8955, 12.4823)  # Piazza Venezia / Campidoglio
DEFAULT_PIN = (41.8992, 12.4731)         # Piazza Navona

PRESET_LOCATIONS = {
    "Piazza Navona": (41.8992, 12.4731),
    "Trastevere": (41.8897, 12.4700),
    "Prati": (41.9082, 12.4638),
    "San Lorenzo": (41.8980, 12.5137),
    "EUR": (41.8336, 12.4703),
    "Montesacro": (41.9380, 12.5347),
}

BASEMAPS = {
    "Street Map": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        "Tiles &copy; Esri",
    ),
    "Light Canvas": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "Tiles &copy; Esri",
    ),
}

LABEL_MAP = {
    "dist_to_center_m": "Distance to Center (Piazza Venezia)",
    "dist_nearest_monuments_m": "Distance to Nearest Monument",
    "dist_nearest_metro_m": "Distance to Nearest Metro",
    "dist_nearest_parks_m": "Distance to Nearest Park",
    "monuments_within_500m": "Monuments within 500m",
    "food_nightlife_within_500m": "Food & Nightlife within 500m",
    "supermarkets_within_500m": "Supermarkets within 500m",
    "public_transit_within_500m": "Bus/Tram Stops within 500m",
}

# ---------------------------------------------------------------------------
# Custom CSS Polish
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Editorial Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #24527A 0%, #1C3B57 60%, #3E2F2B 100%);
        color: #FAF8F5;
        padding: 1.75rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(28, 59, 87, 0.14);
    }
    .hero-banner h1 {
        font-family: 'Fraunces', serif;
        font-size: 2.15rem;
        font-weight: 700;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0 0 0.9rem 0;
        font-size: 0.98rem;
        color: rgba(250, 248, 245, 0.88);
        max-width: 820px;
        line-height: 1.5;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #FAF8F5;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        letter-spacing: 0.02em;
    }

    /* Elevated Metric Cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E8E1D9;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 8px rgba(30, 37, 43, 0.04);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #5C6770;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1E252B;
    }

    /* Cleaner Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #E5DDD3;
        padding-bottom: 0.2rem;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 1.2rem;
        border-radius: 10px 10px 0 0;
        font-weight: 600;
        font-size: 0.94rem;
        color: #5C6770;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF;
        color: #C85A32;
        border-bottom: 3px solid #C85A32;
    }

    /* Section & Insight Cards */
    .insight-card {
        background: #FFFFFF;
        border: 1px solid #E8E1D9;
        border-left: 4px solid #C85A32;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(30, 37, 43, 0.03);
    }
    .insight-card.blue {
        border-left-color: #24527A;
    }
    .insight-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #5C6770;
        margin-bottom: 0.2rem;
    }
    .insight-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1E252B;
    }
    .insight-sub {
        font-size: 0.84rem;
        color: #5C6770;
        margin-top: 0.15rem;
    }

    /* Occupancy Progress Gauge */
    .occ-box {
        background: #FFFFFF;
        border: 1px solid #E8E1D9;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin: 0.75rem 0 1rem 0;
        box-shadow: 0 2px 8px rgba(30, 37, 43, 0.04);
    }
    .occ-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.45rem;
    }
    .occ-track {
        width: 100%;
        height: 12px;
        background: #EDE7DF;
        border-radius: 999px;
        overflow: hidden;
    }
    .occ-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .occ-caption {
        font-size: 0.83rem;
        color: #5C6770;
        margin-top: 0.5rem;
    }

    /* Zone Badge */
    .zone-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: #F2EDE6;
        border: 1px solid #E2D9CE;
        color: #1E252B;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.4rem 0 0.8rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_datasets():
    st_df = gpd.read_parquet("data/processed/roma_short_term_enriched.parquet")
    lt_df = gpd.read_parquet("data/processed/roma_long_term_enriched.parquet")

    municipi_wgs84 = gpd.read_file("data/external/neighbourhoods.geojson").to_crs("EPSG:4326")
    municipi_metric = municipi_wgs84.to_crs(epsg=ROME_EPSG).rename(
        columns={"neighbourhood": "municipio"}
    )
    geojson_dict = json.loads(municipi_wgs84.to_json())

    st_agg = st_df.groupby("municipio").agg(
        st_count=("id", "count"),
        median_nightly_eur=("nightly_price_eur", "median"),
    )
    lt_agg = lt_df.groupby("municipio").agg(
        lt_count=("listing_id", "count"),
        median_monthly_rent=("monthly_rent_eur", "median"),
        median_rent_sqm=("rent_per_sqm", "median"),
        median_airbnb_500m=("airbnb_within_500m", "median"),
    )

    summary = (
        municipi_metric[["municipio"]]
        .merge(st_agg, on="municipio", how="left")
        .merge(lt_agg, on="municipio", how="left")
    )
    summary["break_even_nights"] = (
        summary["median_monthly_rent"] / summary["median_nightly_eur"]
    ).round(1)

    return st_df, lt_df, municipi_wgs84, municipi_metric, geojson_dict, summary


@st.cache_resource
def load_models_and_spatial_index():
    rf_st = joblib.load("models/rf_short_term.joblib")
    rf_lt = joblib.load("models/rf_long_term.joblib")

    # Single-row web inference is faster on 1 thread and avoids Python 3.14 thread-pool warnings
    rf_st.named_steps["model"].n_jobs = 1
    rf_lt.named_steps["model"].n_jobs = 1

    with open("models/model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    poi_coords = {}
    layers = [
        "metro",
        "parks",
        "monuments",
        "supermarkets",
        "public_transit",
        "food_nightlife",
    ]
    for layer in layers:
        gdf = gpd.read_file("data/external/roma_pois.gpkg", layer=layer)
        pts = gdf.geometry.centroid
        poi_coords[layer] = (pts.x.to_numpy(dtype=float), pts.y.to_numpy(dtype=float))

    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{ROME_EPSG}", always_xy=True)
    center_xy = transformer.transform(ROME_CENTER_LATLON[1], ROME_CENTER_LATLON[0])

    return rf_st, rf_lt, meta, poi_coords, transformer, center_xy


@st.cache_data
def load_report_tables():
    metrics_df = pd.read_csv("models/model_metrics.csv")
    perm_df = pd.read_csv("models/perm_importance.csv")
    ols_df = pd.read_csv("models/ols_summary.csv")
    return metrics_df, perm_df, ols_df


def compute_point_features(lat: float, lon: float, poi_coords, airbnb_xy, transformer, center_xy, municipi_metric):
    """Computes exact metric distances and 500m counts for any clicked coordinate in Rome."""
    px_m, py_m = transformer.transform(lon, lat)
    pt_geom = Point(px_m, py_m)

    matched = municipi_metric[municipi_metric.geometry.contains(pt_geom)]
    municipio_name = matched["municipio"].iloc[0] if not matched.empty else "Outside Municipi Bounds"

    features = {
        "dist_to_center_m": round(float(np.hypot(px_m - center_xy[0], py_m - center_xy[1])), 1),
    }

    for layer in ["metro", "parks", "monuments"]:
        xs, ys = poi_coords[layer]
        features[f"dist_nearest_{layer}_m"] = round(float(np.min(np.hypot(xs - px_m, ys - py_m))), 1)

    for layer in ["supermarkets", "public_transit", "monuments", "food_nightlife"]:
        xs, ys = poi_coords[layer]
        features[f"{layer}_within_500m"] = int(np.sum(np.hypot(xs - px_m, ys - py_m) <= 500.0))

    ab_x, ab_y = airbnb_xy
    airbnb_500m = int(np.sum(np.hypot(ab_x - px_m, ab_y - py_m) <= 500.0))

    return features, municipio_name, airbnb_500m


# ---------------------------------------------------------------------------
# Load Assets
# ---------------------------------------------------------------------------
st_df, lt_df, municipi_wgs84, municipi_metric, geojson_dict, summary = load_datasets()
rf_st, rf_lt, meta, poi_coords, transformer, center_xy = load_models_and_spatial_index()
metrics_df, perm_df, ols_df = load_report_tables()

airbnb_xy = (
    st_df.geometry.x.to_numpy(dtype=float),
    st_df.geometry.y.to_numpy(dtype=float),
)

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>Rome Housing &amp; Amenity Scoring</h1>
        <p>
            Comparing how tourists and long-term residents value the exact same streets across Rome's
            15 Municipi, combining Inside Airbnb, scraped residential leases, and OpenStreetMap urban amenities.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">Metric CRS: EPSG:32633</span>
            <span class="hero-pill">{len(st_df):,} Short-Term Stays</span>
            <span class="hero-pill">{len(lt_df):,} Long-Term Rentals</span>
            <span class="hero-pill">Random Forest + Controlled OLS</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🗺️  Rome Market Explorer",
    "📍  Live Rent vs. Airbnb Predictor",
    "📊  Amenity Drivers & Evidence",
])

# ===========================================================================
# TAB 1: ROME MARKET EXPLORER
# ===========================================================================
with tab1:
    city_nightly = st_df["nightly_price_eur"].median()
    city_rent_sqm = lt_df["rent_per_sqm"].median()
    city_monthly = lt_df["monthly_rent_eur"].median()
    city_be = city_monthly / city_nightly

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Short-Term Supply", f"{len(st_df):,}", "Entire homes")
    k2.metric("Long-Term Sample", f"{len(lt_df):,}", "Residential leases")
    k3.metric("Median Nightly Rate", f"€{city_nightly:,.0f}", "per night")
    k4.metric("Median Monthly Rent", f"€{city_monthly:,.0f}", f"€{city_rent_sqm:.2f} / m²")
    k5.metric("City Break-Even", f"{city_be:.1f} nights", f"{city_be / 30 * 100:.0f}% occupancy")

    st.markdown("")

    metric_options = {
        "Break-Even Nights / Month": ("break_even_nights", "RdYlGn_r"),
        "Short-Term: Median Nightly Rate (€)": ("median_nightly_eur", "YlOrRd"),
        "Long-Term: Median Rent (€/m²)": ("median_rent_sqm", "YlGnBu"),
        "Tourist Density: Median Airbnbs within 500m": ("median_airbnb_500m", "Magma_r"),
    }

    with st.container(border=True):
        c_ctrl1, c_ctrl2 = st.columns([2.2, 1])
        selected_label = c_ctrl1.selectbox("Map indicator", list(metric_options.keys()))
        min_lt_sample = c_ctrl2.slider(
            "Minimum long-term sample per Municipio", min_value=1, max_value=15, value=5
        )

    col_name, color_scale = metric_options[selected_label]
    map_df = summary.copy()
    if col_name in {"break_even_nights", "median_rent_sqm", "median_airbnb_500m"}:
        map_df.loc[map_df["lt_count"].fillna(0) < min_lt_sample, col_name] = np.nan

    col_map_main, col_side_cards = st.columns([2.4, 1], gap="large")

    with col_map_main:
        fig_map = px.choropleth_map(
            map_df,
            geojson=geojson_dict,
            locations="municipio",
            featureidkey="properties.neighbourhood",
            color=col_name,
            color_continuous_scale=color_scale,
            map_style="carto-positron",
            zoom=10.15,
            center={"lat": 41.8955, "lon": 12.4823},
            opacity=0.72,
            hover_name="municipio",
            hover_data={
                "st_count": ":,",
                "lt_count": ":,",
                "median_nightly_eur": ":.0f",
                "median_monthly_rent": ":.0f",
                "median_rent_sqm": ":.2f",
                "break_even_nights": ":.1f",
            },
            labels={
                "st_count": "Short-Term Count",
                "lt_count": "Long-Term Count",
                "median_nightly_eur": "Median Nightly (€)",
                "median_monthly_rent": "Median Monthly Rent (€)",
                "median_rent_sqm": "Median Rent (€/m²)",
                "break_even_nights": "Break-Even Nights",
            },
        )
        fig_map.update_layout(
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            height=520,
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_colorbar=dict(
                title="",
                thickness=14,
                len=0.72,
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#E8E1D9",
                borderwidth=1,
            ),
        )
        st.plotly_chart(fig_map, width="stretch")

    with col_side_cards:
        valid_zones = map_df.dropna(subset=["break_even_nights"])
        st.markdown("#### Market Snapshot")

        if not valid_zones.empty:
            low_row = valid_zones.loc[valid_zones["break_even_nights"].idxmin()]
            high_row = valid_zones.loc[valid_zones["break_even_nights"].idxmax()]
            top_st = summary.loc[summary["st_count"].idxmax()]

            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-title">Strongest Short-Term Arbitrage</div>
                    <div class="insight-value">{low_row['municipio']}</div>
                    <div class="insight-sub">
                        Breaks even in <b>{low_row['break_even_nights']:.1f} nights/mo</b>
                        (€{low_row['median_nightly_eur']:.0f}/night vs. €{low_row['median_monthly_rent']:,.0f}/mo)
                    </div>
                </div>
                <div class="insight-card blue">
                    <div class="insight-title">Most Residential-Favorable</div>
                    <div class="insight-value">{high_row['municipio']}</div>
                    <div class="insight-sub">
                        Requires <b>{high_row['break_even_nights']:.1f} nights/mo</b>
                        (€{high_row['median_nightly_eur']:.0f}/night vs. €{high_row['median_monthly_rent']:,.0f}/mo)
                    </div>
                </div>
                <div class="insight-card">
                    <div class="insight-title">Highest Tourist Concentration</div>
                    <div class="insight-value">{top_st['municipio']}</div>
                    <div class="insight-sub">
                        <b>{int(top_st['st_count']):,}</b> active entire-home listings
                        ({top_st['st_count'] / len(st_df) * 100:.1f}% of Rome's supply)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "Break-Even Nights = Median Long-Term Monthly Rent ÷ Median Short-Term Nightly Rate. "
            "Lower values signal stronger financial incentive to shift apartments toward short-term stays."
        )

    st.subheader("Municipio Breakdown")
    st.dataframe(
        summary.sort_values("break_even_nights").reset_index(drop=True),
        width="stretch",
        hide_index=True,
        column_config={
            "municipio": st.column_config.TextColumn("Municipio", width="medium"),
            "st_count": st.column_config.NumberColumn("Short-Term Listings", format="%d"),
            "lt_count": st.column_config.NumberColumn("Long-Term Rentals", format="%d"),
            "median_nightly_eur": st.column_config.NumberColumn("Median Nightly", format="€%.0f"),
            "median_monthly_rent": st.column_config.NumberColumn("Median Rent / mo", format="€%,.0f"),
            "median_rent_sqm": st.column_config.NumberColumn("Rent / m²", format="€%.2f"),
            "median_airbnb_500m": st.column_config.NumberColumn("Airbnbs (500m)", format="%.0f"),
            "break_even_nights": st.column_config.ProgressColumn(
                "Break-Even Nights",
                format="%.1f nights",
                min_value=0,
                max_value=30,
            ),
        },
    )

# ===========================================================================
# TAB 2: LIVE CLICK-TO-PREDICT BREAK-EVEN CALCULATOR
# ===========================================================================
with tab2:
    if "clicked_coords" not in st.session_state:
        st.session_state["clicked_coords"] = DEFAULT_PIN
    if "last_map_click" not in st.session_state:
        st.session_state["last_map_click"] = None

    # Quick-jump neighborhood presets
    st.markdown("**Quick-jump to a Rome neighborhood** (or click anywhere on the map below):")
    preset_cols = st.columns(len(PRESET_LOCATIONS))
    for col, (place_name, coords) in zip(preset_cols, PRESET_LOCATIONS.items()):
        if col.button(place_name, key=f"preset_{place_name}"):
            st.session_state["clicked_coords"] = coords
            st.rerun()

    lat, lon = st.session_state["clicked_coords"]

    col_map, col_pred = st.columns([1.22, 1.0], gap="large")

    with col_map:
        h_left, h_right = st.columns([2, 1])
        h_left.subheader("Interactive Location Picker")
        basemap_choice = h_right.selectbox(
            "Basemap", list(BASEMAPS.keys()), label_visibility="collapsed"
        )
        tile_url, tile_attr = BASEMAPS[basemap_choice]

        m = folium.Map(location=[lat, lon], zoom_start=13, tiles=None)
        folium.TileLayer(tiles=tile_url, attr=tile_attr, name=basemap_choice).add_to(m)

        folium.GeoJson(
            geojson_dict,
            name="Municipi",
            style_function=lambda _: {
                "fillColor": "transparent",
                "color": "#4A5560",
                "weight": 1.2,
                "dashArray": "4",
            },
            tooltip=folium.GeoJsonTooltip(fields=["neighbourhood"], aliases=["Zone:"]),
        ).add_to(m)

        folium.Circle(
            location=[lat, lon],
            radius=500,
            color=TERRACOTTA,
            weight=2,
            fill=True,
            fill_color=TERRACOTTA,
            fill_opacity=0.14,
            tooltip="500m Amenity Buffer",
        ).add_to(m)
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color="darkred", icon="home", prefix="fa"),
            tooltip=f"Selected Pin: {lat:.4f}, {lon:.4f}",
        ).add_to(m)

        map_state = st_folium(
            m,
            height=540,
            width=None,
            returned_objects=["last_clicked"],
            key="rome_click_map",
        )

        if map_state and map_state.get("last_clicked"):
            new_click = (
                round(map_state["last_clicked"]["lat"], 6),
                round(map_state["last_clicked"]["lng"], 6),
            )
            if new_click != st.session_state["last_map_click"]:
                st.session_state["last_map_click"] = new_click
                st.session_state["clicked_coords"] = new_click
                st.rerun()

    with col_pred:
        st.subheader("Apartment Specs & Valuation")

        with st.container(border=True):
            r1, r2 = st.columns(2)
            surface_sqm = r1.slider("Surface Area (m²)", min_value=25, max_value=220, value=70, step=5)
            rooms = r2.number_input("Total Rooms", min_value=1, max_value=7, value=3)

            r3, r4 = st.columns(2)
            bathrooms = r3.number_input("Bathrooms", min_value=1, max_value=4, value=1)
            has_elevator = r4.toggle("Building has elevator", value=True)

            r5, r6 = st.columns(2)
            bedrooms = r5.number_input("Airbnb Bedrooms", min_value=0, max_value=6, value=max(1, rooms - 1))
            accommodates = r6.number_input("Airbnb Guests Capacity", min_value=1, max_value=12, value=max(2, bedrooms * 2))

        spatial_vals, municipio_name, airbnb_500m = compute_point_features(
            lat, lon, poi_coords, airbnb_xy, transformer, center_xy, municipi_metric
        )

        # Assemble exact feature vectors matching Notebook 03 schemas
        st_input = {**meta["st_defaults"], **spatial_vals}
        st_input["bedrooms"] = float(bedrooms)
        st_input["accommodates"] = float(accommodates)
        X_st = pd.DataFrame([st_input])[meta["st_features"]]

        lt_input = {**meta["lt_defaults"], **spatial_vals}
        lt_input["surface_sqm"] = float(surface_sqm)
        lt_input["rooms"] = float(rooms)
        lt_input["bathrooms"] = float(bathrooms)
        lt_input["has_elevator"] = int(has_elevator)
        X_lt = pd.DataFrame([lt_input])[meta["lt_features"]]

        pred_nightly = float(rf_st.predict(X_st)[0])
        pred_rent_sqm = float(rf_lt.predict(X_lt)[0])
        pred_monthly_rent = pred_rent_sqm * surface_sqm
        break_even_nights = pred_monthly_rent / max(pred_nightly, 1.0)

        st.markdown(
            f'<div class="zone-badge">📍 {municipio_name} &nbsp;·&nbsp; {lat:.4f}, {lon:.4f}</div>',
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns(2)
        p1.metric("Predicted Long-Term Rent", f"€{pred_monthly_rent:,.0f} / mo", f"€{pred_rent_sqm:.2f} / m²")
        p2.metric("Predicted Short-Term Rate", f"€{pred_nightly:,.0f} / night", f"{accommodates} guests")

        # Visual Break-Even Occupancy Bar
        occ_pct = min(break_even_nights / 30.0, 1.0) * 100
        if break_even_nights <= 12:
            bar_color = TERRACOTTA
            verdict = "Strong short-term arbitrage — fewer than 12 booked nights match a full month's lease."
        elif break_even_nights <= 18:
            bar_color = "#D98A2B"
            verdict = "Balanced trade-off — profitability depends on seasonal occupancy and hosting costs."
        else:
            bar_color = TIBER_BLUE
            verdict = "Long-term favorable — requires high monthly occupancy to beat steady residential rent."

        zone_row = summary[summary["municipio"] == municipio_name]
        zone_note = ""
        if not zone_row.empty and pd.notna(zone_row["break_even_nights"].iloc[0]):
            diff = break_even_nights - float(zone_row["break_even_nights"].iloc[0])
            zone_note = f" ({diff:+.1f} vs. zone median)"

        st.markdown(
            f"""
            <div class="occ-box">
                <div class="occ-header">
                    <span style="font-size:0.80rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#5C6770;">
                        Personal Break-Even Threshold
                    </span>
                    <span style="font-size:1.25rem;font-weight:700;color:{bar_color};">
                        {break_even_nights:.1f} nights / mo
                    </span>
                </div>
                <div class="occ-track">
                    <div class="occ-fill" style="width:{occ_pct:.1f}%;background:{bar_color};"></div>
                </div>
                <div class="occ-caption">
                    <b>{occ_pct:.0f}% monthly occupancy</b> needed to match long-term rent{zone_note}. {verdict}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Computed Spatial Amenities at This Pin (500m radius)", expanded=True):
            a1, a2, a3 = st.columns(3)
            a1.metric("To Center", f"{spatial_vals['dist_to_center_m'] / 1000:.2f} km")
            a2.metric("Nearest Metro", f"{spatial_vals['dist_nearest_metro_m']:.0f} m")
            a3.metric("Nearest Monument", f"{spatial_vals['dist_nearest_monuments_m']:.0f} m")

            b1, b2, b3 = st.columns(3)
            b1.metric("Airbnbs (500m)", f"{airbnb_500m:,}")
            b2.metric("Monuments (500m)", f"{spatial_vals['monuments_within_500m']:,}")
            b3.metric("Supermarkets (500m)", f"{spatial_vals['supermarkets_within_500m']:,}")

# ===========================================================================
# TAB 3: AMENITY DRIVERS & STATISTICAL EVIDENCE
# ===========================================================================
with tab3:
    # Dynamic summary cards for Random Forest test performance
    rf_rows = metrics_df[metrics_df["Model"].str.contains("Random Forest", case=False, na=False)]
    if len(rf_rows) >= 2:
        st_rf = rf_rows.iloc[0]
        lt_rf = rf_rows.iloc[1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Short-Term RF Test R²", f"{st_rf['Test R2']:.3f}", f"CV R²: {st_rf['CV R2']:.3f}")
        m2.metric("Short-Term Test MAE", f"€{st_rf['Test MAE']:.2f}", "per night")
        m3.metric("Long-Term RF Test R²", f"{lt_rf['Test R2']:.3f}", f"CV R²: {lt_rf['CV R2']:.3f}")
        m4.metric("Long-Term Test MAE", f"€{lt_rf['Test MAE']:.2f}", "per m²")
        st.markdown("")

    st.subheader("Spatial Permutation Importance: Tourists vs. Residents")
    st.caption(
        "Mean decrease in held-out Test R² when each spatial feature is randomly shuffled (15 repeats). "
        "Higher bars indicate stronger unique predictive signal."
    )

    perm_plot = perm_df.copy()
    perm_plot["label"] = perm_plot["feature"].map(LABEL_MAP).fillna(perm_plot["feature"])

    fig_imp = px.bar(
        perm_plot.sort_values("importance_mean"),
        x="importance_mean",
        y="label",
        color="market",
        barmode="group",
        orientation="h",
        error_x="importance_std",
        color_discrete_map={
            "Short-Term (€/night)": TERRACOTTA,
            "Long-Term (€/m²)": TIBER_BLUE,
        },
        labels={
            "importance_mean": "Mean Test R² Drop When Shuffled",
            "label": "",
            "market": "Market",
        },
        height=460,
    )
    fig_imp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", color="#1E252B"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title=None,
        ),
        xaxis=dict(gridcolor="#EFEAE3", zerolinecolor="#CFC6BA"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        margin={"r": 16, "t": 32, "l": 10, "b": 10},
    )
    st.plotly_chart(fig_imp, width="stretch")

    c_left, c_right = st.columns([1, 1.35], gap="large")

    with c_left:
        st.subheader("Model Benchmark")
        st.caption("5-fold cross-validation and 20% held-out test metrics.")
        st.dataframe(
            metrics_df,
            width="stretch",
            hide_index=True,
            column_config={
                "CV R2": st.column_config.NumberColumn("CV R²", format="%.3f"),
                "Test R2": st.column_config.NumberColumn("Test R²", format="%.3f"),
                "Test MAE": st.column_config.NumberColumn("Test MAE", format="%.2f"),
                "Test RMSE": st.column_config.NumberColumn("Test RMSE", format="%.2f"),
            },
        )

    with c_right:
        st.subheader("RQ2: Controlled OLS Test for Tourist Pressure")
        st.caption(
            "Standardized coefficients (€/m² change per +1 SD), controlling for distance to Piazza Venezia and apartment size."
        )

        if "Significant (p < 0.05)" in ols_df.columns:
            def highlight_sig(row):
                if str(row["Significant (p < 0.05)"]).strip().lower() == "yes":
                    return ["background-color: #FDF1EA; font-weight: 600;"] * len(row)
                return [""] * len(row)

            st.dataframe(
                ols_df.style.apply(highlight_sig, axis=1),
                width="stretch",
                hide_index=True,
            )
        else:
            st.dataframe(ols_df, width="stretch", hide_index=True)