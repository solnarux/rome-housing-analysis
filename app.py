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
    layout="wide",
)

ROME_EPSG = 32633
ROME_CENTER_LATLON = (41.8955, 12.4823)  # Piazza Venezia / Campidoglio
DEFAULT_PIN = (41.8992, 12.4731)         # Piazza Navona (initial map click)

ESRI_STREETS = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
)
ESRI_ATTR = "Tiles &copy; Esri"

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

    # Municipio-level summary table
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

    # Pre-load OSM POI coordinates into fast NumPy arrays (EPSG:32633 meters)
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

    # Identify Municipio containing the clicked point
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
# Header & Navigation Tabs
# ---------------------------------------------------------------------------
st.title("Rome Housing & Amenity Scoring")
st.caption(
    "Comparing short-term tourist stays (Inside Airbnb) against long-term residential leases "
    "across Rome's 15 Municipi using OpenStreetMap amenities (EPSG:32633)."
)

tab1, tab2, tab3 = st.tabs([
    "1. Rome Market Explorer",
    "2. Live Rent vs. Airbnb Predictor",
    "3. Amenity Drivers & Evidence",
])

# ===========================================================================
# TAB 1: ROME MARKET EXPLORER
# ===========================================================================
with tab1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Short-Term Listings", f"{len(st_df):,}", border=True)
    k2.metric("Long-Term Rentals", f"{len(lt_df):,}", border=True)
    k3.metric("City Median Nightly Rate", f"€{st_df['nightly_price_eur'].median():.0f}", border=True)
    k4.metric("City Median Rent / m²", f"€{lt_df['rent_per_sqm'].median():.2f}", border=True)
    city_be = lt_df["monthly_rent_eur"].median() / st_df["nightly_price_eur"].median()
    k5.metric("City Break-Even Nights", f"{city_be:.1f} nights/mo", border=True)

    metric_options = {
        "Break-Even Nights / Month": ("break_even_nights", "RdYlGn_r"),
        "Short-Term: Median Nightly Rate (€)": ("median_nightly_eur", "YlOrRd"),
        "Long-Term: Median Rent (€/m²)": ("median_rent_sqm", "YlGnBu"),
        "Tourist Density: Median Airbnbs within 500m": ("median_airbnb_500m", "Magma_r"),
    }

    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    selected_label = c_ctrl1.selectbox("Select map indicator", list(metric_options.keys()))
    min_lt_sample = c_ctrl2.slider(
        "Mask Municipi with fewer than N rentals", min_value=1, max_value=15, value=5
    )

    col_name, color_scale = metric_options[selected_label]
    map_df = summary.copy()
    if col_name in {"break_even_nights", "median_rent_sqm", "median_airbnb_500m"}:
        map_df.loc[map_df["lt_count"].fillna(0) < min_lt_sample, col_name] = np.nan

    fig_map = px.choropleth_map(
        map_df,
        geojson=geojson_dict,
        locations="municipio",
        featureidkey="properties.neighbourhood",
        color=col_name,
        color_continuous_scale=color_scale,
        map_style="carto-positron",
        zoom=10.2,
        center={"lat": 41.8955, "lon": 12.4823},
        opacity=0.68,
        hover_name="municipio",
        hover_data={
            "st_count": True,
            "lt_count": True,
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
    fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, height=520)
    st.plotly_chart(fig_map, width="stretch")

    st.subheader("Municipio Breakdown")
    st.dataframe(
        summary.sort_values("break_even_nights").reset_index(drop=True),
        width="stretch",
        hide_index=True,
    )

# ===========================================================================
# TAB 2: LIVE CLICK-TO-PREDICT BREAK-EVEN CALCULATOR
# ===========================================================================
with tab2:
    if "clicked_coords" not in st.session_state:
        st.session_state["clicked_coords"] = DEFAULT_PIN

    lat, lon = st.session_state["clicked_coords"]

    col_map, col_pred = st.columns([1.25, 1.0], gap="large")

    with col_map:
        st.subheader("Click any location in Rome")
        m = folium.Map(location=[lat, lon], zoom_start=13, tiles=None)
        folium.TileLayer(tiles=ESRI_STREETS, attr=ESRI_ATTR, name="Esri Streets").add_to(m)

        # Lightly draw Municipio boundaries for context
        folium.GeoJson(
            geojson_dict,
            name="Municipi",
            style_function=lambda _: {
                "fillColor": "transparent",
                "color": "#444444",
                "weight": 1.2,
                "dashArray": "3",
            },
            tooltip=folium.GeoJsonTooltip(fields=["neighbourhood"], aliases=["Zone:"]),
        ).add_to(m)

        # 500m amenity radius circle + selected pin
        folium.Circle(
            location=[lat, lon],
            radius=500,
            color="#1f77b4",
            fill=True,
            fill_opacity=0.12,
            tooltip="500m Amenity Buffer",
        ).add_to(m)
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color="red", icon="home", prefix="fa"),
            tooltip=f"Selected: {lat:.4f}, {lon:.4f}",
        ).add_to(m)

        map_state = st_folium(
            m,
            height=520,
            width=None,
            returned_objects=["last_clicked"],
            key="rome_click_map",
        )

        if map_state and map_state.get("last_clicked"):
            new_lat = round(map_state["last_clicked"]["lat"], 6)
            new_lon = round(map_state["last_clicked"]["lng"], 6)
            if (new_lat, new_lon) != (round(lat, 6), round(lon, 6)):
                st.session_state["clicked_coords"] = (new_lat, new_lon)
                st.rerun()

    with col_pred:
        st.subheader("Apartment Specs & Prediction")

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

        st.markdown(f"**Detected Zone:** `{municipio_name}` (`{lat:.4f}, {lon:.4f}`)")

        p1, p2 = st.columns(2)
        p1.metric("Predicted Long-Term Rent", f"€{pred_monthly_rent:,.0f} / mo", f"€{pred_rent_sqm:.2f} / m²", border=True)
        p2.metric("Predicted Short-Term Rate", f"€{pred_nightly:,.0f} / night", f"{accommodates} guests", border=True)

        # Compare predicted break-even against the zone median if available
        zone_row = summary[summary["municipio"] == municipio_name]
        zone_delta = None
        if not zone_row.empty and pd.notna(zone_row["break_even_nights"].iloc[0]):
            diff = break_even_nights - float(zone_row["break_even_nights"].iloc[0])
            zone_delta = f"{diff:+.1f} vs. {municipio_name} median"

        st.metric(
            "Personal Break-Even Threshold",
            f"{break_even_nights:.1f} booked nights / month",
            delta=zone_delta,
            delta_color="inverse",
            border=True,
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
    st.subheader("Model Performance: Ridge Baseline vs. Random Forest")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    st.subheader("Spatial Permutation Importance (Tourists vs. Residents)")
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
            "Short-Term (€/night)": "#e67e22",
            "Long-Term (€/m²)": "#2980b9",
        },
        labels={
            "importance_mean": "Mean Test R² Drop When Shuffled",
            "label": "Spatial Feature",
            "market": "Market",
        },
        height=460,
    )
    fig_imp.update_layout(margin={"r": 10, "t": 10, "l": 10, "b": 10})
    st.plotly_chart(fig_imp, width="stretch")

    st.subheader("RQ2: Controlled OLS Test for Tourist Rent Pressure")
    st.caption(
        "Standardized coefficients measure €/m² change in long-term rent for a +1 SD increase "
        "in each predictor, holding centrality and apartment characteristics constant."
    )
    st.dataframe(ols_df, width="stretch", hide_index=True)