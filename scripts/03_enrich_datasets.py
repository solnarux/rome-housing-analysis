import os
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

ROME_EPSG = 32633  # UTM Zone 33N (meters)
ROME_CENTER_LATLON = (41.8955, 12.4823)  # Piazza Venezia / Campidoglio

GPKG_PATH = "data/external/roma_pois.gpkg"
MUNICIPI_PATH = "data/external/neighbourhoods.geojson"
AIRBNB_RAW_PATH = "data/raw/roma_airbnb_listings.csv.gz"
RENTALS_RAW_PATH = "data/raw/roma_affitti_raw.csv"

OUT_DIR = "data/processed"
OUT_SHORT_TERM = os.path.join(OUT_DIR, "roma_short_term_enriched.parquet")
OUT_LONG_TERM = os.path.join(OUT_DIR, "roma_long_term_enriched.parquet")


def assign_municipio(gdf_metric: gpd.GeoDataFrame, municipi_metric: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Spatially assigns each listing to one of Rome's 15 Municipi."""
    joined = gdf_metric[["geometry"]].sjoin(
        municipi_metric[["municipio", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]
    gdf_metric["municipio"] = joined["municipio"]
    return gdf_metric


def add_osm_features(gdf_metric: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Adds distance to center, nearest POI distances, and 500m POI counts in meters."""
    gdf = gdf_metric.copy()

    # 1. Distance to Piazza Venezia (meters)
    center_pt = (
        gpd.GeoSeries([Point(ROME_CENTER_LATLON[1], ROME_CENTER_LATLON[0])], crs="EPSG:4326")
        .to_crs(epsg=ROME_EPSG)
        .iloc[0]
    )
    gdf["dist_to_center_m"] = gdf.geometry.distance(center_pt).round(1)

    # 2. Nearest distance to key anchor amenities (meters)
    for layer in ["metro", "parks", "monuments"]:
        pois = gpd.read_file(GPKG_PATH, layer=layer)[["geometry"]]
        joined = gdf[["geometry"]].sjoin_nearest(
            pois, how="left", distance_col=f"dist_nearest_{layer}_m"
        )
        joined = joined[~joined.index.duplicated(keep="first")]
        gdf[f"dist_nearest_{layer}_m"] = joined[f"dist_nearest_{layer}_m"].round(1)

    # 3. 500m radius density counts
    buffers_500m = gdf[["geometry"]].copy()
    buffers_500m["geometry"] = buffers_500m.geometry.buffer(500)

    for layer in ["supermarkets", "public_transit", "monuments", "food_nightlife"]:
        pois = gpd.read_file(GPKG_PATH, layer=layer)[["geometry"]]
        joined_buf = buffers_500m.sjoin(pois, how="left", predicate="intersects")
        counts = joined_buf["index_right"].notna().groupby(joined_buf.index).sum().astype(int)
        gdf[f"{layer}_within_500m"] = counts.reindex(gdf.index, fill_value=0)

    return gdf


def clean_short_term(csv_path: str) -> gpd.GeoDataFrame:
    """Loads and cleans Inside Airbnb Rome entire-home listings."""
    ab = pd.read_csv(csv_path, low_memory=False)
    ab = ab[ab["room_type"] == "Entire home/apt"].copy()

    # Strip currency symbols and thousands commas (e.g., "$1,250.00" -> 1250.0)
    ab["nightly_price_eur"] = pd.to_numeric(
        ab["price"].astype(str).str.replace(r"[^\d.]", "", regex=True),
        errors="coerce",
    )

    keep_cols = [
        "id",
        "nightly_price_eur",
        "bedrooms",
        "accommodates",
        "minimum_nights",
        "number_of_reviews",
        "review_scores_rating",
        "latitude",
        "longitude",
    ]
    keep_cols = [c for c in keep_cols if c in ab.columns]
    ab = ab[keep_cols].dropna(subset=["nightly_price_eur", "latitude", "longitude"]).copy()

    # Filter realistic nightly rates (EUR 30 to 1,000)
    ab = ab[(ab["nightly_price_eur"] >= 30) & (ab["nightly_price_eur"] <= 1000)].reset_index(drop=True)

    return gpd.GeoDataFrame(
        ab,
        geometry=gpd.points_from_xy(ab["longitude"], ab["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=ROME_EPSG)


def clean_long_term(csv_path: str) -> gpd.GeoDataFrame:
    """Loads and cleans scraped Rome long-term residential rentals."""
    lt = pd.read_csv(csv_path).drop_duplicates(subset=["listing_id"]).copy()

    lt["monthly_rent_eur"] = pd.to_numeric(lt["price_eur"], errors="coerce")
    lt["surface_sqm"] = pd.to_numeric(
        lt["surface_raw"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )
    lt["rooms"] = pd.to_numeric(
        lt["rooms_raw"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )
    lt["bathrooms"] = pd.to_numeric(
        lt["bathrooms_raw"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )
    lt["has_elevator"] = (
        lt["has_elevator"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    )

    lt = lt.dropna(subset=["monthly_rent_eur", "surface_sqm", "latitude", "longitude"]).copy()

    # Filter realistic residential apartments (20-350 sqm, EUR 400-8,000/month)
    lt = lt[
        (lt["surface_sqm"] >= 20)
        & (lt["surface_sqm"] <= 350)
        & (lt["monthly_rent_eur"] >= 400)
        & (lt["monthly_rent_eur"] <= 8000)
    ].reset_index(drop=True)

    lt["rent_per_sqm"] = (lt["monthly_rent_eur"] / lt["surface_sqm"]).round(2)

    return gpd.GeoDataFrame(
        lt,
        geometry=gpd.points_from_xy(lt["longitude"], lt["latitude"]),
        crs="EPSG:4326",
    ).to_crs(epsg=ROME_EPSG)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load Rome's 15 Municipi polygons in metric CRS
    municipi = gpd.read_file(MUNICIPI_PATH).to_crs(epsg=ROME_EPSG)
    municipi = municipi.rename(columns={"neighbourhood": "municipio"})

    # 1. Process Short-Term Stays
    print("Cleaning & enriching short-term stays (Inside Airbnb)...")
    ab_gdf = clean_short_term(AIRBNB_RAW_PATH)
    ab_gdf = assign_municipio(ab_gdf, municipi)
    ab_gdf = add_osm_features(ab_gdf)
    ab_gdf = ab_gdf.dropna(subset=["municipio"]).reset_index(drop=True)
    print(f"  -> {len(ab_gdf):,} cleaned short-term listings ready.")

    # 2. Process Long-Term Rentals
    print("Cleaning & enriching long-term rentals (scraped)...")
    lt_gdf = clean_long_term(RENTALS_RAW_PATH)
    lt_gdf = assign_municipio(lt_gdf, municipi)
    lt_gdf = add_osm_features(lt_gdf)
    lt_gdf = lt_gdf.dropna(subset=["municipio"]).reset_index(drop=True)
    print(f"  -> {len(lt_gdf):,} cleaned long-term rentals ready.")

    # 3. Cross-Enrichment: Short-term tourist pressure within 500m of each long-term rental
    print("Computing Airbnb density within 500m of each long-term rental...")
    lt_buffers = lt_gdf[["geometry"]].copy()
    lt_buffers["geometry"] = lt_buffers.geometry.buffer(500)

    ab_near_lt = lt_buffers.sjoin(
        ab_gdf[["geometry", "nightly_price_eur"]], how="left", predicate="intersects"
    )
    ab_counts = ab_near_lt["index_right"].notna().groupby(ab_near_lt.index).sum().astype(int)
    ab_avg_price = ab_near_lt.groupby(ab_near_lt.index)["nightly_price_eur"].mean().round(2)

    lt_gdf["airbnb_within_500m"] = ab_counts.reindex(lt_gdf.index, fill_value=0)
    lt_gdf["local_avg_airbnb_nightly_eur"] = ab_avg_price.reindex(lt_gdf.index)

    # 4. Save processed GeoParquet files
    ab_gdf.to_parquet(OUT_SHORT_TERM, index=False)
    lt_gdf.to_parquet(OUT_LONG_TERM, index=False)

    print("\nSaved enriched datasets:")
    print(f"  - {OUT_SHORT_TERM} ({len(ab_gdf):,} rows, {len(ab_gdf.columns)} cols)")
    print(f"  - {OUT_LONG_TERM} ({len(lt_gdf):,} rows, {len(lt_gdf.columns)} cols)")


if __name__ == "__main__":
    main()