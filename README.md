# Rome Housing & Amenity Scoring: Short-Term Stays vs. Long-Term Rents

A geospatial data science project analyzing how urban infrastructure, historical monuments, and tourism pressure shape housing prices across Rome's 15 Municipi. Using a unified spatial pipeline in metric coordinates (`EPSG:32633`), this study compares **short-term tourist stays** (Inside Airbnb) against **long-term residential leases** (web-scraped rental listings).

---

## Research Questions

1. **Divergent Location Drivers:** Do historical monuments and nightlife density primarily drive *short-term nightly rates*, while commuter transit, parks, and supermarkets drive *long-term residential rents*?
2. **Tourist Displacement Pressure:** Does a high concentration of active short-term rentals within 500 meters (`airbnb_within_500m`) correlate with higher monthly residential rents per square meter?
3. **Neighborhood Arbitrage (Break-Even Nights):** Across Rome's 15 Municipi, how many booked nights per month on Airbnb equal a full month of residential rent, and where is the profitability gap widest?

$$\text{Break-Even Nights per Month} = \frac{\text{Median Long-Term Monthly Rent (€)}}{\text{Median Short-Term Nightly Rate (€)}}$$

---

## Data Sources

| Dataset | Source | Collection Method | Scope & Key Fields |
| :--- | :--- | :--- | :--- |
| **Urban Amenities & POIs** | OpenStreetMap (Overpass API) | `OSMnx` API extraction | 6 layers (`metro`, `public_transit`, `parks`, `supermarkets`, `monuments`, `food_nightlife`) saved in `roma_pois.gpkg` |
| **Short-Term Stays** | [Inside Airbnb (Rome)](https://insideairbnb.com/get-the-data/) | Public snapshot (`.csv.gz`) | Filtered to `Entire home/apt`; nightly rate, bedrooms, accommodates, reviews, GPS coordinates |
| **Long-Term Rentals** | Immobiliare.it (Rome) | Custom `Playwright` + `BeautifulSoup` scraper | Monthly rent (€), surface area (m²), rooms, floor, elevator, GPS coordinates |
| **Administrative Boundaries** | Inside Airbnb / Roma Capitale | GeoJSON polygons | Official polygons for Rome's 15 Municipi (`neighbourhoods.geojson`) |
