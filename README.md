# Rome Housing & Amenity Analysis: Short-Term Stays vs. Long-Term Rents

A geospatial data science project analyzing how urban infrastructure, historical monuments, and tourism pressure shape housing prices across Rome's 15 Municipi. Using a unified metric pipeline (`EPSG:32633` — WGS 84 / UTM Zone 33N), this study compares **short-term tourist stays** (Inside Airbnb, `n = 23,980`) against **long-term residential leases** (web-scraped Immobiliare.it listings, `n = 704`).

---

## Research Questions

1. **Location Drivers (Q1):** Do historical monuments and nightlife density primarily drive *short-term nightly rates*, while commuter transit, parks, and supermarkets drive *long-term residential rents*?
2. **Tourism Pressure (Q2):** Does a high concentration of active short-term rentals within 500 meters (`airbnb_within_500m`) correlate with higher monthly residential rent per square meter, even after controlling for distance to the historic center and apartment characteristics?
3. **Neighborhood Arbitrage — Break-Even Nights (Q3):** Across Rome's 15 Municipi, how many booked nights per month on Airbnb equal a full month of residential rent, and where is the arbitrage gap widest?

$$\text{Break-Even Nights per Month} = \frac{\text{Median Long-Term Monthly Rent (€)}}{\text{Median Short-Term Nightly Rate (€)}}$$

---

## Key Findings

* **Q1 — Historic Centrality Dominates Both Markets:** Rather than splitting neatly into tourist vs. commuter amenities, proximity to Piazza Venezia (`dist_to_center_m`) and historic monuments dominates both markets (Spearman $\rho = -0.57$ for short-term rates and $-0.64$ for long-term rent/m²; top permutation importance driver in both Random Forest models). Once centrality is accounted for, proximity to metro stations, parks, and elevators shows no statistically significant independent rent premium.
* **Q2 — Localized Tourism Pressure Is Statistically Significant:** In a controlled standardized OLS regression holding distance to the center, amenities, apartment size, and elevator access constant (city baseline intercept: **€23.62/m²**), `airbnb_within_500m` is the single strongest positive predictor of residential asking rent at **+€3.97/m² per +1 SD** ($t = 7.12, p < 0.0001$, or ~16.8% of the citywide mean). A non-linear Random Forest cross-check confirms the signal, lifting 5-fold CV $R^2$ from `0.4436` to `0.4512` (`+0.0076`).
* **Q3 — Break-Even Thresholds Span 6.4 to 18.1 Nights/Month (City Median: 8.6):**
  * **Municipio I (Centro Storico)** concentrates **53.9%** of Rome's entire-home Airbnbs (`12,914` units) and posts the highest nightly rate (**€255.78/night**) and residential rent (**€27.78/m²**), yet sits mid-range at **9.4 break-even nights/month** (€2,400/mo median rent) because elevated local rents offset peak tourist pricing.
  * **Lowest raw thresholds** appear in lower-rent outer districts such as **V Prenestino/Centocelle** (`6.4` nights, $n = 6$) and **VI Roma delle Torri** (`7.2` nights).
  * **Highest thresholds** appear in larger-apartment residential areas such as **XV Cassia/Flaminia** (`18.1` nights, €2,500/mo), **II Parioli/Nomentano** (`11.9`), and **IX EUR** (`11.9`).

---

## Data Sources

| Dataset | Source | Collection Method | Cleaned Scope & Key Fields |
| :--- | :--- | :--- | :--- |
| **Urban Amenities & POIs** | OpenStreetMap (Overpass API) | `OSMnx` API extraction | 6 layers (`metro`, `public_transit`, `parks`, `supermarkets`, `monuments`, `food_nightlife`) saved in `roma_pois.gpkg` |
| **Short-Term Stays** | [Inside Airbnb (Rome)](https://insideairbnb.com/get-the-data/) | Public snapshot (`.csv.gz`) | `23,980` listings filtered to `Entire home/apt` (€30–€1,000/night); bedrooms, accommodates, reviews, GPS |
| **Long-Term Rentals** | Immobiliare.it (Rome) | Custom `Playwright` + `BeautifulSoup` scraper | `704` deduplicated apartments (20–350 m², €400–€8,000/mo); `rent_per_sqm`, rooms, bathrooms, elevator, GPS |
| **Administrative Boundaries** | Inside Airbnb / Roma Capitale | GeoJSON polygons | Official polygons for Rome's 15 Municipi (`neighbourhoods.geojson`) |
