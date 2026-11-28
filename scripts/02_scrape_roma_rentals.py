import json
import os
import random
import time
import pandas as pd
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

OUTPUT_CSV = "data/raw/roma_affitti_raw.csv"
BASE_URL = "https://www.immobiliare.it/affitto-appartamenti/roma/"


def find_listing_results(node) -> list:
    """Recursively locates the 'results' array holding realEstate objects inside __NEXT_DATA__."""
    if isinstance(node, dict):
        if "results" in node and isinstance(node["results"], list) and node["results"]:
            if isinstance(node["results"][0], dict) and "realEstate" in node["results"][0]:
                return node["results"]
        for value in node.values():
            found = find_listing_results(value)
            if found:
                return found
    elif isinstance(node, list):
        for item in node:
            found = find_listing_results(item)
            if found:
                return found
    return []


def parse_page_listings(html: str) -> list[dict]:
    """Parses embedded Next.js JSON for price, surface, rooms, floor, and GPS coordinates."""
    soup = BeautifulSoup(html, "html.parser")
    script_tag = soup.find("script", id="__NEXT_DATA__")
    if not script_tag or not script_tag.string:
        return []

    data = json.loads(script_tag.string)
    results = find_listing_results(data)

    rows = []
    for item in results:
        re_data = item.get("realEstate", {})
        props = (re_data.get("properties") or [{}])[0]
        location = props.get("location", {}) or {}
        price_info = re_data.get("price", {}) or {}
        floor_info = props.get("floor", {}) or {}

        rows.append({
            "listing_id": re_data.get("id"),
            "title": re_data.get("title"),
            "price_eur": price_info.get("value"),
            "surface_raw": props.get("surface"),
            "rooms_raw": props.get("rooms"),
            "bathrooms_raw": props.get("bathrooms"),
            "floor_raw": floor_info.get("abbreviation") or floor_info.get("value"),
            "has_elevator": props.get("elevator"),
            "latitude": location.get("latitude"),
            "longitude": location.get("longitude"),
            "macrozone": location.get("macrozone"),
            "microzone": location.get("microzone"),
            "listing_url": item.get("seo", {}).get("url"),
        })
    return rows


def save_checkpoint(new_rows: list[dict], csv_path: str) -> int:
    """Appends new rows, deduplicates by listing_id, and saves to disk."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    new_df = pd.DataFrame(new_rows)

    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.drop_duplicates(subset=["listing_id"], keep="last")
    combined.to_csv(csv_path, index=False)
    return len(combined)


def scrape_rome_rentals(start_page: int = 1, end_page: int = 30):
    """
    Scrapes Rome apartment rentals (roughly 25 listings per page).
    30 pages yields ~650-750 unique listings with coordinates.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            locale="it-IT",
            timezone_id="Europe/Rome",
            viewport={"width": 1366, "height": 800},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        for page_num in range(start_page, end_page + 1):
            url = f"{BASE_URL}?pag={page_num}"
            print(f"\n[Page {page_num}/{end_page}] Opening {url}")

            page.goto(url, wait_until="domcontentloaded", timeout=60000)

            if page_num == start_page:
                input("Accept cookies or solve any initial check in Chromium, then press ENTER...")
            else:
                time.sleep(random.uniform(4.0, 7.5))

            rows = parse_page_listings(page.content())

            # Pause for manual recovery if a CAPTCHA/403 block appears mid-run
            if not rows:
                action = input(
                    f"  No listings parsed on page {page_num} (possible CAPTCHA/block). "
                    "Solve it in the browser and press ENTER to retry, or type 'skip': "
                ).strip().lower()
                if action == "skip":
                    continue
                rows = parse_page_listings(page.content())

            if rows:
                total_saved = save_checkpoint(rows, OUTPUT_CSV)
                print(f"  Extracted {len(rows)} listings | Total unique saved: {total_saved}")
            else:
                print(f"  Still empty on page {page_num}; moving on.")

        browser.close()
    print(f"\nDone! Raw rentals stored at: {OUTPUT_CSV}")


if __name__ == "__main__":
    # Targeting ~600-750 listings first
    scrape_rome_rentals(start_page=1, end_page=30)