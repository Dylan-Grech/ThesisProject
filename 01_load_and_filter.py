import json
import pandas as pd
from tqdm import tqdm


REVIEWS_FILE  = "reviews.json"       # reviews .json file
METADATA_FILE = "metadata.json"      # metadata .json file
STATE_FILTER  = ", RI "              # Rhode Island primary dataset
OUTPUT_FILE   = "ri_restaurants.csv" # cleaned output saved here


def load_jsonl(filepath):
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {filepath}"):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def is_restaurant(category_list):
    """
    Returns True if any item in the category list contains
    the word 'restaurant' (case-insensitive).
    """
    if not category_list:
        return False
    for cat in category_list:
        if "restaurant" in cat.lower():
            return True
    return False


def extract_price_tier(price_str):
    """
    Converts the Google Maps price string ($, $$, $$$, $$$$)
    into a numeric ordinal value (1, 2, 3, 4).
    Returns None if price is missing.
    """
    if not price_str:
        return None
    mapping = {"$": 1, "$$": 2, "$$$": 3, "$$$$": 4}
    return mapping.get(price_str.strip(), None)


def main():
    print("\n--- Loading metadata ---")
    meta_records = load_jsonl(METADATA_FILE)
    print(f"Total metadata records loaded: {len(meta_records)}")

    ri_restaurants = {}
    for record in tqdm(meta_records, desc="Filtering RI restaurants"):
        address = record.get("address", "") or ""
        category = record.get("category", []) or []

        if STATE_FILTER in address and is_restaurant(category):
            gmap_id = record.get("gmap_id")
            if gmap_id:
                ri_restaurants[gmap_id] = {
                    "gmap_id"     : gmap_id,
                    "name"        : record.get("name"),
                    "address"     : address,
                    "category"    : ", ".join(category),
                    "avg_rating"  : record.get("avg_rating"),
                    "num_reviews" : record.get("num_of_reviews"),
                    "price_raw"   : record.get("price"),
                    "price_tier"  : extract_price_tier(record.get("price")),
                    "latitude"    : record.get("latitude"),
                    "longitude"   : record.get("longitude"),
                }

    print(f"Rhode Island restaurants found: {len(ri_restaurants)}")

    print("\n--- Loading reviews ---")
    review_records = load_jsonl(REVIEWS_FILE)
    print(f"Total review records loaded: {len(review_records)}")

    matched_reviews = []
    for review in tqdm(review_records, desc="Matching reviews to RI restaurants"):
        gmap_id = review.get("gmap_id")

        if gmap_id not in ri_restaurants:
            continue

        text = review.get("text", "") or ""

        if not text.strip():
            continue

        timestamp_ms = review.get("time")
        review_year  = None
        if timestamp_ms:
            review_year = pd.to_datetime(timestamp_ms, unit="ms").year

        matched_reviews.append({
            "gmap_id"      : gmap_id,
            "user_id"      : review.get("user_id"),
            "reviewer_name": review.get("name"),
            "rating"       : review.get("rating"),
            "text"         : text.strip(),
            "review_year"  : review_year,
        })

    print(f"Matched reviews (with text): {len(matched_reviews)}")

    print("\n--- Merging reviews with metadata ---")
    reviews_df  = pd.DataFrame(matched_reviews)
    metadata_df = pd.DataFrame(ri_restaurants.values())

    merged_df = reviews_df.merge(metadata_df, on="gmap_id", how="left")

    merged_df = merged_df.dropna(subset=["rating"])

    merged_df["rating"] = merged_df["rating"].astype(int)

    missing_price = merged_df["price_tier"].isna().sum()
    total         = len(merged_df)
    print(f"\nReviews with missing price tier: {missing_price} "
          f"({round(missing_price / total * 100, 1)}% of total)")

    merged_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\n--- Done ---")
    print(f"Final dataset: {len(merged_df)} reviews across "
          f"{merged_df['gmap_id'].nunique()} restaurants")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nSample of first 3 rows:")
    print(merged_df[["name", "rating", "review_year",
                      "price_tier", "text"]].head(3).to_string())


if __name__ == "__main__":
    main()