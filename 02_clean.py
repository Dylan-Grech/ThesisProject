import pandas as pd

INPUT_FILE  = "ri_restaurants.csv"
OUTPUT_FILE = "ri_restaurants_clean.csv"


def fix_price_tier(price_raw):
    if pd.isna(price_raw):
        return None
    mapping = {
        "$"    : 1,
        "$$"   : 2,
        "$$$"  : 3,
        "$$$$" : 4,
        "₩"    : 1,
        "₩₩"   : 2,
    }
    return mapping.get(str(price_raw).strip(), None)


def main():

    print("--- Loading dataset ---")
    df = pd.read_csv(INPUT_FILE)
    print(f"Rows before cleaning: {len(df)}")

    before = len(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    print(f"Dropped {before - len(df)} rows with missing/empty text")

    df["price_tier"] = df["price_raw"].apply(fix_price_tier)

    df = df.drop(columns=["reviewer_name"], errors="ignore")

    df = df.drop(columns=["user_id"], errors="ignore")

    df["rating"]      = df["rating"].astype(int)
    df["review_year"] = df["review_year"].astype(int)
    df["avg_rating"]  = df["avg_rating"].astype(float)
    df["num_reviews"] = df["num_reviews"].astype(int)

    before = len(df)
    df = df.drop_duplicates(subset=["gmap_id", "text", "rating"])
    print(f"Dropped {before - len(df)} duplicate reviews")

    df = df.reset_index(drop=True)

    print(f"\n--- Cleaning complete ---")
    print(f"Final row count: {len(df)}")
    print(f"Unique restaurants: {df['gmap_id'].nunique()}")
    print(f"\nMissing values per column:")
    print(df.isnull().sum())
    print(f"\nPrice tier distribution:")
    print(df["price_tier"].value_counts(dropna=False))
    print(f"\nRating distribution:")
    print(df["rating"].value_counts().sort_index())
    print(f"\nReview year range: "
          f"{df['review_year'].min()} — {df['review_year'].max()}")

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()