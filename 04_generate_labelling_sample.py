import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_FILE      = "ri_restaurants_features.csv"
OUTPUT_FILE     = "labelling_sample.csv"
SAMPLE_SIZE     = 400
RANDOM_SEED     = 42
MIN_WORD_COUNT  = 5      # exclude very short reviews
# ============================================================


def main():

    print("--- Loading feature dataset ---")
    df = pd.read_csv(INPUT_FILE)
    print(f"Total rows available: {len(df)}")

    # ----------------------------------------------------------
    # STEP 1: Filter out very short reviews
    # Reviews under 5 words carry almost no sentiment signal
    # and are genuinely ambiguous to label manually
    # ----------------------------------------------------------
    df = df[df["review_length"] >= MIN_WORD_COUNT].copy()
    print(f"Rows after removing short reviews: {len(df)}")

    # ----------------------------------------------------------
    # STEP 2: Create gap category bins for stratified sampling
    # We define three gap tiers:
    #   Low    = gap < 0.25  (likely consistent)
    #   Medium = 0.25 to 0.75 (borderline)
    #   High   = gap >= 0.75 (likely inconsistent)
    # ----------------------------------------------------------
    def gap_category(gap):
        if gap < 0.25:
            return "low"
        elif gap < 0.75:
            return "medium"
        else:
            return "high"

    df["gap_category"] = df["sentiment_gap"].apply(gap_category)

    print(f"\nGap category distribution:")
    print(df["gap_category"].value_counts())

    # ----------------------------------------------------------
    # STEP 3: Stratified sampling
    # We sample across all five rating levels AND across
    # gap categories to ensure balance in both dimensions.
    # Target breakdown:
    #   80 reviews per rating level (1 through 5) = 400 total
    #   Within each rating level, split evenly across gap tiers
    # ----------------------------------------------------------
    reviews_per_rating = SAMPLE_SIZE // 5     # 80 per rating
    reviews_per_tier   = reviews_per_rating // 3  # ~26 per gap tier

    sampled_frames = []

    for rating in [1, 2, 3, 4, 5]:
        rating_df = df[df["rating"] == rating]

        for gap_cat in ["low", "medium", "high"]:
            tier_df = rating_df[rating_df["gap_category"] == gap_cat]

            # take as many as available up to the target
            n = min(reviews_per_tier, len(tier_df))

            if n > 0:
                sampled = tier_df.sample(n=n, random_state=RANDOM_SEED)
                sampled_frames.append(sampled)

    sample_df = pd.concat(sampled_frames).drop_duplicates()

    # if we are slightly under 400 due to small strata,
    # top up with random rows not already selected
    if len(sample_df) < SAMPLE_SIZE:
        shortfall  = SAMPLE_SIZE - len(sample_df)
        already_selected = sample_df.index
        remainder  = df[~df.index.isin(already_selected)]
        top_up     = remainder.sample(
            n=min(shortfall, len(remainder)),
            random_state=RANDOM_SEED
        )
        sample_df = pd.concat([sample_df, top_up])
        print(f"Topped up sample by {len(top_up)} rows to reach target size")

    sample_df = sample_df.sample(
        frac=1, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    print(f"\nFinal sample size: {len(sample_df)}")

    # ----------------------------------------------------------
    # STEP 4: Verify balance
    # ----------------------------------------------------------
    print(f"\nRating distribution in sample:")
    print(sample_df["rating"].value_counts().sort_index())

    print(f"\nGap category distribution in sample:")
    print(sample_df["gap_category"].value_counts())

    print(f"\nVADER score distribution in sample:")
    print(sample_df["vader_score"].describe().round(4))

    print(f"\nSentiment gap distribution in sample:")
    print(sample_df["sentiment_gap"].describe().round(4))

    # ----------------------------------------------------------
    # STEP 5: Add labelling columns
    # These are the columns you will fill in manually
    # ----------------------------------------------------------
    sample_df["label"]   = ""   # fill with: consistent / inconsistent
    sample_df["notes"]   = ""   # optional notes on why you labelled it

    # ----------------------------------------------------------
    # STEP 6: Select and reorder columns for readability
    # Only include what you actually need to see while labelling
    # ----------------------------------------------------------
    output_cols = [
        "label",           # YOU FILL THIS IN
        "notes",           # YOU FILL THIS IN (optional)
        "rating",          # star rating given by reviewer
        "vader_score",     # VADER sentiment score
        "sentiment_gap",   # gap between text and rating
        "gap_category",    # low / medium / high
        "review_length",   # word count
        "price_tier",      # 1-4 or blank
        "price_mentioned", # 1 if review mentions price or money
        "review_year",     # year of review
        "name",            # restaurant name
        "text",            # full review text — what you read to label
    ]

    sample_df = sample_df[output_cols]

    # ----------------------------------------------------------
    # STEP 7: Save to CSV for manual labelling
    # ----------------------------------------------------------
    sample_df.to_csv(OUTPUT_FILE, index=True, encoding="utf-8")
    print(f"\nSaved labelling sample to: {OUTPUT_FILE}")
    print(f"\nNext step: open {OUTPUT_FILE} in Excel or Google Sheets")
    print(f"Read each review text and fill in the 'label' column")
    print(f"Use only two values: 'consistent' or 'inconsistent'")

    # ----------------------------------------------------------
    # STEP 8: Print 5 examples to illustrate what to expect
    # ----------------------------------------------------------
    print(f"\n--- Sample reviews to label ---\n")
    for _, row in sample_df.head(5).iterrows():
        print(f"Restaurant : {row['name']}")
        print(f"Rating     : {row['rating']} stars")
        print(f"VADER      : {round(row['vader_score'], 3)}")
        print(f"Gap        : {round(row['sentiment_gap'], 3)} ({row['gap_category']})")
        print(f"Text       : {row['text'][:200]}")
        print(f"Label      : [YOU DECIDE — consistent or inconsistent]")
        print("-" * 60)


if __name__ == "__main__":
    main()