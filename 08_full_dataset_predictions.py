import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
FEATURES_FILE = "ri_restaurants_features.csv"
RF_MODEL_FILE = "model_random_forest.pkl"
OUTPUT_FILE   = "ri_full_predictions.csv"
THRESHOLD     = 0.50  # probability threshold for inconsistent label
# ============================================================

FEATURE_COLS = [
    "vader_score",
    "rating_normalised",
    "sentiment_gap",
    "review_length",
    "price_mentioned",
    "price_tier",
    "review_year",
]


def prepare_features(df):
    """
    Prepares the feature matrix from the full dataset.
    Fills missing price_tier with median.
    """
    df = df.copy()
    median_price = df["price_tier"].median()
    df["price_tier"] = df["price_tier"].fillna(median_price)
    return df[FEATURE_COLS].copy()


def main():

    # ----------------------------------------------------------
    # STEP 1: Load full feature dataset and trained model
    # ----------------------------------------------------------
    print("--- Loading full feature dataset ---")
    df = pd.read_csv(FEATURES_FILE)
    print(f"Total reviews: {len(df)}")

    print("\n--- Loading trained Random Forest model ---")
    rf_model = joblib.load(RF_MODEL_FILE)
    print(f"Model loaded: {RF_MODEL_FILE}")

    # ----------------------------------------------------------
    # STEP 2: Prepare features and generate predictions
    # ----------------------------------------------------------
    print("\n--- Preparing features ---")
    X = prepare_features(df)
    print(f"Feature matrix shape: {X.shape}")

    print("\n--- Generating inconsistency predictions ---")
    # predict_proba returns probability of each class
    # [:, 1] = probability of inconsistent class for all reviews
    probas = rf_model.predict_proba(X)[:, 1]
    df["inconsistency_probability"] = probas

    # binary prediction using threshold
    df["predicted_inconsistent"] = (
        probas >= THRESHOLD
    ).astype(int)

    print(f"Predictions generated for {len(df):,} reviews")

    # ----------------------------------------------------------
    # STEP 3: Overall inconsistency statistics
    # ----------------------------------------------------------
    print("\n--- Overall Inconsistency Statistics ---")

    total          = len(df)
    n_inconsistent = df["predicted_inconsistent"].sum()
    pct_inconsistent = round(n_inconsistent / total * 100, 2)

    print(f"Total reviews analysed:      {total:,}")
    print(f"Predicted inconsistent:      {n_inconsistent:,}")
    print(f"Inconsistency rate:          {pct_inconsistent}%")
    print(f"Mean inconsistency prob:     "
          f"{round(df['inconsistency_probability'].mean(), 4)}")

    # ----------------------------------------------------------
    # STEP 4: Inconsistency by star rating
    # Research Question 1 — what inconsistencies exist across
    # different rating levels?
    # ----------------------------------------------------------
    print("\n--- Inconsistency Rate by Star Rating ---")
    rating_stats = df.groupby("rating").agg(
        total_reviews    = ("predicted_inconsistent", "count"),
        inconsistent     = ("predicted_inconsistent", "sum"),
        mean_probability = ("inconsistency_probability", "mean"),
        mean_gap         = ("sentiment_gap", "mean")
    ).reset_index()
    rating_stats["inconsistency_rate_%"] = round(
        rating_stats["inconsistent"] /
        rating_stats["total_reviews"] * 100, 2
    )
    print(rating_stats.to_string(index=False))

    # ----------------------------------------------------------
    # STEP 5: Inconsistency by price tier
    # Research Question 2 — does price tier moderate inconsistency?
    # ----------------------------------------------------------
    print("\n--- Inconsistency Rate by Price Tier ---")
    price_df = df.dropna(subset=["price_tier"])
    price_stats = price_df.groupby("price_tier").agg(
        total_reviews    = ("predicted_inconsistent", "count"),
        inconsistent     = ("predicted_inconsistent", "sum"),
        mean_probability = ("inconsistency_probability", "mean"),
        mean_gap         = ("sentiment_gap", "mean")
    ).reset_index()
    price_stats["inconsistency_rate_%"] = round(
        price_stats["inconsistent"] /
        price_stats["total_reviews"] * 100, 2
    )
    price_stats["price_tier_label"] = price_stats[
        "price_tier"
    ].map({1.0: "$", 2.0: "$$", 3.0: "$$$", 4.0: "$$$$"})
    print(price_stats.to_string(index=False))

    # ----------------------------------------------------------
    # STEP 6: Inconsistency and price mentions over time
    # Research Question 3 — does price complaint language
    # predict rating decline over time?
    # ----------------------------------------------------------
    print("\n--- Inconsistency and Price Mentions Over Time ---")
    time_stats = df.groupby("review_year").agg(
        total_reviews      = ("predicted_inconsistent", "count"),
        inconsistent       = ("predicted_inconsistent", "sum"),
        price_mentions     = ("price_mentioned", "sum"),
        mean_rating        = ("rating", "mean"),
        mean_gap           = ("sentiment_gap", "mean"),
        mean_probability   = ("inconsistency_probability", "mean")
    ).reset_index()
    time_stats["inconsistency_rate_%"] = round(
        time_stats["inconsistent"] /
        time_stats["total_reviews"] * 100, 2
    )
    time_stats["price_mention_rate_%"] = round(
        time_stats["price_mentions"] /
        time_stats["total_reviews"] * 100, 2
    )
    print(time_stats.to_string(index=False))

    # ----------------------------------------------------------
    # STEP 7: Price mentions vs inconsistency
    # Reviews that mention price vs those that do not
    # ----------------------------------------------------------
    print("\n--- Price Mention vs Inconsistency ---")
    price_mention_stats = df.groupby("price_mentioned").agg(
        total_reviews    = ("predicted_inconsistent", "count"),
        inconsistent     = ("predicted_inconsistent", "sum"),
        mean_probability = ("inconsistency_probability", "mean"),
        mean_rating      = ("rating", "mean"),
        mean_gap         = ("sentiment_gap", "mean")
    ).reset_index()
    price_mention_stats["inconsistency_rate_%"] = round(
        price_mention_stats["inconsistent"] /
        price_mention_stats["total_reviews"] * 100, 2
    )
    price_mention_stats["price_mentioned"] = price_mention_stats[
        "price_mentioned"
    ].map({0: "No price mention", 1: "Price mentioned"})
    print(price_mention_stats.to_string(index=False))

    # ----------------------------------------------------------
    # STEP 8: Top inconsistent restaurants
    # Restaurants with the highest average inconsistency probability
    # minimum 10 reviews to be included
    # ----------------------------------------------------------
    print("\n--- Top 10 Most Inconsistent Restaurants ---")
    restaurant_stats = df.groupby("name").agg(
        total_reviews    = ("predicted_inconsistent", "count"),
        inconsistent     = ("predicted_inconsistent", "sum"),
        mean_probability = ("inconsistency_probability", "mean"),
        mean_rating      = ("rating", "mean"),
        mean_gap         = ("sentiment_gap", "mean")
    ).reset_index()

    # filter to restaurants with at least 10 reviews
    restaurant_stats = restaurant_stats[
        restaurant_stats["total_reviews"] >= 10
    ]
    restaurant_stats["inconsistency_rate_%"] = round(
        restaurant_stats["inconsistent"] /
        restaurant_stats["total_reviews"] * 100, 2
    )
    top_restaurants = restaurant_stats.nlargest(
        10, "mean_probability"
    )
    print(top_restaurants[[
        "name", "total_reviews", "inconsistent",
        "inconsistency_rate_%", "mean_probability", "mean_rating"
    ]].to_string(index=False))

    # ----------------------------------------------------------
    # STEP 9: Sample of most confidently inconsistent reviews
    # ----------------------------------------------------------
    print("\n--- Top 10 Most Confidently Inconsistent Reviews ---")
    top_reviews = df.nlargest(10, "inconsistency_probability")[[
        "name", "rating", "vader_score",
        "sentiment_gap", "inconsistency_probability", "text"
    ]]
    for _, row in top_reviews.iterrows():
        print(f"\nRestaurant: {row['name']}")
        print(f"Rating: {row['rating']} stars | "
              f"VADER: {round(row['vader_score'], 3)} | "
              f"Gap: {round(row['sentiment_gap'], 3)} | "
              f"Confidence: "
              f"{round(row['inconsistency_probability']*100, 1)}%")
        print(f"Text: {str(row['text'])[:200]}")
        print("-" * 60)

    # ----------------------------------------------------------
    # STEP 10: Save full predictions dataset
    # ----------------------------------------------------------
    print("\n--- Saving full predictions ---")
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Columns: {df.columns.tolist()}")

    print("\n--- Script 8 Complete ---")
    print(f"This file is ready for the Streamlit dashboard.")


if __name__ == "__main__":
    main()