import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from tqdm import tqdm
import re

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_FILE  = "ri_restaurants_clean.csv"
OUTPUT_FILE = "ri_restaurants_features.csv"
# ============================================================


def compute_vader_score(text, analyser):
    """
    Runs VADER on a review text and returns the compound score.
    Compound score ranges from -1 (most negative) to +1 (most positive).
    Returns 0.0 if text is missing or empty.
    """
    if not text or not isinstance(text, str):
        return 0.0
    return analyser.polarity_scores(text)["compound"]


def normalise_rating(rating):
    """
    Normalises a 1-5 star rating to a -1 to +1 scale
    so it is directly comparable to the VADER compound score.
    Formula: ((rating - 1) / 4) * 2 - 1
    1 star  -> -1.0
    2 stars -> -0.5
    3 stars ->  0.0
    4 stars ->  0.5
    5 stars ->  1.0
    """
    return ((rating - 1) / 4) * 2 - 1


def compute_sentiment_rating_gap(vader_score, normalised_rating):
    """
    Computes the absolute difference between the VADER sentiment
    score and the normalised star rating.
    A high gap value indicates potential inconsistency.
    Both inputs are on the same -1 to +1 scale.
    Maximum possible gap is 2.0 (e.g. VADER = +1, rating = -1).
    """
    return abs(vader_score - normalised_rating)


def compute_review_length(text):
    """
    Returns the word count of the review text.
    """
    if not text or not isinstance(text, str):
        return 0
    return len(text.split())


import re

def mentions_price(text):
    """
    Returns 1 if the review text mentions price or money in any way,
    regardless of whether the mention is positive or negative.
    Uses whole-word matching to avoid false positives from substrings
    (e.g. 'fee' inside 'coffee', 'pay' inside 'payment').
    Supported by Zheng et al. (2020).
    """
    if not text or not isinstance(text, str):
        return 0

    # These keywords use whole-word matching via regex word boundaries
    # to avoid substring false positives
    whole_word_keywords = [
        "price", "prices", "priced", "pricing",
        "cost", "costs", "costly",
        "cheap", "cheaper", "cheapest",
        "expensive", "overpriced", "pricey",
        "affordable", "affordability", "unaffordable",
        "inexpensive", "reasonable", "unreasonable",
        "value", "worth", "worthwhile",
        "money", "cash", "dollar", "dollars",
        "bill", "bills", "fee", "fees",
        "charge", "charged", "charges",
        "tip", "tips",
        "budget", "wallet",
        "paid", "paying", "spend", "spent", "spending",
        "portion", "portions", "serving", "servings",
        "quantity",
    ]

    # These phrases are matched as-is (already whole phrases,
    # no substring risk)
    phrase_keywords = [
        "rip off", "ripoff", "ripped off",
        "highway robbery", "not worth",
        "worth every penny", "worth the price",
        "worth the money", "worth the cost",
        "good deal", "great deal", "bad deal",
        "good value", "great value", "poor value",
        "bad value", "no value", "amount for",
    ]

    # Currency symbols matched as-is
    currency_symbols = ["$", "£", "€"]

    text_lower = text.lower()

    # Check whole word keywords using regex word boundaries
    for keyword in whole_word_keywords:
        pattern = r'\b' + re.escape(keyword) + r'\b'
        if re.search(pattern, text_lower):
            return 1

    # Check phrase keywords using simple substring match
    # (phrases are long enough that false positives are unlikely)
    for phrase in phrase_keywords:
        if phrase in text_lower:
            return 1

    # Check currency symbols
    for symbol in currency_symbols:
        if symbol in text_lower:
            return 1

    return 0


def main():

    print("--- Loading cleaned dataset ---")
    df = pd.read_csv(INPUT_FILE)
    print(f"Rows loaded: {len(df)}")

    # ----------------------------------------------------------
    # STEP 1: Initialise VADER
    # ----------------------------------------------------------
    print("\n--- Initialising VADER ---")
    analyser = SentimentIntensityAnalyzer()

    # ----------------------------------------------------------
    # STEP 2: Compute VADER compound sentiment score
    # This is the most time-consuming step — ~2-5 mins for 400k rows
    # ----------------------------------------------------------
    print("\n--- Computing VADER sentiment scores ---")
    texts = df["text"].tolist()
    scores = []
    for i, text in enumerate(texts):
        scores.append(compute_vader_score(text, analyser))
        if i % 10000 == 0:
            print(f"  Processed {i:,} / {len(texts):,} reviews...")
    df["vader_score"] = scores
    print(f"  Processed {len(texts):,} / {len(texts):,} reviews... done")

    # ----------------------------------------------------------
    # STEP 3: Normalise star rating to -1 to +1 scale
    # ----------------------------------------------------------
    print("\n--- Normalising star ratings ---")
    df["rating_normalised"] = df["rating"].apply(normalise_rating)

    # ----------------------------------------------------------
    # STEP 4: Compute sentiment-rating gap
    # ----------------------------------------------------------
    print("\n--- Computing sentiment-rating gap ---")
    df["sentiment_gap"] = df.apply(
        lambda row: compute_sentiment_rating_gap(
            row["vader_score"], row["rating_normalised"]
        ), axis=1
    )

    # ----------------------------------------------------------
    # STEP 5: Compute review length (word count)
    # ----------------------------------------------------------
    print("\n--- Computing review length ---")
    df["review_length"] = df["text"].apply(compute_review_length)

    # ----------------------------------------------------------
    # STEP 6: Detect price mentions
    # ----------------------------------------------------------
    print("\n--- Detecting price mentions ---")
    df["price_mentioned"] = df["text"].apply(mentions_price)

    # ----------------------------------------------------------
    # STEP 7: Summary statistics
    # ----------------------------------------------------------
    print("\n--- Feature Engineering Complete ---")
    print(f"\nDataset shape: {df.shape}")

    print(f"\nVADER score distribution:")
    print(df["vader_score"].describe().round(4))

    print(f"\nSentiment-rating gap distribution:")
    print(df["sentiment_gap"].describe().round(4))

    print(f"\nReview length distribution:")
    print(df["review_length"].describe().round(1))

    print(f"\nReviews mentioning price: "
          f"{df['price_mentioned'].sum()} "
          f"({round(df['price_mentioned'].mean() * 100, 2)}% of total)")

    # ----------------------------------------------------------
    # STEP 8: Quick inconsistency preview
    # Reviews with a high sentiment gap are likely inconsistent.
    # We use 0.75 as a rough preview threshold only —
    # the actual labelling is done manually in the next step.
    # ----------------------------------------------------------
    high_gap = df[df["sentiment_gap"] >= 0.75]
    print(f"\nPotentially inconsistent reviews (gap >= 0.75): "
          f"{len(high_gap)} "
          f"({round(len(high_gap) / len(df) * 100, 2)}% of total)")

    print(f"\nSample of high-gap reviews:")
    sample_cols = ["name", "rating", "vader_score",
                   "sentiment_gap", "price_mentioned", "text"]
    print(high_gap[sample_cols].head(5).to_string())

    # ----------------------------------------------------------
    # STEP 9: Save
    # ----------------------------------------------------------
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()