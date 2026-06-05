import pandas as pd
from sklearn.metrics import cohen_kappa_score
import os

LABELLED_FILE   = "labelling_sample.csv"
SECOND_RATER    = "final_labelling_sample.csv"
COMPARISON_FILE = "kappa_comparison.csv"
RANDOM_SEED     = 42
SAMPLE_PERCENT  = 0.10

def interpret_kappa(kappa):
    """
    Returns a human-readable interpretation of a Cohen's Kappa
    score using the scale established by Landis and Koch (1977).
    """
    if kappa < 0:
        return "Poor (worse than chance)"
    elif kappa < 0.20:
        return "Slight agreement"
    elif kappa < 0.40:
        return "Fair agreement"
    elif kappa < 0.60:
        return "Moderate agreement"
    elif kappa < 0.80:
        return "Substantial agreement"
    else:
        return "Almost perfect agreement"


def generate_second_rater_file(df, sample_size, seed):
    """
    Extracts a stratified subsample for the second rater.
    Stratified by label to ensure both consistent and
    inconsistent reviews are represented in the subsample.
    """
    consistent = df[df["label"] == "consistent"].sample(
        n=round(sample_size *
                df[df["label"]=="consistent"].shape[0] / len(df)),
        random_state=seed
    )
    inconsistent = df[df["label"] == "inconsistent"].sample(
        n=round(sample_size *
                df[df["label"]=="inconsistent"].shape[0] / len(df)),
        random_state=seed
    )

    subsample = pd.concat([consistent, inconsistent])
    subsample = subsample.sample(
        frac=1, random_state=seed
    ).reset_index()
    subsample = subsample.rename(
        columns={"index": "original_index"}
    )

    second_rater_df = subsample[[
        "original_index",
        "rating",
        "vader_score",
        "sentiment_gap",
        "gap_category",
        "review_length",
        "price_tier",
        "price_mentioned",
        "review_year",
        "name",
        "text",
    ]].copy()

    second_rater_df["rater2_label"] = ""

    return subsample, second_rater_df

def compute_kappa(labelled_df, second_rater_df):
    """
    Merges the original labels with the second rater labels
    and computes Cohen's Kappa.
    """
    merged = labelled_df.merge(
        second_rater_df[["original_index", "rater2_label"]],
        on="original_index",
        how="inner"
    )

    merged = merged.dropna(subset=["rater2_label"])
    merged = merged[merged["rater2_label"] != ""]

    if len(merged) == 0:
        print("No second rater labels found yet.")
        return None, None

    valid = ["consistent", "inconsistent"]
    invalid = merged[~merged["rater2_label"].isin(valid)]
    if len(invalid) > 0:
        print(f"WARNING: {len(invalid)} invalid labels found:")
        print(invalid[["rater2_label"]].value_counts())
        merged = merged[merged["rater2_label"].isin(valid)]

    rater1 = merged["label"].tolist()
    rater2 = merged["rater2_label"].tolist()

    kappa = cohen_kappa_score(rater1, rater2)
    return kappa, merged


def main():

    print("--- Loading labelled dataset ---")
    df = pd.read_csv(LABELLED_FILE)
    df.index.name = "original_index"
    df = df.reset_index()
    print(f"Total labelled reviews: {len(df)}")
    print(f"Label distribution:")
    print(df["label"].value_counts())

    sample_size = round(len(df) * SAMPLE_PERCENT)
    print(f"\nTarget subsample size (10%): {sample_size} reviews")

    if not os.path.exists(SECOND_RATER):

        # STAGE 1: Generate second rater file
        print(f"\n--- Generating second rater file ---")
        subsample, second_rater_df = generate_second_rater_file(
            df, sample_size, RANDOM_SEED
        )

        second_rater_df.to_csv(
            SECOND_RATER, index=False, encoding="utf-8"
        )
        subsample.to_csv(
            COMPARISON_FILE, index=False, encoding="utf-8"
        )

        print(f"\nSecond rater file saved to: {SECOND_RATER}")
        print(f"This file contains {len(second_rater_df)} reviews.")
        print(f"\nYour labels are NOT included in this file.")
        print(f"\nNext steps:")
        print(f"  1. Send {SECOND_RATER} to your second rater")
        print(f"  2. Ask them to fill in the 'rater2_label' column")
        print(f"     using only: consistent / inconsistent")
        print(f"  3. Save the file and rerun this script")

    else:

        # STAGE 2: Compute Kappa
        print(f"\n--- Second rater file found ---")
        print(f"--- Computing Cohen's Kappa ---")

        second_rater_df  = pd.read_csv(SECOND_RATER)
        labelled_subsample = pd.read_csv(COMPARISON_FILE)

        kappa, merged = compute_kappa(
            labelled_subsample, second_rater_df
        )

        if kappa is None:
            return

        interpretation = interpret_kappa(kappa)

        print(f"\n--- Inter-Rater Reliability Results ---")
        print(f"Reviews compared: {len(merged)}")
        print(f"Cohen's Kappa:    {round(kappa, 4)}")
        print(f"Interpretation:   {interpretation}")

        merged["agreement"] = (
            merged["label"] == merged["rater2_label"]
        )
        agreed    = merged["agreement"].sum()
        disagreed = len(merged) - agreed

        print(f"\nAgreement:    {agreed} / {len(merged)}")
        print(f"Disagreement: {disagreed} / {len(merged)}")

        print(f"\nDisagreements in detail:")
        disagreements = merged[~merged["agreement"]][[
            "rating", "vader_score", "sentiment_gap",
            "label", "rater2_label", "text"
        ]]
        for _, row in disagreements.iterrows():
            print(f"\nRating: {row['rating']} | "
                  f"Gap: {round(row['sentiment_gap'], 3)}")
            print(f"Rater 1 (you):    {row['label']}")
            print(f"Rater 2:          {row['rater2_label']}")
            print(f"Text: {str(row['text'])[:200]}")
            print("-" * 60)

        print(f"\n--- Threshold Check ---")
        if kappa >= 0.60:
            print(f"Kappa of {round(kappa, 4)} meets the "
                  f"0.60 threshold.")
            print(f"Labels are sufficiently reliable to proceed"
                  f" with model training.")
        else:
            print(f"Kappa of {round(kappa, 4)} is below 0.60.")
            print(f"Consider reviewing your labelling protocol.")


if __name__ == "__main__":
    main()