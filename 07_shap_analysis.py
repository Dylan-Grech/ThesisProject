import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
FEATURES_FILE   = "ri_restaurants_features.csv"
LABELS_FILE     = "labelling_sample.csv"
RF_MODEL_FILE   = "model_random_forest.pkl"
OUTPUT_DIR      = "shap_outputs"
RANDOM_SEED     = 42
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

FEATURE_LABELS = {
    "vader_score"      : "VADER Sentiment Score",
    "rating_normalised": "Normalised Star Rating",
    "sentiment_gap"    : "Sentiment-Rating Gap",
    "review_length"    : "Review Length (words)",
    "price_mentioned"  : "Price Mentioned",
    "price_tier"       : "Price Tier",
    "review_year"      : "Review Year",
}


def load_and_prepare():
    """
    Loads labelled data, merges rating_normalised from features,
    and prepares the full feature matrix for SHAP analysis.
    """
    labels_df   = pd.read_csv(LABELS_FILE)
    features_df = pd.read_csv(FEATURES_FILE)

    # rename index column if present
    if "Unnamed: 0" in labels_df.columns:
        labels_df = labels_df.rename(
            columns={"Unnamed: 0": "original_index"}
        )

    # merge rating_normalised if missing
    if "rating_normalised" not in labels_df.columns:
        features_deduped = features_df[
            ["text", "rating_normalised"]
        ].drop_duplicates(subset=["text"], keep="first")
        labels_df = labels_df.merge(
            features_deduped, on="text", how="left"
        )

    # encode labels
    labels_df["label_encoded"] = labels_df["label"].map({
        "consistent"  : 0,
        "inconsistent": 1
    })

    # fill missing price_tier with median
    median_price = labels_df["price_tier"].median()
    labels_df["price_tier"] = labels_df["price_tier"].fillna(
        median_price
    )

    X = labels_df[FEATURE_COLS].copy()
    y = labels_df["label_encoded"].copy()

    return X, y, labels_df


def rename_features(X):
    """
    Renames feature columns to human-readable labels for plots.
    """
    return X.rename(columns=FEATURE_LABELS)


def main():

    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ----------------------------------------------------------
    # STEP 1: Load data and model
    # ----------------------------------------------------------
    print("--- Loading data and model ---")
    X, y, df = load_and_prepare()
    rf_model  = joblib.load(RF_MODEL_FILE)
    print(f"Data loaded: {len(X)} reviews")
    print(f"Model loaded: {RF_MODEL_FILE}")

    # ----------------------------------------------------------
    # STEP 2: Compute SHAP values using TreeSHAP
    # ----------------------------------------------------------
    print("\n--- Computing SHAP values (TreeSHAP) ---")
    explainer   = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X)

    # newer versions of SHAP return a 3D array of shape
    # (n_samples, n_features, n_classes) instead of a list
    # we handle both formats here
    if isinstance(shap_values, list):
        # old format: list of arrays, one per class
        # index 1 = inconsistent class
        shap_vals_inconsistent = shap_values[1]
        expected_value = explainer.expected_value[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # new format: single 3D array (n_samples, n_features, n_classes)
        shap_vals_inconsistent = shap_values[:, :, 1]
        expected_value = explainer.expected_value[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
        # binary classification returning single 2D array
        shap_vals_inconsistent = shap_values
        expected_value = explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = expected_value[1]
    else:
        # fallback — try treating as is
        shap_vals_inconsistent = np.array(shap_values)
        expected_value = explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = expected_value[-1]

    print(f"SHAP values computed.")
    print(f"Shape: {shap_vals_inconsistent.shape}")
    print(f"Expected value: {round(float(expected_value), 4)}")

    # ----------------------------------------------------------
    # STEP 3: Global feature importance from SHAP
    # Mean absolute SHAP value per feature
    # ----------------------------------------------------------
    print("\n--- Global SHAP Feature Importance ---")
    mean_shap = pd.DataFrame({
        "feature"         : FEATURE_COLS,
        "mean_abs_shap"   : np.abs(shap_vals_inconsistent).mean(axis=0),
        "readable_name"   : [FEATURE_LABELS[f] for f in FEATURE_COLS]
    }).sort_values("mean_abs_shap", ascending=False)

    print(mean_shap[["readable_name", "mean_abs_shap"]].to_string(
        index=False
    ))

    # ----------------------------------------------------------
    # STEP 4: Plot 1 — SHAP Summary Bar Plot (global importance)
    # ----------------------------------------------------------
    print("\n--- Generating Plot 1: Global Feature Importance Bar ---")
    X_readable = rename_features(X)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_vals_inconsistent,
        X_readable,
        plot_type="bar",
        show=False,
        color="#e63946"
    )
    plt.title(
        "Global Feature Importance — Inconsistency Prediction\n"
        "(Mean Absolute SHAP Values)",
        fontsize=13, pad=15
    )
    plt.tight_layout()
    plot1_path = os.path.join(OUTPUT_DIR, "01_global_importance_bar.png")
    plt.savefig(plot1_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot1_path}")

    # ----------------------------------------------------------
    # STEP 5: Plot 2 — SHAP Beeswarm Summary Plot
    # Shows direction and magnitude of each feature's effect
    # ----------------------------------------------------------
    print("\n--- Generating Plot 2: SHAP Beeswarm Summary ---")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_vals_inconsistent,
        X_readable,
        show=False
    )
    plt.title(
        "SHAP Feature Impact on Inconsistency Prediction\n"
        "(Blue = pushes toward consistent, Red = pushes toward inconsistent)",
        fontsize=12, pad=15
    )
    plt.tight_layout()
    plot2_path = os.path.join(OUTPUT_DIR, "02_beeswarm_summary.png")
    plt.savefig(plot2_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot2_path}")

    # ----------------------------------------------------------
    # STEP 6: Plot 3 — SHAP Dependence Plot for sentiment_gap
    # Shows how sentiment_gap interacts with rating_normalised
    # ----------------------------------------------------------
    print("\n--- Generating Plot 3: Dependence Plot (sentiment_gap) ---")
    gap_idx = FEATURE_COLS.index("sentiment_gap")
    rat_idx = FEATURE_COLS.index("rating_normalised")

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        gap_idx,
        shap_vals_inconsistent,
        X,
        feature_names=[FEATURE_LABELS[f] for f in FEATURE_COLS],
        interaction_index=rat_idx,
        show=False
    )
    plt.title(
        "SHAP Dependence: Sentiment-Rating Gap\n"
        "(coloured by Normalised Star Rating)",
        fontsize=12, pad=15
    )
    plt.tight_layout()
    plot3_path = os.path.join(OUTPUT_DIR, "03_dependence_sentiment_gap.png")
    plt.savefig(plot3_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot3_path}")

    # ----------------------------------------------------------
    # STEP 7: Plot 4 — SHAP Dependence Plot for price_tier
    # Shows how price tier drives inconsistency predictions
    # ----------------------------------------------------------
    print("\n--- Generating Plot 4: Dependence Plot (price_tier) ---")
    price_idx = FEATURE_COLS.index("price_tier")

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        price_idx,
        shap_vals_inconsistent,
        X,
        feature_names=[FEATURE_LABELS[f] for f in FEATURE_COLS],
        interaction_index=gap_idx,
        show=False
    )
    plt.title(
        "SHAP Dependence: Price Tier\n"
        "(coloured by Sentiment-Rating Gap)",
        fontsize=12, pad=15
    )
    plt.tight_layout()
    plot4_path = os.path.join(OUTPUT_DIR, "04_dependence_price_tier.png")
    plt.savefig(plot4_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot4_path}")

    # ----------------------------------------------------------
    # STEP 8: Local explanations — 5 individual review examples
    # Show how the model arrived at specific predictions
    # ----------------------------------------------------------
    print("\n--- Generating Local SHAP Explanations ---")

    # find the most confidently predicted inconsistent reviews
    rf_probas = rf_model.predict_proba(X)[:, 1]
    df["inconsistency_probability"] = rf_probas
    df["label_encoded"] = y.values

    # select examples: top 3 most confidently inconsistent
    # and top 2 most confidently consistent for contrast
    top_inconsistent = df[
        df["label"] == "inconsistent"
    ].nlargest(3, "inconsistency_probability")

    top_consistent = df[
        df["label"] == "consistent"
    ].nsmallest(2, "inconsistency_probability")

    examples = pd.concat([top_inconsistent, top_consistent])

    print(f"\nLocal explanation examples:")
    print(f"{'='*60}")

    for i, (_, row) in enumerate(examples.iterrows()):
        idx = df.index.get_loc(_)

        label_str = row["label"].upper()
        prob      = round(row["inconsistency_probability"] * 100, 1)

        print(f"\nExample {i+1}: {label_str}")
        print(f"Restaurant : {row['name']}")
        print(f"Rating     : {row['rating']} stars")
        print(f"VADER      : {round(row['vader_score'], 3)}")
        print(f"Gap        : {round(row['sentiment_gap'], 3)}")
        print(f"Model confidence: {prob}% inconsistent")
        print(f"Text: {str(row['text'])[:250]}")

        # SHAP values for this individual review
        individual_shap = shap_vals_inconsistent[idx]
        feature_contributions = pd.DataFrame({
            "feature"     : [FEATURE_LABELS[f] for f in FEATURE_COLS],
            "shap_value"  : individual_shap,
            "feature_val" : [row[f] for f in FEATURE_COLS]
        }).sort_values("shap_value", ascending=False)

        print(f"\nFeature contributions (positive = toward inconsistent):")
        for _, fc_row in feature_contributions.iterrows():
            direction = "↑ inconsistent" if fc_row["shap_value"] > 0 \
                        else "↓ consistent"
            print(f"  {fc_row['feature']:<30} "
                  f"{round(fc_row['shap_value'], 4):>8}  "
                  f"({direction})")
        print(f"{'='*60}")

        # save individual waterfall plot
        plt.figure(figsize=(10, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values      = shap_vals_inconsistent[idx],
                base_values = expected_value,
                data        = X.iloc[idx].values,
                feature_names = [FEATURE_LABELS[f] for f in FEATURE_COLS]
            ),
            show=False
        )
        plt.title(
            f"Example {i+1}: {label_str} "
            f"({row['rating']} stars, {prob}% inconsistent)",
            fontsize=11, pad=15
        )
        plt.tight_layout()
        waterfall_path = os.path.join(
            OUTPUT_DIR, f"05_waterfall_example_{i+1}.png"
        )
        plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Waterfall plot saved: {waterfall_path}")

    # ----------------------------------------------------------
    # STEP 9: Summary statistics from SHAP
    # ----------------------------------------------------------
    print(f"\n--- SHAP Summary Statistics ---")
    print(f"\nMean SHAP values per feature "
          f"(positive = drives inconsistency):")
    mean_signed = pd.DataFrame({
        "feature"     : [FEATURE_LABELS[f] for f in FEATURE_COLS],
        "mean_shap"   : shap_vals_inconsistent.mean(axis=0),
        "mean_abs_shap": np.abs(shap_vals_inconsistent).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)
    print(mean_signed.to_string(index=False))

    print(f"\nAll SHAP plots saved to: {OUTPUT_DIR}/")
    print(f"\nScript 7 complete — ready for Script 8 (validation).")


if __name__ == "__main__":
    main()