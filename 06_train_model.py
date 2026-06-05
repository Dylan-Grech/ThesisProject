import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
LABELS_FILE   = "labellingsamplefinal.csv"
FEATURES_FILE = "ri_restaurants_features.csv"
LR_MODEL_FILE = "model_logistic_regression.pkl"
RF_MODEL_FILE = "model_random_forest.pkl"
RANDOM_SEED   = 42
TEST_SIZE     = 0.20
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


def load_and_merge(labels_file, features_file):
    """
    Loads the labelled sample and merges in any missing feature
    columns from the full feature dataset.
    Deduplicates the features file on text before merging to
    prevent row multiplication from identical review texts
    appearing across multiple restaurants.
    """
    labels_df   = pd.read_csv(labels_file)
    features_df = pd.read_csv(features_file)

    # rename index column if present
    if "Unnamed: 0" in labels_df.columns:
        labels_df = labels_df.rename(
            columns={"Unnamed: 0": "original_index"}
        )

    # add rating_normalised if missing
    if "rating_normalised" not in labels_df.columns:
        # deduplicate features on text before merging
        # keep first occurrence only to prevent row multiplication
        features_deduped = features_df[
            ["text", "rating_normalised"]
        ].drop_duplicates(subset=["text"], keep="first")

        labels_df = labels_df.merge(
            features_deduped,
            on="text",
            how="left"
        )
        print(f"Added rating_normalised via deduplicated text merge.")

    # add price_tier if missing
    if "price_tier" not in labels_df.columns:
        features_deduped = features_df[
            ["text", "price_tier"]
        ].drop_duplicates(subset=["text"], keep="first")

        labels_df = labels_df.merge(
            features_deduped,
            on="text",
            how="left"
        )
        print(f"Added price_tier via deduplicated text merge.")

    print(f"Rows after merge: {len(labels_df)} "
          f"(expected 400)")

    return labels_df


def encode_labels(df):
    """
    Encodes string labels to binary integers.
    consistent   -> 0
    inconsistent -> 1
    """
    df = df.copy()
    df["label_encoded"] = df["label"].map({
        "consistent"  : 0,
        "inconsistent": 1
    })
    return df


def prepare_features(df):
    """
    Extracts the feature matrix X and target vector y.
    Handles missing price_tier by filling with the median.
    """
    df = df.copy()

    # fill missing price_tier with median
    # (restaurants with no price info)
    median_price = df["price_tier"].median()
    df["price_tier"] = df["price_tier"].fillna(median_price)

    X = df[FEATURE_COLS].copy()
    y = df["label_encoded"].copy()

    return X, y


def evaluate_model(model, X_test, y_test, model_name):
    """
    Prints a full evaluation report for a trained model.
    """
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec  = recall_score(y_test, y_pred, average="macro")
    f1   = f1_score(y_test, y_pred, average="macro")
    auc  = roc_auc_score(y_test, y_proba)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy:        {round(acc, 4)}")
    print(f"  Precision (mac): {round(prec, 4)}")
    print(f"  Recall (mac):    {round(rec, 4)}")
    print(f"  F1 (macro):      {round(f1, 4)}")
    print(f"  AUC-ROC:         {round(auc, 4)}")
    print(f"\n  Confusion Matrix:")
    print(f"  (rows=actual, cols=predicted)")
    print(f"                 Predicted")
    print(f"                 Consist  Inconsist")
    print(f"  Actual Consist    {cm[0][0]}       {cm[0][1]}")
    print(f"  Actual Inconsist  {cm[1][0]}       {cm[1][1]}")
    print(f"\n  Full Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["consistent", "inconsistent"]
    ))

    return {
        "model"    : model_name,
        "accuracy" : acc,
        "precision": prec,
        "recall"   : rec,
        "f1_macro" : f1,
        "auc_roc"  : auc
    }


def main():

    # ----------------------------------------------------------
    # STEP 1: Load and merge data
    # ----------------------------------------------------------
    print("--- Loading and merging data ---")
    df = load_and_merge(LABELS_FILE, FEATURES_FILE)
    print(f"Rows loaded: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")

    # ----------------------------------------------------------
    # STEP 2: Encode labels
    # ----------------------------------------------------------
    print("\n--- Encoding labels ---")
    df = encode_labels(df)
    print(f"Label distribution:")
    print(df["label"].value_counts())

    # ----------------------------------------------------------
    # STEP 3: Prepare features
    # ----------------------------------------------------------
    print("\n--- Preparing feature matrix ---")
    X, y = prepare_features(df)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Features used: {FEATURE_COLS}")
    print(f"\nClass distribution:")
    print(f"  Consistent (0):   {(y==0).sum()}")
    print(f"  Inconsistent (1): {(y==1).sum()}")

    # ----------------------------------------------------------
    # STEP 4: Train/test split
    # ----------------------------------------------------------
    print("\n--- Splitting into train and test sets (80/20) ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y  # preserve class balance in both splits
    )
    print(f"Training set: {len(X_train)} reviews")
    print(f"Test set:     {len(X_test)} reviews")
    print(f"Train class distribution: "
          f"{(y_train==0).sum()} consistent, "
          f"{(y_train==1).sum()} inconsistent")

    # ----------------------------------------------------------
    # STEP 5: Apply SMOTE to training set only
    # ----------------------------------------------------------
    print("\n--- Applying SMOTE to training set ---")
    smote = SMOTE(random_state=RANDOM_SEED)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE:")
    print(f"  Consistent (0):   {(y_train_bal==0).sum()}")
    print(f"  Inconsistent (1): {(y_train_bal==1).sum()}")

    # ----------------------------------------------------------
    # STEP 6: Train Logistic Regression (baseline)
    # ----------------------------------------------------------
    print("\n--- Training Logistic Regression (baseline) ---")
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_SEED,
        class_weight="balanced"
    )
    lr_model.fit(X_train_bal, y_train_bal)

    # cross-validation on training set
    lr_cv = cross_val_score(
        lr_model, X_train_bal, y_train_bal,
        cv=5, scoring="f1_macro"
    )
    print(f"LR 5-fold CV F1 (macro): "
          f"{round(lr_cv.mean(), 4)} "
          f"(+/- {round(lr_cv.std(), 4)})")

    # ----------------------------------------------------------
    # STEP 7: Train Random Forest (primary model)
    # ----------------------------------------------------------
    print("\n--- Training Random Forest (primary model) ---")
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_SEED,
        class_weight="balanced",
        n_jobs=-1
    )
    rf_model.fit(X_train_bal, y_train_bal)

    # cross-validation on training set
    rf_cv = cross_val_score(
        rf_model, X_train_bal, y_train_bal,
        cv=5, scoring="f1_macro"
    )
    print(f"RF 5-fold CV F1 (macro): "
          f"{round(rf_cv.mean(), 4)} "
          f"(+/- {round(rf_cv.std(), 4)})")

    # ----------------------------------------------------------
    # STEP 8: Evaluate both models on held-out test set
    # ----------------------------------------------------------
    print("\n--- Evaluating models on test set ---")
    lr_results = evaluate_model(
        lr_model, X_test, y_test, "Logistic Regression"
    )
    rf_results = evaluate_model(
        rf_model, X_test, y_test, "Random Forest"
    )

    # ----------------------------------------------------------
    # STEP 9: Compare models
    # ----------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"  MODEL COMPARISON SUMMARY")
    print(f"{'='*50}")
    print(f"  {'Metric':<20} {'Log Reg':>10} {'Rand Forest':>12}")
    print(f"  {'-'*44}")
    metrics = ["accuracy", "precision", "recall", "f1_macro", "auc_roc"]
    for m in metrics:
        print(f"  {m:<20} "
              f"{round(lr_results[m], 4):>10} "
              f"{round(rf_results[m], 4):>12}")

    # identify winner
    if rf_results["f1_macro"] > lr_results["f1_macro"]:
        print(f"\n  Random Forest outperforms Logistic Regression")
        print(f"  on macro F1 — primary model confirmed.")
    else:
        print(f"\n  Logistic Regression matches or outperforms")
        print(f"  Random Forest — discuss in findings chapter.")

    # ----------------------------------------------------------
    # STEP 10: Save both models
    # ----------------------------------------------------------
    print(f"\n--- Saving models ---")
    joblib.dump(lr_model, LR_MODEL_FILE)
    joblib.dump(rf_model, RF_MODEL_FILE)
    print(f"Logistic Regression saved to: {LR_MODEL_FILE}")
    print(f"Random Forest saved to:       {RF_MODEL_FILE}")

    # ----------------------------------------------------------
    # STEP 11: Feature importance from Random Forest
    # (native importance — SHAP comes in Script 7)
    # ----------------------------------------------------------
    print(f"\n--- Random Forest Feature Importance ---")
    importances = pd.DataFrame({
        "feature"   : FEATURE_COLS,
        "importance": rf_model.feature_importances_
    }).sort_values("importance", ascending=False)
    print(importances.to_string(index=False))


if __name__ == "__main__":
    main()