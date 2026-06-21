"""
Project 4 - Step 2: Full Pipeline
===================================
Ingest -> Pre-Process -> Vectorize -> Model -> Evaluate

Follows the 5-step production blueprint from the brief:
  1. Stop-Words: negation-aware custom set (see preprocessing.py)
  2. Lemmatization: POS-guided WordNetLemmatizer (see preprocessing.py)
  3. Vectorization: TF-IDF, unigrams+bigrams, max_features + min_df bounds
  4. Memory Optimization: SciPy CSR sparse matrices throughout
  5. Inference: MultinomialNB and ComplementNB with Laplace smoothing,
     compared head-to-head per the brief's "Choosing the Right Bayes" slide
"""

import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from preprocessing import preprocess

RAW_PATH = "/home/claude/project4/data/product_reviews_raw.csv"
CLEAN_PATH = "/home/claude/project4/data/product_reviews_clean.csv"
HOLDOUT_PATH = "/home/claude/project4/data/holdout_unseen_reviews.csv"
ARTIFACT_DIR = "/home/claude/project4/outputs"
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. INGEST
# ---------------------------------------------------------------------------

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_raw = len(df)

    # Handle missing/empty review_text (simulated scrape corruption)
    df["review_text"] = df["review_text"].fillna("")
    df = df[df["review_text"].str.strip() != ""].copy()
    n_after_missing = len(df)

    # Drop exact duplicate reviews
    df = df.drop_duplicates(subset=["review_text", "sentiment"]).copy()
    n_after_dupes = len(df)

    print(f"Rows loaded: {n_raw}")
    print(f"Rows after dropping empty review_text: {n_after_missing} "
          f"(-{n_raw - n_after_missing})")
    print(f"Rows after dropping duplicates: {n_after_dupes} "
          f"(-{n_after_missing - n_after_dupes})")

    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. PRE-PROCESS
# ---------------------------------------------------------------------------

def apply_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    df["clean_text"] = df["review_text"].apply(preprocess)
    # Drop rows that became empty after stop-word removal (e.g. all-stopword reviews)
    before = len(df)
    df = df[df["clean_text"].str.strip() != ""].copy()
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} rows that were empty after cleaning")
    df["label"] = (df["sentiment"] == "Positive").astype(int)  # 1=Positive, 0=Negative
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. VECTORIZE
# ---------------------------------------------------------------------------

def vectorize(X_train_text, X_test_text):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),     # unigrams + bigrams (captures "not good")
        max_features=10000,     # bound vocabulary size (per Engineering Rule)
        min_df=2,               # exclude rare typos appearing in <2 docs
        sublinear_tf=True       # dampens raw term-frequency for long reviews
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # Confirm CSR sparse format (Memory Optimization step)
    assert sparse.issparse(X_train_tfidf) and X_train_tfidf.format == "csr"

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Train matrix shape: {X_train_tfidf.shape}, "
          f"sparsity: {1 - X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.4f}")

    return vectorizer, X_train_tfidf, X_test_tfidf


# ---------------------------------------------------------------------------
# 4. MODEL + EVALUATE
# ---------------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # LinearSVC has no predict_proba; use decision_function for ROC-AUC
        y_proba = model.decision_function(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Negative", "Positive"])

    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:10s}: {v:.4f}")
    print(f"  Confusion Matrix:\n{cm}")
    print(report)

    return metrics, cm, y_pred, y_proba


def main():
    print("=" * 70)
    print("STEP 1: INGEST")
    print("=" * 70)
    df = load_and_clean(RAW_PATH)

    print("\n" + "=" * 70)
    print("STEP 2: PRE-PROCESS")
    print("=" * 70)
    df = apply_preprocessing(df)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned dataset -> {CLEAN_PATH}")
    print(f"Final dataset size: {len(df)} rows")
    print(df["sentiment"].value_counts())

    # Train/test split (stratified to preserve class balance)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"\nTrain size: {len(X_train_text)} | Test size: {len(X_test_text)}")

    print("\n" + "=" * 70)
    print("STEP 3: VECTORIZE (TF-IDF, CSR sparse)")
    print("=" * 70)
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize(X_train_text, X_test_text)

    print("\n" + "=" * 70)
    print("STEP 4 & 5: MODEL + INFERENCE")
    print("=" * 70)

    results = {}

    # MultinomialNB with Laplace smoothing (alpha=1.0)
    mnb = MultinomialNB(alpha=1.0)
    mnb.fit(X_train_tfidf, y_train)
    m, cm, pred, proba = evaluate_model("MultinomialNB (alpha=1.0)", mnb, X_test_tfidf, y_test)
    results["MultinomialNB"] = {"metrics": m, "cm": cm.tolist(), "pred": pred.tolist(), "proba": proba.tolist()}

    # ComplementNB (recommended for imbalanced data, per brief)
    cnb = ComplementNB(alpha=1.0)
    cnb.fit(X_train_tfidf, y_train)
    m, cm, pred, proba = evaluate_model("ComplementNB (alpha=1.0)", cnb, X_test_tfidf, y_test)
    results["ComplementNB"] = {"metrics": m, "cm": cm.tolist(), "pred": pred.tolist(), "proba": proba.tolist()}

    # LinearSVC as the brief's alternative "SVM classifier" option
    svm = LinearSVC(C=1.0, random_state=RANDOM_STATE, max_iter=5000)
    svm.fit(X_train_tfidf, y_train)
    m, cm, pred, proba = evaluate_model("LinearSVC", svm, X_test_tfidf, y_test)
    results["LinearSVC"] = {"metrics": m, "cm": cm.tolist(), "pred": pred.tolist(), "proba": proba.tolist()}

    # Persist artifacts
    joblib.dump(vectorizer, f"{ARTIFACT_DIR}/tfidf_vectorizer.joblib")
    joblib.dump(mnb, f"{ARTIFACT_DIR}/model_multinomial_nb.joblib")
    joblib.dump(cnb, f"{ARTIFACT_DIR}/model_complement_nb.joblib")
    joblib.dump(svm, f"{ARTIFACT_DIR}/model_linear_svm.joblib")

    # Save y_test for downstream plotting
    np.save(f"{ARTIFACT_DIR}/y_test.npy", y_test.values)

    summary = {name: r["metrics"] for name, r in results.items()}
    with open(f"{ARTIFACT_DIR}/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(f"{ARTIFACT_DIR}/full_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY TABLE (in-distribution test set)")
    print("=" * 70)
    summary_df = pd.DataFrame(summary).T
    print(summary_df.round(4))
    summary_df.to_csv(f"{ARTIFACT_DIR}/metrics_summary.csv")

    # -----------------------------------------------------------------------
    # HELD-OUT GENERALIZATION STRESS TEST
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("HELD-OUT GENERALIZATION TEST (unseen phrasing + ambiguous reviews)")
    print("=" * 70)
    holdout_df = pd.read_csv(HOLDOUT_PATH)
    holdout_df["clean_text"] = holdout_df["review_text"].apply(preprocess)
    holdout_df["label"] = (holdout_df["sentiment"] == "Positive").astype(int)

    X_holdout_tfidf = vectorizer.transform(holdout_df["clean_text"])

    holdout_results = {}
    for name, model in [("MultinomialNB", mnb), ("ComplementNB", cnb), ("LinearSVC", svm)]:
        m, cm, pred, proba = evaluate_model(
            f"{name} (Held-Out Unseen Set)", model, X_holdout_tfidf, holdout_df["label"]
        )
        holdout_results[name] = m

    holdout_summary_df = pd.DataFrame(holdout_results).T
    holdout_summary_df.to_csv(f"{ARTIFACT_DIR}/holdout_metrics_summary.csv")
    with open(f"{ARTIFACT_DIR}/holdout_metrics_summary.json", "w") as f:
        json.dump(holdout_results, f, indent=2)

    print("\nAll artifacts saved to:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
