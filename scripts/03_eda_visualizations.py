"""
Project 4 - Step 3: EDA & Visualizations
==========================================
Generates the visual assets used in the PDF report and PPTX deck:
 1. Class balance (Positive vs Negative)
 2. Review length distribution by sentiment
 3. Top TF-IDF terms by class (highest mean TF-IDF weight)
 4. Confusion matrices for all 3 models (test set)
 5. ROC curves comparison
 6. Model comparison bar chart (test vs held-out generalization)
 7. Negation-handling before/after illustration
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix

from preprocessing import preprocess, normalize_text, CUSTOM_STOPWORDS

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.size"] = 11

FIG_DIR = "/home/claude/project4/figures"
ARTIFACT_DIR = "/home/claude/project4/outputs"
CLEAN_PATH = "/home/claude/project4/data/product_reviews_clean.csv"
HOLDOUT_PATH = "/home/claude/project4/data/holdout_unseen_reviews.csv"

COLOR_POS = "#2E7D5B"
COLOR_NEG = "#C0392B"
COLOR_ACCENT = "#2C5F8A"


def fig1_class_balance(df):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    counts = df["sentiment"].value_counts()
    colors = [COLOR_POS if c == "Positive" else COLOR_NEG for c in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
                 str(int(b.get_height())), ha="center", fontweight="bold")
    ax.set_title("Class Balance: Positive vs Negative Reviews", fontweight="bold")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_class_balance.png", bbox_inches="tight")
    plt.close()


def fig2_review_length(df):
    df = df.copy()
    df["word_count"] = df["review_text"].astype(str).apply(lambda x: len(x.split()))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sentiment, color in [("Positive", COLOR_POS), ("Negative", COLOR_NEG)]:
        subset = df[df["sentiment"] == sentiment]["word_count"]
        ax.hist(subset, bins=15, alpha=0.6, label=sentiment, color=color, edgecolor="white")
    ax.set_title("Review Length Distribution by Sentiment", fontweight="bold")
    ax.set_xlabel("Word Count per Review")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_review_length.png", bbox_inches="tight")
    plt.close()


def fig3_top_terms(vectorizer, X_train_tfidf, y_train, top_n=12):
    feature_names = np.array(vectorizer.get_feature_names_out())

    pos_mask = (y_train == 1).values
    neg_mask = (y_train == 0).values

    pos_mean = np.asarray(X_train_tfidf[pos_mask].mean(axis=0)).ravel()
    neg_mean = np.asarray(X_train_tfidf[neg_mask].mean(axis=0)).ravel()

    top_pos_idx = pos_mean.argsort()[-top_n:][::-1]
    top_neg_idx = neg_mean.argsort()[-top_n:][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    axes[0].barh(feature_names[top_pos_idx][::-1], pos_mean[top_pos_idx][::-1], color=COLOR_POS)
    axes[0].set_title("Top TF-IDF Terms — Positive Reviews", fontweight="bold")
    axes[0].set_xlabel("Mean TF-IDF Weight")

    axes[1].barh(feature_names[top_neg_idx][::-1], neg_mean[top_neg_idx][::-1], color=COLOR_NEG)
    axes[1].set_title("Top TF-IDF Terms — Negative Reviews", fontweight="bold")
    axes[1].set_xlabel("Mean TF-IDF Weight")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_top_tfidf_terms.png", bbox_inches="tight")
    plt.close()


def fig4_confusion_matrices(full_results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    names = ["MultinomialNB", "ComplementNB", "LinearSVC"]
    for ax, name in zip(axes, names):
        cm = np.array(full_results[name]["cm"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Negative", "Positive"],
                    yticklabels=["Negative", "Positive"])
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices — In-Distribution Test Set", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_confusion_matrices.png", bbox_inches="tight")
    plt.close()


def fig5_roc_curves(full_results, y_test):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = {"MultinomialNB": "#1B5E20", "ComplementNB": COLOR_ACCENT, "LinearSVC": "#8E44AD"}
    for name in ["MultinomialNB", "ComplementNB", "LinearSVC"]:
        proba = np.array(full_results[name]["proba"])
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = full_results[name]["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=colors[name], linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random Baseline")
    ax.set_title("ROC Curves — Model Comparison", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_roc_curves.png", bbox_inches="tight")
    plt.close()


def fig6_generalization_gap(test_summary, holdout_summary):
    models = list(test_summary.keys())
    test_acc = [test_summary[m]["accuracy"] for m in models]
    holdout_acc = [holdout_summary[m]["accuracy"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 5))
    b1 = ax.bar(x - width / 2, test_acc, width, label="In-Distribution Test Set", color=COLOR_ACCENT)
    b2 = ax.bar(x + width / 2, holdout_acc, width, label="Held-Out Unseen Set", color="#E67E22")

    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                     f"{b.get_height():.2f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Generalization Gap: Test Set vs. Unseen Phrasing", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/06_generalization_gap.png", bbox_inches="tight")
    plt.close()


def fig7_negation_demo():
    """Illustrates the negation-handling fix described in the brief."""
    examples = ["I am not happy.", "This is not good at all.", "Not disappointed at all."]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis("off")

    rows_text = []
    for ex in examples:
        # Simulate default NLTK behavior (negations removed)
        import nltk
        default_stop = set(nltk.corpus.stopwords.words("english"))
        norm = normalize_text(ex)
        tokens = norm.split()
        default_result = " ".join([t for t in tokens if t not in default_stop])
        custom_result = " ".join([t for t in tokens if t not in CUSTOM_STOPWORDS])
        rows_text.append((ex, default_result, custom_result))

    table_data = [["Original Review", "Default NLTK Stopwords\n(negation lost)", "Negation-Aware Filter\n(this pipeline)"]]
    table_data += rows_text

    table = ax.table(cellText=table_data, loc="center", cellLoc="left",
                      colWidths=[0.34, 0.33, 0.33])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.6)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold", color="white")
            cell.set_facecolor(COLOR_ACCENT)
        elif c == 1:
            cell.set_facecolor("#FADBD8")
        elif c == 2:
            cell.set_facecolor("#D5F5E3")

    ax.set_title("Why Negation-Aware Stop-Word Filtering Matters", fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/07_negation_demo.png", bbox_inches="tight")
    plt.close()


def main():
    df = pd.read_csv(CLEAN_PATH)

    print("Generating Figure 1: Class balance...")
    fig1_class_balance(df)

    print("Generating Figure 2: Review length distribution...")
    fig2_review_length(df)

    print("Generating Figure 3: Top TF-IDF terms...")
    vectorizer = joblib.load(f"{ARTIFACT_DIR}/tfidf_vectorizer.joblib")
    from sklearn.model_selection import train_test_split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    X_train_tfidf = vectorizer.transform(X_train_text)
    fig3_top_terms(vectorizer, X_train_tfidf, y_train)

    print("Generating Figure 4: Confusion matrices...")
    with open(f"{ARTIFACT_DIR}/full_results.json") as f:
        full_results = json.load(f)
    fig4_confusion_matrices(full_results)

    print("Generating Figure 5: ROC curves...")
    y_test_saved = np.load(f"{ARTIFACT_DIR}/y_test.npy")
    fig5_roc_curves(full_results, y_test_saved)

    print("Generating Figure 6: Generalization gap...")
    with open(f"{ARTIFACT_DIR}/metrics_summary.json") as f:
        test_summary = json.load(f)
    with open(f"{ARTIFACT_DIR}/holdout_metrics_summary.json") as f:
        holdout_summary = json.load(f)
    fig6_generalization_gap(test_summary, holdout_summary)

    print("Generating Figure 7: Negation-handling demo...")
    fig7_negation_demo()

    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
