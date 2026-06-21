"""
Project 4 - Step 4: PDF Report Generation
============================================
Builds a multi-page professional PDF report documenting the NLP &
Sentiment Analysis pipeline: problem framing, methodology, engineering
decisions, results, and honest discussion of generalization limits.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle,
    HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import json

FIG_DIR = "/home/claude/project4/figures"
OUT_DIR = "/home/claude/project4/outputs"
PDF_PATH = "/home/claude/project4/outputs/Project4_NLP_Sentiment_Analysis_Report.pdf"

NAVY = colors.HexColor("#1B3A5C")
ACCENT = colors.HexColor("#2C5F8A")
GREEN = colors.HexColor("#2E7D5B")
RED = colors.HexColor("#C0392B")
LIGHT_GRAY = colors.HexColor("#F4F6F7")

with open(f"{OUT_DIR}/metrics_summary.json") as f:
    test_summary = json.load(f)
with open(f"{OUT_DIR}/holdout_metrics_summary.json") as f:
    holdout_summary = json.load(f)

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(name="ReportTitle", fontSize=24, leading=28,
                           textColor=NAVY, fontName="Helvetica-Bold",
                           alignment=TA_CENTER, spaceAfter=6))
styles.add(ParagraphStyle(name="ReportSubtitle", fontSize=13, leading=16,
                           textColor=ACCENT, fontName="Helvetica",
                           alignment=TA_CENTER, spaceAfter=4))
styles.add(ParagraphStyle(name="SectionHeading", fontSize=16, leading=20,
                           textColor=NAVY, fontName="Helvetica-Bold",
                           spaceBefore=18, spaceAfter=10))
styles.add(ParagraphStyle(name="SubHeading", fontSize=12.5, leading=16,
                           textColor=ACCENT, fontName="Helvetica-Bold",
                           spaceBefore=12, spaceAfter=6))
styles.add(ParagraphStyle(name="BodyJustified", fontSize=10.3, leading=15,
                           fontName="Helvetica", alignment=TA_JUSTIFY,
                           spaceAfter=8))
styles.add(ParagraphStyle(name="BulletText", fontSize=10.3, leading=15,
                           fontName="Helvetica", leftIndent=14,
                           bulletIndent=4, spaceAfter=4))
styles.add(ParagraphStyle(name="Caption", fontSize=9, leading=12,
                           textColor=colors.HexColor("#555555"),
                           fontName="Helvetica-Oblique", alignment=TA_CENTER,
                           spaceAfter=14))
styles.add(ParagraphStyle(name="CodeBlock", fontSize=9, leading=12.5,
                           fontName="Courier", backColor=LIGHT_GRAY,
                           leftIndent=8, rightIndent=8, spaceBefore=4,
                           spaceAfter=10, borderPadding=6))
styles.add(ParagraphStyle(name="TableHeader", fontSize=9.5,
                           textColor=colors.white, fontName="Helvetica-Bold",
                           alignment=TA_CENTER))
styles.add(ParagraphStyle(name="TableCell", fontSize=9.5,
                           fontName="Helvetica", alignment=TA_CENTER))


def hr():
    return HRFlowable(width="100%", thickness=1, color=ACCENT, spaceBefore=4, spaceAfter=14)


def metric_table(summary_dict, title_note=""):
    header = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    data = [[Paragraph(h, styles["TableHeader"]) for h in header]]
    for name, m in summary_dict.items():
        row = [
            Paragraph(name, styles["TableCell"]),
            Paragraph(f"{m['accuracy']:.3f}", styles["TableCell"]),
            Paragraph(f"{m['precision']:.3f}", styles["TableCell"]),
            Paragraph(f"{m['recall']:.3f}", styles["TableCell"]),
            Paragraph(f"{m['f1']:.3f}", styles["TableCell"]),
            Paragraph(f"{m['roc_auc']:.3f}", styles["TableCell"]),
        ]
        data.append(row)

    t = Table(data, colWidths=[1.7 * inch, 0.85 * inch, 0.85 * inch, 0.8 * inch, 0.85 * inch, 0.85 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBBBBB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def build():
    doc = SimpleDocTemplate(
        PDF_PATH, pagesize=letter,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch
    )
    story = []

    # ----------------------------------------------------------------- COVER
    story.append(Spacer(1, 1.4 * inch))
    story.append(Paragraph("Project 4: NLP &amp; Sentiment Analysis", styles["ReportTitle"]))
    story.append(Paragraph("Building a Production-Grade Text Classification Pipeline", styles["ReportSubtitle"]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(HRFlowable(width="60%", thickness=1.5, color=ACCENT, hAlign="CENTER"))
    story.append(Spacer(1, 0.4 * inch))

    cover_info = [
        ["Track:", "DecodeLabs Industrial Training Kit — Data Science, Project 4 (Optional Mastery Phase)"],
        ["Author:", "Mohammad Tosif"],
        ["Scope:", "Text pre-processing, TF-IDF vectorization, Naive Bayes / SVM sentiment classification"],
        ["Dataset:", "Synthetic e-commerce product review corpus (industry-representative schema)"],
        ["Tools:", "Python, NLTK, scikit-learn, SciPy, Pandas, Matplotlib"],
    ]
    info_table = Table(cover_info, colWidths=[1.1 * inch, 5.1 * inch])
    info_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(PageBreak())

    # ----------------------------------------------------------------- 1. PROBLEM
    story.append(Paragraph("1. Problem Statement", styles["SectionHeading"]))
    story.append(hr())
    story.append(Paragraph(
        "Roughly 80% of enterprise data exists in unstructured, qualitative formats such as "
        "reviews, emails, and support tickets, and is largely invisible to traditional SQL-based "
        "analytics. This project builds an engineering pipeline that converts raw, unstructured "
        "product review text into a quantitative representation a machine learning classifier can "
        "consume, in order to predict whether a review expresses Positive or Negative sentiment.",
        styles["BodyJustified"]
    ))
    story.append(Paragraph(
        "Machine learning models operate on numeric arrays, not raw strings. The core engineering "
        "challenge of this project is therefore building a strict, repeatable assembly line that "
        "bridges human language and mathematics without losing the signal that determines sentiment "
        "polarity &mdash; particularly negation, which is the most common point of failure in naive "
        "text-cleaning pipelines.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("1.1 Key Requirements", styles["SubHeading"]))
    for req in [
        "Build a strict text pre-processing pipeline: tokenization, stop-word removal, lemmatization.",
        "Convert text into numeric arrays using TF-IDF (Term Frequency &ndash; Inverse Document Frequency).",
        "Train a Naive Bayes or SVM classifier to predict Positive / Negative sentiment.",
        "Store vectorized representations in memory-efficient sparse matrix format.",
    ]:
        story.append(Paragraph(f"&bull; {req}", styles["BulletText"]))

    story.append(Paragraph("1.2 Architecture", styles["SubHeading"]))
    story.append(Paragraph(
        "The pipeline follows four stages: <b>Ingest</b> (raw string) &rarr; <b>Pre-Process</b> "
        "(cleaned tokens) &rarr; <b>Vectorize</b> (sparse matrix) &rarr; <b>Model</b> (probability "
        "distribution / class prediction). Each stage is implemented as an independently testable "
        "module so that pre-processing logic can be validated in isolation before it ever reaches "
        "the classifier.",
        styles["BodyJustified"]
    ))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 2. DATASET
    story.append(Paragraph("2. Dataset", styles["SectionHeading"]))
    story.append(hr())
    story.append(Paragraph(
        "Because no proprietary review corpus was supplied with the brief, a synthetic product "
        "review dataset (832 raw rows) was generated to match the schema used by real e-commerce "
        "review platforms: <font face='Courier'>review_id, product_category, review_text, rating, "
        "sentiment</font>. The dataset deliberately includes the data-quality issues seen in real "
        "scraped corpora &mdash; a handful of missing review texts and duplicate rows &mdash; which "
        "the Ingest stage must detect and handle before pre-processing begins.",
        styles["BodyJustified"]
    ))
    story.append(Paragraph(
        "Sentiment labels were derived from star ratings (4&ndash;5 stars &rarr; Positive, "
        "1&ndash;2 stars &rarr; Negative), mirroring the labeling convention used in widely cited "
        "review datasets such as Amazon product reviews. After deduplication and removal of empty "
        "records, 604 labeled reviews remained for the modeling stage, split 80/20 into train and "
        "test sets with stratification to preserve class balance.",
        styles["BodyJustified"]
    ))

    story.append(Image(f"{FIG_DIR}/01_class_balance.png", width=4.3 * inch, height=3.0 * inch))
    story.append(Paragraph("Figure 1. Class balance after cleaning: 312 Positive vs 292 Negative reviews.", styles["Caption"]))

    story.append(Image(f"{FIG_DIR}/02_review_length.png", width=5.6 * inch, height=3.6 * inch))
    story.append(Paragraph("Figure 2. Review length distribution by sentiment class (word count).", styles["Caption"]))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 3. PREPROCESSING
    story.append(Paragraph("3. Text Pre-Processing Pipeline", styles["SectionHeading"]))
    story.append(hr())

    story.append(Paragraph("3.1 Character Normalization &amp; Tokenization", styles["SubHeading"]))
    story.append(Paragraph(
        "Raw review text is first stripped of HTML artifacts (e.g. &lt;br&gt; tags left over from "
        "scraped web data), lowercased, and stripped of punctuation and digit noise while preserving "
        "apostrophes (so contractions tokenize correctly). The cleaned string is then tokenized using "
        "NLTK's word_tokenize.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("3.2 The Stop-Word Trap: Negation-Aware Filtering", styles["SubHeading"]))
    story.append(Paragraph(
        "Default NLTK stop-word dictionaries include negation terms such as &ldquo;not&rdquo;, "
        "&ldquo;no&rdquo;, and contracted negations like &ldquo;wasn't&rdquo;. Removing these "
        "destroys sentiment polarity: the review &ldquo;I am not happy&rdquo; becomes &ldquo;I am "
        "happy&rdquo; after default filtering, flipping the true label. This pipeline builds a "
        "custom stop-word set using an explicit set-difference operation that excludes a curated "
        "list of negation terms from the standard NLTK English stop-word list before filtering.",
        styles["BodyJustified"]
    ))
    story.append(Image(f"{FIG_DIR}/07_negation_demo.png", width=5.8 * inch, height=2.6 * inch))
    story.append(Paragraph("Figure 3. Default stop-word filtering destroys negation; the custom filter preserves it.", styles["Caption"]))

    story.append(Paragraph("3.3 POS-Guided Lemmatization", styles["SubHeading"]))
    story.append(Paragraph(
        "Stemming (e.g. Porter stemmer) was rejected in favor of lemmatization because rule-based "
        "suffix stripping produces non-words (&ldquo;studying&rdquo; &rarr; &ldquo;studi&rdquo;) that "
        "destroy semantic structure. NLTK's WordNetLemmatizer was used instead, which returns valid "
        "dictionary base forms. Critically, the lemmatizer requires a Part-of-Speech (POS) tag to "
        "reduce words correctly &mdash; without it, every word is assumed to be a noun, so verbs such "
        "as &ldquo;went&rdquo; fail to reduce to their base form &ldquo;go&rdquo;. This pipeline runs "
        "NLTK's POS tagger on each token stream and maps Penn Treebank tags to the WordNet tag "
        "schema (adjective, verb, noun, adverb) before lemmatizing.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("3.4 Pipeline Validation", styles["SubHeading"]))
    story.append(Paragraph("Sample transformations produced by the pipeline:", styles["BodyJustified"]))
    story.append(Paragraph(
        "'I am not happy.' &rarr; 'not happy'<br/>"
        "'This product is TERRIBLE!!! &lt;br&gt;' &rarr; 'product terrible'<br/>"
        "'He went to the store and it was not good at all.' &rarr; 'go store not good'",
        styles["CodeBlock"]
    ))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 4. VECTORIZATION
    story.append(Paragraph("4. Vectorization: TF-IDF", styles["SectionHeading"]))
    story.append(hr())
    story.append(Paragraph(
        "Term Frequency &ndash; Inverse Document Frequency assigns each term a spatial weight that "
        "balances how often a word appears in a given review (Term Frequency) against how rare that "
        "word is across the entire corpus (Inverse Document Frequency). Common words like "
        "&ldquo;the&rdquo; have high TF but near-zero IDF, so their resulting weight collapses to "
        "approximately zero. Distinctive words like &ldquo;terrible&rdquo; have high TF and high IDF, "
        "producing a high resulting weight that the classifier can use as a discriminative signal.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("4.1 Capturing Negated Phrases with Bigrams", styles["SubHeading"]))
    story.append(Paragraph(
        "Using unigrams alone, the phrase &ldquo;not good&rdquo; is split into the independent tokens "
        "&ldquo;not&rdquo; and &ldquo;good&rdquo;, and a model may over-weight the word "
        "&ldquo;good&rdquo; toward a positive prediction. Including bigrams allows the vectorizer to "
        "treat &ldquo;not good&rdquo; as a single feature that captures the negated sentiment exactly. "
        "The trade-off is that n-grams exponentially increase vocabulary size, so this pipeline bounds "
        "the feature space using <font face='Courier'>max_features=10000</font> and "
        "<font face='Courier'>min_df=2</font> to exclude rare typos and one-off tokens.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("4.2 Memory Optimization: Sparse Matrices", styles["SubHeading"]))
    story.append(Paragraph(
        "A TF-IDF matrix is overwhelmingly composed of zeros &mdash; in this corpus, roughly 97.7% of "
        "matrix cells are zero, since any single review only uses a small fraction of the full "
        "vocabulary. Storing this as a dense NumPy array would waste gigabytes of RAM on cells that "
        "carry no information. scikit-learn's TfidfVectorizer returns a SciPy CSR (Compressed Sparse "
        "Row) matrix by default, which stores only non-zero values along with their row/column "
        "indices. This format was preserved through every stage of the pipeline rather than densified, "
        "which is the industry-standard approach for training linear classifiers on text.",
        styles["BodyJustified"]
    ))

    story.append(Image(f"{FIG_DIR}/03_top_tfidf_terms.png", width=6.0 * inch, height=2.95 * inch))
    story.append(Paragraph(
        "Figure 4. Top TF-IDF terms by class. Note that the negative class's top features include "
        "the bigrams &ldquo;not good&rdquo; and &ldquo;feel cheap&rdquo; &mdash; direct evidence that "
        "the negation-aware stop-word filter and bigram vectorization are working as intended.",
        styles["Caption"]
    ))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 5. MODELING
    story.append(Paragraph("5. Classification Models", styles["SectionHeading"]))
    story.append(hr())
    story.append(Paragraph(
        "Three classifiers were trained and compared on the identical TF-IDF feature matrix: "
        "Multinomial Naive Bayes, Complement Naive Bayes, and a Linear Support Vector Classifier "
        "(the SVM option permitted by the brief).",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("5.1 Naive Bayes &amp; Laplace Smoothing", styles["SubHeading"]))
    story.append(Paragraph(
        "Multinomial Naive Bayes estimates the probability of a class given a document by multiplying "
        "the prior probability of the class, P(y), by the conditional probability of the observed "
        "features given that class, P(x|y). A critical vulnerability is the zero-frequency problem: "
        "if a word in a new review never appeared in the training data for a given class, its "
        "conditional probability is exactly zero, and because Naive Bayes multiplies probabilities "
        "together, a single zero collapses the entire posterior probability to zero regardless of "
        "how strong the other evidence is. This pipeline applies Laplace smoothing "
        "(<font face='Courier'>alpha=1.0</font>) to every model, which adds a small pseudocount to "
        "every word so that no conditional probability is ever exactly zero.",
        styles["BodyJustified"]
    ))

    story.append(Paragraph("5.2 Choosing the Right Bayes Variant", styles["SubHeading"]))
    story.append(Paragraph(
        "MultinomialNB performs best on roughly balanced datasets, which matches this corpus "
        "(312 Positive vs. 292 Negative). ComplementNB was trained alongside it as the brief "
        "recommends for imbalanced data, since it estimates probability relative to the complement "
        "of each class, which normalizes feature weights and corrects for extreme class bias. Both "
        "are reported here for direct comparison, and a LinearSVC was added as the brief's alternative "
        "SVM-based option, which typically performs well on high-dimensional, sparse TF-IDF features.",
        styles["BodyJustified"]
    ))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 6. RESULTS
    story.append(Paragraph("6. Results", styles["SectionHeading"]))
    story.append(hr())

    story.append(Paragraph("6.1 In-Distribution Test Set", styles["SubHeading"]))
    story.append(Paragraph(
        "All three models achieved perfect scores (Accuracy = Precision = Recall = F1 = ROC-AUC = "
        "1.000) on the stratified 20% hold-out split drawn from the same synthetic template "
        "distribution as the training data.",
        styles["BodyJustified"]
    ))
    story.append(Spacer(1, 6))
    story.append(metric_table(test_summary))
    story.append(Spacer(1, 14))

    story.append(Image(f"{FIG_DIR}/04_confusion_matrices.png", width=6.2 * inch, height=2.0 * inch))
    story.append(Paragraph("Figure 5. Confusion matrices on the in-distribution test set: zero misclassifications for all three models.", styles["Caption"]))

    story.append(Image(f"{FIG_DIR}/05_roc_curves.png", width=4.3 * inch, height=3.6 * inch))
    story.append(Paragraph("Figure 6. ROC curves on the in-distribution test set.", styles["Caption"]))

    story.append(PageBreak())

    story.append(Paragraph("6.2 Honest Evaluation: The Generalization Gap", styles["SubHeading"]))
    story.append(Paragraph(
        "A perfect test score on a template-generated dataset is a known limitation of synthetic "
        "data, not evidence of a flawless model: held-out test reviews are drawn from the same finite "
        "pool of phrasing patterns used during training, so the models can partly succeed by "
        "recognizing template-specific vocabulary rather than generalizing the underlying sentiment "
        "signal. To evaluate genuine generalization, each model was additionally scored on a 44-review "
        "held-out set written with phrasing that never appears in the training templates, including "
        "several deliberately ambiguous, mixed-sentiment reviews.",
        styles["BodyJustified"]
    ))
    story.append(Spacer(1, 6))
    story.append(metric_table(holdout_summary))
    story.append(Spacer(1, 14))

    story.append(Image(f"{FIG_DIR}/06_generalization_gap.png", width=5.0 * inch, height=3.3 * inch))
    story.append(Paragraph(
        "Figure 7. Accuracy drops from 1.00 to roughly 0.64&ndash;0.66 on unseen phrasing. LinearSVC "
        "shows the strongest generalization (ROC-AUC 0.820 vs. 0.760 for both Naive Bayes variants), "
        "consistent with SVM's known robustness on high-dimensional sparse text features.",
        styles["Caption"]
    ))

    story.append(Paragraph(
        "This gap is the expected and informative outcome of evaluating a bag-of-words / TF-IDF model "
        "on genuinely novel vocabulary and ambiguous sentiment. It demonstrates the limits of "
        "lexical-feature classifiers: they detect known sentiment-bearing words and phrases rather "
        "than reasoning about meaning, so reviews using unfamiliar wording or deliberately mixed "
        "signals are harder to classify correctly. Reporting this gap, rather than only the optimistic "
        "in-distribution score, is the more defensible and production-honest way to present this model's "
        "true capability.",
        styles["BodyJustified"]
    ))

    story.append(PageBreak())

    # ----------------------------------------------------------------- 7. CONCLUSION
    story.append(Paragraph("7. Engineering Summary &amp; Conclusion", styles["SectionHeading"]))
    story.append(hr())

    story.append(Paragraph("7.1 Production Pipeline Blueprint", styles["SubHeading"]))
    blueprint = [
        ("1. Stop-Words", "Exclude negations ('not', 'no', contracted forms) from default NLTK dictionaries via set difference."),
        ("2. Lemmatization", "Map Penn Treebank POS tags to WordNet tags; pass POS into WordNetLemmatizer for accurate morphological reduction."),
        ("3. Vectorization", "TF-IDF with unigrams + bigrams; max_features=10000, min_df=2 to bound dimensionality."),
        ("4. Memory Optimization", "Persist all vectorized matrices strictly in SciPy CSR sparse format."),
        ("5. Inference", "MultinomialNB / ComplementNB with Laplace smoothing (alpha=1.0), or LinearSVC."),
    ]
    bp_data = [[Paragraph(f"<b>{step}</b>", styles["TableCell"]), Paragraph(desc, styles["BodyJustified"])] for step, desc in blueprint]
    bp_table = Table(bp_data, colWidths=[1.4 * inch, 4.7 * inch])
    bp_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#D6E4F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(bp_table)
    story.append(Spacer(1, 14))

    story.append(Paragraph("7.2 Key Takeaways", styles["SubHeading"]))
    for point in [
        "Negation handling is the single highest-leverage fix in sentiment pipelines &mdash; a naive stop-word list silently inverts labels.",
        "POS-guided lemmatization is necessary, not optional: lemmatizing without POS tags defaults every word to noun reduction and fails on verbs.",
        "Sparse CSR storage is what makes TF-IDF tractable at scale; densifying a vocabulary-sized matrix is a common and costly mistake.",
        "A model's in-distribution test accuracy can substantially overstate its real-world performance; evaluating on genuinely unseen phrasing is essential for an honest capability assessment.",
        "LinearSVC generalized better than either Naive Bayes variant on unseen phrasing in this experiment, suggesting it as the stronger production candidate despite identical in-distribution scores.",
    ]:
        story.append(Paragraph(f"&bull; {point}", styles["BulletText"]))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "This concludes the optional Project 4 mastery deliverable: a complete NLP and sentiment "
        "analysis pipeline covering text pre-processing, TF-IDF vectorization, sparse memory "
        "optimization, and probabilistic and margin-based classification, evaluated with both "
        "standard test-set metrics and an explicit generalization stress test.",
        styles["BodyJustified"]
    ))

    doc.build(story)
    print(f"PDF report saved to {PDF_PATH}")


if __name__ == "__main__":
    build()
