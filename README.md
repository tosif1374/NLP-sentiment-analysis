# Project 4: NLP & Sentiment Analysis
**DecodeLabs Industrial Training Kit — Data Science, Batch 2026 (Optional Mastery Phase)**

## What this is

This is my submission for Project 4 — building an end-to-end NLP pipeline that
reads product reviews and predicts whether they're Positive or Negative. The
brief asked for three things: a strict text pre-processing pipeline
(tokenization, stop-word removal, lemmatization), TF-IDF vectorization, and a
Naive Bayes or SVM classifier. I built all three, plus a couple of things I
thought were worth adding once I got into it.

## Why there's a synthetic dataset

No dataset was provided with the brief, so I generated one myself
(`scripts/01_generate_dataset.py`) — 832 e-commerce-style product reviews with
the schema `review_id, product_category, review_text, rating, sentiment`.
I deliberately built in the kind of mess real scraped data has: a few missing
review texts, a few duplicate rows, HTML artifacts like `<br>` tags, and
inconsistent casing/punctuation. The pipeline has to handle all of that before
it ever gets to modeling.

## The part I think matters most: negation handling

The brief's slides flagged something I hadn't thought about before — default
NLTK stop-word lists include words like "not", "no", and "wasn't". If you
filter those out blindly, "I am not happy" becomes "I am happy" and your label
flips. I fixed this in `scripts/preprocessing.py` by building a custom
stop-word set that's the standard NLTK list minus a curated set of negation
terms, using a plain set-difference operation. I tested it directly:

```
'I am not happy.'                                 -> 'not happy'
'This product is TERRIBLE!!! <br>'                -> 'product terrible'
'He went to the store and it was not good at all.' -> 'go store not good'
```

Note "went" correctly lemmatizes to "go" — that only works because I pass the
POS tag into WordNetLemmatizer (mapped from Penn Treebank tags). Without the
POS tag, the lemmatizer assumes every word is a noun and verbs don't reduce
properly. This is also called out explicitly in the brief, and it's an easy
thing to get wrong silently.

## Pipeline overview

```
Ingest → Pre-Process → Vectorize → Model
```

1. **Ingest** (`scripts/02_pipeline.py`): load raw CSV, drop empty/duplicate
   reviews, log how many rows got dropped at each step.
2. **Pre-Process** (`scripts/preprocessing.py`): strip HTML/punctuation,
   lowercase, tokenize, negation-aware stop-word filtering, POS-guided
   lemmatization.
3. **Vectorize**: TF-IDF with unigrams + bigrams (bigrams matter here —
   "not good" needs to survive as one feature, not get split into "not" and
   "good" separately), `max_features=10000` and `min_df=2` to keep the
   vocabulary bounded. Kept everything in SciPy CSR sparse format the whole
   way through — never densified.
4. **Model**: trained MultinomialNB, ComplementNB, and LinearSVC side by side
   on the same TF-IDF matrix, all with Laplace smoothing (alpha=1.0) on the
   NB variants to avoid the zero-frequency problem.

## A thing I want to be upfront about: the results

On the in-distribution 80/20 test split, all three models hit 1.000 across
every metric (accuracy, precision, recall, F1, ROC-AUC). I want to be honest
that this isn't really a "the model is perfect" result — it's a known
limitation of evaluating on a template-generated dataset where train and test
reviews are drawn from the same finite pool of phrasing.

So I built a second, separate held-out set (`data/holdout_unseen_reviews.csv`)
with 44 reviews written using phrasing that never appears anywhere in
training, plus a few genuinely ambiguous/mixed-sentiment reviews. On that set,
accuracy drops to roughly 0.64–0.66 across all three models, and LinearSVC
generalizes best (ROC-AUC 0.820 vs. 0.760 for both Naive Bayes variants).

I think reporting this gap is more useful than just reporting the 1.000 score.
It shows the model is doing what TF-IDF/bag-of-words models actually do —
matching known sentiment-bearing words and phrases — rather than reasoning
about meaning, and that unfamiliar wording is genuinely harder for it.

## Files in this submission

```
data/
  product_reviews_raw.csv          - 832-row synthetic dataset (raw, messy)
  product_reviews_clean.csv        - post pre-processing, with clean_text + label
  holdout_unseen_reviews.csv       - 44-review generalization stress set

scripts/
  01_generate_dataset.py           - synthetic dataset generator
  preprocessing.py                 - the negation-aware, POS-guided pipeline
  02_pipeline.py                   - ingest -> preprocess -> vectorize -> model -> evaluate
  03_eda_visualizations.py         - all 7 charts used in the report/deck
  04_build_pdf_report.py           - generates the PDF report

figures/                           - all 7 PNG charts

outputs/
  Project4_NLP_Sentiment_Analysis_Report.pdf   - full written report (10 pages)
  Project4_NLP_Sentiment_Analysis_Deck.pptx    - 12-slide presentation deck
  tfidf_vectorizer.joblib, model_*.joblib      - saved/trained artifacts
  metrics_summary.csv/json                     - in-distribution test results
  holdout_metrics_summary.csv/json             - generalization test results
  full_results.json                            - raw predictions + confusion matrices
```

## How to reproduce

```bash
pip install nltk scikit-learn pandas scipy joblib matplotlib seaborn --break-system-packages
python3 -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt','punkt_tab','stopwords','wordnet','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','omw-1.4']]"

cd scripts
python3 01_generate_dataset.py
python3 02_pipeline.py
python3 03_eda_visualizations.py
python3 04_build_pdf_report.py
```

## Key takeaways (for my own notes / interview prep)

- Negation handling is the single highest-leverage fix in a sentiment
  pipeline — it's an easy mistake to make and an easy one to miss if you
  don't specifically test for it.
- POS tagging before lemmatization isn't optional if you want verbs to reduce
  correctly.
- Sparse CSR storage is what makes TF-IDF usable at any real scale — a dense
  matrix with 97%+ zeros will eat memory for no reason.
- A model's test-set score can be much higher than its real-world score.
  Testing on genuinely unseen phrasing — not just a random split of the same
  data — gave me a much more honest picture of what this pipeline can
  actually do.
