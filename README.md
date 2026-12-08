# Sentiment Analysis – Movie Reviews

Binary sentiment classification (positive / negative) of **4,000 movie reviews** using a **Naive Bayes classifier written from scratch**, custom text preprocessing, and a hand-built **TF-IDF** pipeline. The from-scratch model is then compared with scikit-learn's Multinomial Naive Bayes, Logistic Regression and Linear SVM.

> University coursework (Natural Language Processing, 2023).

## Highlights

- **Naive Bayes built from scratch:** class priors, TF-IDF-weighted term likelihoods, log-probability scoring, and a fallback probability for unseen terms.
- **Custom TF-IDF:** term frequency, document frequency and inverse document frequency are all computed by hand, with no vectoriser library.
- **Three preprocessing pipelines** compared: lemmatisation, stemming, and minimal processing.
- **Baselines:** scikit-learn `MultinomialNB`, `LogisticRegression` and `LinearSVC`, trained on the same TF-IDF features.

## Dataset

| | |
|---|---|
| Reviews | 4,000 (2,000 positive, 2,000 negative) |
| Format | One `.txt` file per review in `data/pos/` and `data/neg/` |
| File name | `{id}_{rating}.txt`, where the rating is out of 10 |
| Label | `1` (positive) if rating ≥ 7, otherwise `0` (negative) |

### Train / validation / test split

The split is stratified, so every set holds the same number of positive and negative reviews (fixed with `random.seed(3)`).

| Split | Share | Reviews |
|---|---|---|
| Train | 70% | 2,800 |
| Validation | 20% | 800 |
| Test | 10% | 400 |

## Pipeline

```
raw .txt reviews
   │
   ▼
Preprocessing ── tokenise (NLTK) → lowercase → remove stopwords & punctuation
   │             → lemmatise → strip HTML artefacts (<br />, quotes, "...")
   ▼
n-grams (unigrams by default; n is configurable)
   │
   ▼
TF-IDF (hand-written TF, DF, IDF = log10(N / df))
   │
   ├──► Naive Bayes from scratch
   └──► dense document-term matrix (NumPy) ──► scikit-learn models
```

### Preprocessing variants

| Variant | Lowercase | Stopword & punctuation removal | Normalisation |
|---|---|---|---|
| `generate_features_1` *(used for the results below)* | ✓ | ✓ | WordNet lemmatiser |
| `generate_features_2` | ✗ | ✓ | Lancaster stemmer |
| `generate_features_3` | ✗ | ✗ | WordNet lemmatiser only |

With variant 1 on unigrams, the vocabulary is **40,609** unique terms.

### Naive Bayes (from scratch)

`NaiveBayesClassifier` in the notebook:

- **Priors:** `P(pos)` and `P(neg)` from class counts in the training set.
- **Likelihoods:** for each class, a term's summed TF-IDF weight divided by the class's total TF-IDF mass, so P(term | class) is weighted by TF-IDF instead of raw counts.
- **Prediction:** sum of log-probabilities for each class; the larger one wins. Terms the model has not seen get a small fallback probability.
- An alternative training method using **PPMI** (positive pointwise mutual information) from a term co-occurrence matrix was also written; it is commented out in the notebook.

## Results

All models use preprocessing variant 1 with unigram TF-IDF features.

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| **Naive Bayes (from scratch)** | 77.5% | 78.3% |
| scikit-learn `MultinomialNB` | 79.6% | 80.0% |
| scikit-learn `LogisticRegression` (no penalty) | **84.5%** | **87.5%** |
| scikit-learn `LinearSVC` (5 configurations) | 82.0 – 83.6% | — |

**Takeaways**

- The from-scratch Naive Bayes comes within about 2 points of scikit-learn's implementation.
- The discriminative linear models (Logistic Regression and SVM) beat both generative Naive Bayes models by about 5–9 points on these TF-IDF features.
- The SVM settings tried (L1 vs L2 penalty, primal vs dual, with or without intercept) all scored within about 1.5 points of each other on validation. The SVMs were not run on the test set.

## Running it

```bash
git clone https://github.com/noraphatp/sentiment_analysis.git
cd sentiment_analysis
pip install numpy nltk scikit-learn jupyter
jupyter notebook assignment.ipynb
```

The notebook downloads the NLTK `stopwords` and `wordnet` data itself. Recent NLTK versions may also need the tokenizer data:

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
```

> **scikit-learn ≥ 1.4:** `LogisticRegression(penalty='none')` has been removed. Change it to `penalty=None`.

To try the other preprocessing variants or n-gram sizes, edit `n_value` and the `generate_features_*` call in the *Feature generation* cell, then re-run the cells below it.

## Repository structure

```
sentiment_analysis/
├── assignment.ipynb   # all code: loading, preprocessing, TF-IDF, models, evaluation
└── data/
    ├── pos/           # 2,000 positive reviews
    └── neg/           # 2,000 negative reviews
```

## Limitations and possible improvements

- The validation and test TF-IDF matrices compute IDF from their own split. Reusing the **training** IDF would be the more standard approach (as `TfidfVectorizer.fit` on train, then `transform` does).
- The document-term matrix is dense (`reviews × 40k terms`). Using `scipy.sparse` would cut memory use a lot.
- Next steps: bigrams and trigrams with feature selection, hyperparameter search for regularisation strength, and k-fold cross-validation instead of a single split.

## Tech stack

Python · NumPy · NLTK · scikit-learn · Jupyter
