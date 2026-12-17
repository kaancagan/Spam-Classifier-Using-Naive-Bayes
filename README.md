# Email Spam Classifier (Naive Bayes)

Classifying emails as **spam** or **ham** (legitimate) with a bag-of-words model and Multinomial Naive Bayes.

**Stack:** Python · pandas · scikit-learn · NLTK

## Data

`emails.csv`: 5,728 emails, each with its full text and a label. **23.9 %** are spam; the legitimate emails come from the Enron corpus.

## Approach

1. **Exploration:** class balance and email length (median ≈ 980 characters, longest ≈ 44,000).
2. **Cleaning:** remove punctuation and English stop words (NLTK).
3. **Features:** word counts with `CountVectorizer` (≈ 37,000 distinct tokens).
4. **Model:** Multinomial Naive Bayes, evaluated on a stratified 80 / 20 split.
5. **Experiment:** the same model on TF-IDF features instead of raw counts.

## Results (test set, 1,146 emails)

| Features | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| **Word counts** | **0.99** | **0.96** | **1.00** | **0.98** |
| TF-IDF | 0.90 | 0.99 | 0.58 | 0.74 |

Raw word counts work much better here: with TF-IDF the model becomes very cautious and misses 42 % of spam.

## What I'd improve

- Fit the vectorizer on the training set only (it currently learns the vocabulary from all emails before the split).
- Report cross-validated scores instead of a single split.
- Compare with logistic regression or a linear SVM on the same features.

## Run it

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords
jupyter notebook spam_classifier.ipynb
```
