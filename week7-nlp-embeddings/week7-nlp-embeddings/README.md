# Week 7 - NLP Fundamentals and Embeddings (IMDB)

Classical NLP (cleaning, stemming/lemmatisation, BoW/TF-IDF, Logistic Regression / Naive Bayes), then dense embeddings (Word2Vec, GloVe, sentence-transformers), semantic search, subword tokenisers, and the FAISS / NER stretch tasks.

## Contents
| Path | Description |
|---|---|
| `week7_nlp_embeddings.ipynb` | Everything: theory notes, experiments, weekend tasks, stretch tasks, report |
| `outputs/` | Metrics (CSV/JSON), feature lists, search examples, plots (created by the notebook) |
| `weights/` | Saved TF-IDF + LogReg model, review embeddings, search corpus (created by the notebook; the model file can be tens of MB) |

## Results (fill in after running)
**Sentiment classifier (test set)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | _fill_ | _fill_ | _fill_ | _fill_ |
| TF-IDF + Multinomial NB | _fill_ | _fill_ | _fill_ | _fill_ |

**Top 10 positive features:** _fill (from `outputs/top_features.csv`)_
**Top 10 negative features:** _fill_

![top features](outputs/top_features.png)

## Semantic search (3 example queries)
_Paste from `outputs/search_examples.md`._

## Takeaways
1. _fill in (stopwords/negation, TF-IDF vs BoW)_
2. _fill in (semantic vs keyword search)_
3. _fill in_

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook week7_nlp_embeddings.ipynb
```
Set `QUICK_TEST = True` in the first cell for a fast smoke test. Data loads from Hugging Face (`stanfordnlp/imdb`); fallback: put Kaggle's `IMDB Dataset.csv` in `data/`. First run downloads GloVe (~130 MB) and the MiniLM model.
