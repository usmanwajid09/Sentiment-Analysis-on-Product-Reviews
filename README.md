# Task 4: Sentiment Analysis on Product Reviews
Optimus Automate Virtual Internship | Machine Learning Task 4

An NLP (Natural Language Processing) text classification model designed to classify product reviews into positive, negative, or neutral sentiment classes.

## Workflow & Features
- **Exploratory Data Analysis**: Analyzes text lengths, word counts, and isolates top frequent terms for positive and negative review categories.
- **Text Preprocessing**: Normalizes text, filters out non-alphabetic characters, tokenizes, removes stopwords, and performs Porter Stemming.
- **Vectorization**: Transforms cleaned reviews using a **TF-IDF Vectorizer** (with unigrams and bigrams).
- **Models Evaluated**:
  - **Multinomial Naive Bayes**
  - **Linear Support Vector Classifier (LinearSVC)**
  - **Logistic Regression**
- **Metrics**: Computes Accuracy, Weighted Precision, Recall, and F1-Score.

## Tech Stack
- **Python 3.x**
- **Libraries**: `scikit-learn`, `nltk`, `pandas`, `numpy`, `matplotlib`, `seaborn`

## Generated Plots
- `task4_eda.png`: Text lengths, sentiment distributions, pie charts, and top words per class.
- `task4_results.png`: Model metric comparisons and confusion matrices for all classifiers.

## How to Run
```bash
python task4_sentiment.py
```
