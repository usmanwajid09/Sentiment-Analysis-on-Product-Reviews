"""
=============================================================
TASK 4: Sentiment Analysis on Product Reviews
OptimusAutomate Virtual Internship – Machine Learning
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
import re

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

import warnings
warnings.filterwarnings("ignore")

# Download NLTK data quietly
for pkg in ['punkt','stopwords','punkt_tab']:
    try:
        nltk.download(pkg, quiet=True)
    except:
        pass

print("=" * 60)
print("  TASK 4 – SENTIMENT ANALYSIS ON PRODUCT REVIEWS")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC PRODUCT REVIEWS
# ─────────────────────────────────────────────
positive_templates = [
    "This product is absolutely amazing and works perfectly",
    "Excellent quality, very satisfied with this purchase",
    "Great value for money, highly recommend to everyone",
    "Outstanding performance, exceeded all my expectations",
    "Love this item, it works exactly as described",
    "Best purchase I have made this year, very happy",
    "Superb quality and fast delivery, will buy again",
    "Fantastic product, very durable and well built",
    "Perfect fit and great quality, totally worth it",
    "Very impressed with this product, works flawlessly",
    "Wonderful item, top notch quality and great design",
    "Brilliant product that does exactly what it promises",
]
negative_templates = [
    "Terrible product, broke after just one day of use",
    "Very disappointed with the quality, complete waste of money",
    "Does not work as advertised, extremely poor quality",
    "Worst purchase ever, fell apart immediately",
    "Horrible experience, product is completely useless",
    "Defective item, stopped working within a week",
    "Absolutely awful, nothing like the description at all",
    "Poor build quality and very disappointing overall",
    "Total waste of money, do not buy this product",
    "Failed completely after first use, really bad quality",
    "Cheap material, broke on day one, very unhappy",
    "Misleading description, product is garbage",
]
neutral_templates = [
    "The product is okay, nothing special about it",
    "Average quality for the price, does the job",
    "Decent product, meets basic requirements nothing more",
    "It is fine, not great but not terrible either",
    "Acceptable quality, works as expected for the price",
    "Mediocre product, could be better could be worse",
    "Standard quality, does what it is supposed to do",
    "Neither good nor bad, just an average product",
    "Reasonable product for the price point I suppose",
    "It is alright, not amazing but not awful either",
]

np.random.seed(42)
n_pos, n_neg, n_neu = 1200, 1000, 800
reviews, labels = [], []

for t in np.random.choice(positive_templates, n_pos, replace=True):
    noise = np.random.choice(['', ' very good', ' great buy', ' love it', ''], p=[0.2,0.2,0.2,0.2,0.2])
    reviews.append(t + noise); labels.append('positive')

for t in np.random.choice(negative_templates, n_neg, replace=True):
    noise = np.random.choice(['', ' avoid this', ' bad experience', ' not recommended', ''], p=[0.2,0.2,0.2,0.2,0.2])
    reviews.append(t + noise); labels.append('negative')

for t in np.random.choice(neutral_templates, n_neu, replace=True):
    noise = np.random.choice(['', ' it is ok', ' average', ''], p=[0.25,0.25,0.25,0.25])
    reviews.append(t + noise); labels.append('neutral')

df = pd.DataFrame({'review': reviews, 'sentiment': labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n[INFO] Dataset shape: {df.shape}")
print(f"[INFO] Sentiment distribution:\n{df['sentiment'].value_counts()}")

# ─────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.suptitle("Task 4 – Sentiment EDA", fontsize=18, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

color_map = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#3498db'}

# Class distribution
ax1 = fig.add_subplot(gs[0, 0])
counts = df['sentiment'].value_counts()
counts.plot(kind='bar', color=[color_map[s] for s in counts.index], ax=ax1, edgecolor='white')
ax1.set_title("Sentiment Distribution")
ax1.set_xticklabels(counts.index, rotation=0)
ax1.set_ylabel("Count")

# Review length distribution
df['review_len'] = df['review'].apply(len)
ax2 = fig.add_subplot(gs[0, 1])
for sentiment, color in color_map.items():
    subset = df[df['sentiment'] == sentiment]['review_len']
    subset.plot(kind='hist', bins=20, alpha=0.6, color=color, ax=ax2, label=sentiment)
ax2.set_title("Review Length Distribution")
ax2.set_xlabel("Characters"); ax2.legend()

# Word count distribution
df['word_count'] = df['review'].apply(lambda x: len(x.split()))
ax3 = fig.add_subplot(gs[0, 2])
df.boxplot(column='word_count', by='sentiment', ax=ax3, grid=False)
ax3.set_title("Word Count by Sentiment")
plt.sca(ax3); plt.title("Word Count by Sentiment")
ax3.set_ylabel("Words")

# Top positive words
ax4 = fig.add_subplot(gs[1, 0])
pos_words = ' '.join(df[df['sentiment']=='positive']['review']).lower().split()
pos_words = [w for w in pos_words if w not in ['the','a','an','is','it','and','of',
             'for','this','to','that','with','not','as','its','i','very','be']]
pos_common = Counter(pos_words).most_common(10)
words_p = [x[0] for x in pos_common]
counts_p = [x[1] for x in pos_common]
ax4.barh(words_p, counts_p, color='#2ecc71', edgecolor='white')
ax4.set_title("Top Words – Positive Reviews")
ax4.set_xlabel("Frequency")

# Top negative words
ax5 = fig.add_subplot(gs[1, 1])
neg_words = ' '.join(df[df['sentiment']=='negative']['review']).lower().split()
neg_words = [w for w in neg_words if w not in ['the','a','an','is','it','and','of',
             'for','this','to','that','with','not','as','its','i','very','be']]
neg_common = Counter(neg_words).most_common(10)
words_n = [x[0] for x in neg_common]
counts_n = [x[1] for x in neg_common]
ax5.barh(words_n, counts_n, color='#e74c3c', edgecolor='white')
ax5.set_title("Top Words – Negative Reviews")
ax5.set_xlabel("Frequency")

# Pie chart
ax6 = fig.add_subplot(gs[1, 2])
sizes = df['sentiment'].value_counts()
ax6.pie(sizes, labels=sizes.index, colors=[color_map[s] for s in sizes.index],
        autopct='%1.1f%%', startangle=90)
ax6.set_title("Sentiment Share")

plt.savefig("task4_eda.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] EDA plot saved → task4_eda.png")

# ─────────────────────────────────────────────
# 3. TEXT PREPROCESSING
# ─────────────────────────────────────────────
stop_words = set(stopwords.words('english'))
stemmer    = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

df['clean_review'] = df['review'].apply(preprocess)
print(f"\n[INFO] Sample cleaned review:")
print(f"  Before: {df['review'].iloc[0]}")
print(f"  After : {df['clean_review'].iloc[0]}")

# ─────────────────────────────────────────────
# 4. TF-IDF VECTORIZATION
# ─────────────────────────────────────────────
X = df['clean_review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print(f"\n[INFO] TF-IDF features: {X_train_tfidf.shape[1]}")

# ─────────────────────────────────────────────
# 5. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Naive Bayes"         : MultinomialNB(),
    "SVM (LinearSVC)"     : LinearSVC(max_iter=2000, random_state=42),
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42, C=5),
}

results = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    results[name] = {
        "preds"    : preds,
        "accuracy" : accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, average='weighted'),
        "recall"   : recall_score(y_test, preds, average='weighted'),
        "f1"       : f1_score(y_test, preds, average='weighted'),
    }
    m = results[name]
    print(f"\n  ── {name} ──")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-Score : {m['f1']:.4f}")

# ─────────────────────────────────────────────
# 6. VISUALISE RESULTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
fig.suptitle("Task 4 – Sentiment Model Evaluation", fontsize=16, fontweight='bold')

# Bar chart – metric comparison
metrics = ['accuracy','precision','recall','f1']
x = np.arange(len(metrics))
width = 0.25
colors = ['#3498db','#e74c3c','#2ecc71']
ax = axes[0]
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics]
    ax.bar(x + i*width, vals, width, label=name, color=colors[i], edgecolor='white')
ax.set_title("Model Comparison")
ax.set_xticks(x + width)
ax.set_xticklabels(['Acc','Prec','Rec','F1'])
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7)
ax.set_ylabel("Score")

# Confusion matrices for each model
class_labels = ['negative','neutral','positive']
for i, (name, res) in enumerate(results.items()):
    ax = axes[i + 1]
    cm = confusion_matrix(y_test, res['preds'], labels=class_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_labels, yticklabels=class_labels)
    ax.set_title(f"Confusion Matrix\n{name}")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.tick_params(axis='x', labelrotation=30)

plt.tight_layout()
plt.savefig("task4_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] Results plot saved → task4_results.png")
print("\n[DONE] Task 4 complete.\n")
