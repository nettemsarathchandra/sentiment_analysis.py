"""
Customer Feedback Sentiment Analysis
Author: Nettem Sarath Chandra
GitHub: https://github.com/nettemsarathchandra

Classifies customer support feedback as Positive, Neutral, or Negative
using NLP (TF-IDF) + Logistic Regression.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')

# ─── 1. DATASET ──────────────────────────────────────────────────────────────
reviews = [
    # Positive
    ("The service was absolutely fantastic and resolved my issue quickly.", "positive"),
    ("Very helpful support team, resolved everything perfectly.", "positive"),
    ("Amazing experience! The agent was professional and kind.", "positive"),
    ("Quick resolution, very satisfied with the outcome.", "positive"),
    ("Excellent support, went above and beyond expectations.", "positive"),
    ("The team was very responsive and solved the problem fast.", "positive"),
    ("I'm really happy with how my complaint was handled.", "positive"),
    ("Great customer care, truly impressive service.", "positive"),
    ("Five stars! The support agent was knowledgeable and friendly.", "positive"),
    ("Resolved my issue in minutes, great experience overall.", "positive"),
    ("Very professional and efficient handling of my request.", "positive"),
    ("Loved the support chat, quick and effective solution.", "positive"),
    ("Outstanding help, will definitely come back.", "positive"),
    ("Super fast response and accurate fix. Very impressed.", "positive"),
    ("The issue was fixed correctly and the staff was polite.", "positive"),
    # Neutral
    ("The issue was resolved but it took longer than expected.", "neutral"),
    ("Service was okay, nothing special but got the job done.", "neutral"),
    ("Average support, took a few tries but finally fixed.", "neutral"),
    ("The agent was polite but the solution was not immediate.", "neutral"),
    ("Not the best but not bad either. Issue eventually fixed.", "neutral"),
    ("Decent experience, had to follow up twice though.", "neutral"),
    ("Support was acceptable but could be faster.", "neutral"),
    ("Managed to solve my problem after some back and forth.", "neutral"),
    ("The process was a bit slow but the outcome was fine.", "neutral"),
    ("I'm neither satisfied nor dissatisfied with the support.", "neutral"),
    # Negative
    ("Terrible experience, my issue is still unresolved after a week.", "negative"),
    ("Very disappointed, the support team was unhelpful.", "negative"),
    ("Worst customer service I've ever experienced.", "negative"),
    ("My complaint was ignored and nobody followed up.", "negative"),
    ("Waited hours for a response and the issue was never fixed.", "negative"),
    ("Extremely frustrating, the agent kept transferring me.", "negative"),
    ("No resolution after multiple contacts, very unprofessional.", "negative"),
    ("Very poor service, I regret reaching out at all.", "negative"),
    ("The support is completely useless, issues keep recurring.", "negative"),
    ("Absolutely awful, lost data and no compensation offered.", "negative"),
]

# Expand with variations
expanded = []
for text, label in reviews:
    expanded.append((text, label))
    expanded.append((text.lower() + " honestly.", label))
    expanded.append(("Feedback: " + text, label))

df = pd.DataFrame(expanded * 3, columns=['text', 'sentiment'])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("=" * 55)
print("  CUSTOMER FEEDBACK SENTIMENT ANALYSIS")
print("  Author: Nettem Sarath Chandra")
print("=" * 55)
print(f"\nDataset size     : {len(df)}")
print(f"Class distribution:\n{df['sentiment'].value_counts()}\n")

# ─── 2. TEXT PREPROCESSING ───────────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['text'].apply(clean_text)

# ─── 3. TF-IDF VECTORIZATION ─────────────────────────────────────────────────
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=500, stop_words='english')
X = tfidf.fit_transform(df['clean_text'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── 4. LOGISTIC REGRESSION ──────────────────────────────────────────────────
model = LogisticRegression(max_iter=300, C=1.5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
cv_acc = cross_val_score(model, X, y, cv=5).mean()

print(f"Test Accuracy    : {acc*100:.2f}%")
print(f"CV Accuracy (5-fold): {cv_acc*100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# ─── 5. VISUALISE ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Sentiment Analysis — Nettem Sarath Chandra', fontsize=13, fontweight='bold')

cm = confusion_matrix(y_test, y_pred, labels=['positive', 'neutral', 'negative'])
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', ax=axes[0],
            xticklabels=['Pos', 'Neu', 'Neg'], yticklabels=['Pos', 'Neu', 'Neg'])
axes[0].set_title(f'Confusion Matrix  (Acc: {acc*100:.1f}%)')
axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')

counts = df['sentiment'].value_counts()
axes[1].bar(counts.index, counts.values,
            color=['#2ecc71', '#f39c12', '#e74c3c'], edgecolor='white', linewidth=0.8)
axes[1].set_title('Sentiment Class Distribution')
axes[1].set_ylabel('Count')
for i, (label, val) in enumerate(counts.items()):
    axes[1].text(i, val + 1, str(val), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('sentiment_analysis_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved → sentiment_analysis_results.png")

# ─── 6. LIVE PREDICTION ──────────────────────────────────────────────────────
print("\n── Live Prediction Examples ──")
samples = [
    "The support team was incredibly fast and helpful!",
    "My issue is still not resolved after three days.",
    "Service was okay, took some time but eventually worked.",
]
for s in samples:
    vec  = tfidf.transform([clean_text(s)])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    conf = max(prob) * 100
    emoji = {'positive':'✅','neutral':'➡️','negative':'❌'}[pred]
    print(f"  {emoji}  [{pred.upper():8s} {conf:.0f}%]  \"{s}\"")
