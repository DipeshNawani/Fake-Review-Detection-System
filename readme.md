# 🕵️ Fake Review Detection System

### Rule-Based Weak Supervision · Machine Learning · Bidirectional LSTM · Sentiment Analysis

**Tech:** Python 3.10+ · Streamlit · scikit-learn · TensorFlow/Keras · Pandas · NumPy · Matplotlib · Seaborn

> An end-to-end system that detects fake online reviews using rule-based heuristics, traditional Machine Learning, a Bidirectional LSTM deep learning model and sentiment analysis, all delivered through an interactive Streamlit dashboard.

---

## 📑 Table of Contents
- [Project at a Glance](#-project-at-a-glance)
- [Key Features](#-key-features)
- [System Pipeline](#-system-pipeline)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Dashboard](#-dashboard-6-tabs)
- [Technology Stack](#-technology-stack)
- [Getting Started](#-getting-started)
- [Datasets](#-datasets)
- [Key Learnings](#-key-learnings)
- [Author](#-author)

---

## 📌 Project at a Glance

| | |
| :--- | :--- |
| **Role** | Developer & Author, Dipesh Nawani |
| **Problem** | Fake and low-quality reviews mislead buyers and distort product ratings, and most review datasets come with **no fake/genuine labels** to train a detector on. |
| **Solution** | A universal pipeline that auto-detects the review column, **generates fake labels with 8 explainable rules**, trains 3 ML models and a Bi-LSTM on those labels, adds sentiment analysis, and exposes everything in a 6-tab dashboard with live prediction. |
| **Input** | Any CSV that contains a review or text column |
| **Interface** | Streamlit web dashboard (`streamlit run app.py`) |

---

## ✨ Key Features

- 🔍 **Auto column detection**: no manual configuration; upload any review CSV (product, hotel, app, food, movie).
- 🏷️ **No pre-labeled data needed**: 8 rule-based heuristics generate fake/genuine labels automatically.
- 🤖 **3 ML models**: Logistic Regression, Naive Bayes and SVM (LinearSVC) on TF-IDF features.
- 🧠 **Bidirectional LSTM**: deep learning model for sequential text understanding.
- 💬 **Sentiment analysis**: Positive / Neutral / Negative using a lexicon plus an ML classifier.
- 💡 **Explainable predictions**: shows exactly which rule flagged a review.
- 📦 **Batch prediction**: classify every row of a new CSV in one go.

---

## 🏗️ System Pipeline

```text
 +------------------+    +----------------------+    +---------------------------+
 |  Review CSV      | -> |  Auto Column         | -> |  Text Preprocessing       |
 |  (any dataset)   |    |  Detection (3-pass)  |    |  (clean, stopwords)       |
 +------------------+    +----------------------+    +-------------+-------------+
                                                                   |
                                                                   v
                                                     +---------------------------+
                                                     |  8-Rule Fake Label        |
                                                     |  Generation (0 / 1)       |
                                                     +-------------+-------------+
                                         +-------------------------+-------------------------+
                                         v                         v                         v
                              +--------------------+   +--------------------+   +--------------------+
                              | TF-IDF + ML Models |   | Bidirectional LSTM |   | Sentiment Analysis |
                              | LR / NB / SVM      |   | (TensorFlow/Keras) |   | Lexicon + ML       |
                              +---------+----------+   +---------+----------+   +---------+----------+
                                        +------------------------+------------------------+
                                                                 v
                                               +------------------------------+
                                               |  Streamlit Dashboard         |
                                               |  EDA, Metrics, Live Predict  |
                                               +------------------------------+
```

---

## 📁 Project Structure

```text
Fake-Review-Detection-System/
│
├── app.py                  # Main Streamlit dashboard (entry point)
├── preprocessor.py         # Text cleaning, auto column detection, 8-rule fake label generation
├── ml_model.py             # Logistic Regression, Naive Bayes, SVM + TF-IDF
├── dl_model.py             # Bidirectional LSTM (TensorFlow / Keras)
├── sentiment_analysis.py   # Lexicon-based + ML sentiment classifier
├── visualizations.py       # All charts and graphs
├── sample_datasets/        # Sample review data (archive.zip)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🔬 How It Works

### Step 1: Auto Column Detection
A three-pass algorithm identifies the review column automatically:
1. **Exact name match**: `reviews.text`, `review`, `translated_review`
2. **Substring match**: excludes metadata columns (date, url, id, city)
3. **Fallback**: selects the text column with the longest average length

### Step 2: Text Preprocessing
```text
Raw Text → Lowercase → Remove URLs → Remove symbols/numbers → Remove stopwords → Clean_Review column
```

### Step 3: Fake Label Generation (8 Rules)

| Rule | Condition | Example |
| :--- | :--- | :--- |
| **Too Short** | Review < 15 characters | "ok", "nice" |
| **Repeated Words** | 40%+ meaningful words identical | "clean clean clean clean service clean" |
| **Duplicate Phrase** | Same bigram 3+ times, or half the text repeats | "very nice hotel very nice stay very nice rooms" |
| **Rating Mismatch** | 5-star + Negative, or 1-star + Positive | Rating = 5, Review = "Worst stay ever" |
| **Generic Only** | Only vague words, no specific nouns | "good product nice item great stuff" |
| **Excessive Caps** | 3+ "!" or 60% of words ALL_CAPS | "AMAZING!!! BUY NOW!!!" |
| **Exaggerated Language** | "1000%", "best ever", "must buy" | "1000% recommend must visit" |
| **No Specific Details** | 15+ words but zero concrete nouns | "Very amazing wonderful fantastic experience overall great" |

> **Any one rule triggered → FAKE (1). All rules clear → GENUINE (0).**

### Step 4: Machine Learning Models (TF-IDF Features)
- **Logistic Regression**: linear decision boundary in TF-IDF space
- **Naive Bayes**: word-probability-based classification
- **SVM (LinearSVC)**: maximum-margin hyperplane separator

### Step 5: Deep Learning (Bidirectional LSTM)
```text
Text → Tokenize → Pad to length 100 → Embedding (64-dim)
     → BiLSTM (64 units, forward + backward) → Dropout (0.3)
     → Dense (32, ReLU) → Dropout (0.3) → Dense (1, Sigmoid)
     → Output > 0.5 = FAKE   |   Output ≤ 0.5 = GENUINE
```

### Step 6: Sentiment Analysis
- **Lexicon-based**: custom dictionaries of 100+ positive/negative words with intensifier multipliers and negation handling
- **ML classifier**: Logistic Regression trained on lexicon-generated labels, reaching **88% accuracy**

---

## 📊 Results

### Fake Detection (Datafiniti Hotel Reviews, n = 5,000)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 72.4% | 73.92% | 72.4% | 72.93% |
| Naive Bayes | 71.9% | 69.93% | 71.9% | 68.25% |
| SVM (LinearSVC) | 70.6% | 71.18% | 70.6% | 70.85% |
| **Bidirectional LSTM** | **~88–93%** | – | – | – |

### Sentiment Analysis

| Method | Accuracy |
| :--- | :---: |
| Lexicon-Based | ~80% |
| **ML Sentiment Classifier** | **88.0%** |

> **Evaluation note:** fake labels are generated by the 8 heuristic rules rather than by human annotation, so the scores above measure how well each model learns to reproduce the rule-based labeling, not agreement with human-verified fake reviews.

---

## 🖥️ Dashboard (6 Tabs)

| Tab | Contents |
| :--- | :--- |
| **Dataset Overview** | KPI cards, column detection results, processed data sample, downloads |
| **EDA and Visuals** | Pie chart, rating distribution, word frequency, review length, rule triggers |
| **Sentiment Analysis** | Sentiment pie, score distribution, by-rating breakdown, live predictor |
| **ML Results** | Summary table, accuracy comparison, per-model confusion matrix |
| **Deep Learning: LSTM** | Architecture, training curves, confusion matrix, ML vs DL comparison |
| **Live Prediction** | Rule-based + ML + DL prediction, confidence %, batch CSV prediction |

---

## 🛠️ Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10+** | Core language |
| **Streamlit 1.20+** | Interactive web dashboard |
| **Scikit-learn 1.2+** | ML models, TF-IDF, evaluation metrics |
| **TensorFlow / Keras 2.10+** | Bidirectional LSTM |
| **Pandas / NumPy** | Data manipulation |
| **Matplotlib / Seaborn** | Visualizations |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/DipeshNawani/Fake-Review-Detection-System.git
cd Fake-Review-Detection-System
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser and upload a review CSV.

---

## 📂 Datasets

**This project does not require any specific dataset.** It works with any CSV file that contains a review or text column. The system automatically detects the review column, generates fake labels and trains all models regardless of dataset structure or domain.

| Dataset | Source |
| :--- | :--- |
| Flipkart Product Reviews | Kaggle |
| Datafiniti Hotel Reviews | Kaggle |
| Google Play Store Reviews | Kaggle |
| Zomato / Food Reviews | Kaggle |
| IMDb Movie Reviews | Kaggle |
| Any CSV with a review/text column | – |

- **Used for testing and development:** [Datafiniti Hotel Reviews on Kaggle](https://www.kaggle.com/datasets/datafiniti/hotel-reviews). The file is not included in this repository due to its size; download it from Kaggle and upload it through the dashboard.
- **Bundled sample:** `sample_datasets/archive.zip` contains sample e-commerce review data. Extract it and upload one of the review CSVs to try the dashboard right away.

---

## 🧠 Key Learnings

- **Weak supervision works as a bootstrap:** explainable heuristic rules can generate usable training labels when no labeled data exists, but evaluation needs care because the labels come from the rules themselves.
- **Classical vs. sequential models:** comparing TF-IDF models with a Bi-LSTM on identical labels showed how much word order and sequence information contributes.
- **Dataset-agnostic design:** the 3-pass column detection removes manual setup and makes one pipeline reusable across hotel, product, app and food reviews.
- **Explainability matters:** surfacing which rule flagged a review makes predictions easier to trust and debug than a bare probability.

---

## 👤 Author

**Dipesh Nawani**
📧 dipeshnawani1610@gmail.com
🔗 GitHub: https://github.com/DipeshNawani
