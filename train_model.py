# ============================================================
# train_model.py  — Run this FIRST before launching the app
# Usage: py train_model.py
# ============================================================

import os
import sys
import logging
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import re
import random

# ── Logging ──────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
os.makedirs("models/saved_models", exist_ok=True)
os.makedirs("models/vectorizers", exist_ok=True)
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/training.log", mode="w")
    ]
)
log = logging.getLogger(__name__)


# ============================================================
# STEP 1 — LOAD / GENERATE DATASET
# ============================================================

def load_dataset():
    """Load Flipkart CSV or generate sample data if not present."""
    paths = [
        "data/raw/flipkart_reviews.csv",
        "data/raw/sample_flipkart_reviews.csv",
        "Flipkart_reviews.csv",
        "flipkart_reviews.csv",
    ]
    for p in paths:
        if os.path.exists(p):
            log.info(f"Loading dataset: {p}")
            df = pd.read_csv(p, encoding="utf-8", on_bad_lines="skip")
            log.info(f"Loaded {len(df)} rows, columns: {list(df.columns)}")
            return df

    log.warning("No dataset found — generating 1000 realistic sample records...")
    return _generate_sample()


def _generate_sample():
    np.random.seed(42)
    random.seed(42)

    pos = [
        "Absolutely love this product! Best purchase I have ever made.",
        "Excellent quality, very satisfied with this purchase.",
        "Amazing! Works perfectly, highly recommended to everyone.",
        "Superb product. Delivery was fast and packaging was neat.",
        "Outstanding performance, worth every rupee spent.",
        "Fantastic build quality. Very happy with this purchase.",
        "Great value for money. Exceeded my expectations completely.",
        "Perfect product! Five stars without any second thought.",
        "Brilliant! Loved it from the moment I unboxed it.",
        "Top-notch quality. Will definitely buy again from here.",
    ]
    neg = [
        "Very disappointed. Stopped working after just two days.",
        "Worst product I have ever bought. Complete waste of money.",
        "Pathetic quality. Do not buy this product at all.",
        "Defective item delivered. Customer service was of no help.",
        "Terrible experience. Returned immediately after receiving it.",
        "Poor build quality. Broke within a week of usage.",
        "Fake product delivered. Not as described on the website.",
        "Extremely bad. I regret buying this. Avoid at all costs.",
        "Totally useless. Nothing works as advertised. Disappointed.",
        "Waste of money. Quality is zero. Very bad product.",
    ]
    neu = [
        "Average product. Does the basic job but nothing more.",
        "Okay for the price. Could be better in some areas.",
        "Decent quality but delivery was slightly delayed.",
        "Works as described. Neither great nor particularly bad.",
        "Not bad but not great either. Just an average product.",
    ]
    products = [
        "Samsung Galaxy S21", "iPhone 13", "OnePlus 9 Pro",
        "Nike Air Max", "Adidas Ultraboost 22",
        "Sony WH-1000XM4", "boAt Airdopes 441",
        "Prestige Induction Cooktop", "Philips Air Fryer",
        "Dell Inspiron 15", "HP Pavilion x360",
        "Fossil Gen 6 Smartwatch", "Levi's 511 Slim Fit Jeans",
        "Puma Unisex Sneakers", "Instant Pot Duo 7-in-1",
    ]
    rows = []
    for _ in range(1000):
        s = random.choices(["Positive","Negative","Neutral"], weights=[0.58,0.27,0.15])[0]
        if s == "Positive":
            rev = random.choice(pos)
            rat = random.choice([4, 5])
        elif s == "Negative":
            rev = random.choice(neg)
            rat = random.choice([1, 2])
        else:
            rev = random.choice(neu)
            rat = 3
        rows.append({
            "Product_name": random.choice(products),
            "Review": rev,
            "Rating": rat,
            "Summary": rev[:40],
            "Sentiment": s
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/raw/sample_flipkart_reviews.csv", index=False)
    log.info("Sample dataset saved → data/raw/sample_flipkart_reviews.csv")
    return df


# ============================================================
# STEP 2 — PREPROCESS
# ============================================================

CONTRACTIONS = {
    "won't":"will not","can't":"cannot","n't":" not","'re":" are",
    "'s":" is","'d":" would","'ll":" will","'ve":" have","'m":" am",
}

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    for c, e in CONTRACTIONS.items():
        text = re.sub(re.escape(c), e, text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-zA-Z0-9\s\.\!\?\,]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def rating_to_sentiment(r):
    try:
        r = float(r)
        return "positive" if r >= 4 else ("negative" if r <= 2 else "neutral")
    except:
        return "neutral"


# ============================================================
# STEP 3 — SENTIMENT ANALYZER
# ============================================================

class SentimentEngine:
    def __init__(self):
        self.vader = None
        self.textblob = None
        self._load()

    def _load(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.vader = SentimentIntensityAnalyzer()
            log.info("✅ VADER loaded")
        except ImportError:
            log.warning("VADER not installed. pip install vaderSentiment")
        try:
            from textblob import TextBlob
            self.textblob = TextBlob
            log.info("✅ TextBlob loaded")
        except ImportError:
            log.warning("TextBlob not installed. pip install textblob")

    def analyze(self, text: str) -> dict:
        if not text.strip():
            return {"label": "neutral", "score": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}

        votes = {"positive": 0, "negative": 0, "neutral": 0}
        score = 0.0
        pos_prob = neg_prob = neu_prob = 0.0

        if self.vader:
            s = self.vader.polarity_scores(text)
            compound = s["compound"]
            score += compound
            pos_prob  = s["pos"]
            neg_prob  = s["neg"]
            neu_prob  = s["neu"]
            if compound >= 0.05:
                votes["positive"] += 2
            elif compound <= -0.05:
                votes["negative"] += 2
            else:
                votes["neutral"] += 2

        if self.textblob:
            tb_pol = self.textblob(text).sentiment.polarity
            score += tb_pol
            if tb_pol > 0.1:
                votes["positive"] += 1
            elif tb_pol < -0.1:
                votes["negative"] += 1
            else:
                votes["neutral"] += 1

        if not self.vader and not self.textblob:
            # Rule-based fallback
            pos_words = {"great","excellent","amazing","love","best","fantastic","superb","perfect","outstanding","brilliant","wonderful","happy","satisfied","recommend"}
            neg_words = {"terrible","worst","bad","poor","awful","horrible","hate","disappointed","defective","waste","useless","pathetic","fake","broken","regret"}
            words = set(text.lower().split())
            p = len(words & pos_words)
            n = len(words & neg_words)
            if p > n:
                votes["positive"] += 3; score = 0.5
            elif n > p:
                votes["negative"] += 3; score = -0.5
            else:
                votes["neutral"] += 3; score = 0.0
            pos_prob = min(p / (p+n+1), 1.0)
            neg_prob = min(n / (p+n+1), 1.0)
            neu_prob = 1 - pos_prob - neg_prob

        label = max(votes, key=votes.get)
        total = sum(votes.values()) or 1
        confidence = votes[label] / total

        return {
            "label": label,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
            "pos": round(pos_prob, 4),
            "neg": round(neg_prob, 4),
            "neu": round(neu_prob, 4),
            "votes": votes
        }


# ============================================================
# STEP 4 — RATING CLASSIFIER (XGBoost / GradBoost / LR)
# ============================================================

class RatingClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=12000, ngram_range=(1,3),
            sublinear_tf=True, min_df=1
        )
        self.le = LabelEncoder()
        self.model = None
        self.model_name = None

    def train(self, X_train, y_train, X_val, y_val):
        Xtr = self.vectorizer.fit_transform(X_train)
        Xv  = self.vectorizer.transform(X_val)
        ytr = self.le.fit_transform(y_train)
        yv  = self.le.transform(y_val)

        candidates = {}

        # Logistic Regression
        lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced",
                                 random_state=42, solver="lbfgs")
        lr.fit(Xtr, ytr)
        candidates["logistic_regression"] = (lr, accuracy_score(yv, lr.predict(Xv)))

        # Gradient Boosting
        gb = GradientBoostingClassifier(n_estimators=120, learning_rate=0.1,
                                         max_depth=5, random_state=42)
        gb.fit(Xtr, ytr)
        candidates["gradient_boosting"] = (gb, accuracy_score(yv, gb.predict(Xv)))

        # Random Forest
        rf = RandomForestClassifier(n_estimators=150, max_depth=12,
                                     class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(Xtr, ytr)
        candidates["random_forest"] = (rf, accuracy_score(yv, rf.predict(Xv)))

        # XGBoost
        try:
            from xgboost import XGBClassifier
            xgb = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6,
                                  eval_metric="mlogloss", random_state=42, n_jobs=-1,
                                  verbosity=0)
            xgb.fit(Xtr, ytr)
            candidates["xgboost"] = (xgb, accuracy_score(yv, xgb.predict(Xv)))
        except ImportError:
            log.warning("XGBoost not installed — skipping")

        best = max(candidates, key=lambda k: candidates[k][1])
        self.model, best_acc = candidates[best]
        self.model_name = best

        log.info(f"\n📊 Classifier Results:")
        for name, (_, acc) in candidates.items():
            flag = "🏆" if name == best else "  "
            log.info(f"   {flag} {name:<25} accuracy = {acc:.4f}")
        log.info(f"\n✅ Best: {best} ({best_acc:.4f})")

        report = classification_report(yv, self.model.predict(Xv),
                                        target_names=[str(c) for c in self.le.classes_])
        log.info(f"\nClassification Report:\n{report}")
        return best_acc

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return self.le.inverse_transform(self.model.predict(X)).tolist()

    def save(self):
        path = "models/saved_models/rating_classifier.pkl"
        joblib.dump({"model": self.model, "vectorizer": self.vectorizer,
                     "le": self.le, "name": self.model_name}, path)
        log.info(f"Classifier saved → {path}")

    def load(self):
        path = "models/saved_models/rating_classifier.pkl"
        d = joblib.load(path)
        self.model = d["model"]; self.vectorizer = d["vectorizer"]
        self.le = d["le"];       self.model_name = d["name"]


# ============================================================
# STEP 5 — TF-IDF RETRIEVAL ENGINE
# ============================================================

class RetrievalEngine:
    def __init__(self):
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        self._cos = cos_sim
        self.vec = TfidfVectorizer(max_features=10000, ngram_range=(1,2),
                                    stop_words="english", sublinear_tf=True, min_df=1)
        self.matrix = None
        self.reviews = []
        self.responses = []
        self.sentiments = []
        self.fitted = False

    def fit(self, reviews, responses, sentiments):
        self.reviews   = reviews
        self.responses = responses
        self.sentiments = sentiments
        self.matrix = self.vec.fit_transform(reviews)
        self.fitted = True
        log.info(f"TF-IDF retrieval index built on {len(reviews)} reviews")

    def retrieve(self, query, top_k=3):
        if not self.fitted:
            return []
        q = self.vec.transform([query])
        sims = self._cos(q, self.matrix).flatten()
        idxs = sims.argsort()[-top_k:][::-1]
        return [{"response": self.responses[i], "similarity": sims[i],
                  "sentiment": self.sentiments[i]} for i in idxs]

    def save(self):
        path = "models/vectorizers/retrieval_engine.pkl"
        joblib.dump({"vec": self.vec, "matrix": self.matrix,
                     "reviews": self.reviews, "responses": self.responses,
                     "sentiments": self.sentiments}, path)
        log.info(f"Retrieval engine saved → {path}")

    def load(self):
        path = "models/vectorizers/retrieval_engine.pkl"
        d = joblib.load(path)
        self.vec = d["vec"]; self.matrix = d["matrix"]
        self.reviews = d["reviews"]; self.responses = d["responses"]
        self.sentiments = d["sentiments"]; self.fitted = True


# ============================================================
# STEP 6 — TEMPLATE RESPONSE ENGINE
# ============================================================

TEMPLATES = {
    "positive": {
        5: [
            "Thank you so much for your wonderful 5-star review! 🌟 We're absolutely thrilled to hear you had such a great experience. Your satisfaction means everything to us, and we look forward to serving you again!",
            "Wow — what an amazing review! 😊 We're over the moon reading your kind words. Feedback like yours motivates our entire team every single day. Thank you for choosing us!",
            "We're delighted to hear you loved your experience! ⭐ Your 5-star rating truly made our day. We work hard to deliver excellence, and it's incredibly rewarding to know we delivered for you!",
        ],
        4: [
            "Thank you for your lovely 4-star review! 😊 We're so glad you had a great experience. We're always working to improve, and we hope to earn that 5th star on your next visit!",
            "We really appreciate your positive feedback! Your kind words mean a lot to the whole team. We'll keep working hard and hope to make your next experience even better!",
        ],
    },
    "negative": {
        1: [
            "We're truly sorry to hear about your experience. 😔 This is absolutely not the standard we hold ourselves to, and we sincerely apologize. Please reach out to our support team with your details and we'll make this right immediately.",
            "We deeply regret that you had such a disappointing experience. Your feedback is incredibly important to us. Please contact our customer support — we'd like to personally resolve this for you as quickly as possible.",
            "We sincerely apologize for falling short of your expectations. 😔 We take every concern seriously and would like to urgently address yours. Please get in touch with us so we can turn this around for you.",
        ],
        2: [
            "We're sorry your experience didn't meet your expectations. Thank you for taking the time to share your feedback — it truly helps us improve. Please reach out so our team can make things right for you.",
            "We apologize for the inconvenience you experienced. Your honest feedback helps us get better every day. Our support team would love the opportunity to address your concerns directly.",
        ],
    },
    "neutral": {
        3: [
            "Thank you for your honest review! 😊 We appreciate you sharing your experience with us. We're always striving to do better, and feedback like yours helps us improve. We hope to exceed your expectations next time!",
            "Thank you for taking the time to review us! We're glad we could meet your basic expectations and we're committed to continuously improving. Hope your next experience earns a higher rating from you!",
        ],
    },
}

KEYWORD_EXTRAS = {
    "delivery": " We've noted your delivery feedback and are working with our logistics partners to ensure faster, more reliable shipping.",
    "quality": " Product quality is our top priority and your feedback has been flagged for our quality assurance team to review.",
    "packaging": " We're reviewing our packaging standards to ensure every product arrives in perfect condition.",
    "refund": " If you'd like a refund, please contact our support team with your order ID and we'll process it promptly.",
    "defective": " If your item is defective, please contact us immediately — we'll arrange a replacement or full refund right away.",
    "return": " Our hassle-free returns process is always available. Visit our returns portal or contact support for assistance.",
}

def template_response(review: str, sentiment: str, rating: int) -> str:
    pool = TEMPLATES.get(sentiment, TEMPLATES["neutral"])
    star_pool = pool.get(rating, list(pool.values())[-1] if pool else [])
    base = random.choice(star_pool) if star_pool else "Thank you for your feedback!"
    rl = review.lower()
    for kw, extra in KEYWORD_EXTRAS.items():
        if kw in rl:
            base += extra
            break
    return base


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def run():
    log.info("=" * 60)
    log.info("🚀  AI Review Response Generator — Training Pipeline")
    log.info("=" * 60)

    # 1 — Load
    df = load_dataset()

    # Normalise column names
    df.columns = [c.strip() for c in df.columns]
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if "review" in cl and "product" not in cl:
            col_map["review"] = c
        elif "rating" in cl:
            col_map["rating"] = c
        elif "product" in cl:
            col_map["product"] = c
        elif "sentiment" in cl:
            col_map["sentiment"] = c

    review_col  = col_map.get("review", "Review")
    rating_col  = col_map.get("rating", "Rating")
    product_col = col_map.get("product", "Product_name")

    log.info(f"Using columns → review:{review_col}  rating:{rating_col}  product:{product_col}")

    # 2 — Preprocess
    log.info("\n🧹 Preprocessing text...")
    df["clean"] = df[review_col].apply(clean_text)
    df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
    df.dropna(subset=["clean", rating_col], inplace=True)
    df = df[df["clean"].str.len() > 5]
    df["sentiment"] = df[rating_col].apply(rating_to_sentiment)
    df[rating_col]  = df[rating_col].astype(int).clip(1, 5)
    log.info(f"Cleaned dataset: {len(df)} records")
    log.info(f"Sentiment distribution:\n{df['sentiment'].value_counts().to_string()}")

    # 3 — Save processed
    df.to_csv("data/processed/cleaned_reviews.csv", index=False)

    # 4 — Train classifier
    log.info("\n🤖 Training Rating Classifier...")
    X = df["clean"].tolist()
    y = df[rating_col].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )

    clf = RatingClassifier()
    test_acc = clf.train(X_train, y_train, X_val, y_val)
    clf.save()

    # 5 — Build retrieval index
    log.info("\n📚 Building TF-IDF Retrieval Index...")
    # Generate synthetic response pairs for retrieval
    responses = []
    for _, row in df.iterrows():
        r = template_response(
            str(row["clean"]),
            str(row["sentiment"]),
            int(row[rating_col])
        )
        responses.append(r)

    retrieval = RetrievalEngine()
    retrieval.fit(df["clean"].tolist(), responses, df["sentiment"].tolist())
    retrieval.save()

    # 6 — Save metadata
    meta = {
        "total_records": len(df),
        "best_classifier": clf.model_name,
        "test_accuracy": round(test_acc, 4),
        "sentiment_counts": df["sentiment"].value_counts().to_dict(),
        "rating_counts": df[rating_col].value_counts().to_dict(),
        "columns": col_map
    }
    with open("models/saved_models/metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    log.info("\n" + "=" * 60)
    log.info("✅  Training Complete!")
    log.info(f"   Best Classifier : {clf.model_name}")
    log.info(f"   Test Accuracy   : {test_acc:.4f}")
    log.info(f"   Reviews indexed : {len(df)}")
    log.info("   Models saved to : models/")
    log.info("   Now run:  streamlit run app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    run()