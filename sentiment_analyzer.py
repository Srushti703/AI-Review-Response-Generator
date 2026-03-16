# ============================================================
# src/sentiment_analyzer.py — Multi-Model Sentiment Analysis
# ============================================================
# Algorithms used:
#   1. VADER     — Rule-based, fast, great for short reviews
#   2. TextBlob  — Lightweight ML-based backup
#   3. RoBERTa   — Deep learning transformer (most accurate)
#   4. Ensemble  — Combines all three for best results
# ============================================================

import logging
import numpy as np
import pandas as pd
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Multi-model sentiment analyzer.
    
    Supports:
      - VADER (rule-based, fast)
      - TextBlob (pattern-based ML)
      - RoBERTa (transformer, highest accuracy)
      - Ensemble (majority vote)
    """

    def __init__(self, config: dict):
        self.method = config.get("sentiment", {}).get("model", "vader")
        self.thresholds = config.get("sentiment", {}).get(
            "thresholds", {"positive": 0.05, "negative": -0.05}
        )
        self._init_models()

    def _init_models(self):
        """Initialize sentiment models."""
        # VADER
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.vader = SentimentIntensityAnalyzer()
            logger.info("✅ VADER loaded")
        except ImportError:
            self.vader = None
            logger.warning("VADER not available. Install: pip install vaderSentiment")

        # TextBlob
        try:
            from textblob import TextBlob
            self.textblob = TextBlob
            logger.info("✅ TextBlob loaded")
        except ImportError:
            self.textblob = None

        # RoBERTa (optional — heavy model)
        self.roberta = None
        self.roberta_tokenizer = None
        if self.method == "roberta":
            try:
                from transformers import pipeline
                self.roberta = pipeline(
                    "sentiment-analysis",
                    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                    max_length=512,
                    truncation=True
                )
                logger.info("✅ RoBERTa loaded")
            except Exception as e:
                logger.warning(f"RoBERTa not loaded: {e}. Falling back to VADER.")
                self.method = "vader"

    # ----------------------------------------------------------
    # Individual Model Predictions
    # ----------------------------------------------------------

    def analyze_vader(self, text: str) -> Dict:
        """VADER sentiment — returns compound score + label."""
        if self.vader is None:
            return {"score": 0.0, "label": "neutral", "model": "vader"}
        
        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]
        
        if compound >= self.thresholds["positive"]:
            label = "positive"
        elif compound <= self.thresholds["negative"]:
            label = "negative"
        else:
            label = "neutral"
        
        return {
            "score": compound,
            "label": label,
            "pos": scores["pos"],
            "neg": scores["neg"],
            "neu": scores["neu"],
            "model": "vader"
        }

    def analyze_textblob(self, text: str) -> Dict:
        """TextBlob sentiment — polarity and subjectivity."""
        if self.textblob is None:
            return {"score": 0.0, "label": "neutral", "model": "textblob"}
        
        blob = self.textblob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.1:
            label = "positive"
        elif polarity < -0.1:
            label = "negative"
        else:
            label = "neutral"
        
        return {
            "score": polarity,
            "subjectivity": subjectivity,
            "label": label,
            "model": "textblob"
        }

    def analyze_roberta(self, text: str) -> Dict:
        """RoBERTa transformer sentiment."""
        if self.roberta is None:
            return self.analyze_vader(text)
        
        try:
            result = self.roberta(text[:512])[0]
            label_map = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive",
                         "NEGATIVE": "negative", "NEUTRAL": "neutral", "POSITIVE": "positive"}
            label = label_map.get(result["label"].upper(), result["label"].lower())
            return {
                "score": result["score"],
                "label": label,
                "model": "roberta"
            }
        except Exception as e:
            logger.warning(f"RoBERTa error: {e}")
            return self.analyze_vader(text)

    # ----------------------------------------------------------
    # Ensemble Prediction
    # ----------------------------------------------------------

    def analyze_ensemble(self, text: str) -> Dict:
        """
        Ensemble: weighted vote across VADER + TextBlob + (RoBERTa if available).
        VADER and TextBlob each count 1 vote; RoBERTa counts 2 if available.
        """
        vader_result = self.analyze_vader(text)
        tb_result = self.analyze_textblob(text)
        
        votes = {
            "positive": 0,
            "negative": 0,
            "neutral": 0
        }
        
        votes[vader_result["label"]] += 1
        votes[tb_result["label"]] += 1
        
        if self.roberta:
            roberta_result = self.analyze_roberta(text)
            votes[roberta_result["label"]] += 2  # Higher weight for transformer
        
        final_label = max(votes, key=votes.get)
        
        # Compute a composite confidence score
        avg_score = np.mean([vader_result["score"], tb_result["score"]])
        
        return {
            "label": final_label,
            "score": avg_score,
            "votes": votes,
            "vader": vader_result["label"],
            "textblob": tb_result["label"],
            "model": "ensemble"
        }

    # ----------------------------------------------------------
    # Main Analyze Function
    # ----------------------------------------------------------

    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment using the configured method.
        
        Args:
            text: Review text to analyze
        
        Returns:
            dict with 'label' (positive/negative/neutral) and 'score'
        """
        if not isinstance(text, str) or not text.strip():
            return {"label": "neutral", "score": 0.0}
        
        method_map = {
            "vader": self.analyze_vader,
            "textblob": self.analyze_textblob,
            "roberta": self.analyze_roberta,
            "ensemble": self.analyze_ensemble,
            "hybrid": self.analyze_ensemble
        }
        
        fn = method_map.get(self.method, self.analyze_vader)
        return fn(text)

    def analyze_batch(self, texts: list) -> list:
        """Analyze a list of reviews."""
        return [self.analyze(t) for t in texts]

    def classify_dataframe(self, df: pd.DataFrame, 
                            text_col: str = "clean_review") -> pd.DataFrame:
        """
        Add predicted sentiment column to dataframe.
        Returns df with new columns: pred_sentiment, sentiment_score
        """
        logger.info(f"Running sentiment analysis ({self.method}) on {len(df)} reviews...")
        results = self.analyze_batch(df[text_col].tolist())
        df = df.copy()
        df["pred_sentiment"] = [r["label"] for r in results]
        df["sentiment_score"] = [r["score"] for r in results]
        return df


if __name__ == "__main__":
    config = {"sentiment": {"model": "ensemble", 
                             "thresholds": {"positive": 0.05, "negative": -0.05}}}
    analyzer = SentimentAnalyzer(config)
    
    test_reviews = [
        "This product is absolutely amazing! Best purchase ever!",
        "Terrible quality. Complete waste of money. Very disappointed.",
        "It's okay I guess. Nothing special about it.",
        "Fast delivery but the product quality could be better.",
    ]

    print("🎭 Sentiment Analysis Demo\n")
    for review in test_reviews:
        result = analyzer.analyze(review)
        emoji = "😊" if result["label"] == "positive" else ("😡" if result["label"] == "negative" else "😐")
        print(f"{emoji} [{result['label'].upper():8}] (score: {result['score']:.3f})")
        print(f"   Review: {review[:60]}...\n")
