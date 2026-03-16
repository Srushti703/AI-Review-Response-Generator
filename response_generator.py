# ============================================================
# src/response_generator.py — Core AI Response Generator
# ============================================================
# Algorithms used:
#   1. Template-Based  — Fast, reliable, rule-based fallback
#   2. TF-IDF Retrieval — Find similar past responses (IR approach)
#   3. T5 Transformer   — Seq2Seq generation (deep learning)
#   4. Hybrid           — Best of all three combined
# ============================================================

import os
import re
import json
import logging
import random
import numpy as np
import pandas as pd
from typing import Optional, Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

logger = logging.getLogger(__name__)


# ============================================================
# 1. TEMPLATE-BASED RESPONSE ENGINE
# ============================================================

class TemplateResponseEngine:
    """
    Rule-based template engine.
    Generates professional responses based on:
      - Sentiment (positive / negative / neutral)
      - Star rating (1-5)
      - Keywords detected in review
    """

    TEMPLATES = {
        "positive": {
            "5_star": [
                "Thank you so much for your wonderful {rating}-star review! 🌟 We're absolutely delighted to hear that you loved the {product}. Your satisfaction means the world to us. We look forward to serving you again!",
                "Wow, what a fantastic review! 😊 Thank you for taking the time to share your experience with {product}. We're thrilled you're happy with your purchase. See you next time!",
                "We're over the moon reading your amazing feedback about {product}! 🚀 Thank you for the {rating} stars — it motivates our entire team. Hope to see you shopping with us soon!",
            ],
            "4_star": [
                "Thank you for your great {rating}-star review of {product}! 😊 We're so glad you had a positive experience. We're always working to make things even better — hope to earn that 5th star next time!",
                "Thank you for your positive feedback! We're happy to hear that {product} met your expectations. We'll keep working to improve and hope to delight you even more on your next purchase!",
            ],
            "general": [
                "Thank you for your kind words! We truly appreciate you taking the time to review {product}. Your satisfaction is our top priority and it's great to hear we delivered!",
            ]
        },
        "negative": {
            "1_star": [
                "We sincerely apologize for the poor experience you had with {product}. 😔 This is absolutely not the standard we hold ourselves to. Please reach out to our customer support team with your order details and we'll make this right immediately.",
                "We're truly sorry to hear about your disappointing experience. Your feedback about {product} is very important to us. Please contact us at support so we can resolve this urgently and turn this experience around for you.",
                "We deeply regret that {product} did not meet your expectations. We take quality very seriously and would like to personally address your concerns. Please share your order ID with us and we'll prioritize your case.",
            ],
            "2_star": [
                "Thank you for your honest feedback about {product}. We're sorry we didn't fully meet your expectations. Could you reach out to our team with more details? We'd like to understand what went wrong and make it right.",
                "We apologize for the inconvenience you experienced. Your feedback helps us improve. Please contact our support team — we'd love the opportunity to resolve this for you.",
            ],
            "general": [
                "We're sorry to hear about your experience with {product}. Your feedback is very valuable to us. Please reach out to our customer service team so we can address your concerns and improve our service.",
            ]
        },
        "neutral": {
            "3_star": [
                "Thank you for your balanced review of {product}! We appreciate your honest feedback. We're always striving to improve and your insights help us do just that. Hope we can exceed your expectations next time! 😊",
                "Thank you for taking the time to review {product}. We're glad it served its purpose, but we know we can do better! We're constantly working on improvements. We hope your next experience with us is a 5-star one!",
            ],
            "general": [
                "Thank you for your feedback on {product}. We appreciate you sharing your thoughts. We're committed to continuously improving our products and services based on valuable customer input like yours.",
            ]
        }
    }

    # Keyword-triggered additions
    KEYWORD_ADDITIONS = {
        "delivery": " We've noted your delivery feedback and are working with our logistics team to ensure faster, more reliable shipping.",
        "quality": " We take product quality very seriously and your feedback has been flagged for our quality assurance team.",
        "packaging": " We're reviewing our packaging standards to ensure products arrive in perfect condition.",
        "customer service": " We're committed to improving our customer service experience based on feedback like yours.",
        "price": " We strive to offer the best value for money and appreciate your input on pricing.",
        "defective": " If your product is defective, please contact us immediately for a replacement or full refund.",
        "return": " Our returns process is simple and hassle-free. Please visit our returns portal or contact support.",
        "refund": " If you'd like a refund, please contact our support team with your order ID and we'll process it promptly.",
    }

    def generate(self, review: str, sentiment: str, rating: float,
                 product_name: str = "your product") -> str:
        """Generate a template-based response."""
        sentiment = sentiment.lower()
        rating = int(round(float(rating))) if rating else 3

        # Select template pool
        templates = self.TEMPLATES.get(sentiment, self.TEMPLATES["neutral"])
        
        if f"{rating}_star" in templates:
            pool = templates[f"{rating}_star"]
        else:
            pool = templates.get("general", ["Thank you for your feedback!"])

        response = random.choice(pool)
        response = response.format(product=product_name, rating=rating)

        # Append keyword-triggered additions
        review_lower = review.lower()
        for keyword, addition in self.KEYWORD_ADDITIONS.items():
            if keyword in review_lower:
                response += addition
                break  # Only add one keyword addition

        return response


# ============================================================
# 2. TF-IDF RETRIEVAL-BASED ENGINE
# ============================================================

class TFIDFRetrievalEngine:
    """
    Retrieval-Augmented Generation (RAG) approach using TF-IDF.
    
    Algorithm:
      1. Build TF-IDF index of all training reviews
      2. At inference: vectorize new review
      3. Find K most similar reviews using cosine similarity
      4. Return the response template of the most similar review
    
    Best for: When you have a large corpus of past review-response pairs.
    """

    def __init__(self, config: dict):
        self.config = config
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
            sublinear_tf=True  # Apply log normalization
        )
        self.review_matrix = None
        self.reviews = []
        self.responses = []
        self.sentiments = []
        self.template_engine = TemplateResponseEngine()
        self.is_fitted = False

    def fit(self, reviews: List[str], responses: List[str],
            sentiments: List[str]):
        """Build TF-IDF index from training data."""
        logger.info(f"Building TF-IDF index on {len(reviews)} reviews...")
        self.reviews = reviews
        self.responses = responses
        self.sentiments = sentiments
        self.review_matrix = self.vectorizer.fit_transform(reviews)
        self.is_fitted = True
        logger.info("TF-IDF index built successfully.")

    def retrieve(self, query_review: str, top_k: int = 3) -> List[Dict]:
        """Find K most similar reviews."""
        if not self.is_fitted:
            return []
        
        query_vec = self.vectorizer.transform([query_review])
        similarities = cosine_similarity(query_vec, self.review_matrix).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        return [
            {
                "review": self.reviews[i],
                "response": self.responses[i],
                "sentiment": self.sentiments[i],
                "similarity": similarities[i]
            }
            for i in top_indices
        ]

    def generate(self, review: str, sentiment: str, rating: float,
                 product_name: str = "your product", top_k: int = 3) -> str:
        """Retrieve most similar response, or fall back to templates."""
        if not self.is_fitted:
            return self.template_engine.generate(review, sentiment, rating, product_name)
        
        similar = self.retrieve(review, top_k=top_k)
        
        if similar and similar[0]["similarity"] > 0.3:
            # High similarity — use retrieved response directly
            base_response = similar[0]["response"]
            # Personalize with product name
            base_response = re.sub(
                r"(the product|this product|your product)",
                product_name,
                base_response,
                flags=re.IGNORECASE
            )
            return base_response
        else:
            # Low similarity — fall back to templates
            return self.template_engine.generate(review, sentiment, rating, product_name)

    def save(self, path: str = "models/vectorizers/tfidf_engine.pkl"):
        """Save fitted engine."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "vectorizer": self.vectorizer,
            "reviews": self.reviews,
            "responses": self.responses,
            "sentiments": self.sentiments
        }, path)
        logger.info(f"TF-IDF engine saved to {path}")

    def load(self, path: str = "models/vectorizers/tfidf_engine.pkl"):
        """Load saved engine."""
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.reviews = data["reviews"]
        self.responses = data["responses"]
        self.sentiments = data["sentiments"]
        self.review_matrix = self.vectorizer.transform(self.reviews)
        self.is_fitted = True
        logger.info("TF-IDF engine loaded.")


# ============================================================
# 3. T5 TRANSFORMER ENGINE
# ============================================================

class T5ResponseEngine:
    """
    Sequence-to-Sequence generation using Google T5.
    
    Algorithm:
      - Fine-tuned T5-small/base on (review → response) pairs
      - Uses beam search for high quality output
      - Falls back to template if T5 not available
    
    Note: Requires transformers + torch. Falls back gracefully.
    """

    def __init__(self, config: dict):
        self.config = config.get("response_generation", {})
        self.model_name = self.config.get("t5_model", "t5-small")
        self.model = None
        self.tokenizer = None
        self.template_engine = TemplateResponseEngine()
        self._load_model()

    def _load_model(self):
        """Load T5 model and tokenizer."""
        try:
            from transformers import T5ForConditionalGeneration, T5Tokenizer
            logger.info(f"Loading T5 model: {self.model_name}...")
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            logger.info(f"✅ T5 model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"T5 not available: {e}. Using template fallback.")

    def generate(self, review: str, sentiment: str, rating: float,
                 product_name: str = "your product") -> str:
        """Generate response using T5."""
        if self.model is None:
            return self.template_engine.generate(review, sentiment, rating, product_name)

        try:
            # Construct T5 input prompt
            input_text = (
                f"generate response: "
                f"sentiment: {sentiment} "
                f"rating: {int(rating)} stars "
                f"product: {product_name} "
                f"review: {review[:300]}"
            )

            input_ids = self.tokenizer(
                input_text,
                return_tensors="pt",
                max_length=512,
                truncation=True
            ).input_ids

            output_ids = self.model.generate(
                input_ids,
                max_length=self.config.get("max_response_length", 150),
                min_length=self.config.get("min_response_length", 30),
                num_beams=self.config.get("num_beams", 4),
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.0
            )

            response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return response if len(response) > 20 else \
                self.template_engine.generate(review, sentiment, rating, product_name)

        except Exception as e:
            logger.warning(f"T5 generation error: {e}")
            return self.template_engine.generate(review, sentiment, rating, product_name)


# ============================================================
# 4. HYBRID RESPONSE GENERATOR (Main Class)
# ============================================================

class HybridResponseGenerator:
    """
    Production-grade hybrid response generator.
    
    Strategy:
      1. Use TF-IDF retrieval if similarity > threshold
      2. Use T5 for unseen/complex reviews  
      3. Fall back to templates for edge cases
      4. Post-process all responses for quality
    """

    def __init__(self, config: dict):
        self.config = config
        self.template_engine = TemplateResponseEngine()
        self.retrieval_engine = TFIDFRetrievalEngine(config)
        self.t5_engine = T5ResponseEngine(config)
        self.gen_config = config.get("response_generation", {})

    def fit(self, df: pd.DataFrame,
            review_col: str = "clean_review",
            sentiment_col: str = "sentiment_label",
            rating_col: str = "Rating",
            product_col: str = "Product_name"):
        """
        Fit the retrieval engine on training data.
        Also builds synthetic response pairs for retrieval.
        """
        logger.info("Fitting hybrid response generator...")
        
        # Generate synthetic responses for training data
        synthetic_responses = []
        for _, row in df.iterrows():
            sentiment = row.get(sentiment_col, "neutral")
            rating = row.get(rating_col, 3)
            product = row.get(product_col, "your product")
            review = row.get(review_col, "")
            
            response = self.template_engine.generate(review, sentiment, rating, product)
            synthetic_responses.append(response)
        
        self.retrieval_engine.fit(
            reviews=df[review_col].tolist(),
            responses=synthetic_responses,
            sentiments=df[sentiment_col].tolist() if sentiment_col in df.columns else ["neutral"] * len(df)
        )
        logger.info("Hybrid generator fitted.")

    def generate(self, review: str, sentiment: str = None,
                 rating: float = None, product_name: str = "the product") -> Dict:
        """
        Generate a response for a given review.
        
        Args:
            review      : Customer review text
            sentiment   : Pre-computed sentiment (optional)
            rating      : Star rating 1-5 (optional)
            product_name: Product name for personalization
        
        Returns:
            dict with response, method used, confidence
        """
        # Auto-detect sentiment if not provided
        if sentiment is None:
            if rating:
                if float(rating) >= 4:
                    sentiment = "positive"
                elif float(rating) <= 2:
                    sentiment = "negative"
                else:
                    sentiment = "neutral"
            else:
                sentiment = "neutral"
        
        rating = float(rating) if rating else 3.0
        method = self.gen_config.get("method", "hybrid")

        if method == "template":
            response = self.template_engine.generate(review, sentiment, rating, product_name)
            used_method = "template"

        elif method == "tfidf_retrieval":
            response = self.retrieval_engine.generate(review, sentiment, rating, product_name)
            used_method = "tfidf_retrieval"

        elif method == "t5":
            response = self.t5_engine.generate(review, sentiment, rating, product_name)
            used_method = "t5"

        else:  # hybrid
            # Try retrieval first
            if self.retrieval_engine.is_fitted:
                similar = self.retrieval_engine.retrieve(review, top_k=1)
                if similar and similar[0]["similarity"] > 0.35:
                    response = self.retrieval_engine.generate(review, sentiment, rating, product_name)
                    used_method = "tfidf_retrieval"
                else:
                    # Use T5 or template
                    response = self.t5_engine.generate(review, sentiment, rating, product_name)
                    used_method = "t5/template"
            else:
                response = self.template_engine.generate(review, sentiment, rating, product_name)
                used_method = "template"

        response = self._post_process(response)

        return {
            "response": response,
            "method": used_method,
            "sentiment": sentiment,
            "rating": rating,
            "product": product_name
        }

    def _post_process(self, response: str) -> str:
        """Clean and format the generated response."""
        # Remove duplicate spaces
        response = re.sub(r"\s+", " ", response).strip()
        # Capitalize first letter
        if response:
            response = response[0].upper() + response[1:]
        # Ensure it ends with punctuation
        if response and response[-1] not in ".!?":
            response += "."
        return response

    def generate_batch(self, df: pd.DataFrame,
                        review_col: str = "clean_review",
                        sentiment_col: str = "sentiment_label",
                        rating_col: str = "Rating",
                        product_col: str = "Product_name") -> pd.DataFrame:
        """Generate responses for entire dataframe."""
        logger.info(f"Generating responses for {len(df)} reviews...")
        results = []
        
        for _, row in df.iterrows():
            result = self.generate(
                review=str(row.get(review_col, "")),
                sentiment=str(row.get(sentiment_col, "neutral")),
                rating=row.get(rating_col, 3),
                product_name=str(row.get(product_col, "the product"))
            )
            results.append(result)
        
        df = df.copy()
        df["generated_response"] = [r["response"] for r in results]
        df["generation_method"] = [r["method"] for r in results]
        return df


if __name__ == "__main__":
    config = {
        "response_generation": {
            "method": "hybrid",
            "t5_model": "t5-small",
            "max_response_length": 150,
            "min_response_length": 30,
            "num_beams": 4
        }
    }
    
    generator = HybridResponseGenerator(config)
    
    test_cases = [
        {"review": "This phone is absolutely amazing! Best purchase ever!",
         "sentiment": "positive", "rating": 5, "product": "Samsung Galaxy S21"},
        {"review": "Very disappointed. Product stopped working after just 2 days.",
         "sentiment": "negative", "rating": 1, "product": "boAt Airdopes 441"},
        {"review": "Average product. Does the job but nothing special.",
         "sentiment": "neutral", "rating": 3, "product": "Prestige Induction Cooktop"},
    ]
    
    print("🤖 AI Review Response Generator Demo\n" + "="*60)
    for tc in test_cases:
        result = generator.generate(**tc)
        print(f"\n📝 Review  : {tc['review']}")
        print(f"⭐ Rating  : {tc['rating']} | Sentiment: {tc['sentiment']}")
        print(f"💬 Response: {result['response']}")
        print(f"🔧 Method  : {result['method']}")
        print("-" * 60)
