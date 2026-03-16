# ============================================================
# src/preprocessor.py — Text Cleaning & Preprocessing
# ============================================================

import re
import string
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Comprehensive text preprocessor for Flipkart reviews.
    Handles HTML tags, special characters, emojis, contractions,
    and other noise common in e-commerce review text.
    """

    # Common contractions dictionary
    CONTRACTIONS = {
        "won't": "will not", "can't": "cannot", "n't": " not",
        "'re": " are", "'s": " is", "'d": " would",
        "'ll": " will", "'t": " not", "'ve": " have", "'m": " am",
        "don't": "do not", "doesn't": "does not", "didn't": "did not",
        "isn't": "is not", "aren't": "are not", "wasn't": "was not",
        "weren't": "were not", "haven't": "have not", "hasn't": "has not",
        "hadn't": "had not", "wouldn't": "would not", "shouldn't": "should not",
        "couldn't": "could not", "mustn't": "must not"
    }

    def __init__(self, config: dict):
        self.config = config["preprocessing"]
        self._load_nltk_resources()

    def _load_nltk_resources(self):
        """Download required NLTK data."""
        try:
            import nltk
            for resource in ["stopwords", "wordnet", "punkt", "averaged_perceptron_tagger"]:
                try:
                    nltk.download(resource, quiet=True)
                except:
                    pass
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer
            self.stop_words = set(stopwords.words("english"))
            self.lemmatizer = WordNetLemmatizer()
        except ImportError:
            self.stop_words = set()
            self.lemmatizer = None
            logger.warning("NLTK not available. Some preprocessing steps will be skipped.")

    # ----------------------------------------------------------
    # Core Cleaning Functions
    # ----------------------------------------------------------

    def remove_html(self, text: str) -> str:
        """Strip HTML tags."""
        return re.sub(r"<[^>]+>", " ", text)

    def remove_urls(self, text: str) -> str:
        """Remove URLs and hyperlinks."""
        return re.sub(r"http\S+|www\.\S+", " ", text)

    def expand_contractions(self, text: str) -> str:
        """Expand English contractions."""
        for contraction, expansion in self.CONTRACTIONS.items():
            text = re.sub(re.escape(contraction), expansion,
                          text, flags=re.IGNORECASE)
        return text

    def remove_special_characters(self, text: str) -> str:
        """Remove special characters, keeping alphanumeric and basic punctuation."""
        text = re.sub(r"[^a-zA-Z0-9\s\.\!\?\,\']", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def remove_emojis(self, text: str) -> str:
        """Remove emoji characters."""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )
        return emoji_pattern.sub(r" ", text)

    def normalize_repeated_chars(self, text: str) -> str:
        """Normalize repeated characters e.g. 'greaaaat' -> 'great'."""
        return re.sub(r"(.)\1{2,}", r"\1\1", text)

    def lemmatize_text(self, text: str) -> str:
        """Lemmatize words to their base form."""
        if self.lemmatizer is None:
            return text
        words = text.split()
        return " ".join([self.lemmatizer.lemmatize(w) for w in words])

    def remove_stopwords(self, text: str) -> str:
        """Remove common stopwords."""
        words = text.split()
        return " ".join([w for w in words if w.lower() not in self.stop_words])

    # ----------------------------------------------------------
    # Main Pipeline
    # ----------------------------------------------------------

    def clean(self, text: str, for_generation: bool = True) -> str:
        """
        Full cleaning pipeline.
        
        Args:
            text: Raw review text
            for_generation: If True, preserve more context (no stopword removal)
        
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""

        # Step 1: Basic cleanup
        text = self.remove_html(text)
        text = self.remove_urls(text)
        text = self.expand_contractions(text)

        # Step 2: Normalize
        if self.config.get("remove_emojis", False):
            text = self.remove_emojis(text)
        
        text = self.normalize_repeated_chars(text)
        text = self.remove_special_characters(text)
        
        if self.config.get("lowercase", True):
            text = text.lower()

        # Step 3: NLP processing (skip stopword removal for generation)
        if self.config.get("lemmatize", True):
            text = self.lemmatize_text(text)
        
        if not for_generation and self.config.get("remove_stopwords", False):
            text = self.remove_stopwords(text)

        return text.strip()

    def process_dataframe(self, df: pd.DataFrame, 
                           review_col: str = "Review",
                           rating_col: str = "Rating") -> pd.DataFrame:
        """
        Process entire dataframe — clean reviews + engineer features.
        
        New columns added:
            - clean_review        : Preprocessed review text
            - review_length       : Word count
            - sentiment_label     : Derived from rating (1-2=neg, 3=neu, 4-5=pos)
            - rating_category     : low / medium / high
        """
        logger.info("Processing dataframe...")
        df = df.copy()

        # Clean review text
        df["clean_review"] = df[review_col].apply(
            lambda x: self.clean(str(x), for_generation=True)
        )

        # Feature engineering
        df["review_length"] = df["clean_review"].apply(lambda x: len(x.split()))
        
        # Filter by length
        min_len = self.config.get("min_review_length", 5)
        max_len = self.config.get("max_review_length", 512)
        df = df[df["review_length"].between(min_len, max_len)]

        # Derive sentiment from rating if not present
        if rating_col in df.columns:
            df["sentiment_label"] = df[rating_col].apply(self._rating_to_sentiment)
            df["rating_category"] = df[rating_col].apply(self._rating_to_category)

        logger.info(f"Processed {len(df)} reviews.")
        return df

    @staticmethod
    def _rating_to_sentiment(rating) -> str:
        """Convert numeric rating to sentiment label."""
        try:
            r = float(rating)
            if r >= 4:
                return "positive"
            elif r <= 2:
                return "negative"
            else:
                return "neutral"
        except:
            return "neutral"

    @staticmethod
    def _rating_to_category(rating) -> str:
        try:
            r = float(rating)
            if r >= 4:
                return "high"
            elif r == 3:
                return "medium"
            else:
                return "low"
        except:
            return "medium"


if __name__ == "__main__":
    config = {
        "preprocessing": {
            "max_review_length": 512,
            "min_review_length": 5,
            "remove_html": True,
            "remove_emojis": False,
            "lowercase": True,
            "remove_stopwords": False,
            "lemmatize": True
        }
    }

    preprocessor = TextPreprocessor(config)
    
    sample_texts = [
        "GREAAAT product!!! <b>Totally</b> love it won't regret buying 😍",
        "Terrible quality. Didn't work at all. DON'T buy this!!!",
        "It's okay I guess... nothing special about it",
    ]
    
    print("🧹 Text Preprocessing Demo\n")
    for text in sample_texts:
        cleaned = preprocessor.clean(text)
        print(f"Original : {text}")
        print(f"Cleaned  : {cleaned}\n")