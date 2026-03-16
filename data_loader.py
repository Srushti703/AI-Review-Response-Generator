# ============================================================
# src/data_loader.py — Dataset Loading & Validation
# ============================================================

import pandas as pd
import numpy as np
import yaml
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class FlipkartDataLoader:
    """
    Loads and validates the Flipkart Product Reviews dataset.
    
    Dataset columns expected:
        - Product_name : Name of the product
        - Review       : Customer review text
        - Rating       : Star rating (1-5)
        - Summary      : Short summary of review
        - Sentiment    : Positive / Negative / Neutral
    """

    def __init__(self, config: dict):
        self.config = config
        self.col = config["data"]["columns"]
        self.df = None

    def load(self, filepath: str = None) -> pd.DataFrame:
        """Load raw CSV dataset."""
        path = filepath or self.config["data"]["raw_path"]
        
        if not os.path.exists(path):
            logger.warning(f"Dataset not found at {path}. Generating sample data...")
            return self._generate_sample_data()

        logger.info(f"Loading dataset from: {path}")
        self.df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        logger.info(f"Loaded {len(self.df)} records with columns: {list(self.df.columns)}")
        
        self._validate()
        return self.df

    def _validate(self):
        """Basic validation checks on dataset."""
        required = list(self.col.values())
        missing = [c for c in required if c not in self.df.columns]
        
        if missing:
            # Try case-insensitive column matching
            self.df.columns = [c.strip() for c in self.df.columns]
            logger.warning(f"Missing columns: {missing}. Available: {list(self.df.columns)}")

        # Drop fully empty rows
        before = len(self.df)
        self.df.dropna(subset=[self.col["review"]], inplace=True)
        logger.info(f"Dropped {before - len(self.df)} rows with empty reviews.")

        # Validate rating range
        if self.col["rating"] in self.df.columns:
            self.df[self.col["rating"]] = pd.to_numeric(
                self.df[self.col["rating"]], errors="coerce"
            )
            self.df = self.df[self.df[self.col["rating"]].between(1, 5)]

        logger.info(f"Final dataset size: {len(self.df)} records")

    def _generate_sample_data(self) -> pd.DataFrame:
        """Generate realistic sample data for testing without the actual dataset."""
        np.random.seed(42)
        
        products = [
            "Samsung Galaxy S21", "iPhone 13", "OnePlus 9",
            "Nike Running Shoes", "Adidas Ultraboost",
            "Sony WH-1000XM4 Headphones", "boAt Airdopes 441",
            "Prestige Induction Cooktop", "Instant Pot Duo",
            "Dell Inspiron Laptop", "HP Pavilion x360"
        ]
        
        positive_reviews = [
            "Excellent product! Highly satisfied with the quality.",
            "Great value for money. Very happy with this purchase.",
            "Amazing product, works perfectly. Highly recommended!",
            "Superb quality! Delivery was fast and packaging was good.",
            "Absolutely love it! Best purchase I have made this year.",
            "Fantastic! Exceeded my expectations in every way.",
        ]
        
        negative_reviews = [
            "Very disappointed. Product stopped working after 2 days.",
            "Worst purchase ever. Quality is very poor.",
            "Do not buy this. Totally waste of money.",
            "Pathetic quality. Returned it immediately.",
            "Defective product delivered. Customer service unhelpful.",
        ]
        
        neutral_reviews = [
            "Average product. Does the job but nothing special.",
            "Okay for the price. Could be better.",
            "Decent product but delivery was delayed.",
            "Works as described. Neither great nor bad.",
        ]
        
        records = []
        for _ in range(500):
            sentiment = np.random.choice(["Positive", "Negative", "Neutral"],
                                          p=[0.6, 0.25, 0.15])
            if sentiment == "Positive":
                review = np.random.choice(positive_reviews)
                rating = np.random.choice([4, 5])
            elif sentiment == "Negative":
                review = np.random.choice(negative_reviews)
                rating = np.random.choice([1, 2])
            else:
                review = np.random.choice(neutral_reviews)
                rating = 3

            records.append({
                "Product_name": np.random.choice(products),
                "Review": review,
                "Rating": rating,
                "Summary": review[:40] + "...",
                "Sentiment": sentiment
            })

        df = pd.DataFrame(records)
        
        # Save sample data
        os.makedirs("data/raw", exist_ok=True)
        df.to_csv("data/raw/sample_flipkart_reviews.csv", index=False)
        logger.info("Sample dataset generated and saved to data/raw/sample_flipkart_reviews.csv")
        
        self.df = df
        return df

    def get_stats(self) -> dict:
        """Return dataset statistics."""
        if self.df is None:
            return {}
        
        return {
            "total_records": len(self.df),
            "rating_distribution": self.df[self.col["rating"]].value_counts().to_dict(),
            "sentiment_distribution": self.df[self.col["sentiment"]].value_counts().to_dict()
            if self.col["sentiment"] in self.df.columns else {},
            "avg_review_length": self.df[self.col["review"]].str.len().mean(),
            "null_counts": self.df.isnull().sum().to_dict()
        }

    def save_processed(self, df: pd.DataFrame, path: str = None):
        """Save processed dataframe."""
        path = path or self.config["data"]["processed_path"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Processed data saved to: {path}")


if __name__ == "__main__":
    config = load_config()
    loader = FlipkartDataLoader(config)
    df = loader.load()
    print("\n📊 Dataset Statistics:")
    for k, v in loader.get_stats().items():
        print(f"  {k}: {v}")
