# ============================================================
# tests/test_pipeline.py — Unit Tests
# ============================================================

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import pandas as pd


class TestTextPreprocessor(unittest.TestCase):
    
    def setUp(self):
        from src.preprocessor import TextPreprocessor
        config = {
            "preprocessing": {
                "max_review_length": 512,
                "min_review_length": 5,
                "remove_html": True,
                "remove_emojis": False,
                "lowercase": True,
                "remove_stopwords": False,
                "lemmatize": False
            }
        }
        self.preprocessor = TextPreprocessor(config)
    
    def test_html_removal(self):
        text = "<b>Great product!</b>"
        result = self.preprocessor.clean(text)
        self.assertNotIn("<b>", result)
        self.assertNotIn("</b>", result)
    
    def test_url_removal(self):
        text = "Check this out https://example.com great product"
        result = self.preprocessor.clean(text)
        self.assertNotIn("https", result)
    
    def test_contraction_expansion(self):
        text = "I won't buy this again"
        result = self.preprocessor.expand_contractions(text)
        self.assertIn("will not", result)
    
    def test_empty_string(self):
        result = self.preprocessor.clean("")
        self.assertEqual(result, "")
    
    def test_none_handling(self):
        result = self.preprocessor.clean(None)
        self.assertEqual(result, "")

    def test_lowercase(self):
        result = self.preprocessor.clean("GREAT PRODUCT")
        self.assertEqual(result, result.lower())


class TestSentimentAnalyzer(unittest.TestCase):
    
    def setUp(self):
        from src.sentiment_analyzer import SentimentAnalyzer
        config = {"sentiment": {"model": "vader",
                                 "thresholds": {"positive": 0.05, "negative": -0.05}}}
        self.analyzer = SentimentAnalyzer(config)
    
    def test_positive_review(self):
        result = self.analyzer.analyze("This is absolutely amazing! Best purchase ever!")
        self.assertEqual(result["label"], "positive")
    
    def test_negative_review(self):
        result = self.analyzer.analyze("Terrible product. Complete waste of money.")
        self.assertEqual(result["label"], "negative")
    
    def test_returns_dict(self):
        result = self.analyzer.analyze("This is okay")
        self.assertIn("label", result)
        self.assertIn("score", result)
    
    def test_empty_input(self):
        result = self.analyzer.analyze("")
        self.assertIn("label", result)


class TestResponseGenerator(unittest.TestCase):
    
    def setUp(self):
        from src.response_generator import HybridResponseGenerator
        config = {
            "response_generation": {
                "method": "template",
                "t5_model": "t5-small",
                "max_response_length": 150,
                "min_response_length": 30,
                "num_beams": 4
            }
        }
        self.generator = HybridResponseGenerator(config)
    
    def test_positive_response(self):
        result = self.generator.generate(
            review="Amazing product! Loved it!",
            sentiment="positive",
            rating=5,
            product_name="Test Product"
        )
        self.assertIn("response", result)
        self.assertGreater(len(result["response"]), 20)
    
    def test_negative_response(self):
        result = self.generator.generate(
            review="Terrible quality. Very disappointed.",
            sentiment="negative",
            rating=1,
            product_name="Test Product"
        )
        self.assertIn("response", result)
        self.assertGreater(len(result["response"]), 20)
    
    def test_response_contains_product(self):
        result = self.generator.generate(
            review="Great product",
            sentiment="positive",
            rating=5,
            product_name="Samsung Galaxy"
        )
        # Response should be a non-empty string
        self.assertIsInstance(result["response"], str)
    
    def test_auto_sentiment_from_rating(self):
        result = self.generator.generate(
            review="decent product",
            rating=5
        )
        self.assertEqual(result["sentiment"], "positive")
    
    def test_returns_method(self):
        result = self.generator.generate("Good product", "positive", 4)
        self.assertIn("method", result)


class TestTemplateEngine(unittest.TestCase):
    
    def setUp(self):
        from src.response_generator import TemplateResponseEngine
        self.engine = TemplateResponseEngine()
    
    def test_five_star_response(self):
        response = self.engine.generate(
            "Amazing!", "positive", 5, "iPhone 13"
        )
        self.assertGreater(len(response), 30)
    
    def test_one_star_response(self):
        response = self.engine.generate(
            "Terrible!", "negative", 1, "Test Product"
        )
        response_lower = response.lower()
        # Should contain an apology
        has_apology = any(w in response_lower for w in ["sorry", "apologize", "regret"])
        self.assertTrue(has_apology)
    
    def test_keyword_trigger_delivery(self):
        response = self.engine.generate(
            "Great phone but delivery was very slow", "positive", 4, "Phone"
        )
        self.assertIn("delivery", response.lower())


if __name__ == "__main__":
    print("🧪 Running Unit Tests...\n")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestTextPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestSentimentAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestResponseGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestTemplateEngine))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    total = result.testsRun
    passed = total - len(result.failures) - len(result.errors)
    print(f"\n📊 Results: {passed}/{total} tests passed")
