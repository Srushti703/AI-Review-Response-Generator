# 🤖 AI Review Response Generator
### Flipkart Product Reviews — Intelligent Response System

---

## 📁 Project Structure

```
ai_review_response_generator/
├── data/
│   ├── raw/                    # Original Flipkart CSV dataset
│   ├── processed/              # Cleaned & preprocessed data
│   └── augmented/              # Augmented training data
├── models/
│   ├── saved_models/           # Trained model checkpoints
│   └── vectorizers/            # TF-IDF / embedding files
├── src/
│   ├── data_loader.py          # Dataset loading & validation
│   ├── preprocessor.py         # Text cleaning & preprocessing
│   ├── sentiment_analyzer.py   # Sentiment classification
│   ├── response_generator.py   # Core response generation
│   ├── train.py                # Model training pipeline
│   ├── evaluate.py             # Evaluation metrics
│   └── utils.py                # Helper functions
├── config/
│   └── config.yaml             # All hyperparameters & settings
├── notebooks/
│   └── EDA.ipynb               # Exploratory Data Analysis
├── tests/
│   └── test_pipeline.py        # Unit tests
├── app.py                      # Streamlit / CLI demo app
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place dataset
cp flipkart_reviews.csv data/raw/

# 3. Run full pipeline
python src/train.py

# 4. Generate a response
python app.py

# 5. Launch Streamlit UI
streamlit run app.py
```

---

## 🧠 Algorithms Used

| Stage | Algorithm | Why |
|---|---|---|
| Sentiment Analysis | VADER + RoBERTa | Fast + accurate |
| Text Classification | Logistic Regression / XGBoost | Rating prediction |
| Response Generation | T5 / Template + GPT-style | Best quality |
| Similarity Search | TF-IDF + Cosine Similarity | Retrieve similar responses |
| Evaluation | BLEU, ROUGE, BERTScore | Standard NLG metrics |
