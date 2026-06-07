# COVID-19 Tweet Sentiment Analyzer

NLP Group Project — Semester 2, 2025/2026  
International Islamic University Malaysia (IIUM)

## Overview

This application classifies COVID-19 related text into five sentiment categories:
**Extremely Negative**, **Negative**, **Neutral**, **Positive**, **Extremely Positive**.

It compares two models side by side:
- **Baseline:** TF-IDF vectorizer + Logistic Regression
- **Advanced:** Fine-tuned DistilBERT (`distilbert-base-uncased`)

## Project Structure

```
nlp-gpro/
├── app.py                              # Streamlit UI
├── README.md                           # This file
├── system_development_section.docx     # System development report section (Fawwaz)
├── data-preprocessing/
│   ├── NLP Preprocessing.ipynb        # Data collection & preprocessing (Iqbal)
│   └── Kaggle Archive.zip             # Raw dataset (Corona NLP tweets)
├── distilbert_corona_sentiment/        # Fine-tuned DistilBERT model (Iqmal)
│   ├── config.json
│   ├── label_map.json
│   ├── model.safetensors
│   ├── test_preprocessed.csv
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── instructions-rubrics/
│   └── project-instruction-rubric.pdf
└── paper-review/
    └── paper-review-submission.pdf     # Assignment 1 submission
```

## Requirements

- Python 3.9+
- The following packages:

```
streamlit>=1.30.0
torch>=2.0.0
transformers>=4.35.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
nltk>=3.8.0
```

## Setup & Installation

### 1. Install dependencies

```bash
pip install streamlit torch transformers scikit-learn pandas numpy nltk
```

> **Note:** If you use a virtual environment (recommended):
> ```bash
> python -m venv venv
> source venv/bin/activate      # macOS/Linux
> venv\Scripts\activate         # Windows
> pip install streamlit torch transformers scikit-learn pandas numpy nltk
> ```

### 2. Download NLTK data (optional — used by baseline preprocessing)

```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

### 3. Run the app

From the `nlp-gpro/` directory:

```bash
streamlit run app.py
```

The app loads the DistilBERT model from the `distilbert_corona_sentiment/` directory.

Your browser should open at **http://localhost:8501**

## Usage

1. Type or paste any COVID-19 related tweet or text into the text area.
2. Click **Analyze Sentiment**.
3. Both the DistilBERT and baseline predictions are shown side by side with confidence scores.

## Dataset

**Coronavirus Tweets NLP Dataset** (Kaggle)  
Source: https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification  
Size: ~41,157 training tweets, 3,798 test tweets  
Classes: 5-class sentiment (Extremely Negative → Extremely Positive)

## Group Members

| Name | Role |
|------|------|
| Amer | Introduction, Literature Review, Conclusion |
| Iqbal | Data Collection & Preprocessing, Methodology |
| Iqmal | NLP Modeling (Baseline + DistilBERT), Results & Discussion |
| Fawwaz | System Development (UI), README |
