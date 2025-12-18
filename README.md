# Game Spike Predictor

A machine learning system that predicts short-term surges in video game popularity by analyzing social media activity and streaming viewership patterns.

## Project Overview

This project investigates whether Twitter/X activity and Twitch viewership can predict player count spikes on Steam. By combining sentiment analysis, time-series features, and event data, predictive models were built to help content creators and game developers anticipate trending games.

## Key Features

- **Multi-Platform Data Integration**: Combined data from Twitter/X (~40,000 tweets), Twitch (daily viewership), and Steam (player counts) across 15 games
- **Sentiment Analysis**: Implemented transformer-based sentiment scoring using HuggingFace's RoBERTa model
- **Feature Engineering**: Created time-series features including rolling averages, z-scores, and event-based indicators
- **Model Comparison**: Evaluated Logistic Regression, Random Forest, and XGBoost classifiers

## Tech Stack

- **Languages**: Python
- **Libraries**: pandas, scikit-learn, XGBoost, transformers (HuggingFace), NLTK
- **ML Models**: Logistic Regression, Random Forest, XGBoost
- **Data Processing**: ftfy, langdetect, VADER sentiment analysis

## Results

- **Best Model**: Logistic Regression with engineered features
- **Performance**: 93% accuracy, 100% precision, 82% recall on spike detection
- **Key Finding**: Feature engineering (rolling averages, momentum indicators) improved accuracy from 65% to 93%

## Dataset

- **Games Analyzed**: Apex Legends, Baldur's Gate 3, Dead by Daylight, Elden Ring, Marvel Rivals, and 10+ others
- **Time Period**: 150+ days of data per game
- **Data Sources**:
  - Twitter/X: Manual scraping with browser extensions
  - Twitch: SullyGnome API
  - Steam: SteamDB API

## Setup & Usage

1. Clone the repository:

```bash
git clone https://github.com/cs418-fa25/game-spike-predictor.git
```

2. Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost transformers ftfy langdetect matplotlib seaborn
```

3. Run the notebooks:
   - `merge_data.ipynb`: Process and merge raw data
   - `train_model.ipynb`: Train and evaluate models
   - `analysis.ipynb`: View summarized findings and results
