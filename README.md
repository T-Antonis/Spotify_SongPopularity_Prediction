# Predicting Spotify Song Popularity

This project explores a Spotify tracks dataset and builds machine learning models to predict whether a song is likely to become a "hit".

The workflow combines exploratory data analysis, feature engineering, preprocessing, model comparison, hyperparameter tuning, and final model evaluation. The project was originally developed in a notebook environment and then organized into a clean GitHub-ready Python project.

## Project Overview

We analyze a dataset of more than 8,500 Spotify tracks and investigate how different song and artist attributes relate to track popularity.

The main objective is to classify songs into two categories:

- **Hit song**: track popularity greater than 60
- **Non-hit song**: track popularity less than or equal to 60

We compare several machine learning models and evaluate how well they can predict the target class.

## Dataset

The dataset contains Spotify track, album, and artist-level information, including:

- Track popularity
- Explicit content flag
- Artist popularity
- Artist followers
- Artist genres
- Album type
- Album release date
- Track duration

The dataset file is expected to be placed inside the `data/` directory.

Example expected path:

```text
data/spotify_data_clean.csv
```

## Repository Structure

```text
Spotify_Song_Popularity_Prediction/
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── outputs/
│   ├── popularity_distribution.png
│   ├── top_artists.png
│   ├── top_genres.png
│   ├── explicit_vs_popularity.png
│   ├── duration_vs_popularity.png
│   ├── album_type_popularity.png
│   └── correlation_heatmap.png
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── exploratory_analysis.py
│   ├── model_training.py
│   └── main.py
├── .gitignore
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Methodology

### 1. Exploratory Data Analysis

We first inspect the dataset structure, missing values, and feature distributions.

The analysis focuses on:

- Distribution of track popularity
- Top artists by average popularity
- Top genres by average popularity
- Popularity differences between explicit and non-explicit tracks
- Relationship between duration and popularity
- Average popularity by album type
- Correlation between numerical features

Key observations from the analysis:

- Most songs have low to medium popularity.
- A smaller group of tracks reaches high popularity scores.
- Artist popularity has a meaningful positive relationship with track popularity.
- Artist followers are not always a reliable direct indicator of song success.
- Explicit tracks show slightly higher average popularity in this dataset.
- Most popular tracks tend to fall within a typical commercial song duration range.
- Album tracks appear to perform better on average than singles.

## Preprocessing

The preprocessing pipeline includes:

- Converting album release date into datetime format
- Extracting release year and release month
- Filling missing artist genre values with `"Unknown"`
- Dropping ID/name columns that are not useful for model training
- Converting the `explicit` column into binary format
- Creating the target variable `is_hit`
- Scaling numerical features
- One-hot encoding categorical features

The final feature set includes:

```text
album_type
explicit
artist_popularity
artist_followers
artist_genres
track_duration_min
release_year
release_month
```

## Models

We trained and compared the following classifiers:

- K-Nearest Neighbors
- Logistic Regression
- Multi-Layer Perceptron
- Support Vector Classifier
- Decision Tree
- Random Forest

After baseline comparison, we used `GridSearchCV` to tune the models and select stronger configurations.

## Results

### Baseline Validation Results

| Model | F1-score |
|---|---:|
| KNN | 0.7280 |
| Logistic Regression | 0.7214 |
| MLP | 0.7212 |
| SVC | 0.7588 |
| Decision Tree | 0.6842 |
| Random Forest | 0.7412 |

The Support Vector Classifier performed best in the initial baseline comparison.

### Tuned Validation Results

| Model | F1-score |
|---|---:|
| KNN | 0.7304 |
| Logistic Regression | 0.7214 |
| MLP | 0.7399 |
| SVC | 0.7559 |
| Decision Tree | 0.7550 |
| Random Forest | 0.7682 |

After hyperparameter tuning, the Random Forest model achieved the best validation F1-score.

### Final Test Results

| Model | F1-score | Accuracy |
|---|---:|---:|
| KNN | 0.7819 | 0.80 |
| Logistic Regression | 0.7467 | 0.75 |
| MLP | 0.8092 | 0.82 |
| SVC | 0.7686 | 0.76 |
| Decision Tree | 0.7577 | 0.74 |
| Random Forest | 0.8102 | 0.80 |

The final evaluation shows that the **Random Forest** and **MLP** models achieved the strongest performance, with Random Forest reaching an F1-score of approximately **0.81**.

## Visual Results

The generated plots are stored in the `outputs/` directory.

Examples:

```markdown
![Popularity Distribution](outputs/popularity_distribution.png)
![Correlation Heatmap](outputs/correlation_heatmap.png)
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/spotify-song-popularity-prediction.git
cd spotify-song-popularity-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the dataset in the `data/` directory:

```text
data/spotify_data_clean.csv
```

### 5. Run the full pipeline

```bash
python src/main.py
```

You can also run each stage separately:

```bash
python src/exploratory_analysis.py
python src/model_training.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## What We Learned

This project shows that song popularity prediction depends on a combination of artist-level, track-level, and album-level features.

The most important takeaways are:

- Artist popularity is one of the strongest available signals.
- Popularity prediction is not only about follower count.
- Feature engineering from release dates improves the dataset representation.
- Hyperparameter tuning can noticeably improve model performance.
- Ensemble models such as Random Forest are strong candidates for this type of structured tabular classification problem.

## Future Improvements

Possible future extensions include:

- Adding audio features such as danceability, energy, tempo, valence, and acousticness.
- Using Spotify API data to enrich the dataset.
- Applying feature importance analysis with SHAP.
- Testing gradient boosting models such as XGBoost or LightGBM.
- Building a small dashboard for interactive song popularity prediction.

## Author

Developed as a machine learning portfolio project focused on Spotify data analysis and hit song classification.
