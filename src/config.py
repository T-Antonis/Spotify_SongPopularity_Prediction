from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "spotify_data_clean.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
HIT_THRESHOLD = 60

FEATURES = [
    "album_type",
    "explicit",
    "artist_popularity",
    "artist_followers",
    "artist_genres",
    "track_duration_min",
    "release_year",
    "release_month",
]

CATEGORICAL_COLUMNS = ["artist_genres", "album_type"]
NUMERICAL_COLUMNS = [
    "explicit",
    "artist_popularity",
    "artist_followers",
    "track_duration_min",
    "release_year",
    "release_month",
]
