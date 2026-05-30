import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_COLUMNS,
    FEATURES,
    HIT_THRESHOLD,
    NUMERICAL_COLUMNS,
    RANDOM_STATE,
)


def load_dataset(path):
    return pd.read_csv(path)


def prepare_dataframe(df):
    df = df.copy()
    df["album_release_date"] = pd.to_datetime(df["album_release_date"], format="%Y-%m-%d")
    df["release_year"] = df["album_release_date"].dt.year
    df["release_month"] = df["album_release_date"].dt.month
    df["artist_genres"] = df["artist_genres"].fillna("Unknown")

    columns_to_drop = [
        "track_id",
        "track_name",
        "track_number",
        "artist_name",
        "album_id",
        "album_name",
        "album_release_date",
        "album_total_tracks",
    ]
    df = df.drop(columns=columns_to_drop, errors="ignore")
    df["explicit"] = df["explicit"].astype(int)
    df["is_hit"] = (df["track_popularity"] > HIT_THRESHOLD).astype(int)
    return df


def build_preprocessor():
    numerical_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )


def create_splits(df):
    X = df[FEATURES]
    y = df["is_hit"]

    X_trainval, X_val, y_trainval, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    return X_trainval, X_val, X_train, X_test, y_trainval, y_val, y_train, y_test


def preprocess_data(df):
    prepared_df = prepare_dataframe(df)
    preprocessor = build_preprocessor()
    splits = create_splits(prepared_df)
    X_trainval, X_val, X_train, X_test, y_trainval, y_val, y_train, y_test = splits

    X_trainval_processed = preprocessor.fit_transform(X_trainval)
    X_val_processed = preprocessor.transform(X_val)
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return {
        "df": prepared_df,
        "preprocessor": preprocessor,
        "X_trainval_processed": X_trainval_processed,
        "X_val_processed": X_val_processed,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "y_trainval": y_trainval,
        "y_val": y_val,
        "y_train": y_train,
        "y_test": y_test,
    }
