from config import DATA_PATH
from data_preprocessing import load_dataset
from exploratory_analysis import run_eda
from model_training import run_training


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Place the Spotify CSV file in the data/ directory and name it spotify_data_clean.csv."
        )

    df = load_dataset(DATA_PATH)
    run_eda(df)
    run_training()


if __name__ == "__main__":
    main()
