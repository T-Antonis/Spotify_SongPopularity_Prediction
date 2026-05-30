import matplotlib.pyplot as plt
import seaborn as sns

from config import OUTPUT_DIR
from data_preprocessing import load_dataset


def save_plot(filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def run_eda(df):
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())

    plt.figure(figsize=(8, 5))
    sns.histplot(df["track_popularity"], bins=40, kde=True)
    plt.title("Distribution of Track Popularity")
    plt.xlabel("Track Popularity")
    plt.ylabel("Count")
    save_plot("popularity_distribution.png")

    top_artists = df.groupby("artist_name")["track_popularity"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=top_artists.values, y=top_artists.index)
    plt.title("Top 10 Artists by Average Track Popularity")
    plt.xlabel("Average Popularity")
    plt.ylabel("Artist Name")
    save_plot("top_artists.png")

    top_genres = df.groupby("artist_genres")["track_popularity"].mean().sort_values(ascending=False).head(10)
    top_genres.index = top_genres.index.str.slice(0, 25) + "..."
    plt.figure(figsize=(9, 5))
    sns.barplot(x=top_genres.values, y=top_genres.index)
    plt.title("Top 10 Genres by Average Track Popularity")
    plt.xlabel("Average Popularity")
    plt.ylabel("Genre")
    save_plot("top_genres.png")

    plt.figure(figsize=(7, 5))
    sns.barplot(x="explicit", y="track_popularity", data=df)
    plt.title("Track Popularity vs Explicit Content")
    plt.xlabel("Explicit Content")
    plt.ylabel("Popularity")
    save_plot("explicit_vs_popularity.png")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x="track_duration_min", y="track_popularity", data=df, alpha=0.6)
    plt.title("Track Duration vs Popularity")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Popularity")
    save_plot("duration_vs_popularity.png")

    plt.figure(figsize=(7, 5))
    sns.barplot(data=df, x="album_type", y="track_popularity", estimator="mean")
    plt.title("Average Popularity by Album Type")
    plt.xlabel("Album Type")
    plt.ylabel("Average Popularity")
    save_plot("album_type_popularity.png")

    numerical_df = df.select_dtypes(include="number")
    plt.figure(figsize=(15, 6))
    sns.heatmap(numerical_df.corr(), annot=True)
    save_plot("correlation_heatmap.png")

    print("\nCorrelation matrix:")
    print(numerical_df.corr())


if __name__ == "__main__":
    from config import DATA_PATH
    dataset = load_dataset(DATA_PATH)
    run_eda(dataset)
