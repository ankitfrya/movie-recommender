"""First look at MovieLens 32M: sizes, sparsity, the long tail and the time range."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ml-32m"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def main():
    ratings = pd.read_csv(
        RAW / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    )
    movies = pd.read_csv(RAW / "movies.csv")

    n_ratings = len(ratings)
    n_users = ratings["userId"].nunique()
    n_movies = ratings["movieId"].nunique()
    print(f"Ratings: {n_ratings:,} | users: {n_users:,} | movies rated: {n_movies:,}")
    print(f"Sparsity: {100 * (1 - n_ratings / (n_users * n_movies)):.2f}% of user-movie pairs have no rating")

    dates = pd.to_datetime(ratings["timestamp"], unit="s")
    print(f"Date range: {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")

    print("\nRating values (% of all ratings):")
    print((ratings["rating"].value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    print(f"Average rating: {ratings['rating'].mean():.2f}")

    per_user = ratings.groupby("userId").size()
    print("\nRatings per user:")
    print(per_user.describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())

    per_movie = ratings.groupby("movieId").size().sort_values(ascending=False)
    print("\nRatings per movie:")
    print(per_movie.describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())
    print(f"Movies with fewer than 10 ratings: {100 * (per_movie < 10).mean():.1f}%")
    top_1pct = per_movie.head(max(1, int(0.01 * len(per_movie)))).sum() / n_ratings
    print(f"Top 1% of movies account for {100 * top_1pct:.1f}% of all ratings")

    top = per_movie.head(10).rename("n_ratings").reset_index().merge(movies[["movieId", "title"]], on="movieId")
    top = top.sort_values("n_ratings", ascending=False)
    print("\nMost-rated movies:")
    print(top[["title", "n_ratings"]].to_string(index=False))

    print("\nRatings per year:")
    print(dates.dt.year.value_counts().sort_index().to_string())

    # Two charts saved to the reports folder
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(range(1, len(per_movie) + 1), per_movie.values)
    ax.set_xlabel("Movie rank (1 = most rated)")
    ax.set_ylabel("Number of ratings")
    ax.set_title("The long tail: a few movies get most of the ratings")
    fig.tight_layout()
    fig.savefig(REPORTS / "long_tail.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    ratings["rating"].value_counts().sort_index().plot.bar(ax=ax)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of ratings")
    ax.set_title("How people rate")
    fig.tight_layout()
    fig.savefig(REPORTS / "rating_values.png", dpi=120)
    print(f"\nSaved charts to {REPORTS}")


if __name__ == "__main__":
    main()