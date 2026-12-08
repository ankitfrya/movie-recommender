"""Convert the raw MovieLens 32M files to Parquet and split them by time.

train:      before 2022-07-01
validation: 2022-07-01 to 2022-12-31
test:       2023-01-01 onward  (kept untouched until the very end)

Splitting by time, never randomly, means a model is always judged on the future,
as it would be in production, and never sees ratings from after the moment it predicts.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ml-32m"
OUT = ROOT / "data" / "processed"

VAL_START = int(pd.Timestamp("2022-07-01").timestamp())
TEST_START = int(pd.Timestamp("2023-01-01").timestamp())
LIKED = 4.0   # a rating at or above this counts as "liked"


def describe(name, df, train):
    users_seen = df["userId"].isin(train["userId"].unique())
    movies_seen = df["movieId"].isin(train["movieId"].unique())
    liked = df["rating"] >= LIKED
    print(f"\n{name}: {len(df):,} ratings, {df['userId'].nunique():,} users, {df['movieId'].nunique():,} movies")
    print(f"  from {pd.to_datetime(df['timestamp'].min(), unit='s'):%Y-%m-%d} "
          f"to {pd.to_datetime(df['timestamp'].max(), unit='s'):%Y-%m-%d}")
    print(f"  ratings from users never seen in train:  {100 * (~users_seen).mean():.1f}%")
    print(f"  ratings of movies never seen in train:   {100 * (~movies_seen).mean():.1f}%")
    print(f"  liked ratings (>= {LIKED}):                  {100 * liked.mean():.1f}%")
    eligible = df.loc[liked & users_seen, "userId"].nunique()
    print(f"  users we can evaluate (known user with a liked rating): {eligible:,}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(
        RAW / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    )
    train = ratings[ratings["timestamp"] < VAL_START]
    val = ratings[(ratings["timestamp"] >= VAL_START) & (ratings["timestamp"] < TEST_START)]
    test = ratings[ratings["timestamp"] >= TEST_START]

    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_parquet(OUT / f"{name}.parquet", index=False)
    pd.read_csv(RAW / "movies.csv").to_parquet(OUT / "movies.parquet", index=False)

    print(f"train: {len(train):,} ratings, {train['userId'].nunique():,} users, {train['movieId'].nunique():,} movies")
    describe("val", val, train)
    describe("test", test, train)
    print(f"\nSaved Parquet files to {OUT}")


if __name__ == "__main__":
    main()