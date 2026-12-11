"""Step 2 of the two-stage recommender: add features to the candidate table.

For every (person, candidate movie) row we describe the movie, the person, and how well the
two fit together, using ONLY ratings from before that row's cutoff date (no peeking at the future).

Input:  data/processed/ranker_candidates.parquet   (from build_ranker_table.py)
Output: data/processed/ranker_features.parquet
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import LIKED

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

MOVIE_FEATURES = ["pop_all", "pop_recent", "recent_share", "movie_avg_rating", "movie_like_rate", "movie_age"]
USER_FEATURES = ["user_n_ratings", "user_n_recent", "user_avg_rating", "user_like_rate",
                 "days_since_last", "user_taste"]
PAIR_FEATURES = ["genre_affinity", "rank_a", "rank_b", "score_b", "in_a", "in_b"]


def ts(date):
    return int(pd.Timestamp(date).timestamp())


def add_features(part, allr, cutoff, movies, release_year, genre_matrix, movie_row):
    start = pd.Timestamp(cutoff)
    T = ts(start)
    recent_start = ts(start - pd.DateOffset(months=6))
    hist = allr[allr["timestamp"] < T]            # everything known at the cutoff

    # --- movie features ---
    by_movie = hist.groupby("movieId")
    stats = pd.DataFrame({"pop_all": by_movie.size(), "movie_avg_rating": by_movie["rating"].mean()})
    stats["movie_like_rate"] = (hist["rating"] >= LIKED).groupby(hist["movieId"]).mean()
    recent = hist[hist["timestamp"] >= recent_start].groupby("movieId").size()
    stats["pop_recent"] = recent.reindex(stats.index).fillna(0)
    stats["recent_share"] = stats["pop_recent"] / stats["pop_all"]
    stats["pop_pct"] = stats["pop_all"].rank(pct=True)       # 1.0 = most-rated movie

    # --- person features ---
    users = part["userId"].unique()
    hu = hist[hist["userId"].isin(users)]
    by_user = hu.groupby("userId")
    ustats = pd.DataFrame({
        "user_n_ratings": by_user.size(),
        "user_avg_rating": by_user["rating"].mean(),
        "user_like_rate": (hu["rating"] >= LIKED).groupby(hu["userId"]).mean(),
        "days_since_last": (T - by_user["timestamp"].max()) / 86400,
    })
    ustats["user_n_recent"] = hu[hu["timestamp"] >= recent_start].groupby("userId").size() \
        .reindex(ustats.index).fillna(0)
    liked_u = hu[hu["rating"] >= LIKED]
    ustats["user_taste"] = liked_u["movieId"].map(stats["pop_pct"]).groupby(liked_u["userId"]).mean() \
        .reindex(ustats.index)                                # higher = likes more mainstream movies

    # --- person x movie fit: how much of the person's liked movies share this movie's genres ---
    urow = pd.Series(np.arange(len(ustats)), index=ustats.index)
    lu = liked_u[liked_u["movieId"].isin(movie_row.index)]
    U = sparse.csr_matrix(
        (np.ones(len(lu), dtype=np.float32), (lu["userId"].map(urow).to_numpy(), lu["movieId"].map(movie_row).to_numpy())),
        shape=(len(ustats), genre_matrix.shape[0]),
    )
    profile = (U @ genre_matrix).toarray()
    share = profile / np.maximum(profile.sum(axis=1, keepdims=True), 1)
    genres_dense = genre_matrix.toarray()
    ur = part["userId"].map(urow).to_numpy()
    mr = part["movieId"].map(movie_row).to_numpy()
    rows_g = genres_dense[mr]
    affinity = (share[ur] * rows_g).sum(axis=1) / np.maximum(rows_g.sum(axis=1), 1)

    out = part.merge(stats[["pop_all", "pop_recent", "recent_share", "movie_avg_rating", "movie_like_rate"]],
                     left_on="movieId", right_index=True, how="left")
    out = out.merge(ustats, left_on="userId", right_index=True, how="left")
    out["movie_age"] = (start.year - out["movieId"].map(release_year)).clip(lower=0)
    out["genre_affinity"] = affinity
    out["in_a"] = out["rank_a"].notna().astype(int)
    out["in_b"] = out["rank_b"].notna().astype(int)
    return out


def signal_table(df):
    """How often candidates were liked when a feature is low vs high (a quick look for signal)."""
    rows = []
    for f in MOVIE_FEATURES + USER_FEATURES + ["genre_affinity", "score_b"]:
        x = df[f]
        lo, hi = x.quantile([0.25, 0.75])
        rows.append({
            "feature": f,
            "liked % (lowest 25%)": round(100 * df.loc[x <= lo, "label"].mean(), 1),
            "liked % (highest 25%)": round(100 * df.loc[x >= hi, "label"].mean(), 1),
            "missing %": round(100 * x.isna().mean(), 1),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    t0 = time.time()
    cand = pd.read_parquet(DATA / "ranker_candidates.parquet")
    allr = pd.concat([pd.read_parquet(DATA / "train.parquet"), pd.read_parquet(DATA / "val.parquet")],
                     ignore_index=True)
    movies = pd.read_parquet(DATA / "movies.parquet")
    release_year = pd.to_numeric(movies["title"].str.strip().str.extract(r"\((\d{4})\)\s*$")[0]) \
        .set_axis(movies["movieId"])
    # movies x genres matrix (1 if the movie has that genre)
    genre_lists = movies["genres"].str.split("|")
    vocab = sorted({g for gs in genre_lists for g in gs if g != "(no genres listed)"})
    gidx = {g: i for i, g in enumerate(vocab)}
    r, c = [], []
    for row, gs in enumerate(genre_lists):
        for g in gs:
            if g in gidx:
                r.append(row)
                c.append(gidx[g])
    genre_matrix = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(movies), len(vocab)))
    movie_row = pd.Series(np.arange(len(movies)), index=movies["movieId"])
    print(f"{len(vocab)} genres, {len(movies):,} movies")

    parts = []
    for cutoff, part in cand.groupby("cutoff", sort=True):
        parts.append(add_features(part, allr, cutoff, movies, release_year, genre_matrix, movie_row))
        print(f"  {cutoff}: {len(part):,} rows ({time.time() - t0:.0f}s)")
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DATA / "ranker_features.parquet", index=False)

    print(f"\nSaved {len(out):,} rows x {out.shape[1]} columns to {DATA / 'ranker_features.parquet'}")
    print("\nFirst look at signal (all cutoffs together):")
    signal_table(out)


if __name__ == "__main__":
    main()