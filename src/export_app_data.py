"""Step 1 of the demo page: export the small files the page needs.

The page cannot hold 32 million ratings, so it ships only compact files in app_data/:
  movies_table.parquet    the 10,000 most-rated movies with the features the lean ranker uses (as of mid-October 2023)
  neighbors.parquet       for each of those movies, its 50 most similar movies (learned from the last 2 years of likes)
  lean_ranker.joblib      the lean gradient boosting ranker (movie features + list positions, no rating history needed)
  walkthroughs.json       200 randomly chosen people from the 2023 test, with what each method suggested
                          (random, not picked for good results)

MovieLens data is for non-commercial use and must be credited: Harper and Konstan (2015), "The MovieLens
Datasets: History and Context", ACM TiiS 5(4).
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, SEED
from build_ranker_features import add_features
from build_ranker_table import build_snapshot
from final_test import FINAL_FEATURES, LEAN_FEATURES, fit
from hybrid import N_ITEMS, likes_matrix, similarity_from

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "app_data"

AS_OF = "2023-10-14"          # the day after the last rating in the data
TEST_CUTOFF = "2023-01-01"
NEIGHBORS = 50
N_PEOPLE = 200


def ts(date):
    return int(pd.Timestamp(date).timestamp())


def movie_table(allr, movies, release_year):
    start = pd.Timestamp(AS_OF)
    recent_start = ts(start - pd.DateOffset(months=6))
    by_movie = allr.groupby("movieId")
    stats = pd.DataFrame({"pop_all": by_movie.size(), "movie_avg_rating": by_movie["rating"].mean()})
    stats["movie_like_rate"] = (allr["rating"] >= LIKED).groupby(allr["movieId"]).mean()
    recent = allr[allr["timestamp"] >= recent_start].groupby("movieId").size()
    stats["pop_recent"] = recent.reindex(stats.index).fillna(0)
    stats["recent_share"] = stats["pop_recent"] / stats["pop_all"]
    table = stats.loc[stats["pop_all"].nlargest(N_ITEMS).index].reset_index()
    table = table.merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")
    table["movie_age"] = (start.year - table["movieId"].map(release_year)).clip(lower=0)
    table["recent_rank"] = table["pop_recent"].rank(ascending=False, method="first").astype(int)
    return table.sort_values("pop_all", ascending=False).reset_index(drop=True)


def neighbor_table(allr, items):
    start = pd.Timestamp(AS_OF)
    sim_start = ts(start - pd.DateOffset(years=2))
    item_pos = pd.Series(np.arange(len(items)), index=items)
    users = allr["userId"].unique()
    user_pos = pd.Series(np.arange(len(users)), index=users)
    likes = allr[(allr["timestamp"] >= sim_start) & (allr["rating"] >= LIKED) & allr["movieId"].isin(items)]
    S = similarity_from(likes_matrix(likes, user_pos, item_pos, len(users), len(items)), len(items))
    parts = []
    for a in range(0, len(items), 1000):
        block = S[a:a + 1000]
        idx = np.argpartition(-block, NEIGHBORS, axis=1)[:, :NEIGHBORS]
        vals = np.take_along_axis(block, idx, axis=1)
        part = pd.DataFrame({
            "movieId": np.repeat(items[a:a + 1000], NEIGHBORS),
            "neighbor": items[idx.ravel()],
            "similarity": vals.ravel().astype(np.float32),
        })
        parts.append(part[part["similarity"] > 0])
    return pd.concat(parts, ignore_index=True)


def genre_inputs(movies):
    genre_lists = movies["genres"].str.split("|")
    vocab = sorted({g for gs in genre_lists for g in gs if g != "(no genres listed)"})
    gidx = {g: i for i, g in enumerate(vocab)}
    r, c = [], []
    for row, gs in enumerate(genre_lists):
        for g in gs:
            if g in gidx:
                r.append(row)
                c.append(gidx[g])
    matrix = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(movies), len(vocab)))
    return matrix, pd.Series(np.arange(len(movies)), index=movies["movieId"])


def walkthroughs(allr, movies, release_year, final_model):
    rng = np.random.default_rng(SEED)
    snap = build_snapshot(allr, TEST_CUTOFF, np.random.default_rng(SEED))
    genre_matrix, movie_row = genre_inputs(movies)
    df = add_features(snap, allr, TEST_CUTOFF, movies, release_year, genre_matrix, movie_row)
    df["score_b_rel"] = df["score_b"] / df.groupby("userId")["score_b"].transform("max")
    df["p"] = final_model.predict_proba(df[FINAL_FEATURES])[:, 1]

    T = ts(TEST_CUTOFF)
    T_end = ts(pd.Timestamp(TEST_CUTOFF) + pd.DateOffset(months=6))
    titles = movies.set_index("movieId")["title"]
    n_before = df.groupby("userId")["user_n_ratings"].first()
    window = allr[(allr["timestamp"] >= T) & (allr["timestamp"] < T_end) & (allr["rating"] >= LIKED)]
    n_later = window.groupby("userId").size()
    ok = n_before[(n_before >= 30) & (n_before <= 500)].index.intersection(n_later[n_later >= 3].index)
    chosen = rng.choice(ok.to_numpy(), size=min(N_PEOPLE, len(ok)), replace=False)

    before = allr[allr["userId"].isin(chosen) & (allr["timestamp"] < T)] \
        .sort_values(["rating", "timestamp"], ascending=False)
    later = window[window["userId"].isin(chosen)].sort_values("rating", ascending=False)
    people, hits_pop, hits_rank = [], 0, 0
    for i, u in enumerate(chosen, 1):
        rows = df[df["userId"] == u]
        pop = rows[rows["rank_a"] <= K].sort_values("rank_a")["movieId"].tolist()
        rank = rows.sort_values("p", ascending=False).head(K)["movieId"].tolist()
        liked_ids = set(later.loc[later["userId"] == u, "movieId"])
        hits_pop += any(m in liked_ids for m in pop)
        hits_rank += any(m in liked_ids for m in rank)
        mine_before = before[before["userId"] == u].head(8)
        mine_later = later[later["userId"] == u].head(12)
        people.append({
            "name": f"Person {i}",
            "n_ratings_before": int(n_before[u]),
            "liked_before": [{"title": str(titles.get(int(m), "?")), "rating": float(r)}
                             for m, r in zip(mine_before["movieId"], mine_before["rating"])],
            "popularity": [{"title": str(titles.get(int(m), "?")), "hit": bool(m in liked_ids)} for m in pop],
            "ranker": [{"title": str(titles.get(int(m), "?")), "hit": bool(m in liked_ids)} for m in rank],
            "liked_later": [{"title": str(titles.get(int(m), "?")), "rating": float(r),
                             "by_popularity": bool(m in pop), "by_ranker": bool(m in rank)}
                            for m, r in zip(mine_later["movieId"], mine_later["rating"])],
            "n_liked_later": int(len(liked_ids)),
        })
    meta = {"cutoff": TEST_CUTOFF, "people": len(people),
            "hit_rate_popularity": round(hits_pop / len(people), 3), "hit_rate_ranker": round(hits_rank / len(people), 3)}
    return {"meta": meta, "people": people}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    allr = pd.concat([pd.read_parquet(DATA / f"{n}.parquet") for n in ("train", "val", "test")], ignore_index=True)
    movies = pd.read_parquet(DATA / "movies.parquet")
    release_year = pd.to_numeric(movies["title"].str.strip().str.extract(r"\((\d{4})\)\s*$")[0]) \
        .set_axis(movies["movieId"])

    table = movie_table(allr, movies, release_year)
    table.to_parquet(OUT / "movies_table.parquet", index=False)
    print(f"movies_table: {len(table):,} movies ({time.time() - t0:.0f}s)")

    neighbors = neighbor_table(allr, table["movieId"].to_numpy())
    neighbors.to_parquet(OUT / "neighbors.parquet", index=False)
    print(f"neighbors: {len(neighbors):,} rows ({time.time() - t0:.0f}s)")

    train_df = pd.read_parquet(DATA / "ranker_features.parquet")
    train_df["score_b_rel"] = train_df["score_b"] / train_df.groupby(["cutoff", "userId"])["score_b"].transform("max")
    joblib.dump({"model": fit(train_df, LEAN_FEATURES), "features": LEAN_FEATURES}, OUT / "lean_ranker.joblib")
    final_model = fit(train_df, FINAL_FEATURES)
    print(f"models trained ({time.time() - t0:.0f}s)")

    data = walkthroughs(allr, movies, release_year, final_model)
    with open(OUT / "walkthroughs.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"walkthroughs: {data['meta']} ({time.time() - t0:.0f}s)")

    print("\nFiles in app_data/:")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name:<24} {p.stat().st_size / 1e6:6.1f} MB")

    titles = table.set_index("movieId")["title"]
    print("\nSanity check, closest movies to the three most-rated ones:")
    for m in table["movieId"].head(3):
        near = neighbors[neighbors["movieId"] == m].sort_values("similarity", ascending=False).head(5)
        print(f"  {titles[m]}")
        for n, s in zip(near["neighbor"], near["similarity"]):
            print(f"      {s:.2f}  {titles[n]}")
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()