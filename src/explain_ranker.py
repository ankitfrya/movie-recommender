"""Why does the ranker win? Three questions, all on the validation period:

1. For which kinds of people does it beat the simple 5 + 5 mix?
2. Which parts of the model matter? (retrain with a group of features removed)
3. Where do its 10 suggestions come from: recent popularity, collaborative filtering, or both?
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from baselines import K, LIKED, SEED, evaluate
from interleave import blend
from segments import per_user_scores
from train_ranker import FEATURES, VALIDATION_CUTOFF, ordered_lists

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

MOVIE_FEATURES = ["pop_all", "pop_recent", "recent_share", "movie_avg_rating", "movie_like_rate", "movie_age"]
CF_FEATURES = ["rank_b", "score_b_rel", "in_b"]
PERSON_FEATURES = ["user_n_ratings", "user_n_recent", "user_avg_rating", "user_like_rate",
                   "days_since_last", "user_taste"]


def compare(df, group_col):
    rows = []
    for name, g in df.groupby(group_col, observed=True):
        d = g["hit_ranker"] - g["hit_mix"]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        diff = d.mean()
        verdict = "Ranker" if (diff > 2 * se and diff > 0) else "Simple mix" if (diff < -2 * se and diff < 0) else "no clear winner"
        rows.append({
            "Group": name, "People": len(g),
            "Popularity %": round(100 * g["hit_pop"].mean(), 1),
            "Simple mix %": round(100 * g["hit_mix"].mean(), 1),
            "Ranker %": round(100 * g["hit_ranker"].mean(), 1),
            "Ranker minus mix": round(100 * diff, 1),
            "Clear winner?": verdict,
        })
    print()
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA / "ranker_features.parquet")
    df["score_b_rel"] = df["score_b"] / df.groupby(["cutoff", "userId"])["score_b"].transform("max")
    train_df = df[df["cutoff"] < VALIDATION_CUTOFF]
    val_df = df[df["cutoff"] == VALIDATION_CUTOFF].copy()
    users = val_df["userId"].unique()

    val = pd.read_parquet(DATA / "val.parquet")
    liked = val[(val["rating"] >= LIKED) & val["userId"].isin(users)]
    relevant = {u: set(g) for u, g in liked.groupby("userId")["movieId"]}
    n_catalog = pd.read_parquet(DATA / "train.parquet", columns=["movieId"])["movieId"].nunique()
    list_a, list_b = ordered_lists(val_df, "rank_a"), ordered_lists(val_df, "rank_b")

    def fit_top10(features):
        model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1.0, random_state=SEED,
        ).fit(train_df[features], train_df["label"])
        scored = val_df[["userId", "movieId", "in_a", "in_b"]].assign(p=model.predict_proba(val_df[features])[:, 1])
        return scored.sort_values(["userId", "p"], ascending=[True, False]).groupby("userId").head(K)

    full_top = fit_top10(FEATURES)
    recs_ranker = full_top.groupby("userId")["movieId"].apply(list).to_dict()
    recs_mix = {u: blend(list_a.get(u, []), list_b.get(u, []), 5) for u in users}
    recs_pop = {u: list_a.get(u, [])[:K] for u in users}

    # 1. Who does the ranker help?
    seg = pd.DataFrame({
        "hit_pop": per_user_scores(recs_pop, relevant, users)["hit"],
        "hit_mix": per_user_scores(recs_mix, relevant, users)["hit"],
        "hit_ranker": per_user_scores(recs_ranker, relevant, users)["hit"],
    })
    attrs = val_df.groupby("userId")[["user_n_ratings", "user_taste"]].first()
    seg = seg.join(attrs)
    seg["History"] = pd.cut(seg["user_n_ratings"], [0, 49, 99, 249, np.inf],
                            labels=["20-49 ratings", "50-99 ratings", "100-249 ratings", "250+ ratings"])
    seg["Taste"] = pd.qcut(seg["user_taste"].fillna(seg["user_taste"].median()).rank(method="first"), 3,
                           labels=["niche taste", "in between", "mainstream taste"])
    seg["Everyone"] = "all people"
    print("1. WHO DOES THE RANKER HELP?  (share of people with at least one hit in their top 10)")
    compare(seg, "Everyone")
    print("\nBy how much they had rated before July 2022:")
    compare(seg, "History")
    print("\nBy how mainstream their taste is:")
    compare(seg, "Taste")

    # 2. Which parts of the model matter?
    variants = {
        "Full ranker (all features)": FEATURES,
        "Without CF features": [f for f in FEATURES if f not in CF_FEATURES],
        "Without person features": [f for f in FEATURES if f not in PERSON_FEATURES],
        "Without movie features": [f for f in FEATURES if f not in MOVIE_FEATURES],
        "Without genre match": [f for f in FEATURES if f != "genre_affinity"],
        "Only list positions (no extra features)": ["rank_a", "rank_b", "score_b_rel", "in_a", "in_b"],
    }
    rows = {}
    for name, feats in variants.items():
        top = full_top if name.startswith("Full") else fit_top10(feats)
        rows[name] = evaluate(top.groupby("userId")["movieId"].apply(list).to_dict(), relevant, n_catalog)
    table = pd.DataFrame(rows).T[["HitRate@10", "NDCG@10"]].round(4)
    table.loc["(reference) Simple 5 + 5 mix"] = [
        round(evaluate(recs_mix, relevant, n_catalog)["HitRate@10"], 4),
        round(evaluate(recs_mix, relevant, n_catalog)["NDCG@10"], 4)]
    print("\n\n2. WHICH PARTS OF THE MODEL MATTER?  (retrained without each group of features)")
    print()
    print(table.to_string())

    # 3. Where do the ranker's suggestions come from?
    src = full_top.assign(source=np.select(
        [(full_top["in_a"] == 1) & (full_top["in_b"] == 1), full_top["in_a"] == 1, full_top["in_b"] == 1],
        ["both lists", "recent popularity only", "CF only"], default="neither"))
    share = (src["source"].value_counts(normalize=True) * 100).round(1)
    print("\n\n3. WHERE DO THE RANKER'S 10 SUGGESTIONS COME FROM?")
    for name, pct in share.items():
        print(f"   {pct:5.1f}%  {name}")
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()