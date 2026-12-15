"""Is the genre feature really unhelpful, or did we get lucky on one validation period?

We repeat the comparison on three time slices. Each time the ranker is trained only on cutoffs
BEFORE the slice it is judged on, so the future is never used:
    judged on 2021-07-01, trained on 2021-01-01
    judged on 2022-01-01, trained on 2021-01-01 and 2021-07-01
    judged on 2022-07-01, trained on all three earlier cutoffs   (the slice we used before)

Three versions of the ranker are compared:
    Full           all features
    No genre       without the genre-match feature
    Lean           only movie features and the candidate-list positions (no person features, no genre)
                   -> the simpler model a demo page could use, because it needs no rating history

Scores use only the candidate table: hit rate (any liked movie in the top 10) and precision
(share of the 10 suggestions that were liked). They are not the same as the NDCG numbers earlier.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from baselines import K, SEED
from train_ranker import FEATURES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

PERSON = ["user_n_ratings", "user_n_recent", "user_avg_rating", "user_like_rate", "days_since_last", "user_taste"]
VARIANTS = {
    "Full (all features)": FEATURES,
    "No genre match": [f for f in FEATURES if f != "genre_affinity"],
    "Lean (movie + list positions)": [f for f in FEATURES if f not in PERSON and f != "genre_affinity"],
}


def top10_scores(valid, p):
    scored = valid[["userId", "label"]].assign(p=p)
    top = scored.sort_values(["userId", "p"], ascending=[True, False]).groupby("userId").head(K)
    by_user = top.groupby("userId")["label"]
    return (by_user.max() > 0).astype(float), by_user.mean()


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA / "ranker_features.parquet")
    df["score_b_rel"] = df["score_b"] / df.groupby(["cutoff", "userId"])["score_b"].transform("max")
    cutoffs = sorted(df["cutoff"].unique())

    summary = {name: [] for name in VARIANTS}
    for i in range(1, len(cutoffs)):
        train_df = df[df["cutoff"].isin(cutoffs[:i])]
        valid = df[df["cutoff"] == cutoffs[i]]
        print(f"\nJudged on {cutoffs[i]}  (trained on {i} earlier cutoff{'s' if i > 1 else ''}, "
              f"{valid['userId'].nunique():,} people)")
        full_hit = None
        for name, feats in VARIANTS.items():
            model = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                l2_regularization=1.0, random_state=SEED,
            ).fit(train_df[feats], train_df["label"])
            hit, prec = top10_scores(valid, model.predict_proba(valid[feats])[:, 1])
            if full_hit is None:
                full_hit = hit
                note = ""
            else:
                d = hit - full_hit.reindex(hit.index)
                note = f"   vs full: {100 * d.mean():+.1f} points (give or take {200 * d.std(ddof=1) / np.sqrt(len(d)):.1f})"
            summary[name].append((hit.mean(), prec.mean()))
            print(f"  {name:<32} hit rate {100 * hit.mean():5.1f}%   precision {100 * prec.mean():4.1f}%{note}")

    print("\nAVERAGE OVER THE THREE SLICES")
    for name, rows in summary.items():
        h, p = np.mean([r[0] for r in rows]), np.mean([r[1] for r in rows])
        print(f"  {name:<32} hit rate {100 * h:5.1f}%   precision {100 * p:4.1f}%")
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()