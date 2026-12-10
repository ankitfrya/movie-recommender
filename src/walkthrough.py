"""Follow ONE real person through the experiment, with real movie titles.

Shows what they liked before July 2022, what two "clerks" would have suggested to them
(Clerk A: whatever is popular lately; Clerk B: movies similar to what they liked, using
the last 2 years of other people's behaviour), and what they actually liked afterwards.

Run:   python src/walkthrough.py        (person 1)
       python src/walkthrough.py 7      (person 7; pick any number from 1 to 50)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, RECENT_START, SEED, top_unseen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

N_ITEMS = 10_000
N_PEOPLE = 50
SIM_START = int(pd.Timestamp("2020-07-01").timestamp())   # Clerk B learns from the last 2 years of likes


def short(text, width=62):
    return text if len(text) <= width else text[: width - 1] + "…"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if not 1 <= n <= N_PEOPLE:
        sys.exit(f"Pick a person number from 1 to {N_PEOPLE}.")

    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    titles = pd.read_parquet(DATA / "movies.parquet").set_index("movieId")["title"]

    # Pick a person with a readable history who went on to like at least 3 movies
    n_train = train.groupby("userId").size()
    n_liked_val = val[val["rating"] >= LIKED].groupby("userId").size()
    ok = n_train[(n_train >= 30) & (n_train <= 500)].index.intersection(n_liked_val[n_liked_val >= 3].index)
    people = np.random.default_rng(SEED).choice(ok.to_numpy(), size=N_PEOPLE, replace=False)
    user = int(people[n - 1])

    mine = train[train["userId"] == user].sort_values(["rating", "timestamp"], ascending=False)
    seen = set(mine["movieId"])
    later = val[(val["userId"] == user) & (val["rating"] >= LIKED)].sort_values("rating", ascending=False)
    liked_later = set(later["movieId"])

    # Clerk A: what is popular lately
    recent_counts = train[train["timestamp"] >= RECENT_START].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    clerk_a = [int(m) for m in top_unseen(recent_ranked, seen)]

    # Clerk B: movies similar to the ones this person liked
    counts = train.groupby("movieId").size()
    items = counts.nlargest(N_ITEMS).index.to_numpy()
    item_pos = pd.Series(np.arange(len(items)), index=items)
    recent_likes = train[(train["timestamp"] >= SIM_START) & (train["rating"] >= LIKED) & train["movieId"].isin(items)]
    user_idx, _ = pd.factorize(recent_likes["userId"])
    X = sparse.csr_matrix(
        (np.ones(len(recent_likes), dtype=np.float32),
         (user_idx, recent_likes["movieId"].map(item_pos).to_numpy())),
        shape=(user_idx.max() + 1, len(items)),
    )
    norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    Xn = (X @ sparse.diags((1.0 / norms).astype(np.float32))).tocsc()

    my_liked = mine[(mine["rating"] >= LIKED) & mine["movieId"].isin(items)]["movieId"].to_numpy()
    clerk_b, because = [], {}
    if len(my_liked):
        cols = item_pos[my_liked].to_numpy()
        sims = (Xn.T.tocsr() @ Xn[:, cols]).tocsr()          # every movie vs each movie this person liked
        score = np.asarray(sims.sum(axis=1)).ravel()
        score[item_pos[[m for m in seen if m in item_pos.index]].to_numpy()] = -np.inf
        for j in np.argsort(-score)[:K]:
            if score[j] > 0:
                row = sims.getrow(j)
                clerk_b.append(int(items[j]))
                because[int(items[j])] = int(my_liked[row.indices[np.argmax(row.data)]])

    # ---- print the story ----
    n_liked_before = int((mine["rating"] >= LIKED).sum())
    print(f"\nPERSON {n}   (userId {user})")
    print(f"Before July 2022 they rated {len(mine)} movies and liked {n_liked_before} of them (4 stars or more).")

    print("\nMOVIES THEY RATED HIGHEST BEFORE JULY 2022:")
    for mid, rating in zip(mine["movieId"].head(8), mine["rating"].head(8)):
        print(f"   {rating:.1f} stars  {short(titles.get(int(mid), '?'))}")

    def show(label, ids, why=None):
        print(f"\n{label}")
        for k, m in enumerate(ids, 1):
            hit = "   <-- HIT: they liked this later" if m in liked_later else ""
            print(f"  {k:>2}. {short(titles.get(m, '?'))}{hit}")
            if why and m in why:
                print(f"        because they liked: {short(titles.get(why[m], '?'), 50)}")

    show("CLERK A SUGGESTS (what is popular lately):", clerk_a)
    show("CLERK B SUGGESTS (similar to what they liked):", clerk_b, because)

    print("\nWHAT THEY ACTUALLY LIKED LATER (July to December 2022):")
    for mid, rating in zip(later["movieId"].head(12), later["rating"].head(12)):
        by = [name for name, ids in (("A", clerk_a), ("B", clerk_b)) if int(mid) in ids]
        tag = f"   <-- suggested by Clerk {' and '.join(by)}" if by else ""
        print(f"   {rating:.1f} stars  {short(titles.get(int(mid), '?'))}{tag}")
    if len(later) > 12:
        print(f"   ... and {len(later) - 12} more")

    print("\nRESULT FOR THIS PERSON:")
    for name, ids in (("Clerk A (popular lately)", clerk_a), ("Clerk B (similar to what they liked)", clerk_b)):
        k = sum(m in liked_later for m in ids)
        print(f"   {name}: {k} of {len(ids)} suggestions were liked  ->  {'HIT' if k else 'MISS'}")
    print("\nThe percentages we saw earlier are this HIT/MISS result averaged over thousands of people.")


if __name__ == "__main__":
    main()