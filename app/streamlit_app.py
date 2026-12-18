import random
from pathlib import Path

import pandas as pd
import streamlit as st

from recommend import Recommender

APP_DATA = Path(__file__).resolve().parent.parent / "app_data"

st.set_page_config(page_title="Movie recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def load():
    return Recommender(APP_DATA)


rec = load()

st.title("🎬 Movie recommender")
st.caption("A two-step recommender built on 32 million MovieLens ratings. "
           "Step 1 finds candidate movies. Step 2, a trained ranker, puts them in order.")

tab_walk, tab_try, tab_about = st.tabs(["Walk through a real person", "Try it yourself", "About and results"])

# ---------------------------------------------------------------- tab 1
with tab_walk:
    st.write("These are real (anonymous) MovieLens users. We hid their ratings from 2023, "
             "asked each method for 10 movies, then checked which ones the person went on to like. ✅ = a hit.")
    names = [p["name"] for p in rec.people]
    if "person" not in st.session_state:
        st.session_state["person"] = names[0]
    if st.button("🎲 Show me a random person"):
        st.session_state["person"] = random.choice(names)
    chosen = st.selectbox("Person", names, key="person")
    person = next(p for p in rec.people if p["name"] == chosen)

    st.markdown(f"**{person['name']}** had rated {person['n_ratings_before']} movies before 2023. "
                f"After that they liked {person['n_liked_later']} more.")
    with st.expander("Movies they rated highest before 2023"):
        for m in person["liked_before"]:
            st.write(f"{m['title']} ({m['rating']:.0f}★)")

    c1, c2 = st.columns(2)
    for col, key, label in [(c1, "popularity", "Just what's popular"), (c2, "ranker", "The ranker")]:
        with col:
            hits = sum(m["hit"] for m in person[key])
            st.subheader(f"{label}: {hits} hit{'s' if hits != 1 else ''}")
            for m in person[key]:
                st.write(("✅ " if m["hit"] else "▫️ ") + m["title"])
    meta = rec.meta
    st.info(f"Across these {meta['people']} random people: popularity found at least one liked movie for "
            f"{meta['hit_rate_popularity']:.1%}, the ranker for {meta['hit_rate_ranker']:.1%}. "
            "With only 200 people that gap is noisy. The proper test is on the About tab.")

# ---------------------------------------------------------------- tab 2
with tab_try:
    st.write("Pick a few movies you like and see what each method suggests.")
    if "picks" not in st.session_state:
        st.session_state["picks"] = []
    if st.button("Try an example (Toy Story, The Lion King, Finding Nemo)"):
        ex = ["Toy Story (1995)", "Lion King, The (1994)", "Finding Nemo (2003)"]
        st.session_state["picks"] = [t for t in ex if t in rec.title_to_id]
    picks_t = st.multiselect("Movies you like", rec.titles, key="picks")
    picks = rec.ids(picks_t)

    if not picks:
        st.write("Pick at least one movie, or press the example button.")
    else:
        a, b, c = st.columns(3)
        with a:
            st.subheader("Popular right now")
            for m in rec.popular(picks, 10):
                st.write("• " + rec.movies.loc[m, "title"])
        with b:
            st.subheader("Similar to your picks")
            for m in rec.similar(picks, 10):
                st.write("• " + rec.movies.loc[m, "title"])
        with c:
            st.subheader("The ranker's picks")
            out = rec.recommend(picks, 10)
            for _, r in out.iterrows():
                st.write(f"• **{r['title']}**")
                st.caption(f"{r['genres'].replace('|', ' · ')} — {r['because']}")
        st.info("Notice the ranker's list leans toward popular movies. In testing, popular movies were the "
                "safest bet for most people, so the ranker learned to favour them. The 'similar' list is "
                "closer to your taste but scored lower in testing. This is the popularity bias that real "
                "recommenders have to manage.")

# ---------------------------------------------------------------- tab 3
with tab_about:
    st.subheader("Final test: January to June 2023")
    st.write("Run once, on data the models never saw. 4,393 people. "
             "HitRate@10 = share of people for whom at least one of 10 suggestions was a movie they later liked (rated 4+).")
    st.dataframe(pd.DataFrame({
        "Method": ["Recent popularity", "Item-item similarity", "Simple 50/50 mix", "Ranker (17 features)", "Lean ranker (used here)"],
        "HitRate@10": ["38.2%", "31.1%", "41.3%", "44.6%", "45.1%"],
        "NDCG@10": [0.1012, 0.0811, 0.1107, 0.1255, 0.1181],
    }), hide_index=True)
    st.markdown("""
**How it works.** (1) Gather ~50 candidates from the popular list and ~50 from the similarity list.
(2) A gradient-boosted ranker scores each candidate using movie features and where each list ranked it.

**Limits, honestly.**
- Only people who already had ratings and liked something afterwards were tested. Brand-new users were not.
- "Not rated" does not mean "not liked", so measured hit rates understate real quality.
- One six-month period. Results could differ in another period.
- Low variety: the ranker recommends under 1% of the catalogue.
- Popularity bias, as described on the Try it yourself tab.
- This demo uses the 10,000 most-rated movies only and the lean ranker, which does not use personal rating history.

**Data.** MovieLens 32M, GroupLens Research. F. Maxwell Harper and Joseph A. Konstan (2015),
*The MovieLens Datasets: History and Context*, ACM TiiS 5(4). Used for non-commercial learning;
the raw data is not included here. This project is not affiliated with or endorsed by GroupLens.
""")