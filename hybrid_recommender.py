"""
Hybrid Movie Recommender (User-Based + Item-Based Collaborative Filtering)
=========================================================================

Recommends 10 movies to a given user of the MovieLens dataset:
    5 from user-based filtering  - movies liked by users with a similar taste
    5 from item-based filtering  - movies rated like the user's latest favourite movie

Movies that the user has already rated are never recommended.

Usage:
    python hybrid_recommender.py --data-dir data --user-id 108170
"""

import argparse
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 150)


# -----------------------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------------------
def load_data(data_dir):
    movie = pd.read_csv(Path(data_dir) / "movie.csv")
    rating = pd.read_csv(Path(data_dir) / "rating.csv")
    return movie, rating


def create_user_movie_df(movie, rating, min_ratings=1000):
    """Users x movies matrix of ratings, for movies with more than `min_ratings` ratings."""
    df = rating.merge(movie[["movieId", "title"]], on="movieId")
    counts = df["title"].value_counts()
    common = df[df["title"].isin(counts[counts > min_ratings].index)]
    # float32 halves the memory use of this large matrix
    return common.pivot_table(index="userId", columns="title", values="rating").astype("float32")


# -----------------------------------------------------------------------------
# 2. User-based filtering
# -----------------------------------------------------------------------------
def user_based(user_movie_df, rating, movie, user_id, min_overlap=0.6, min_corr=0.65,
               min_score=3.5, top_n=5):
    """Recommend movies that users with a similar taste rated highly."""
    watched = user_movie_df.columns[user_movie_df.loc[user_id].notna()]
    watched_df = user_movie_df[watched]

    # Similar users have rated at least `min_overlap` of the movies that the user rated.
    overlap = watched_df.notna().sum(axis=1)
    candidates = overlap[(overlap >= min_overlap * len(watched)) & (overlap.index != user_id)].index

    # Pearson correlation between the user's ratings and each candidate's ratings
    corr = watched_df.loc[candidates].T.corrwith(watched_df.loc[user_id]).dropna()
    top_users = corr[corr >= min_corr].rename("corr").reset_index()

    # Ratings of the similar users, without the movies the user has already rated
    seen_ids = rating.loc[rating["userId"] == user_id, "movieId"]
    ratings = top_users.merge(rating[["userId", "movieId", "rating"]], on="userId")
    ratings = ratings[~ratings["movieId"].isin(seen_ids)]

    # Weighted average rating, with the correlations as weights
    ratings["weighted"] = ratings["corr"] * ratings["rating"]
    scores = ratings.groupby("movieId").agg(weighted=("weighted", "sum"), weight=("corr", "sum"))
    scores["score"] = scores["weighted"] / scores["weight"]
    scores = scores[scores["score"] > min_score].sort_values("score", ascending=False)

    titles = movie.set_index("movieId")["title"]
    result = titles.loc[scores.index].head(top_n).tolist()
    print(f"User-based: {len(candidates)} users rated >= {min_overlap:.0%} of the same movies, "
          f"{len(top_users)} of them have a correlation >= {min_corr}")
    return result


# -----------------------------------------------------------------------------
# 3. Item-based filtering
# -----------------------------------------------------------------------------
def item_based(user_movie_df, rating, movie, user_id, top_n=5):
    """Recommend movies whose ratings correlate with the user's latest 5-star movie."""
    titles = movie.set_index("movieId")["title"]
    favourites = rating[(rating["userId"] == user_id) & (rating["rating"] == 5.0)]
    favourites = favourites.sort_values("timestamp", ascending=False)
    favourite_titles = [t for t in titles.loc[favourites["movieId"]] if t in user_movie_df.columns]
    if not favourite_titles:
        print("Item-based: the user has no 5-star movie among the common movies")
        return []
    reference = favourite_titles[0]

    similarity = user_movie_df.corrwith(user_movie_df[reference]).dropna().sort_values(ascending=False)
    seen = set(titles.loc[rating.loc[rating["userId"] == user_id, "movieId"]])
    result = [t for t in similarity.index if t != reference and t not in seen][:top_n]
    print(f"Item-based: reference movie = {reference}")
    return result


def hybrid(user_movie_df, rating, movie, user_id, n_each=5):
    user_recs = user_based(user_movie_df, rating, movie, user_id, top_n=n_each)
    item_recs = item_based(user_movie_df, rating, movie, user_id, top_n=2 * n_each)
    item_recs = [t for t in item_recs if t not in user_recs][:n_each]   # no duplicates
    return pd.DataFrame({
        "title": user_recs + item_recs,
        "source": ["user-based"] * len(user_recs) + ["item-based"] * len(item_recs),
    })


def main():
    parser = argparse.ArgumentParser(description="Hybrid movie recommender")
    parser.add_argument("--data-dir", default="data", help="Folder with movie.csv and rating.csv")
    parser.add_argument("--user-id", type=int, default=108170, help="User to recommend movies to")
    parser.add_argument("--min-ratings", type=int, default=1000,
                        help="Only movies with more ratings than this are used")
    args = parser.parse_args()

    movie, rating = load_data(args.data_dir)
    user_movie_df = create_user_movie_df(movie, rating, args.min_ratings)
    print(f"User-movie matrix: {user_movie_df.shape[0]} users x {user_movie_df.shape[1]} movies")
    if args.user_id not in user_movie_df.index:
        raise SystemExit(f"User {args.user_id} has not rated any of the common movies")

    recommendations = hybrid(user_movie_df, rating, movie, args.user_id)
    print(f"\nRecommendations for user {args.user_id}:")
    print(recommendations.to_string())


if __name__ == "__main__":
    main()
