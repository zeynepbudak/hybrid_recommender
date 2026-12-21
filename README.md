# Hybrid Movie Recommender

Recommending 10 movies to a user by combining **user-based** and **item-based** collaborative filtering on the MovieLens dataset.

## Business problem

A streaming service wants to show each user movies that they are likely to enjoy. The recommender combines two ideas:

| Approach | Idea | Recommendations |
|---|---|---|
| **User-based** | Users who rated the same movies in a similar way will also like similar new movies | 5 |
| **Item-based** | Movies that are rated in a similar way by many users are similar to each other | 5 |

## Data

[MovieLens 20M](https://grouplens.org/datasets/movielens/20m/) from GroupLens: 20 million ratings of 27,278 movies by 138,493 users, collected between 1995 and 2015. Every user rated at least 20 movies.

| File | Columns |
|---|---|
| `movie.csv` | `movieId`, `title`, `genres` |
| `rating.csv` | `userId`, `movieId`, `rating` (0.5–5), `timestamp` |

> The data are not included in this repository. Download them and save `movie.csv` and `rating.csv` in the `data/` folder.

## Method

1. **User–movie matrix:** users in rows, movies in columns, ratings as values. Only movies with more than 1,000 ratings are kept, to reduce noise and memory use.
2. **User-based filtering**
   - Find users who rated at least 60% of the movies that the target user rated.
   - Compute the Pearson correlation between their ratings and the target user's ratings, and keep users with a correlation of at least 0.65.
   - Score each movie by the **correlation-weighted average** of these users' ratings, and keep movies with a score above 3.5.
3. **Item-based filtering:** take the movie that the user most recently rated with 5 stars, and find the movies whose ratings correlate most strongly with it.
4. **Hybrid:** the top 5 movies from each method form the final list of 10.

Movies that the user has already rated are excluded from both lists, and a movie is never listed twice.

## How to run

```bash
pip install -r requirements.txt
python hybrid_recommender.py --data-dir data --user-id 108170
```

The full user–movie matrix needs several GB of memory. Use `--min-ratings` with a higher value (for example `--min-ratings 5000`) to keep fewer movies and reduce memory use.

## Tech stack

Python, pandas
