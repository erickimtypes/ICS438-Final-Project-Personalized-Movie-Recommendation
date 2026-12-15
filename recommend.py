from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch


def recommend_movies(user_id, top_n=10):
    matches = np.where(user_ids == user_id)[0]
    if len(matches) == 0:
        raise ValueError("User ID does not exist.")

    user_idx = matches[0]
    if user_idx not in train_users:
        raise ValueError("User was not present in training data.")

    rated_movies = ratings.loc[ratings["userId"] == user_id, "movieId"].values
    candidates = train_movies[~np.isin(movie_ids[train_movies], rated_movies)]

    with torch.no_grad():
        predictions = movie_embeddings[candidates] @ user_embeddings[user_idx]
        scores, indices = torch.topk(predictions, min(top_n, len(candidates)))
        scores = torch.clamp(scores, 0.5, 5.0)

    recommendations = pd.DataFrame({
        "movieId": movie_ids[candidates[indices.numpy()]],
        "predicted_rating": scores.numpy()
    }).merge(movies, on="movieId", how="left")

    return recommendations[["title", "genres", "predicted_rating"]]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    ratings = pd.read_parquet(root / "Data/processed.parquet", columns=["userId", "movieId"])
    movies = pd.read_csv(root / "Data/movies.csv")
    checkpoint = torch.load(root / "Models/final_model.pt", map_location="cpu", weights_only=True)

    user_ids = checkpoint["user_ids"].numpy()
    movie_ids = checkpoint["movie_ids"].numpy()
    train_users = checkpoint["train_users"].numpy()
    train_movies = checkpoint["train_movies"].numpy()
    user_embeddings = checkpoint["model_state_dict"]["user_embeddings.weight"]
    movie_embeddings = checkpoint["model_state_dict"]["movie_embeddings.weight"]

    try:
        user_id = int(input("Enter a user ID: "))
        start = time.perf_counter()
        recommendations = recommend_movies(user_id)
        elapsed = time.perf_counter() - start

        recommendations.index = range(1, len(recommendations) + 1)
        print(f"\nTop 10 Movie Recommendations for User {user_id}:\n")
        print(recommendations.to_string(float_format=lambda x: f"{x:.2f}"))
        print(f"\nResponse time: {elapsed:.4f} seconds")
    except ValueError as e:
        print(f"Invalid input: {e}")
