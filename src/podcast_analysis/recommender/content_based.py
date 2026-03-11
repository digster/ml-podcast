"""Content-based episode recommendation engine using cosine similarity.

Pre-computes a full similarity matrix over all episode embeddings,
enabling fast lookups. Supports episode-to-episode, free-text query,
and guest-based recommendations with optional filtering and diversity.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity


class EpisodeRecommender:
    """Content-based podcast episode recommendation engine.

    Uses pre-computed sentence embeddings and cosine similarity
    to find semantically similar episodes across any podcast(s).
    """

    def __init__(self, df: pd.DataFrame, embeddings: np.ndarray):
        """Initialize with preprocessed data and embeddings.

        Args:
            df: Preprocessed episodes DataFrame (must have same length as embeddings).
            embeddings: (n_episodes, embedding_dim) normalized embeddings.
        """
        assert len(df) == embeddings.shape[0], "DataFrame and embeddings must have same length"

        self.df = df.reset_index(drop=True)
        self.embeddings = embeddings

        # Pre-compute full similarity matrix (~27MB for 2651 episodes, float32)
        logger.info("Pre-computing cosine similarity matrix...")
        self.sim_matrix = cosine_similarity(embeddings).astype(np.float32)
        logger.info(f"Similarity matrix shape: {self.sim_matrix.shape}")

    def recommend(
        self,
        episode_id: str,
        n: int = 10,
        episode_type: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        year_range: tuple[int, int] | None = None,
        podcast: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """Recommend similar episodes to a given episode.

        Args:
            episode_id: Spotify episode ID.
            n: Number of recommendations.
            episode_type: Filter to a specific type (regular, mma, fight_companion).
            min_duration: Minimum duration in minutes.
            max_duration: Maximum duration in minutes.
            year_range: (start_year, end_year) inclusive filter.
            podcast: Filter to specific podcast(s) by slug.

        Returns:
            DataFrame of recommended episodes with similarity scores.
        """
        idx = self.df.index[self.df["id"] == episode_id]
        if len(idx) == 0:
            logger.warning(f"Episode ID '{episode_id}' not found")
            return pd.DataFrame()

        idx = idx[0]
        return self._recommend_from_index(
            idx, n, episode_type, min_duration, max_duration, year_range, podcast=podcast,
        )

    def recommend_by_name(
        self,
        name_query: str,
        n: int = 10,
        podcast: str | list[str] | None = None,
        **filters,
    ) -> pd.DataFrame:
        """Recommend episodes similar to one found by name search.

        Args:
            name_query: Partial name match (case-insensitive).
            n: Number of recommendations.
            podcast: Filter to specific podcast(s) by slug.
            **filters: Passed to _recommend_from_index().

        Returns:
            DataFrame of recommended episodes.
        """
        matches = self.df[self.df["name"].str.contains(name_query, case=False, na=False)]
        if matches.empty:
            logger.warning(f"No episodes matching '{name_query}'")
            return pd.DataFrame()

        # Use the first match
        idx = matches.index[0]
        logger.info(f"Finding episodes similar to: {self.df.loc[idx, 'name']}")
        return self._recommend_from_index(idx, n, podcast=podcast, **filters)

    def recommend_by_query(
        self,
        query_text: str,
        n: int = 10,
        podcast: str | list[str] | None = None,
        **filters,
    ) -> pd.DataFrame:
        """Recommend episodes based on a free-text query.

        Encodes the query text using the same embedding model and finds
        the most similar episodes by cosine similarity.

        Args:
            query_text: Free-text search query.
            n: Number of recommendations.
            podcast: Filter to specific podcast(s) by slug.
            **filters: Filtering options.

        Returns:
            DataFrame of recommended episodes with similarity scores.
        """
        from sentence_transformers import SentenceTransformer
        from podcast_analysis.config import EMBEDDING_MODEL

        logger.info(f"Encoding query: '{query_text[:50]}...'")
        model = SentenceTransformer(EMBEDDING_MODEL)
        query_embedding = model.encode([query_text], normalize_embeddings=True)

        # Compute similarities to all episodes
        sims = cosine_similarity(query_embedding, self.embeddings)[0]
        return self._build_results(sims, n, exclude_idx=None, podcast=podcast, **filters)

    def find_similar_guests(
        self,
        guest_name: str,
        n: int = 10,
    ) -> pd.DataFrame:
        """Find guests with similar content profiles.

        Averages the embeddings of all episodes featuring a guest to create
        a "guest profile", then finds guests with similar profiles.

        Args:
            guest_name: Guest name (case-insensitive partial match).
            n: Number of similar guests to return.

        Returns:
            DataFrame of similar guests with their episodes.
        """
        # Find episodes with this guest
        mask = self.df["guests"].apply(
            lambda gs: any(guest_name.lower() in g.lower() for g in gs)
            if isinstance(gs, list) else False
        )
        if not mask.any():
            logger.warning(f"No episodes found for guest '{guest_name}'")
            return pd.DataFrame()

        # Average embedding for the target guest
        target_embedding = self.embeddings[mask].mean(axis=0, keepdims=True)

        # Get all unique guests and their average embeddings
        guest_profiles = {}
        for idx, row in self.df.iterrows():
            if not isinstance(row["guests"], list):
                continue
            for g in row["guests"]:
                if g.lower() == guest_name.lower():
                    continue
                if g not in guest_profiles:
                    guest_profiles[g] = []
                guest_profiles[g].append(idx)

        # Compute similarity for each guest profile
        results = []
        for g, indices in guest_profiles.items():
            profile = self.embeddings[indices].mean(axis=0, keepdims=True)
            sim = cosine_similarity(target_embedding, profile)[0, 0]
            results.append({
                "guest": g,
                "similarity": round(float(sim), 4),
                "appearances": len(indices),
            })

        result_df = (
            pd.DataFrame(results)
            .sort_values("similarity", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )
        return result_df

    def _recommend_from_index(
        self,
        idx: int,
        n: int = 10,
        episode_type: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        year_range: tuple[int, int] | None = None,
        podcast: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """Get recommendations from a specific DataFrame index."""
        sims = self.sim_matrix[idx]
        return self._build_results(sims, n, exclude_idx=idx, episode_type=episode_type,
                                   min_duration=min_duration, max_duration=max_duration,
                                   year_range=year_range, podcast=podcast)

    def _build_results(
        self,
        similarities: np.ndarray,
        n: int,
        exclude_idx: int | None = None,
        episode_type: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        year_range: tuple[int, int] | None = None,
        podcast: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """Build a results DataFrame from similarity scores with optional filters."""
        result_df = self.df.copy()
        result_df["similarity"] = similarities

        # Exclude source episode
        if exclude_idx is not None:
            result_df = result_df.drop(exclude_idx)

        # Apply filters
        if episode_type:
            result_df = result_df[result_df["episode_type"] == episode_type]
        if min_duration:
            result_df = result_df[result_df["duration_min"] >= min_duration]
        if max_duration:
            result_df = result_df[result_df["duration_min"] <= max_duration]
        if year_range:
            result_df = result_df[
                (result_df["year"] >= year_range[0]) & (result_df["year"] <= year_range[1])
            ]
        # Podcast filter — normalize str to list for uniform isin() check
        if podcast is not None:
            podcast_list = [podcast] if isinstance(podcast, str) else podcast
            result_df = result_df[result_df["podcast"].isin(podcast_list)]

        # Sort by similarity and return top N
        result_df = (
            result_df.sort_values("similarity", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )

        return result_df[["id", "podcast", "name", "primary_guest", "release_date",
                          "duration_min", "episode_type", "similarity"]]
