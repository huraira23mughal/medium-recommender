"""
Part B: Article Recommendation Engine.

Loads scraped Medium articles from scrapping_results.csv, builds a TF-IDF index
over article titles, keywords, subtitles, and content, finds articles similar to
user-supplied text or keywords, and ranks similar articles by clap count.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATA_CSV = "scrapping_results.csv"

logger = logging.getLogger("medium_recommender")


class ArticleRecommender:
    """Content-based + popularity (claps) recommender for Medium articles."""

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_DATA_CSV,
        max_features: int = 50000,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.max_features = max_features
        self.df: pd.DataFrame = pd.DataFrame()
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix: Any = None
        self.is_ready: bool = False

    def load_and_fit(self) -> int:
        """Load dataset from CSV and fit the TF-IDF matrix. Returns article count."""
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            logger.warning("Dataset file missing or empty: %s", self.csv_path)
            self.df = pd.DataFrame()
            self.is_ready = False
            return 0

        df = pd.read_csv(self.csv_path, encoding="utf-8")
        if df.empty:
            self.df = pd.DataFrame()
            self.is_ready = False
            return 0

        for col in ("url", "title", "subtitle", "text", "author_name", "keywords"):
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str)

        if "claps" not in df.columns:
            df["claps"] = 0
        df["claps"] = pd.to_numeric(df["claps"], errors="coerce").fillna(0).astype(int)

        if "reading_time" not in df.columns:
            df["reading_time"] = 0.0
        df["reading_time"] = (
            pd.to_numeric(df["reading_time"], errors="coerce").fillna(0.0).astype(float)
        )

        # Keep valid articles with a title or URL and deduplicate by URL
        df = df[df["url"].str.strip() != ""].copy()
        df = df.sort_values("claps", ascending=False).drop_duplicates(
            subset=["url"], keep="first"
        )
        df = df.reset_index(drop=True)

        if df.empty:
            self.df = df
            self.is_ready = False
            return 0

        # Weight title and keywords higher than full body text
        corpus = (
            (df["title"] + " ") * 3
            + (df["keywords"].str.replace(",", " ", regex=False) + " ") * 3
            + (df["subtitle"] + " ") * 2
            + df["text"]
        ).str.strip()

        # Fallback if all text fields are empty
        non_empty = corpus.str.len() > 0
        df = df[non_empty].reset_index(drop=True)
        corpus = corpus[non_empty].reset_index(drop=True)

        if df.empty:
            self.df = df
            self.is_ready = False
            return 0

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=self.max_features,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        # Drop full body text after indexing to keep runtime memory low
        keep_cols = [
            "url",
            "title",
            "subtitle",
            "author_name",
            "claps",
            "reading_time",
            "keywords",
        ]
        self.df = df[keep_cols].copy()
        self.is_ready = True
        logger.info("Loaded and indexed %d articles from %s", len(self.df), self.csv_path)
        return len(self.df)

    def recommend(
        self,
        text: str | None = None,
        keywords: str | None = None,
        top_k: int = 10,
        min_similarity: float = 0.05,
        candidate_pool: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Return top_k articles similar to the input text/keywords, sorted by claps.
        """
        if not self.is_ready or self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError(
                "Recommender index is not loaded. Run scraper.py first to populate scrapping_results.csv."
            )

        query_parts: list[str] = []
        if text and text.strip():
            query_parts.append(text.strip())
        if keywords and keywords.strip():
            cleaned_kw = keywords.replace(",", " ").strip()
            query_parts.append(cleaned_kw)

        query = " ".join(query_parts).strip()
        if not query:
            raise ValueError("Provide non-empty 'text' or 'keywords'.")

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).ravel()

        positive_mask = similarities > 0
        if not np.any(positive_mask):
            return []

        pool_size = min(candidate_pool, max(top_k * 2, int(len(self.df) * 0.2)))
        above_thresh_idx = np.where(similarities >= min_similarity)[0]

        if len(above_thresh_idx) >= top_k:
            # Keep the most relevant candidates, then sort those by claps descending
            ordered_by_sim = above_thresh_idx[
                np.argsort(similarities[above_thresh_idx])[::-1]
            ]
            candidate_idx = ordered_by_sim[:pool_size]
        else:
            # Fallback to the closest positive matches when threshold yields fewer than top_k
            positive_idx = np.where(positive_mask)[0]
            ordered_by_sim = positive_idx[np.argsort(similarities[positive_idx])[::-1]]
            candidate_idx = ordered_by_sim[:top_k]

        claps_arr = self.df["claps"].to_numpy()
        # Sort candidates by claps descending, breaking ties with similarity descending
        sorted_idx = sorted(
            candidate_idx.tolist(),
            key=lambda i: (int(claps_arr[i]), float(similarities[i])),
            reverse=True,
        )[:top_k]

        results: list[dict[str, Any]] = []
        for idx in sorted_idx:
            row = self.df.iloc[idx]
            results.append(
                {
                    "title": row["title"] or "(Untitled)",
                    "url": row["url"],
                    "claps": int(row["claps"]),
                    "similarity_score": round(float(similarities[idx]), 4),
                    "author_name": row["author_name"],
                    "reading_time": float(row["reading_time"]),
                    "keywords": row["keywords"],
                }
            )
        return results


if __name__ == "__main__":
    rec = ArticleRecommender()
    count = rec.load_and_fit()
    print(f"Indexed {count} articles.")
    if count > 0:
        sample = rec.recommend(text="Machine Learning and Artificial Intelligence", top_k=10)
        for rank, item in enumerate(sample, start=1):
            print(f"{rank}. {item['title']} ({item['claps']} claps) -> {item['url']}")
