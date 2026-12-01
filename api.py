"""
Part B: FastAPI Article Recommendation Service.

Accepts user text or keywords via GET or POST /recommend and returns the top 10
similar Medium articles sorted by clap count.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from recommender import DEFAULT_DATA_CSV, ArticleRecommender

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"

DATA_CSV_PATH = os.getenv("SCRAPED_CSV_PATH", DEFAULT_DATA_CSV)
recommender = ArticleRecommender(csv_path=DATA_CSV_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    recommender.load_and_fit()
    yield


app = FastAPI(
    title="Medium Article Recommendation API",
    description=(
        "Recommends the top 10 most-clapped Medium articles similar to input text or keywords."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    text: Optional[str] = Field(
        default=None,
        description="Free-form topic or article text, e.g. 'How to learn Machine Learning?'",
    )
    keywords: Optional[str] = Field(
        default=None,
        description="Comma-separated keywords, e.g. 'Python, AI, Deep Learning'",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of recommended articles to return (default 10).",
    )

    @model_validator(mode="after")
    def check_text_or_keywords(self) -> "RecommendRequest":
        has_text = bool(self.text and self.text.strip())
        has_kw = bool(self.keywords and self.keywords.strip())
        if not has_text and not has_kw:
            raise ValueError("At least one of 'text' or 'keywords' must be provided.")
        return self


class ArticleResult(BaseModel):
    title: str
    url: str
    claps: int
    similarity_score: float
    author_name: str
    reading_time: float
    keywords: str


class RecommendResponse(BaseModel):
    query: dict[str, Optional[str]]
    total_indexed_articles: int
    count: int
    results: list[ArticleResult]


def _run_recommendation(
    text: Optional[str],
    keywords: Optional[str],
    top_k: int,
) -> RecommendResponse:
    if not recommender.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Recommendation index is empty because scrapping_results.csv is missing or empty. "
                "Run scraper.py first."
            ),
        )
    try:
        results = recommender.recommend(text=text, keywords=keywords, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RecommendResponse(
        query={"text": text, "keywords": keywords},
        total_indexed_articles=len(recommender.df),
        count=len(results),
        results=[ArticleResult(**item) for item in results],
    )


@app.get("/", include_in_schema=False)
def ui_home():
    if INDEX_HTML_PATH.exists():
        return FileResponse(INDEX_HTML_PATH, media_type="text/html")
    return JSONResponse(api_info())


@app.get("/api", tags=["General"])
def api_info() -> dict:
    return {
        "service": "Medium Article Recommendation API",
        "indexed_articles": len(recommender.df) if recommender.is_ready else 0,
        "ui_url": "/",
        "docs_url": "/docs",
        "endpoints": {
            "GET /recommend": "?text=Machine+Learning&keywords=Python,+AI",
            "POST /recommend": '{"text": "How to learn Machine Learning?", "keywords": "Python, AI"}',
            "GET /health": "Check service and dataset status",
        },
    }


@app.get("/health", tags=["General"])
def health() -> dict:
    return {
        "status": "ok" if recommender.is_ready else "no_data",
        "indexed_articles": len(recommender.df) if recommender.is_ready else 0,
        "dataset_path": str(recommender.csv_path),
    }


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_post(payload: RecommendRequest) -> RecommendResponse:
    """Recommend top similar articles sorted by claps using JSON body input."""
    return _run_recommendation(payload.text, payload.keywords, payload.top_k)


@app.get("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_get(
    text: Optional[str] = Query(
        default=None,
        description="Topic or text query, e.g. 'How to learn Machine Learning?'",
    ),
    keywords: Optional[str] = Query(
        default=None,
        description="Keywords query, e.g. 'Python, AI, Deep Learning'",
    ),
    top_k: int = Query(default=10, ge=1, le=50),
) -> RecommendResponse:
    """Recommend top similar articles sorted by claps using URL query parameters."""
    if not (text and text.strip()) and not (keywords and keywords.strip()):
        raise HTTPException(
            status_code=422,
            detail="At least one query parameter ('text' or 'keywords') is required.",
        )
    return _run_recommendation(text, keywords, top_k)
