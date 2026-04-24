from __future__ import annotations

from typing import Any

from scraper import NewsScraper
from storage import JSONStorage
from summarizer import OpenAISummarizer
from trends import detect_trends
from utils import DEFAULT_SOURCES, make_article_hash, utc_timestamp


def run_pipeline(max_articles_per_source: int = 4) -> dict[str, Any]:
    """Runs the news workflow in one linear pass and returns the results."""

    scraper = NewsScraper()
    summarizer = OpenAISummarizer()
    storage = JSONStorage()
    previous_articles = storage.load_previous_run()
    known_hashes = storage.load_hashes()

    metrics = {
        "discovered_urls": 0,
        "duplicates": 0,
        "saved": 0,
        "failed": 0,
        "processed": 0,
    }
    articles_to_store: list[dict[str, Any]] = []

    for source in DEFAULT_SOURCES:
        try:
            article_urls = scraper.extract_article_urls(
                homepage_url=source.homepage_url,
                max_links=max_articles_per_source,
            )
        except Exception:
            metrics["failed"] += max_articles_per_source
            continue

        metrics["discovered_urls"] += len(article_urls)

        for article_url in article_urls:
            try:
                article = scraper.extract_article(article_url)
            except Exception:
                metrics["failed"] += 1
                continue

            if not article:
                metrics["failed"] += 1
                continue

            article_hash = make_article_hash(
                article["url"],
                article["title"],
                article["text"],
            )
            if article_hash in known_hashes:
                metrics["duplicates"] += 1
                continue

            summary = summarizer.summarize_text(
                title=article["title"],
                article_text=article["text"],
            )
            sentiment = summarizer.classify_article(
                title=article["title"],
                article_text=article["text"],
                summary_items=summary,
            )
            importance_score = summarizer.score_importance(
                title=article["title"],
                article_text=article["text"],
                summary_items=summary,
                classification_label=sentiment.label,
            )
            topics = summarizer.extract_topics(
                article_text=article["text"],
                summary_items=summary,
            )

            articles_to_store.append(
                {
                    "url": article["url"],
                    "title": article["title"],
                    "text": article["text"],
                    "summary": summary,
                    "sentiment": sentiment,
                    "topics": topics,
                    "importance_score": importance_score,
                    "timestamp": utc_timestamp(),
                    "source": article["source"],
                    "article_hash": article_hash,
                }
            )
            known_hashes.add(article_hash)
            metrics["processed"] += 1

    trend_comparison = detect_trends(
        current_articles=articles_to_store,
        previous_articles=previous_articles,
    )
    saved_articles = storage.save_articles(articles_to_store)
    metrics["saved"] = len(saved_articles)

    return {
        "articles": saved_articles,
        "metrics": metrics,
        "trends": trend_comparison,
        "openai_configured": summarizer.is_configured,
    }
