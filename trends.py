from __future__ import annotations

from collections import Counter
from typing import Any


TOPIC_ALIASES = {
    "Water / Irrigation": "Water",
    "Electricity": "Electricity",
    "Roads & Infrastructure": "Roads & Infrastructure",
    "Corruption": "Corruption",
    "Welfare Schemes": "Welfare Schemes",
    "Law & Order": "Law & Order",
    "Elections / Politics": "Elections",
    "Economy / Jobs": "Economy / Jobs",
    "Education": "Education",
    "Health": "Health",
}


def get_topic_counts(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts article topics and returns counts plus a sorted topic ranking."""

    topic_counter: Counter[str] = Counter()

    for article in articles:
        topics = article.get("topics") or []
        if isinstance(topics, str):
            topics = [topics]

        seen_topics: set[str] = set()
        for topic in topics:
            normalized_topic = TOPIC_ALIASES.get(str(topic).strip())
            if not normalized_topic or normalized_topic in seen_topics:
                continue
            topic_counter[normalized_topic] += 1
            seen_topics.add(normalized_topic)

    topic_counts = dict(
        sorted(
            topic_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    top_topics = list(topic_counts.keys())

    return {
        "topic_counts": topic_counts,
        "top_topics": top_topics,
    }


def detect_trends(
    current_articles: list[dict[str, Any]],
    previous_articles: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compares topic counts and returns the top five rising topics."""

    current_counts = get_topic_counts(current_articles)["topic_counts"]
    previous_counts = get_topic_counts(previous_articles)["topic_counts"]
    all_topics = set(current_counts) | set(previous_counts)

    trend_rows: list[tuple[str, dict[str, Any]]] = []
    for topic in all_topics:
        current_count = current_counts.get(topic, 0)
        previous_count = previous_counts.get(topic, 0)
        spike = current_count - previous_count
        status = _get_trend_status(spike)

        trend_rows.append(
            (
                topic,
                {
                    "current": current_count,
                    "previous": previous_count,
                    "spike": spike,
                    "status": status,
                },
            )
        )

    rising_topics = [
        (topic, details)
        for topic, details in trend_rows
        if details["status"] == "RISING"
    ]
    rising_topics.sort(
        key=lambda item: (-item[1]["spike"], -item[1]["current"], item[0]),
    )

    return dict(rising_topics[:5])


def _get_trend_status(spike: int) -> str:
    """Maps a spike score to a simple trend label."""

    if spike >= 2:
        return "RISING"
    if spike < 0:
        return "DECLINING"
    return "STABLE"
