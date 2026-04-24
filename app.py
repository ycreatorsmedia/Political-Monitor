from __future__ import annotations

from typing import Any

import streamlit as st

from pipeline import run_pipeline
from storage import JSONStorage
from summarizer import generate_brief
from utils import DEFAULT_SOURCES


def render_sentiment(sentiment: str) -> None:
    """Displays a color-coded sentiment pill in the dashboard."""

    colors = {
        "Govt Positive": "#d4edda",
        "Govt Negative": "#f8d7da",
        "Opposition Attack": "#ffe5b4",
        "Governance Issue": "#fff3cd",
        "Political Strategy": "#d1ecf1",
        "neutral": "#e2e3e5",
        "Neutral": "#e2e3e5",
    }
    background = colors.get(sentiment, "#e2e3e5")
    st.markdown(
        (
            "<span style='display:inline-block;padding:0.2rem 0.6rem;border-radius:999px;"
            f"background:{background};font-size:0.9rem;font-weight:600'>{sentiment}</span>"
        ),
        unsafe_allow_html=True,
    )


def sort_articles_by_importance(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sorts articles by importance score in descending order."""

    return sorted(
        articles,
        key=lambda article: (
            int(article.get("importance_score", 0) or 0),
            article.get("timestamp", ""),
        ),
        reverse=True,
    )


def build_filter_options(articles: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Builds dynamic filter options from the current article data."""

    states = {
        str(article.get("state", "Unknown")).strip() or "Unknown"
        for article in articles
    }
    parties: set[str] = set()

    for article in articles:
        political_party = article.get("political_party", "Unknown")
        if isinstance(political_party, list):
            for party_name in political_party:
                cleaned_party = str(party_name).strip()
                if cleaned_party:
                    parties.add(cleaned_party)
        else:
            cleaned_party = str(political_party).strip()
            if cleaned_party:
                parties.add(cleaned_party)

    state_options = ["All"] + sorted(states)
    party_options = ["All"] + sorted(parties)
    return state_options, party_options


def filter_articles(
    articles: list[dict[str, Any]],
    selected_state: str,
    selected_party: str,
) -> list[dict[str, Any]]:
    """Filters articles by state and political party selections."""

    filtered_articles: list[dict[str, Any]] = []

    for article in articles:
        article_state = str(article.get("state", "Unknown")).strip() or "Unknown"
        political_party = article.get("political_party", "Unknown")
        if isinstance(political_party, list):
            article_parties = [str(item).strip() for item in political_party if str(item).strip()]
        else:
            article_parties = [str(political_party).strip() or "Unknown"]

        state_matches = selected_state == "All" or article_state == selected_state
        party_matches = selected_party == "All" or selected_party in article_parties
        if state_matches and party_matches:
            filtered_articles.append(article)

    return filtered_articles


def build_top_insights(articles: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Builds short top-line insights from the current article set."""

    ranked_articles = sort_articles_by_importance(articles)
    seen_fingerprints: set[str] = set()

    return {
        "key_developments": collect_insight_bullets(
            articles=ranked_articles,
            limit=3,
            seen_fingerprints=seen_fingerprints,
        ),
        "govt_negatives": collect_insight_bullets(
            articles=[article for article in ranked_articles if article.get("sentiment") == "Govt Negative"],
            limit=2,
            seen_fingerprints=seen_fingerprints,
        ),
        "opposition_attacks": collect_insight_bullets(
            articles=[article for article in ranked_articles if article.get("sentiment") == "Opposition Attack"],
            limit=2,
            seen_fingerprints=seen_fingerprints,
        ),
    }


def collect_insight_bullets(
    articles: list[dict[str, Any]],
    limit: int,
    seen_fingerprints: set[str],
) -> list[str]:
    """Collects concise, non-repeating bullets from article summaries."""

    bullets: list[str] = []

    for article in articles:
        for candidate in extract_insight_candidates(article):
            fingerprint = make_insight_fingerprint(candidate)
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            bullets.append(candidate)
            break
        if len(bullets) >= limit:
            break

    return bullets


def extract_insight_candidates(article: dict[str, Any]) -> list[str]:
    """Pulls short bullet candidates from one article record."""

    summary_items = article.get("summary") or []
    if isinstance(summary_items, str):
        summary_items = [summary_items]

    candidates: list[str] = []
    for item in summary_items[:2]:
        cleaned_item = " ".join(str(item).split()).strip(" -\n\t")
        if cleaned_item:
            candidates.append(cleaned_item)

    if not candidates and article.get("title"):
        candidates.append(str(article["title"]).strip())

    return candidates


def make_insight_fingerprint(text: str) -> str:
    """Normalizes insight text so similar bullets are only shown once."""

    normalized = "".join(character.lower() if character.isalnum() else " " for character in text)
    return " ".join(normalized.split()[:12])


def render_top_insights(articles: list[dict[str, Any]]) -> None:
    """Displays a compact insight summary near the top of the dashboard."""

    st.subheader("Top Insights")

    if not articles:
        st.info("No article insights available yet. Fetch news to generate highlights.")
        return

    insights = build_top_insights(articles)
    sections = [
        ("3 key developments today", insights["key_developments"], 3),
        ("2 major govt negatives", insights["govt_negatives"], 2),
        ("2 opposition attacks", insights["opposition_attacks"], 2),
    ]

    with st.container(border=True):
        for heading, bullets, expected_count in sections:
            st.markdown(f"**{heading}**")
            if bullets:
                st.markdown("\n".join(f"- {bullet}" for bullet in bullets))
            else:
                fallback_text = "No major items identified."
                if expected_count == 2:
                    fallback_text = "No strong items identified."
                st.markdown(f"- {fallback_text}")


def render_trending_topics(trends: dict[str, dict[str, Any]]) -> None:
    """Displays the latest topic trend comparison in a compact table."""

    st.subheader("Trending Topics")

    if not trends:
        st.info("No rising topics detected yet.")
        return

    header_columns = st.columns((3, 1, 1, 1))
    header_columns[0].markdown("**Topic**")
    header_columns[1].markdown("**Current**")
    header_columns[2].markdown("**Previous**")
    header_columns[3].markdown("**Status**")

    for topic, details in trends.items():
        status = str(details.get("status", "STABLE"))
        status_color = "#c62828" if status == "RISING" else "#4a4a4a"

        row_columns = st.columns((3, 1, 1, 1))
        row_columns[0].write(topic)
        row_columns[1].write(int(details.get("current", 0)))
        row_columns[2].write(int(details.get("previous", 0)))
        row_columns[3].markdown(
            f"<span style='color:{status_color};font-weight:700'>{status}</span>",
            unsafe_allow_html=True,
        )


def render_article_card(article: dict[str, Any], rank: int) -> None:
    """Renders one saved article as a Streamlit card."""

    summary_items = article.get("summary") or []
    if isinstance(summary_items, str):
        summary_items = [summary_items]
    political_party = article.get("political_party", "Unknown")
    if isinstance(political_party, list):
        political_party_text = ", ".join(str(item) for item in political_party)
    else:
        political_party_text = str(political_party)

    with st.container(border=True):
        if rank <= 5:
            st.markdown(f"**Top {rank} Story**")
        st.subheader(article.get("title", "Untitled Article"))
        st.caption(
            f"{article.get('source', 'Unknown source')} | "
            f"Importance: {article.get('importance_score', 0)} | "
            f"{article.get('timestamp', 'Unknown time')}"
        )
        render_sentiment(article.get("sentiment", "neutral"))
        st.caption(
            f"State: {article.get('state', 'Unknown')} | "
            f"Political Party: {political_party_text}"
        )
        st.markdown("\n".join(f"- {item}" for item in summary_items[:5]))
        st.markdown(f"[Open article]({article.get('url', '#')})")
        with st.expander("Full article text"):
            st.write(article.get("text", "No article text found."))


def load_recent_articles(limit: int = 20) -> list[dict[str, Any]]:
    """Loads the most recent saved articles for the dashboard."""

    storage = JSONStorage()
    articles = storage.load_articles()
    return sort_articles_by_importance(articles)[:limit]


def main() -> None:
    """Builds the Streamlit dashboard."""

    st.set_page_config(page_title="Political News Monitor", layout="wide")
    st.title("Political News Monitoring Dashboard")
    st.write(
        "Track fresh coverage from Indian news sites, summarize each article, "
        "and store the results in JSON."
    )

    if "dashboard_articles" not in st.session_state:
        st.session_state["dashboard_articles"] = load_recent_articles()
    if "generated_brief" not in st.session_state:
        st.session_state["generated_brief"] = ""
    if "trend_rows" not in st.session_state:
        st.session_state["trend_rows"] = {}

    state_options, party_options = build_filter_options(st.session_state["dashboard_articles"])

    with st.sidebar:
        st.header("Settings")
        max_articles_per_source = st.slider(
            "Articles per source",
            min_value=1,
            max_value=10,
            value=4,
        )
        st.caption("Tracked sources")
        for source in DEFAULT_SOURCES:
            st.markdown(f"- {source.name}")
        st.divider()
        selected_state = st.selectbox(
            "Filter by State",
            options=state_options,
        )
        selected_party = st.selectbox(
            "Filter by Political Party",
            options=party_options,
        )

    filtered_articles = filter_articles(
        articles=st.session_state["dashboard_articles"],
        selected_state=selected_state,
        selected_party=selected_party,
    )

    render_top_insights(filtered_articles)

    fetch_col, brief_col = st.columns(2)

    if fetch_col.button("Fetch News", type="primary", use_container_width=True):
        with st.spinner("Running the news pipeline..."):
            pipeline_result = run_pipeline(max_articles_per_source=max_articles_per_source)

        saved_articles = pipeline_result["articles"]
        metrics = pipeline_result["metrics"]
        trends = pipeline_result["trends"]
        openai_configured = pipeline_result["openai_configured"]
        st.session_state["dashboard_articles"] = sort_articles_by_importance(saved_articles) or load_recent_articles()
        st.session_state["generated_brief"] = ""
        st.session_state["trend_rows"] = trends

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("New Articles", metrics["saved"])
        col2.metric("Processed", metrics["processed"])
        col3.metric("Duplicates Skipped", metrics["duplicates"])
        col4.metric("Source Links Found", metrics["discovered_urls"])

        if not openai_configured:
            st.warning(
                "OPENAI_API_KEY is not set, so the app used a fallback extractive summary. "
                "Add your API key to enable OpenAI Responses API summaries."
            )
        elif metrics["saved"] == 0:
            st.info("No fresh articles were saved in this run.")
        else:
            st.success("Fresh news has been saved to JSON.")

    if brief_col.button("Generate Brief", use_container_width=True):
        if not filtered_articles:
            st.info("No articles match the current filters.")
        else:
            st.session_state["generated_brief"] = generate_brief(filtered_articles)

    if st.session_state["generated_brief"]:
        st.divider()
        st.subheader("Generated Brief")
        st.markdown(st.session_state["generated_brief"])

    st.divider()
    render_trending_topics(st.session_state["trend_rows"])

    st.divider()
    st.subheader("Latest Articles")

    if not st.session_state["dashboard_articles"]:
        st.info("No articles saved yet. Click 'Fetch News' to build the first batch.")
        return
    if not filtered_articles:
        st.info("No articles match the selected filters.")
        return

    for rank, article in enumerate(filtered_articles, start=1):
        render_article_card(article, rank)


if __name__ == "__main__":
    main()
