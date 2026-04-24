from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse

DEFAULT_TIMEOUT = 15
DEFAULT_STORAGE_PATH = "data/news_articles.json"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class SourceConfig:
    """Describes one news source and the selectors used to parse it."""

    name: str
    homepage_url: str
    allowed_domains: tuple[str, ...]
    article_patterns: tuple[str, ...]
    article_selectors: tuple[str, ...]
    exclude_fragments: tuple[str, ...] = ()


DEFAULT_SOURCES = (
    SourceConfig(
        name="NDTV India",
        homepage_url="https://www.ndtv.com/india",
        allowed_domains=("www.ndtv.com", "ndtv.com"),
        article_patterns=(r"ndtv\.com/.+?-\d+$",),
        article_selectors=(
            "div[itemprop='articleBody']",
            "div.ins_storybody",
            "#ins_storybody",
            "article",
        ),
        exclude_fragments=(
            "video",
            "videos",
            "photos",
            "webstories",
            "live-updates",
            "live-blog",
        ),
    ),
    SourceConfig(
        name="The Indian Express",
        homepage_url="https://indianexpress.com/section/india/",
        allowed_domains=("www.indianexpress.com", "indianexpress.com"),
        article_patterns=(r"indianexpress\.com/article/",),
        article_selectors=(
            "div.story_details",
            "div.full-details",
            "div[itemprop='articleBody']",
            "article",
        ),
        exclude_fragments=(
            "photos",
            "videos",
            "live-blog",
            "live-updates",
        ),
    ),
    SourceConfig(
        name="ThePrint Politics",
        homepage_url="https://theprint.in/category/politics/",
        allowed_domains=("www.theprint.in", "theprint.in"),
        article_patterns=(r"theprint\.in/[^/]+/[^/]+/\d+/?$",),
        article_selectors=(
            "div.td-post-content",
            "div.tdb-block-inner",
            "div[itemprop='articleBody']",
            "article",
        ),
        exclude_fragments=(
            "photos",
            "videos",
            "opinion",
            "web-stories",
        ),
    ),
)


def build_headers() -> dict[str, str]:
    """Builds a browser-like header set for polite HTTP requests."""

    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    }


def normalize_whitespace(value: str) -> str:
    """Collapses repeated whitespace into single spaces."""

    return " ".join(value.split())


def normalize_url(url: str) -> str:
    """Strips tracking parameters and fragments from a URL."""

    parsed = urlparse(url)
    clean_path = parsed.path.rstrip("/") or parsed.path or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            "",
            "",
            "",
        )
    )


def matches_allowed_domain(hostname: str, allowed_domains: tuple[str, ...]) -> bool:
    """Checks whether a hostname belongs to one of the configured domains."""

    normalized_host = hostname.lower()
    return any(
        normalized_host == domain or normalized_host.endswith(f".{domain}")
        for domain in allowed_domains
    )


def make_article_hash(url: str, title: str, text: str) -> str:
    """Creates a stable hash so duplicate articles can be skipped."""

    payload = f"{normalize_url(url)}|{normalize_whitespace(title)}|{normalize_whitespace(text[:1000])}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def utc_timestamp() -> str:
    """Returns the current timestamp in ISO 8601 format."""

    return datetime.now(timezone.utc).isoformat()
