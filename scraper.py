from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

from utils import (
    DEFAULT_SOURCES,
    DEFAULT_TIMEOUT,
    SourceConfig,
    build_headers,
    matches_allowed_domain,
    normalize_url,
    normalize_whitespace,
)


class NewsScraper:
    """Collects article links from news homepages and extracts article text."""

    def __init__(
        self,
        sources: Iterable[SourceConfig] = DEFAULT_SOURCES,
        timeout: int = DEFAULT_TIMEOUT,
        session: requests.Session | None = None,
    ) -> None:
        """Initializes the scraper with source configs and a shared HTTP session."""

        self.sources = tuple(sources)
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update(build_headers())

    def get_source_config(self, url: str) -> SourceConfig | None:
        """Finds the matching source configuration for a URL."""

        hostname = urlparse(url).netloc.lower()
        for source in self.sources:
            if matches_allowed_domain(hostname, source.allowed_domains):
                return source
        return None

    def fetch_html(self, url: str) -> str:
        """Downloads raw HTML for a page."""

        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return response.text

    def extract_article_urls(self, homepage_url: str, max_links: int = 10) -> list[str]:
        """Extracts article URLs from a homepage or section page."""

        source = self.get_source_config(homepage_url)
        html = self.fetch_html(homepage_url)
        soup = BeautifulSoup(html, "html.parser")

        article_urls: list[str] = []
        seen_urls: set[str] = set()

        for anchor in soup.find_all("a", href=True):
            candidate_url = normalize_url(urljoin(homepage_url, anchor["href"]))
            if not candidate_url or candidate_url in seen_urls:
                continue
            if not self._is_article_url(candidate_url, source):
                continue
            seen_urls.add(candidate_url)
            article_urls.append(candidate_url)
            if len(article_urls) >= max_links:
                break

        return article_urls

    def extract_article(self, article_url: str) -> dict[str, str] | None:
        """Downloads one article page and returns its title and cleaned body text."""

        source = self.get_source_config(article_url)
        html = self.fetch_html(article_url)
        soup = BeautifulSoup(html, "html.parser")

        title = self._extract_title(soup)
        text = self._extract_article_text(soup, source)
        if not title or not text:
            return None

        return {
            "url": normalize_url(article_url),
            "title": title,
            "text": text,
            "source": source.name if source else "Unknown",
        }

    def _is_article_url(self, url: str, source: SourceConfig | None) -> bool:
        """Filters non-article links and keeps article-shaped URLs."""

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False

        path = parsed.path.lower()
        if not path or path == "/":
            return False

        excluded_fragments = {
            "video",
            "videos",
            "photo",
            "photos",
            "gallery",
            "webstories",
            "live-blog",
            "live-updates",
            "podcast",
        }
        if source:
            excluded_fragments.update(source.exclude_fragments)
            if not matches_allowed_domain(parsed.netloc, source.allowed_domains):
                return False

        if any(fragment in path for fragment in excluded_fragments):
            return False

        if source and any(
            re.search(pattern, url, flags=re.IGNORECASE)
            for pattern in source.article_patterns
        ):
            return True

        path_parts = [part for part in path.split("/") if part]
        return len(path_parts) >= 2 and len(path_parts[-1].split("-")) >= 5

    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extracts the most specific title available on an article page."""

        title_candidates = (
            soup.find("meta", attrs={"property": "og:title"}),
            soup.find("meta", attrs={"name": "twitter:title"}),
        )
        for candidate in title_candidates:
            if candidate and candidate.get("content"):
                return normalize_whitespace(candidate["content"])

        header = soup.find("h1")
        if header:
            return normalize_whitespace(header.get_text(" ", strip=True))

        if soup.title and soup.title.string:
            return normalize_whitespace(soup.title.string)

        return ""

    def _extract_article_text(
        self, soup: BeautifulSoup, source: SourceConfig | None
    ) -> str:
        """Chooses the best article container and returns its paragraph text."""

        candidate_containers: list[Tag] = []
        seen_container_ids: set[int] = set()

        selectors = list(source.article_selectors if source else ())
        selectors.extend(
            [
                "article",
                "div[itemprop='articleBody']",
                "main",
                "div.story_details",
                "div.td-post-content",
            ]
        )

        for selector in selectors:
            for container in soup.select(selector):
                if id(container) in seen_container_ids:
                    continue
                seen_container_ids.add(id(container))
                candidate_containers.append(container)

        best_text = ""
        for container in candidate_containers:
            candidate_text = self._collect_paragraphs(container)
            if len(candidate_text) > len(best_text):
                best_text = candidate_text

        if len(best_text) >= 200:
            return best_text

        return self._collect_paragraphs(soup.body or soup)

    def _collect_paragraphs(self, container: Tag) -> str:
        """Collects visible paragraph text from a candidate article container."""

        paragraphs: list[str] = []
        seen_paragraphs: set[str] = set()

        for paragraph in container.find_all("p"):
            text = normalize_whitespace(paragraph.get_text(" ", strip=True))
            if not text or text in seen_paragraphs or self._is_noise_paragraph(text):
                continue
            seen_paragraphs.add(text)
            paragraphs.append(text)

        return "\n\n".join(paragraphs)

    def _is_noise_paragraph(self, text: str) -> bool:
        """Filters common non-article boilerplate paragraphs."""

        normalized_text = text.lower()
        if len(normalized_text.split()) < 6:
            return True

        noise_starts = (
            "read more",
            "also read",
            "watch",
            "follow us",
            "subscribe",
            "advertisement",
            "updated:",
            "published:",
        )
        return normalized_text.startswith(noise_starts)
