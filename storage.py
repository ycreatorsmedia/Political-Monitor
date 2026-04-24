from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from utils import DEFAULT_STORAGE_PATH, make_article_hash


class JSONStorage:
    """Persists article records as timestamped run files on disk."""

    def __init__(self, file_path: str | Path = DEFAULT_STORAGE_PATH) -> None:
        """Stores the data directory and legacy file path."""

        configured_path = Path(file_path)
        if configured_path.suffix.lower() == ".json":
            self.storage_dir = configured_path.parent
            self.legacy_file_path = configured_path
        else:
            self.storage_dir = configured_path
            self.legacy_file_path = configured_path / "news_articles.json"

    def ensure_storage_dir(self) -> None:
        """Creates the parent directory for run files when needed."""

        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def load_articles(self) -> list[dict]:
        """Loads the latest non-empty run, falling back to legacy storage when needed."""

        latest_articles = self.load_latest_run(skip_empty=True)
        if latest_articles:
            return latest_articles
        return self._load_legacy_articles()

    def load_latest_run(self, skip_empty: bool = False) -> list[dict]:
        """Loads the most recent saved run file."""

        for run_file in reversed(self._list_run_files()):
            articles = self._load_json_file(run_file)
            if skip_empty and not articles:
                continue
            return articles
        return []

    def load_previous_run(self) -> list[dict]:
        """Loads the run that should be treated as the previous baseline."""

        latest_run = self.load_latest_run(skip_empty=False)
        if latest_run:
            return latest_run
        return self._load_legacy_articles()

    def load_hashes(self) -> set[str]:
        """Loads all known article hashes across every saved run."""

        hashes: set[str] = set()
        for article in self._load_all_articles():
            article_hash = article.get("article_hash") or make_article_hash(
                article.get("url", ""),
                article.get("title", ""),
                article.get("text", ""),
            )
            hashes.add(article_hash)
        return hashes

    def save_articles(self, articles: list[dict]) -> list[dict]:
        """Saves the current run to a timestamped file and returns the saved records."""

        self.ensure_storage_dir()
        unique_articles: list[dict] = []
        seen_hashes: set[str] = set()

        for article in articles:
            article_hash = article.get("article_hash") or make_article_hash(
                article.get("url", ""),
                article.get("title", ""),
                article.get("text", ""),
            )
            if article_hash in seen_hashes:
                continue

            record = dict(article)
            record["article_hash"] = article_hash
            unique_articles.append(record)
            seen_hashes.add(article_hash)

        run_file_path = self._build_run_file_path()
        run_file_path.write_text(
            json.dumps(unique_articles, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return unique_articles

    def _build_run_file_path(self) -> Path:
        """Builds a unique timestamped file path for the current run."""

        timestamp = datetime.now().strftime("run_%Y_%m_%d_%H")
        candidate_path = self.storage_dir / f"{timestamp}.json"
        if not candidate_path.exists():
            return candidate_path

        suffix = 1
        while True:
            candidate_path = self.storage_dir / f"{timestamp}_{suffix:02d}.json"
            if not candidate_path.exists():
                return candidate_path
            suffix += 1

    def _list_run_files(self) -> list[Path]:
        """Returns all run files in chronological filename order."""

        if not self.storage_dir.exists():
            return []
        return sorted(self.storage_dir.glob("run_*.json"))

    def _load_all_articles(self) -> list[dict]:
        """Loads articles from all run files plus legacy storage."""

        articles: list[dict] = []
        for run_file in self._list_run_files():
            articles.extend(self._load_json_file(run_file))
        articles.extend(self._load_legacy_articles())
        return articles

    def _load_legacy_articles(self) -> list[dict]:
        """Loads the legacy single-file article store when present."""

        return self._load_json_file(self.legacy_file_path)

    def _load_json_file(self, path: Path) -> list[dict]:
        """Loads article data from one JSON file."""

        if not path.exists():
            return []

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

        if isinstance(payload, list):
            return payload
        return []
