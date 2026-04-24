from __future__ import annotations

import json
import os
import re
from typing import Any

from utils import DEFAULT_OPENAI_MODEL

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional until dependencies are installed.
    OpenAI = None


TOPIC_DEFINITIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Water / Irrigation",
        (
            "water",
            "irrigation",
            "canal",
            "dam",
            "reservoir",
            "drinking water",
            "groundwater",
            "river water",
            "water shortage",
            "crop water",
        ),
    ),
    (
        "Electricity",
        (
            "electricity",
            "power supply",
            "power cut",
            "power outage",
            "blackout",
            "energy bill",
            "grid",
            "transformer",
            "discom",
            "electric bill",
        ),
    ),
    (
        "Roads & Infrastructure",
        (
            "road",
            "roads",
            "highway",
            "bridge",
            "flyover",
            "infrastructure",
            "metro",
            "railway",
            "airport",
            "construction",
            "expressway",
        ),
    ),
    (
        "Corruption",
        (
            "corruption",
            "scam",
            "bribe",
            "graft",
            "kickback",
            "money laundering",
            "fraud",
            "irregularity",
            "probe",
            "investigation",
        ),
    ),
    (
        "Welfare Schemes",
        (
            "welfare",
            "scheme",
            "subsidy",
            "beneficiary",
            "ration",
            "cash transfer",
            "pension",
            "housing scheme",
            "free cylinder",
            "social security",
        ),
    ),
    (
        "Law & Order",
        (
            "police",
            "crime",
            "violence",
            "clash",
            "arrest",
            "security",
            "riot",
            "murder",
            "rape",
            "custody",
            "law and order",
        ),
    ),
    (
        "Elections / Politics",
        (
            "election",
            "elections",
            "poll",
            "polls",
            "voting",
            "campaign",
            "alliance",
            "seat sharing",
            "candidate",
            "manifesto",
            "constituency",
            "coalition",
            "floor test",
        ),
    ),
    (
        "Economy / Jobs",
        (
            "economy",
            "jobs",
            "employment",
            "unemployment",
            "inflation",
            "price rise",
            "market",
            "industry",
            "investment",
            "gdp",
            "livelihood",
        ),
    ),
    (
        "Education",
        (
            "education",
            "school",
            "college",
            "university",
            "student",
            "teacher",
            "exam",
            "scholarship",
            "classroom",
            "curriculum",
        ),
    ),
    (
        "Health",
        (
            "health",
            "hospital",
            "medical",
            "doctor",
            "patient",
            "disease",
            "medicine",
            "vaccination",
            "clinic",
            "public health",
        ),
    ),
)


class PoliticalIntentClassification(str):
    """Stores a classification label while keeping extra metadata attached."""

    def __new__(cls, label: str, confidence: int, reasoning: str) -> "PoliticalIntentClassification":
        """Creates a string-like classification object with attached metadata."""

        instance = str.__new__(cls, label)
        instance.label = label
        instance.confidence = confidence
        instance.reasoning = reasoning
        return instance

    def to_dict(self) -> dict[str, Any]:
        """Returns the classification as a serializable dictionary."""

        return {
            "label": self.label,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


class OpenAISummarizer:
    """Summarizes article text and classifies political sentiment."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        """Initializes the OpenAI client and picks a default model."""

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.client = OpenAI(api_key=self.api_key) if self.api_key and OpenAI else None

    @property
    def is_configured(self) -> bool:
        """Reports whether OpenAI credentials are available."""

        return self.client is not None

    def summarize_text(self, title: str, article_text: str) -> list[str]:
        """Builds a 5-bullet summary for an article."""

        if not self.client:
            return self._build_fallback_summary(article_text)["summary"]

        try:
            response = self.client.responses.create(
                model=self.model,
                input=self._build_summary_messages(title=title, article_text=article_text),
                max_output_tokens=500,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "political_news_bullets",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "summary": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["summary"],
                            "additionalProperties": False,
                        },
                    }
                },
            )
            payload = json.loads(response.output_text)
            return self._normalize_summary_items(payload.get("summary", []), article_text)
        except Exception:
            return self._build_fallback_summary(article_text)["summary"]

    def classify_article(
        self,
        title: str,
        article_text: str,
        summary_items: list[str] | None = None,
    ) -> PoliticalIntentClassification:
        """Classifies political intent and returns label, confidence, and reasoning."""

        if not self.client:
            return self._build_disabled_classification()

        try:
            response = self.client.responses.create(
                model=self.model,
                input=self._build_classification_messages(
                    title=title,
                    article_text=article_text,
                    summary_items=summary_items or [],
                ),
                max_output_tokens=150,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "political_news_sentiment",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "label": {
                                    "type": "string",
                                    "enum": [
                                        "Govt Positive",
                                        "Govt Negative",
                                        "Opposition Attack",
                                        "Governance Issue",
                                        "Political Strategy",
                                        "Neutral",
                                    ],
                                },
                                "confidence": {"type": "integer"},
                                "reasoning": {"type": "string"},
                            },
                            "required": ["label", "confidence", "reasoning"],
                            "additionalProperties": False,
                        },
                    }
                },
            )
            payload = json.loads(response.output_text)
            return self._normalize_classification(payload)
        except Exception:
            return self._build_fallback_classification(
                title=title,
                article_text=article_text,
                summary_items=summary_items or [],
            )

    def summarize_article(self, title: str, article_text: str) -> dict[str, Any]:
        """Keeps the original combined interface for backward compatibility."""

        summary = self.summarize_text(title=title, article_text=article_text)
        sentiment = self.classify_article(
            title=title,
            article_text=article_text,
            summary_items=summary,
        )
        topics = self.extract_topics(
            article_text=article_text,
            summary_items=summary,
        )
        return {
            "summary": summary,
            "sentiment": sentiment.label,
            "classification": sentiment.to_dict(),
            "topics": topics,
        }

    def extract_topics(
        self,
        article_text: str,
        summary_items: list[str] | None = None,
    ) -> list[str]:
        """Extracts up to two deterministic topics from the article summary and text."""

        summary_text = " ".join(summary_items or []).lower()
        article_body = article_text.lower()
        scored_topics: list[tuple[int, str]] = []

        for topic_name, keywords in TOPIC_DEFINITIONS:
            score = 0
            for keyword in keywords:
                score += summary_text.count(keyword) * 3
                score += article_body.count(keyword)
            scored_topics.append((score, topic_name))

        ranked_topics = sorted(
            scored_topics,
            key=lambda item: item[0],
            reverse=True,
        )
        selected_topics = [topic_name for score, topic_name in ranked_topics if score > 0][:2]

        if not selected_topics:
            return ["Elections / Politics"]

        return selected_topics

    def score_importance(
        self,
        title: str,
        article_text: str,
        summary_items: list[str] | None = None,
        classification_label: str | None = None,
    ) -> int:
        """Scores how important an article is on a normalized 0-100 scale."""

        combined_text = " ".join(
            [
                title,
                " ".join(summary_items or []),
                article_text[:5000],
                classification_label or "",
            ]
        ).lower()

        national_leader_terms = (
            "prime minister",
            "narendra modi",
            "amit shah",
            "rahul gandhi",
            "mallikarjun kharge",
            "nirmala sitharaman",
            "s jaishankar",
            "jp nadda",
            "sonia gandhi",
            "president",
            "union minister",
            "home minister",
            "finance minister",
            "parliament",
            "lok sabha",
            "rajya sabha",
        )
        cm_pm_terms = (
            "chief minister",
            "cm ",
            "prime minister",
            "pm ",
            "narendra modi",
        )
        conflict_terms = (
            "attack",
            "attacked",
            "protest",
            "protests",
            "controversy",
            "controversial",
            "clash",
            "clashes",
            "row",
            "slam",
            "slammed",
            "hit out",
            "allegation",
            "allegations",
            "criticised",
            "criticized",
            "accused",
        )
        policy_impact_terms = (
            "policy",
            "decision",
            "bill",
            "ordinance",
            "scheme",
            "cabinet",
            "approved",
            "approval",
            "announced",
            "announcement",
            "law",
            "legislation",
            "reform",
            "order",
            "directive",
            "ruling",
            "verdict",
        )
        high_signal_terms = (
            "crisis",
            "scam",
            "protest",
        )

        def has_match(terms: tuple[str, ...]) -> bool:
            """Checks whether any scoring term appears in the article text."""

            return any(term in combined_text for term in terms)

        def count_occurrences(terms: tuple[str, ...]) -> int:
            """Counts keyword occurrences for repeated high-signal terms."""

            return sum(combined_text.count(term) for term in terms)

        raw_score = 0
        if has_match(national_leader_terms):
            raw_score += 30
        if has_match(cm_pm_terms):
            raw_score += 20
        if has_match(conflict_terms) or classification_label in {"Opposition Attack", "Govt Negative"}:
            raw_score += 20
        if has_match(policy_impact_terms) or classification_label == "Govt Positive":
            raw_score += 15
        if count_occurrences(high_signal_terms) >= 2:
            raw_score += 10

        normalized_score = round((min(raw_score, 95) / 95) * 100)
        return max(0, min(normalized_score, 100))

    def _build_summary_messages(
        self, title: str, article_text: str
    ) -> list[dict[str, str]]:
        """Builds the Responses API prompt for structured summarization."""

        trimmed_text = article_text[:12000]
        return [
            {
                "role": "system",
                "content": (
                    "You are analyzing Indian political news. "
                    "Return JSON with exactly 5 short bullet-style summary items. "
                    "Keep each point factual, concise, and grounded in the article."
                ),
            },
            {
                "role": "user",
                "content": f"Title: {title}\n\nArticle:\n{trimmed_text}",
            },
        ]

    def _build_classification_messages(
        self,
        title: str,
        article_text: str,
        summary_items: list[str],
    ) -> list[dict[str, str]]:
        """Builds the Responses API prompt for sentiment classification."""

        summary_block = "\n".join(f"- {item}" for item in summary_items[:5])
        trimmed_text = article_text[:8000]
        return [
            {
                "role": "system",
                "content": (
                    "You are analyzing Indian political news framing. "
                    "Detect three things before labeling the article: "
                    "who is speaking (government, opposition, or media/reporter voice), "
                    "who or what is being targeted (government, opposition, or a public issue), "
                    "and the apparent intent (praise, criticism, attack, or neutral reporting). "
                    "Then return JSON with label, confidence, and one-line reasoning. "
                    "Allowed labels are: Govt Positive, Govt Negative, Opposition Attack, "
                    "Governance Issue, Political Strategy, Neutral. "
                    "Choose Opposition Attack when opposition voices attack the government. "
                    "Choose Govt Positive when the government is announcing, defending, or being praised for action. "
                    "Choose Govt Negative when the reporting highlights government failure, criticism, or damaging allegations. "
                    "Choose Governance Issue when the central focus is a civic or public-service problem such as water, electricity, roads, jobs, health, or corruption. "
                    "Choose Political Strategy for alliances, seat sharing, defections, leadership struggles, campaign tactics, or internal party moves. "
                    "Choose Neutral when the framing is mostly descriptive and none of the other labels clearly dominate."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Title: {title}\n\n"
                    f"Summary:\n{summary_block}\n\n"
                    f"Article:\n{trimmed_text}"
                ),
            },
        ]

    def _normalize_summary_items(
        self, items: list[str], article_text: str
    ) -> list[str]:
        """Normalizes summary output into exactly five concise lines."""

        cleaned_items = [
            item.strip(" -\n\t")
            for item in items
            if isinstance(item, str) and item.strip()
        ]
        if len(cleaned_items) >= 5:
            return cleaned_items[:5]
        return self._build_fallback_summary(article_text)["summary"]

    def _normalize_classification(self, payload: dict[str, Any]) -> PoliticalIntentClassification:
        """Validates and normalizes structured classification output."""

        allowed_labels = {
            "Govt Positive",
            "Govt Negative",
            "Opposition Attack",
            "Governance Issue",
            "Political Strategy",
            "Neutral",
        }
        label = str(payload.get("label", "Neutral")).strip()
        if label not in allowed_labels:
            label = "Neutral"

        try:
            confidence = int(payload.get("confidence", 50))
        except (TypeError, ValueError):
            confidence = 50
        confidence = max(0, min(confidence, 100))

        reasoning = str(payload.get("reasoning", "The article is mostly straightforward reporting.")).strip()
        reasoning = re.sub(r"\s+", " ", reasoning).splitlines()[0]
        if not reasoning:
            reasoning = "The article is mostly straightforward reporting."

        return PoliticalIntentClassification(
            label=label,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _build_fallback_summary(self, article_text: str) -> dict[str, Any]:
        """Creates a simple extractive summary when OpenAI is unavailable."""

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", article_text)
            if sentence.strip()
        ]
        bullets = sentences[:5]
        while len(bullets) < 5:
            bullets.append("Additional article context was limited in the extracted text.")
        return {"summary": bullets, "sentiment": "neutral"}

    def _build_disabled_classification(self) -> PoliticalIntentClassification:
        """Returns an explicit disabled classification when AI is unavailable."""

        return PoliticalIntentClassification(
            label="Unknown (AI disabled)",
            confidence=0,
            reasoning="AI classification is unavailable because the OpenAI API is not configured.",
        )

    def _build_fallback_classification(
        self,
        title: str,
        article_text: str,
        summary_items: list[str],
    ) -> PoliticalIntentClassification:
        """Classifies political intent with keyword-based heuristics."""

        combined_text = " ".join(
            [
                title,
                " ".join(summary_items[:5]),
                article_text[:4000],
            ]
        ).lower()

        govt_speaker_terms = (
            "prime minister",
            "pm ",
            "government",
            "govt",
            "bjp",
            "nda",
            "chief minister",
            "cm ",
            "minister",
            "cabinet",
            "union minister",
            "official said",
            "government said",
        )
        opposition_speaker_terms = (
            "opposition",
            "congress",
            "rahul gandhi",
            "mallikarjun kharge",
            "aap",
            "tmc",
            "trinamool",
            "samajwadi",
            "rjd",
            "dmk",
            "left party",
            "shiv sena",
            "opposition leader",
        )
        govt_target_terms = (
            "government",
            "govt",
            "centre",
            "central government",
            "administration",
            "bjp",
            "nda",
            "prime minister",
            "ministry",
        )
        opposition_target_terms = (
            "opposition",
            "congress",
            "alliance partner",
            "rebel leader",
            "party rival",
            "opposition bloc",
        )
        public_issue_terms = (
            "water",
            "electricity",
            "power cut",
            "roads",
            "healthcare",
            "hospital",
            "jobs",
            "unemployment",
            "inflation",
            "price rise",
            "corruption",
            "shortage",
            "crime",
            "school",
            "education",
            "farmer",
            "flood",
            "drought",
            "civic",
            "public grievance",
        )
        praise_terms = (
            "hailed",
            "praised",
            "launched",
            "announced",
            "inaugurated",
            "approved",
            "boost",
            "benefit",
            "scheme",
            "relief",
            "achievement",
            "success",
        )
        criticism_terms = (
            "criticised",
            "criticized",
            "slammed",
            "attacked",
            "hit out",
            "blamed",
            "failed",
            "failure",
            "crisis",
            "exposed",
            "row",
            "controversy",
            "shortcoming",
            "lapse",
            "alleged",
            "allegation",
        )
        strategy_terms = (
            "alliance",
            "seat sharing",
            "coalition",
            "defection",
            "joined the party",
            "joined bjp",
            "joined congress",
            "candidate list",
            "ticket distribution",
            "internal party",
            "leadership change",
            "reshuffle",
            "campaign strategy",
            "floor test",
            "support from",
            "electoral strategy",
        )

        def count_matches(terms: tuple[str, ...]) -> int:
            """Counts keyword matches in the combined article text."""

            return sum(1 for term in terms if term in combined_text)

        govt_speaker_hits = count_matches(govt_speaker_terms)
        opposition_speaker_hits = count_matches(opposition_speaker_terms)
        govt_target_hits = count_matches(govt_target_terms)
        opposition_target_hits = count_matches(opposition_target_terms)
        public_issue_hits = count_matches(public_issue_terms)
        praise_hits = count_matches(praise_terms)
        criticism_hits = count_matches(criticism_terms)
        strategy_hits = count_matches(strategy_terms)

        if opposition_speaker_hits > govt_speaker_hits:
            speaker = "opposition"
        elif govt_speaker_hits > 0:
            speaker = "government"
        else:
            speaker = "media"

        if public_issue_hits >= max(govt_target_hits, opposition_target_hits, 2):
            target = "public issue"
        elif govt_target_hits >= opposition_target_hits and govt_target_hits > 0:
            target = "government"
        elif opposition_target_hits > 0:
            target = "opposition"
        else:
            target = "public issue" if public_issue_hits > 0 else "government"

        if criticism_hits > praise_hits:
            intent = "criticism"
        elif praise_hits > criticism_hits:
            intent = "praise"
        else:
            intent = "reporting"

        if strategy_hits >= 2:
            label = "Political Strategy"
            confidence = min(95, 60 + strategy_hits * 10)
        elif public_issue_hits >= 2 and target == "public issue":
            label = "Governance Issue"
            confidence = min(95, 60 + public_issue_hits * 8)
        elif speaker == "opposition" and target == "government" and intent == "criticism":
            label = "Opposition Attack"
            confidence = min(95, 65 + opposition_speaker_hits * 8 + criticism_hits * 5)
        elif speaker == "government" and intent == "praise":
            label = "Govt Positive"
            confidence = min(95, 60 + govt_speaker_hits * 8 + praise_hits * 5)
        elif target == "government" and intent == "criticism":
            label = "Govt Negative"
            confidence = min(95, 58 + govt_target_hits * 6 + criticism_hits * 5)
        else:
            label = "Neutral"
            confidence = 50

        reasoning = (
            f"Detected {speaker} voice targeting the {target} with {intent} intent, "
            f"so the article is best categorized as {label}."
        )
        return PoliticalIntentClassification(
            label=label,
            confidence=confidence,
            reasoning=reasoning,
        )


def generate_brief(articles: list[dict[str, Any]]) -> str:
    """Creates a structured political brief from article summaries."""

    ranked_articles = sorted(
        articles,
        key=lambda article: (
            int(article.get("importance_score", 0) or 0),
            article.get("timestamp", ""),
        ),
        reverse=True,
    )
    seen_fingerprints: set[str] = set()

    sections = [
        ("TOP DEVELOPMENTS", _collect_brief_bullets(ranked_articles, limit=5, seen_fingerprints=seen_fingerprints)),
        (
            "GOVT POSITIVE",
            _collect_brief_bullets(
                [article for article in ranked_articles if article.get("sentiment") == "Govt Positive"],
                limit=3,
                seen_fingerprints=seen_fingerprints,
            ),
        ),
        (
            "GOVT NEGATIVE",
            _collect_brief_bullets(
                [article for article in ranked_articles if article.get("sentiment") == "Govt Negative"],
                limit=3,
                seen_fingerprints=seen_fingerprints,
            ),
        ),
        (
            "OPPOSITION ATTACKS",
            _collect_brief_bullets(
                [article for article in ranked_articles if article.get("sentiment") == "Opposition Attack"],
                limit=3,
                seen_fingerprints=seen_fingerprints,
            ),
        ),
        (
            "KEY GOVERNANCE ISSUES",
            _collect_brief_bullets(
                [article for article in ranked_articles if article.get("sentiment") == "Governance Issue"],
                limit=3,
                seen_fingerprints=seen_fingerprints,
            ),
        ),
    ]

    formatted_sections: list[str] = []
    for heading, bullets in sections:
        section_lines = [f"{heading}:"]
        if bullets:
            section_lines.extend(f"- {bullet}" for bullet in bullets)
        else:
            section_lines.append("- No major updates identified.")
        formatted_sections.append("\n".join(section_lines))

    return "\n\n".join(formatted_sections)


def _collect_brief_bullets(
    articles: list[dict[str, Any]],
    limit: int,
    seen_fingerprints: set[str],
) -> list[str]:
    """Collects unique summary bullets from the most important articles."""

    selected_bullets: list[str] = []

    for article in articles:
        for candidate in _extract_brief_candidates(article):
            fingerprint = _make_brief_fingerprint(candidate)
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            selected_bullets.append(candidate)
            break
        if len(selected_bullets) >= limit:
            break

    return selected_bullets


def _extract_brief_candidates(article: dict[str, Any]) -> list[str]:
    """Builds clean bullet candidates from an article summary."""

    summary_items = article.get("summary") or []
    if isinstance(summary_items, str):
        summary_items = [summary_items]

    candidates: list[str] = []
    for item in summary_items[:3]:
        cleaned_item = re.sub(r"\s+", " ", str(item)).strip(" -\n\t")
        if cleaned_item:
            candidates.append(cleaned_item)

    if not candidates and article.get("title"):
        candidates.append(str(article["title"]).strip())

    return candidates


def _make_brief_fingerprint(text: str) -> str:
    """Normalizes a bullet so repeated brief items can be skipped."""

    normalized = re.sub(r"[^a-z0-9\s]", "", text.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    words = normalized.split()
    return " ".join(words[:12])
