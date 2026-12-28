"""CortexAI 5-agent orchestrator with bounded loops, retries, timeouts, and structured Pydantic outputs."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from sqlalchemy.orm import Session

from app.evaluation.rag_metrics import tokenize
from app.modules.cortex.models import AgentStepTrace, ResearchReport, ResearchTask
from app.modules.cortex.schemas import (
    AnalysisOutput,
    CategoryComparison,
    CreateResearchRequest,
    EvidenceItem,
    PlannerOutput,
    ReportOutput,
    ReportSection,
    ResearchOutput,
    ResearchPipelineState,
    ResearchSubtask,
    SourceFinding,
    SourceRecommendation,
    VerificationOutput,
    VerifiedClaimItem,
)
from app.modules.trustlens.retriever import ChunkCandidate, retrieve_chunks
from app.modules.trustlens.service import load_user_chunk_candidates
from app.services.activity import record_activity
from app.services.llm_provider import LLMProviderService
from app.core.logging import get_logger
logger = get_logger(__name__)
T = TypeVar("T")


def execute_with_retry_and_timeout(
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    timeout_seconds: float = 15.0,
) -> Tuple[T, int, float]:
    """Run an agent callable with bounded retries and wall-clock timeout checking."""
    overall_start = time.perf_counter()
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 2):
        elapsed = time.perf_counter() - overall_start
        if elapsed > timeout_seconds:
            raise TimeoutError(f"Agent execution exceeded timeout of {timeout_seconds}s.")
        try:
            result = fn()
            duration_ms = round((time.perf_counter() - overall_start) * 1000, 2)
            if (time.perf_counter() - overall_start) > timeout_seconds:
                raise TimeoutError(f"Agent exceeded timeout ({timeout_seconds}s) during execution.")
            return result, attempt, duration_ms
        except TimeoutError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt > max_retries:
                raise
    raise RuntimeError(f"Agent failed after retries: {last_exc}")


class PlannerAgent:
    name = "PlannerAgent"

    def run(self, query: str, max_subtasks: int) -> PlannerOutput:
        cleaned = query.strip()
        # Break compound questions on conjunctions / clauses, bounded by max_subtasks
        clauses = [
            c.strip(" ?.")
            for c in re.split(r"\b(?:and|vs\.?|versus|compared to|as well as)\b|[;?\n]+", cleaned, flags=re.I)
            if len(c.strip()) >= 4
        ]
        if not clauses:
            clauses = [cleaned]

        subtasks: List[ResearchSubtask] = []
        subtasks.append(
            ResearchSubtask(
                subtask_id="ST-1",
                title="Core Domain Evidence Retrieval",
                search_query=cleaned,
                rationale="Retrieve primary evidence directly addressing the central research question.",
            )
        )

        for idx, clause in enumerate(clauses[: max(0, max_subtasks - 2)], start=2):
            if clause.lower() == cleaned.lower():
                continue
            subtasks.append(
                ResearchSubtask(
                    subtask_id=f"ST-{len(subtasks) + 1}",
                    title=f"Focused Sub-topic: {clause[:48]}",
                    search_query=clause,
                    rationale=f"Gather specific evidence covering '{clause[:60]}'.",
                )
            )

        if len(subtasks) < max_subtasks:
            subtasks.append(
                ResearchSubtask(
                    subtask_id=f"ST-{len(subtasks) + 1}",
                    title="Risks, Limitations & Trade-offs",
                    search_query=f"{cleaned} risks limitations failure modes latency cost",
                    rationale="Identify operational constraints, risks, or contradicting observations.",
                )
            )

        return PlannerOutput(
            goal=cleaned,
            subtasks=subtasks[:max_subtasks],
            strategy_notes=f"Decomposed research objective into {len(subtasks[:max_subtasks])} bounded subtasks.",
        )


class ResearchAgent:
    name = "ResearchAgent"

    def run(
        self,
        *,
        planner_out: PlannerOutput,
        pool: List[ChunkCandidate],
        top_k_per_subtask: int,
    ) -> ResearchOutput:
        findings: List[EvidenceItem] = []
        seen_chunk_ids = set()

        for subtask in planner_out.subtasks:
            fresh_pool = [
                ChunkCandidate(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    filename=c.filename,
                    page_number=c.page_number,
                    chunk_index=c.chunk_index,
                    content=c.content,
                    embedding=c.embedding,
                )
                for c in pool
            ]
            hits, _ = retrieve_chunks(
                query=subtask.search_query,
                candidates=fresh_pool,
                strategy="hybrid",
                top_k=top_k_per_subtask,
                rerank=True,
            )
            for hit in hits:
                if hit.combined_score <= 0.05:
                    continue
                if hit.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(hit.chunk_id)
                findings.append(
                    EvidenceItem(
                        evidence_id=f"EV-{len(findings) + 1}",
                        subtask_id=subtask.subtask_id,
                        source_type="local_knowledge_base",
                        document_id=hit.document_id,
                        filename=hit.filename,
                        page_number=hit.page_number,
                        relevance_score=hit.combined_score,
                        excerpt=hit.content,
                    )
                )

        return ResearchOutput(
            findings=findings,
            tools_used=["trustlens_hybrid_retriever", "cross_feature_reranker"],
            external_search_configured=False,
            external_search_note=(
                "No external web search provider is configured; research was strictly grounded in "
                "the local TrustLens knowledge base."
            ),
            total_evidence_count=len(findings),
        )


class AnalysisAgent:
    name = "AnalysisAgent"

    CATEGORIES = {
        "Database Connection Pool Exhaustion": (
            "database connection pool", "connection pool", "database connection acquisition",
            "connection leak", "connection leaks", "psycopg2", "pgbouncer",
        ),
        "Inference Worker Memory Leak": (
            "inference worker", "memory leak", "memory utilization", "memory consumption",
            "oomkilled", "oom killed", "kv-cache", "memory allocation", "worker restarts",
            "garbage collection", "heap snapshot", "memory limits", "release unused objects",
            "unhealthy workers",
        ),
        "API Gateway CPU Throttling": (
            "api gateway", "gateway cpu", "cpu throttling", "cpu utilization",
            "request queue", "gateway instances", "rate limiting", "response caching",
            "noisy-neighbor",
        ),
    }

    CATEGORY_HEADINGS = {
        "Database Connection Pool Exhaustion": re.compile(
            r"^(?:#{1,6}\s*)?(?:\d+[.)]\s*)?database connection pool exhaustion\s*$",
            re.I,
        ),
        "Inference Worker Memory Leak": re.compile(
            r"^(?:#{1,6}\s*)?(?:\d+[.)]\s*)?inference worker memory leak(?:\s*&\s*oom pressure)?\s*$",
            re.I,
        ),
        "API Gateway CPU Throttling": re.compile(
            r"^(?:#{1,6}\s*)?(?:\d+[.)]\s*)?api gateway cpu throttling\s*$",
            re.I,
        ),
    }

    RECOMMENDATION_CUES = re.compile(
        r"\b(should|must|recommend|use|set|enable|disable|add|remove|increase|decrease|"
        r"reduce|implement|monitor|scale|restart|avoid|configure|cap|alert|"
        r"rotate|retry|failover|throttle|isolate|batch|tune|capture|enforce|profile|release|"
        r"apply|bound)\b",
        re.I,
    )
    EXPLICIT_RECOMMENDATION = re.compile(
        r"^(?:should|must|recommend(?:ed)?|requires?|"
        r"use|set|enable|disable|add|remove|increase|decrease|reduce|implement|"
        r"monitor|scale|restart|avoid|configure|cap|alert|rotate|retry|failover|"
        r"throttle|isolate|batch|tune|capture|enforce|profile|release|apply|bound)\b",
        re.I,
    )

    HEADING_PATTERN = re.compile(
        r"^(?:#{2,6}\s+(?:\d+[.)]\s*)?|(?:\d+[.)]\s+))(.+?)\s*$",
        re.I,
    )
    TOPIC_RULES = (
        ("Metadata Filtering", ("metadata filtering",)),
        ("Operational Risks and Trade-offs", (
            "indexing and storage", "stale embeddings", "poor chunk boundaries",
            "processing cost", "high retrieval recall", "aggressive metadata filtering",
        )),
        ("Vector Indexing", (
            "hnsw", "ivf", "nearest-neighbor", "nearest neighbor",
            "vector database", "vector indexing", "vector index",
        )),
        ("Embedding Models", (
            "embedding model", "embedding models", "embeddings", "re-embedding",
        )),
        ("Chunking", (
            "chunk size", "chunk overlap", "chunk boundaries", "chunking",
        )),
        ("Retrieval Strategies", (
            "bm25", "dense retrieval", "hybrid retrieval", "reranking",
            "retrieved passages", "retrieval strategies",
        )),
        ("Hallucination Prevention", (
            "hallucination", "grounded", "citations", "verification",
            "abstain", "unsupported evidence",
        )),
        ("Evaluation and Monitoring", (
            "recall@k", "precision@k", "mean reciprocal rank", "faithfulness",
            "answer relevance", "retrieval latency", "generation latency",
            "citation validity", "claim support", "evaluation",
        )),
    )

    GENERIC_TOPIC_LABELS = {
        "executive summary",
        "research scope",
        "research scope and methodology",
        "methodology",
        "comparison",
        "comparison table",
        "table of contents",
    }
    GENERIC_QUERY_TERMS = {
        "analysis",
        "compare",
        "document",
        "documents",
        "guide",
        "guides",
        "incident",
        "recommendations",
        "report",
        "research",
        "response",
        "finally",
        "then",
        "also",
        "topic",
        "topics",
        "area",
        "areas",
        "section",
        "sections",
    }

    @staticmethod
    def _normalized(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    @classmethod
    def _normalize_topic_label(cls, topic: str) -> str:
        cleaned = re.sub(r"^(?:#{1,6}\s*)?(?:\d+[.)]\s*)?", "", topic.strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-")
        normalized = cls._normalized(cleaned)
        aliases = {
            "vector database selection": "Vector Indexing",
            "vector indexing": "Vector Indexing",
            "evaluation and monitoring": "Evaluation and Monitoring",
            "evaluation metrics": "Evaluation and Monitoring",
            "hallucination prevention": "Hallucination Prevention",
            "chunking trade offs": "Chunking",
            "chunking and metadata filtering": "Chunking",
            "chunking": "Chunking",
        }
        return aliases.get(normalized, cleaned)

    @classmethod
    def _requested_topic_labels(cls, query: str) -> List[str]:
        cleaned = re.sub(r"^(?:compare|analyze|explain|review|evaluate)\s+", "", query.strip(), flags=re.I)
        cleaned = re.sub(r"(?<=\.)\s+(?=[A-Z])", ", ", cleaned)
        parts = [
            part.strip(" ,.;:")
            for part in re.split(r"(?:\b(?:and|versus|vs\.?|or)\b|,)", cleaned, flags=re.I)
            if len(part.strip(" ,.;:")) >= 4
        ]
        labels: List[str] = []
        for part in parts:
            label = cls._normalize_topic_label(part)
            label_tokens = set(tokenize(label))
            if (
                label_tokens
                and label_tokens - cls.GENERIC_QUERY_TERMS
                and len(label_tokens - cls.GENERIC_QUERY_TERMS) >= 1
                and cls._normalized(label) not in cls.GENERIC_TOPIC_LABELS
                and label not in labels
            ):
                labels.append(label)
        return labels

    @classmethod
    def _classified_segments(cls, evidence: EvidenceItem) -> List[Tuple[str, str]]:
        text = evidence.excerpt
        heading_matches: List[Tuple[int, str]] = []
        offset = 0
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            for category, heading_pattern in cls.CATEGORY_HEADINGS.items():
                if heading_pattern.search(stripped):
                    heading_matches.append((offset, category))
                    break
            offset += len(line)

        if heading_matches:
            segments: List[Tuple[str, str]] = []
            prefix = text[: heading_matches[0][0]].strip()
            if prefix:
                segments.extend(cls._classify_unheaded_segments(prefix))
            for index, (start, category) in enumerate(heading_matches):
                end = heading_matches[index + 1][0] if index + 1 < len(heading_matches) else len(text)
                segment = text[start:end].strip()
                if segment:
                    segments.append((category, segment))
            return segments

        return cls._classify_unheaded_segments(text)

    @classmethod
    def _classify_unheaded_segments(cls, text: str) -> List[Tuple[str, str]]:
        segments: List[Tuple[str, str]] = []
        for chunk in re.split(r"(?<=[.!?])\s+|\n+", text):
            cleaned = chunk.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            scores = {
                category: sum(1 for term in terms if term in lowered)
                for category, terms in cls.CATEGORIES.items()
            }
            best_score = max(scores.values(), default=0)
            categories = [category for category, score in scores.items() if score == best_score]
            if best_score > 0 and len(categories) == 1:
                segments.append((categories[0], cleaned))
        return segments

    @classmethod
    def _topic_segments(cls, query: str, evidence: EvidenceItem) -> List[Tuple[str, str]]:
        incident_segments = cls._classified_segments(evidence)
        incident_categories = {
            category for category, _ in incident_segments
        }
        if incident_categories:
            return incident_segments

        text = evidence.excerpt
        heading_matches: List[Tuple[int, str, Optional[str], bool]] = []
        offset = 0
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            heading_match = cls.HEADING_PATTERN.search(stripped)
            if heading_match:
                title = heading_match.group(1).strip()
                inline_body = None
                title_and_body = re.split(r"\s+-\s+", title, maxsplit=1)
                if len(title_and_body) == 2:
                    title, inline_body = title_and_body
                title = cls._normalize_topic_label(title)
                if (
                    len(title) >= 4
                    and cls._normalized(title) not in cls.GENERIC_TOPIC_LABELS
                    and not title.lower().startswith(("symptoms:", "mitigations:", "immediate mitigations"))
                ):
                    heading_matches.append((offset, title, inline_body, False))
            offset += len(line)

        if not heading_matches:
            embedded_heading = re.search(
                r"\s+(#{2,6}\s+\d+[.)]\s+)(.+?)(?:\s+-\s+)(.+)$",
                text,
                re.S,
            )
            if embedded_heading:
                title = cls._normalize_topic_label(embedded_heading.group(2))
                heading_matches.append(
                    (
                        embedded_heading.start(1),
                        title,
                        embedded_heading.group(3).strip(),
                        True,
                    )
                )
            else:
                trailing_heading = re.search(
                    r"\s+(#{2,6}\s+\d+[.)]\s+)(.+?)\s*$",
                    text,
                    re.S,
                )
                if trailing_heading:
                    title = cls._normalize_topic_label(trailing_heading.group(2))
                    heading_matches.append(
                        (
                            trailing_heading.start(1),
                            title,
                            None,
                            True,
                        )
                    )

        if heading_matches:
            segments: List[Tuple[str, str]] = []
            prefix = text[: heading_matches[0][0]].strip()
            prefix_lines = prefix.splitlines()
            if prefix_lines and prefix_lines[0].startswith("# "):
                prefix = "\n".join(prefix_lines[1:]).strip()
            if prefix:
                for statement in cls._complete_statements(prefix):
                    prefix_topic = cls._topic_for_statement(statement)
                    if prefix_topic:
                        segments.append((prefix_topic, statement))
            for index, (start, topic, inline_body, is_embedded) in enumerate(heading_matches):
                end = heading_matches[index + 1][0] if index + 1 < len(heading_matches) else len(text)
                line_end = text.find("\n", start)
                body_start = line_end + 1 if line_end >= 0 else end
                segment = (
                    (inline_body.strip() if inline_body else "")
                    if is_embedded
                    else "\n".join(
                        part for part in (inline_body, text[body_start:end].strip()) if part
                    ).strip()
                )
                if segment:
                    statements = cls._complete_statements(segment)
                    if statements:
                        for statement in statements:
                            segments.append(
                                (
                                    cls._topic_for_statement(statement, fallback_topic=topic),
                                    statement,
                                )
                            )
                    else:
                        segments.append((topic, segment))
            return segments

        segments = []
        for statement in cls._complete_statements(text):
            topic = cls._topic_for_statement(statement)
            if topic:
                segments.append((topic, statement))
        return segments

    @staticmethod
    def _topic_for_unheaded_text(query: str, text: str) -> Optional[str]:
        if not query.strip():
            return None
        text_tokens = set(tokenize(text))
        for label in AnalysisAgent._requested_topic_labels(query):
            label_tokens = set(tokenize(label))
            if label_tokens and len(label_tokens & text_tokens) == len(label_tokens):
                return label
        return None

    @classmethod
    def _topic_for_statement(
        cls,
        text: str,
        *,
        fallback_topic: Optional[str] = None,
    ) -> Optional[str]:
        lowered = text.lower()
        if fallback_topic:
            for topic, terms in cls.TOPIC_RULES:
                if topic == fallback_topic and any(term in lowered for term in terms):
                    return fallback_topic
        for topic, terms in cls.TOPIC_RULES:
            if any(term in lowered for term in terms):
                return topic
        return fallback_topic

    @classmethod
    def _complete_statements(cls, text: str) -> List[str]:
        statements: List[str] = []
        seen = set()
        for part in re.split(r"(?<=[.!?])\s+|\n+", text):
            statement = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", part).strip()
            if not statement or len(statement.split()) < 2:
                continue
            if not statement[0].isupper() or statement[-1] not in ".!?":
                continue
            if statement.startswith(("## ", "# ")) or re.match(r"^\d+[.)]\s+\S+\s*$", statement):
                continue
            normalized = cls._normalized(statement)
            if normalized in seen:
                continue
            seen.add(normalized)
            statements.append(statement)
        return statements

    @classmethod
    def _topics_for_query(
        cls,
        query: str,
        research_out: ResearchOutput,
    ) -> List[str]:
        topics: List[str] = []
        for evidence in research_out.findings:
            for topic, _ in cls._topic_segments(query, evidence):
                normalized = cls._normalize_topic_label(topic)
                if normalized not in topics:
                    topics.append(normalized)
        return topics

    @classmethod
    def _extract_findings(cls, evidence: EvidenceItem, category: Optional[str] = None) -> List[SourceFinding]:
        output: List[SourceFinding] = []
        seen = set()
        for segment_category, segment in cls._topic_segments(category or "", evidence):
            if category and segment_category != category:
                continue
            for finding in cls._complete_statements(segment):
                if cls._is_explicit_recommendation(finding):
                    continue
                normalized = cls._normalized(finding)
                if normalized in seen:
                    continue
                seen.add(normalized)
                output.append(SourceFinding(
                    evidence_id=evidence.evidence_id,
                    document_id=evidence.document_id,
                    filename=evidence.filename,
                    page_number=evidence.page_number,
                    finding=finding,
                ))
        return output

    @classmethod
    def _is_explicit_recommendation(cls, text: str) -> bool:
        cleaned = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", text).strip()
        if cls.EXPLICIT_RECOMMENDATION.search(cleaned):
            return True
        if re.match(
            r"^For\b.+?,\s*(?:should|must|recommend(?:ed)?|requires?|"
            r"use|set|enable|disable|add|remove|increase|decrease|reduce|implement|"
            r"monitor|scale|restart|avoid|configure|cap|alert|rotate|retry|failover|"
            r"throttle|isolate|batch|tune|capture|enforce|profile|release|apply|bound)\b",
            cleaned,
            re.I,
        ):
            return True
        return bool(
            re.search(
                r"\b(?:should|must|recommend(?:ed)?|requires?)\b",
                cleaned,
                re.I,
            )
        )

    @classmethod
    def _completeness_metrics(
        cls,
        query: str,
        research_out: ResearchOutput,
        category_comparisons: List[CategoryComparison],
    ) -> Dict[str, float]:
        document_names = sorted({finding.filename for finding in research_out.findings})
        slots = len(category_comparisons) * len(document_names)
        missing_slots = sum(len(comparison.missing_evidence) for comparison in category_comparisons)
        evidence_coverage = (
            max(0.0, slots - missing_slots) / slots
            if slots
            else 0.0
        )
        finding_coverage = (
            sum(1 for comparison in category_comparisons if comparison.findings)
            / len(category_comparisons)
            if category_comparisons
            else 0.0
        )

        requested_topics = cls._requested_topic_labels(query)
        if requested_topics:
            covered_requested = 0
            evidence_text = "\n".join(finding.excerpt for finding in research_out.findings).lower()
            for topic in requested_topics:
                topic_tokens = set(tokenize(topic))
                evidence_tokens = set(tokenize(evidence_text))
                if topic_tokens and topic_tokens & evidence_tokens:
                    covered_requested += 1
            topic_coverage = covered_requested / len(requested_topics)
        else:
            topic_coverage = 1.0 if category_comparisons else 0.0

        recommendation_topics = [
            comparison
            for comparison in category_comparisons
            if any(
                cls.RECOMMENDATION_CUES.search(finding.finding)
                for finding in comparison.findings
            )
        ]
        recommendation_coverage = (
            sum(1 for comparison in recommendation_topics if comparison.recommendations)
            / len(recommendation_topics)
            if recommendation_topics
            else 1.0
        )

        multi_source_topics = [
            comparison
            for comparison in category_comparisons
            if len({finding.document_id for finding in comparison.findings}) >= 2
        ]
        comparison_coverage = (
            sum(
                1
                for comparison in multi_source_topics
                if comparison.agreements or comparison.differences or comparison.contradictions
            )
            / len(multi_source_topics)
            if multi_source_topics
            else 0.0
        )
        unanswered_coverage = 1.0 - topic_coverage
        research_completeness = round(
            min(
                0.99,
                0.25 * evidence_coverage
                + 0.20 * finding_coverage
                + 0.20 * topic_coverage
                + 0.15 * recommendation_coverage
                + 0.10 * comparison_coverage
                + 0.10 * (1.0 - unanswered_coverage),
            ),
            4,
        )
        return {
            "evidence_coverage": round(evidence_coverage, 4),
            "finding_coverage": round(finding_coverage, 4),
            "topic_coverage": round(topic_coverage, 4),
            "recommendation_coverage": round(recommendation_coverage, 4),
            "comparison_coverage": round(comparison_coverage, 4),
            "unanswered_coverage": round(unanswered_coverage, 4),
            "research_completeness": research_completeness,
        }

    @classmethod
    def _extract_recommendations(cls, evidence: EvidenceItem, category: Optional[str] = None) -> List[SourceRecommendation]:
        output: List[SourceRecommendation] = []
        seen = set()
        for segment_category, segment in cls._topic_segments(category or "", evidence):
            if category and segment_category != category:
                continue
            for sentence in cls._complete_statements(segment):
                cleaned = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", sentence).strip()
                cue_count = len(cls.RECOMMENDATION_CUES.findall(cleaned))
                first_cue = cls.RECOMMENDATION_CUES.search(cleaned)
                leading_prefix = cleaned[: first_cue.start()].strip().lower() if first_cue else ""
                can_split_clauses = (
                    first_cue is not None
                    and (first_cue.start() == 0 or leading_prefix in {"mitigations:", "immediate mitigations:"})
                )
                candidates = (
                    re.split(r",\s*(?:and\s+)?", cleaned)
                    if cue_count > 1 and can_split_clauses
                    else [cleaned]
                )
                for candidate in candidates:
                    recommendation = re.sub(
                        r"^(?:Immediate\s+)?Mitigations:\s*",
                        "",
                        candidate,
                        flags=re.I,
                    ).strip()
                    if not cls._is_explicit_recommendation(recommendation):
                        continue
                    normalized = cls._normalized(recommendation)
                    if normalized in seen:
                        continue
                    seen.add(normalized)
                    output.append(SourceRecommendation(
                        evidence_id=evidence.evidence_id,
                        document_id=evidence.document_id,
                        filename=evidence.filename,
                        page_number=evidence.page_number,
                        recommendation=recommendation,
                    ))
        return output

    @staticmethod
    def _canonical_signatures(text: str) -> set:
        t = text.lower()
        signatures = set()
        if any(x in t for x in ("pool size", "pool maximum", "pgbouncer", "pooling limits", "connection churn")):
            signatures.add("connection_capacity")
        if any(x in t for x in ("retry", "backoff", "bounded client")):
            signatures.add("retry_backoff")
        if any(x in t for x in ("connection leak", "investigate leak", "long-running lock")):
            signatures.add("connection_leak")
        if any(x in t for x in ("memory limit", "memory limits")):
            signatures.add("memory_limit_control")
        if any(x in t for x in ("kv-cache", "batch tensor", "allocation sizes", "bound")):
            signatures.add("memory_allocation_control")
        if "release unused" in t:
            signatures.add("resource_release")
        if "profile memory" in t:
            signatures.add("memory_profiling")
        if "heap snapshot" in t:
            signatures.add("heap_snapshot")
        if any(x in t for x in ("restart", "recycling", "unhealthy worker")):
            signatures.add("worker_recycling")
        if any(x in t for x in ("monitor", "alert", "observability", "cpu utilization", "queue metrics")):
            signatures.add("monitoring")
        if any(x in t for x in ("scale", "replica", "instances horizontally")):
            signatures.add("horizontal_scaling")
        if any(x in t for x in ("rate limit", "throttle", "cpu limit", "noisy-neighbor")):
            signatures.add("rate_or_resource_control")
        if any(x in t for x in ("cache", "read-heavy")):
            signatures.add("response_caching")
        return signatures

    @staticmethod
    def _agreement_action(left: str, right: str) -> str:
        signatures = AnalysisAgent._canonical_signatures(left) & AnalysisAgent._canonical_signatures(right)
        actions = {
            "connection_capacity": "adjust database connection pool capacity",
            "retry_backoff": "apply retry/backoff behavior",
            "connection_leak": "investigate and remediate connection leaks",
            "memory_limit_control": "configure memory limits",
            "memory_allocation_control": "bound memory allocation",
            "resource_release": "release unused objects and resources",
            "memory_profiling": "profile memory allocations",
            "heap_snapshot": "capture heap snapshots",
            "worker_recycling": "restart or recycle unhealthy workers",
            "monitoring": "monitor the relevant operational metrics and alerts",
            "horizontal_scaling": "scale instances horizontally",
            "rate_or_resource_control": "apply rate or resource controls",
            "response_caching": "enable response caching",
        }
        return " and ".join(actions[signature] for signature in actions if signature in signatures)

    @staticmethod
    def _deterministic_relation(left: str, right: str) -> Optional[str]:
        l, r = left.lower(), right.lower()
        lt, rt = set(tokenize(left)), set(tokenize(right))
        overlap = len(lt & rt) / max(1, min(len(lt), len(rt)))
        common_signatures = AnalysisAgent._canonical_signatures(left) & AnalysisAgent._canonical_signatures(right)

        opposite_pairs = (
            ("increase", "decrease"), ("scale up", "scale down"),
            ("enable", "disable"), ("add", "remove"),
            ("allow", "deny"), ("throttle", "unthrottle"),
        )
        for positive, negative in opposite_pairs:
            if positive in l and negative in r and common_signatures:
                return "contradiction"
            if negative in l and positive in r and common_signatures:
                return "contradiction"
        if overlap >= 0.55 or common_signatures:
            return "agreement"
        if overlap >= 0.20:
            return "difference"
        return None



    def _llm_comparison(
        self,
        category: str,
        recommendations: List[SourceRecommendation],
    ) -> Optional[Dict[str, Any]]:
        llm = LLMProviderService()
        valid_ids = {r.evidence_id for r in recommendations}

        payload = json.dumps(
            [
                {
                    "evidence_id": r.evidence_id,
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "page_number": r.page_number,
                    "recommendation": r.recommendation,
                }
                for r in recommendations
            ],
            ensure_ascii=False,
        )

        try:
            result = llm.generate(
                system_prompt=(
                    "You are an evidence-grounded research analyst. "
                    "Compare only the supplied recommendations. "
                    "Identify agreements, operational differences, "
                    "and genuine direct contradictions. "
                    "Never infer missing evidence or introduce outside facts. "
                    "Return ONLY valid JSON with exactly three arrays: "
                    "agreements, differences, contradictions. "
                    "Every item must cite the supplied evidence IDs."
                ),
                user_prompt=(
                    f"Category: {category}\n"
                    f"Supplied evidence:\n{payload}\n\n"
                    "Return JSON only. Example:\n"
                    '{"agreements":[],"differences":[],"contradictions":[]}'
                ),
                evidence_snippets=[
                    r.recommendation for r in recommendations
                ],
                temperature=0.0,
                max_tokens=1800,
            )

            if result.is_demo_mode:
                logger.warning(
                    "Gemini comparison fell back to demo mode: %s",
                    result.error,
                )
                return None

            response_text = result.text.strip()
            logger.info(
                "CortexAI Gemini raw comparison response: %s",
                response_text,
            )

            if response_text.startswith("```"):
                response_text = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    response_text,
                    flags=re.IGNORECASE,
                ).strip()

            parsed = json.loads(response_text)

            if not isinstance(parsed, dict):
                logger.warning("LLM comparison returned non-object JSON.")
                return None

            def valid_items(value: Any) -> List[str]:
                if not isinstance(value, list):
                    return []

                items: List[str] = []

                for item in value:
                    if not isinstance(item, str):
                        continue

                    ids = set(re.findall(r"EV-[0-9]+", item))

                    if ids and ids.issubset(valid_ids):
                        items.append(item)

                return items

            return {
                "agreements": valid_items(parsed.get("agreements")),
                "differences": valid_items(parsed.get("differences")),
                "contradictions": valid_items(parsed.get("contradictions")),
                "method": f"llm:{result.provider}:{result.model}",
            }

        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
            logger.warning("LLM comparison parsing failed: %s", exc)
            return None

    def _legacy_run(self, query: str, research_out: ResearchOutput) -> AnalysisOutput:
        if not research_out.findings:
            return AnalysisOutput(
                key_insights=["No supporting evidence was found in the local knowledge base for this query."],
                comparisons=[],
                contradictions=[],
                confidence_notes="Zero evidence items retrieved; upload relevant documents to TrustLens first.",
            )

        q_tokens = set(tokenize(query))
        insights: List[str] = []
        doc_summaries: Dict[str, List[str]] = {}

        for item in research_out.findings:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", item.excerpt) if len(s.strip()) >= 20]
            best_sent = item.excerpt.strip()
            if sents:
                best_sent = max(
                    sents,
                    key=lambda s: len(q_tokens & set(tokenize(s))) / max(1, len(q_tokens)),
                )
            insight = f"{best_sent.rstrip('.')} [{item.evidence_id}: {item.filename} p.{item.page_number}]."
            if insight not in insights:
                insights.append(insight)
            doc_summaries.setdefault(item.filename, []).append(best_sent)
        # Build source-specific evidence comparisons by incident category.
        # This stage organizes retrieved evidence; it does not invent
        # semantic agreements or contradictions from keyword overlap.

        comparisons: List[str] = []
        contradictions: List[str] = []

        categories = {
            "Database Connection Pool Exhaustion": (
                "connection pool",
                "database connection",
                "connection acquisition",
                "connection leak",
                "psycopg2",
            ),
            "Inference Worker Memory Leak": (
                "memory leak",
                "memory utilization",
                "inference worker",
                "oom",
                "kv-cache",
                "memory allocation",
            ),
            "API Gateway CPU Throttling": (
                "api gateway",
                "cpu throttling",
                "cpu utilization",
                "request queue",
                "noisy-neighbor",
            ),
        }

        # Use only documents represented in the retrieved evidence.
        doc_names = sorted({
            item.filename for item in research_out.findings
        })

        for category, terms in categories.items():
            comparisons.append(f"## {category}")

            category_findings = [
                item
                for item in research_out.findings
                if any(
                    term in item.excerpt.lower()
                    for term in terms
                )
            ]

            if not category_findings:
                comparisons.append(
                    "No supporting evidence for this category "
                    "was retrieved from the indexed documents."
                )
                continue

            for filename in doc_names:
                source_findings = [
                    item for item in category_findings
                    if item.filename == filename
                ]

                comparisons.append(f"### Source: {filename}")

                if not source_findings:
                    comparisons.append(
                        "No relevant passage from this source "
                        "was retrieved for this category."
                    )
                    continue

                for item in source_findings:
                    comparisons.append(
                        f"- Evidence [{item.evidence_id}] "
                        f"({item.filename}, p.{item.page_number}): "
                        f"{item.excerpt.strip()}"
                    )

        # Do not label different recommendations as contradictions
        # without claim-level semantic verification.
        contradictions = []

        comparisons.append(
            "## Comparison limitations\n"
            "The evidence above is organized by incident category "
            "and source. Agreements, differences, and contradictions "
            "must be determined from the actual claims. This retrieval "
            "stage does not infer them from keyword matches alone. "
            "Absence of retrieved evidence does not prove absence "
            "from the complete source document."
        )

        avg_rel = sum(f.relevance_score for f in research_out.findings) / len(research_out.findings)
        return AnalysisOutput(
            key_insights=insights[:6],
            comparisons=comparisons,
            contradictions=contradictions,
            confidence_notes=f"Analyzed {len(research_out.findings)} passages across {len(doc_names)} source(s); mean relevance {avg_rel:.3f}.",
        )


    def run(self, query: str, research_out: ResearchOutput) -> AnalysisOutput:
        if not research_out.findings:
            return AnalysisOutput(
                key_insights=["No supporting evidence was found in the local knowledge base for this query."],
                comparisons=["No retrieved passages were available for category comparison."],
                contradictions=[],
                confidence_notes="Zero evidence items retrieved; upload relevant documents to TrustLens first.",
                missing_evidence=["No topics could be identified because no evidence was retrieved."],
                comparison_method="empty_retrieval",
            )

        q_tokens = set(tokenize(query))
        insights: List[str] = []
        for item in research_out.findings:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", item.excerpt) if len(s.strip()) >= 20]
            best_sent = item.excerpt.strip()
            if sents:
                best_sent = max(sents, key=lambda s: len(q_tokens & set(tokenize(s))) / max(1, len(q_tokens)))
            insight = f"{best_sent.rstrip('.')} [{item.evidence_id}: {item.filename} p.{item.page_number}]"
            if insight not in insights:
                insights.append(insight)

        doc_names = sorted({item.filename for item in research_out.findings})
        category_comparisons: List[CategoryComparison] = []
        comparisons: List[str] = []
        all_agreements: List[str] = []
        all_additional: List[str] = []
        all_differences: List[str] = []
        all_contradictions: List[str] = []
        all_missing: List[str] = []
        method = "deterministic_demo_rule_based"

        categories = self._topics_for_query(query, research_out)
        requested_topics = self._requested_topic_labels(query)
        evidence_text = "\n".join(item.excerpt for item in research_out.findings).lower()
        unanswered_missing: List[str] = []
        for category in categories:
            category_findings = [
                item for item in research_out.findings
                if any(
                    segment_category == category
                    for segment_category, _ in self._topic_segments(query, item)
                )
            ]
            findings: List[SourceFinding] = []
            recommendations: List[SourceRecommendation] = []
            for item in category_findings:
                findings.extend(self._extract_findings(item, category))
                recommendations.extend(self._extract_recommendations(item, category))
            findings = list({
                (finding.document_id, self._normalized(finding.finding)): finding
                for finding in findings
            }.values())
            recommendations = list({
                (
                    recommendation.document_id,
                    self._normalized(recommendation.recommendation),
                ): recommendation
                for recommendation in recommendations
            }.values())

            missing: List[str] = []
            for filename in doc_names:
                if not any(item.filename == filename for item in category_findings):
                    missing.append(
                        f"No category passage was retrieved for `{filename}` in this run. "
                        "This is missing retrieved evidence, not confirmation that the complete document "
                        "contains no such information."
                    )
            for requested_topic in requested_topics:
                requested_tokens = set(tokenize(requested_topic))
                evidence_tokens = set(tokenize(evidence_text))
                if (
                    requested_tokens
                    and not requested_tokens & evidence_tokens
                    and not any(
                        requested_topic.lower() in category.lower()
                        or category.lower() in requested_topic.lower()
                        for category in categories
                    )
                ):
                    unanswered_missing.append(
                        f"No retrieved passage was identified for requested topic `{requested_topic}`. "
                        "This is missing retrieved evidence, not confirmation that the complete source "
                        "documents omit the topic."
                    )
            agreements: List[str] = []
            differences: List[str] = []
            contradictions: List[str] = []
            distinct_recommendation_documents = {
                recommendation.document_id for recommendation in recommendations
            }
            sufficient_for_llm = (
                len(recommendations) >= 2
                and len(distinct_recommendation_documents) >= 2
            )
            llm_comparison = (
                self._llm_comparison(category, recommendations)
                if sufficient_for_llm
                else None
            )
            if llm_comparison:
                llm_items = (
                    llm_comparison["agreements"]
                    + llm_comparison["differences"]
                    + llm_comparison["contradictions"]
                )
                if llm_items:
                    method = "llm_validated"
                    agreements = llm_comparison["agreements"]
                    differences = llm_comparison["differences"]
            for i, left in enumerate(recommendations):
                for right in recommendations[i + 1:]:
                    if left.document_id == right.document_id:
                        continue
                    relation = self._deterministic_relation(left.recommendation, right.recommendation)
                    if relation == "agreement" and not llm_comparison:
                        action = self._agreement_action(left.recommendation, right.recommendation)
                        if action:
                            agreements.append(
                                f"`{left.filename}` [{left.evidence_id}] and `{right.filename}` "
                                f"[{right.evidence_id}] both recommend {action}."
                            )
                    elif relation == "difference" and not llm_comparison:
                        differences.append(
                            f"`{left.filename}` [{left.evidence_id}]: \"{left.recommendation}\" "
                            f"differs operationally from `{right.filename}` [{right.evidence_id}]: "
                            f"\"{right.recommendation}\"; not treated as contradictory."
                        )
                    elif relation == "contradiction":
                        contradictions.append(
                            f"[{left.evidence_id}] \"{left.recommendation}\" directly opposes "
                            f"[{right.evidence_id}] \"{right.recommendation}\"."
                        )
            agreements = list(dict.fromkeys(agreements))

            comparisons.append(f"## {category}")
            for finding in findings:
                comparisons.append(
                    f"- `{finding.filename}` p.{finding.page_number} [{finding.evidence_id}]: {finding.finding}"
                )
            if recommendations:
                for rec in recommendations:
                    comparisons.append(f"- Recommendation `{rec.filename}` p.{rec.page_number} [{rec.evidence_id}]: {rec.recommendation}")

            source_recs: Dict[Tuple[str, str], List[SourceRecommendation]] = {
                (item.document_id, item.filename): [
                    r for r in recommendations
                    if r.document_id == item.document_id and r.filename == item.filename
                ]
                for item in research_out.findings
            }
            additional_recommendations: List[str] = []
            source_document_ids = {document_id for document_id, _ in source_recs}
            if len(source_document_ids) >= 2:
                for (document_id, filename), recs in source_recs.items():
                    for rec in recs:
                        normalized_recommendation = self._normalized(rec.recommendation)
                        equivalent_in_other_source = any(
                            other_document_id != document_id
                            and (
                                self._normalized(other.recommendation) == normalized_recommendation
                                or bool(
                                    set(self._canonical_signatures(rec.recommendation))
                                    & set(self._canonical_signatures(other.recommendation))
                                )
                            )
                            for (other_document_id, _), other_recs in source_recs.items()
                            for other in other_recs
                        )
                        if not equivalent_in_other_source:
                            additional_recommendations.append(
                                f"`{filename}` [{rec.evidence_id}] additionally recommends: "
                                f"\"{rec.recommendation}\""
                            )
            additional_recommendations = list(dict.fromkeys(additional_recommendations))

            category_comparisons.append(CategoryComparison(
                category=category,
                sources=doc_names,
                findings=findings,
                recommendations=recommendations,
                agreements=agreements,
                additional_recommendations=additional_recommendations,
                differences=differences,
                contradictions=contradictions,
                missing_evidence=missing,
                limitations=(
                    "Deterministic rule-based comparison; no semantic claim inference is implied."
                    if method == "deterministic_demo_rule_based"
                    else "LLM classifications were validated against retrieved evidence IDs; retrieval absence remains unknown."
                ),
            ))
            all_agreements.extend(agreements)
            all_additional.extend(additional_recommendations)
            all_differences.extend(differences)
            all_contradictions.extend(contradictions)
            all_missing.extend(missing)

        all_missing.extend(
            item for item in unanswered_missing if item not in all_missing
        )
        avg_rel = sum(f.relevance_score for f in research_out.findings) / len(research_out.findings)
        doc_names = sorted({ev.filename for ev in research_out.findings})
        return AnalysisOutput(
            research_query=query,
            key_insights=insights[:6],
            comparisons=comparisons,
            contradictions=all_contradictions,
            confidence_notes=(
                f"Analyzed {len(research_out.findings)} passages across {len(doc_names)} source(s); "
                f"mean relevance {avg_rel:.3f}. Category comparison method: {method}."
            ),
            category_comparisons=category_comparisons,
            agreements=all_agreements,
            additional_recommendations=all_additional,
            differences=all_differences,
            direct_contradictions=all_contradictions,
            missing_evidence=all_missing,
            comparison_method=method,
        )


class VerificationAgent:
    name = "VerificationAgent"

    def run(self, analysis_out: AnalysisOutput, research_out: ResearchOutput) -> VerificationOutput:
        if not research_out.findings:
            missing_count = 0
            return VerificationOutput(
                verified_claims=[],
                overall_verification_rate=0.0,
                flagged_unsupported=analysis_out.key_insights,
                claim_support_rate=0.0,
                citation_validity=0.0,
                source_coverage=0.0,
                research_completeness=0.0,
                unsupported_claim_count=len(analysis_out.key_insights),
                missing_evidence_count=missing_count,
            )

        verified_claims: List[VerifiedClaimItem] = []
        flagged: List[str] = []
        supported_count = 0
        citation_refs = 0
        valid_citation_refs = 0
        evidence_by_id = {ev.evidence_id: ev for ev in research_out.findings}

        for insight in analysis_out.key_insights:
            clean_claim = re.sub(r"\[EV-\d+:[^\]]+\]", "", insight).strip()
            c_tokens = set(tokenize(clean_claim))
            supporting_ids: List[str] = []
            best_score = 0.0
            for ev in research_out.findings:
                ev_tokens = set(tokenize(ev.excerpt))
                overlap = len(c_tokens & ev_tokens) / max(1, len(c_tokens)) if c_tokens and ev_tokens else 0.0
                if overlap >= 0.45:
                    supporting_ids.append(ev.evidence_id)
                best_score = max(best_score, overlap)

            claim_refs = re.findall(r"\[(EV-\d+): ([^\]]+) p\.([0-9]+)\]", insight)
            for evidence_id, filename, page in claim_refs:
                citation_refs += 1
                ev = evidence_by_id.get(evidence_id)
                if ev and ev.filename == filename and ev.page_number == int(page):
                    valid_citation_refs += 1

            if best_score >= 0.55:
                status = "verified"
                supported_count += 1
            elif best_score >= 0.35:
                status = "partially_supported"
                supported_count += 1
            else:
                status = "unsupported"
                flagged.append(insight)

            verified_claims.append(VerifiedClaimItem(
                claim=insight,
                status=status,
                support_score=round(float(best_score), 4),
                supporting_evidence_ids=supporting_ids,
            ))

        claim_support_rate = round(supported_count / len(verified_claims), 4) if verified_claims else 0.0
        citation_validity = round(valid_citation_refs / citation_refs, 4) if citation_refs else 0.0

        metrics = AnalysisAgent._completeness_metrics(
            analysis_out.research_query,
            research_out,
            analysis_out.category_comparisons,
        )
        missing_count = len(analysis_out.missing_evidence)

        return VerificationOutput(
            verified_claims=verified_claims,
            overall_verification_rate=claim_support_rate,
            flagged_unsupported=flagged,
            claim_support_rate=claim_support_rate,
            citation_validity=citation_validity,
            source_coverage=metrics["evidence_coverage"],
            research_completeness=metrics["research_completeness"],
            unsupported_claim_count=len(flagged),
            missing_evidence_count=missing_count,
        )


class ReportAgent:
    name = "ReportAgent"

    def run(
        self,
        *,
        query: str,
        planner_out: PlannerOutput,
        research_out: ResearchOutput,
        analysis_out: AnalysisOutput,
        verification_out: VerificationOutput,
    ) -> ReportOutput:
        llm = LLMProviderService()
        title = f"Research Brief: {query[:90]}"
        completeness_metrics = AnalysisAgent._completeness_metrics(
            query,
            research_out,
            analysis_out.category_comparisons,
        )

        citations = [
            {
                "evidence_id": ev.evidence_id,
                "document_id": ev.document_id,
                "filename": ev.filename,
                "page_number": ev.page_number,
                "relevance_score": ev.relevance_score,
                "excerpt": ev.excerpt,
            }
            for ev in research_out.findings
        ]

        if llm.is_external_configured and research_out.findings:
            evidence_txt = "\n".join(
                f"[{ev.evidence_id}] ({ev.filename} p.{ev.page_number}): {ev.excerpt}"
                for ev in research_out.findings
            )
            res = llm.generate(
                system_prompt="Write a concise executive summary grounded strictly in the verified claims and evidence IDs.",
                user_prompt=f"Query: {query}\n\nInsights:\n" + "\n".join(analysis_out.key_insights) + f"\n\nEvidence:\n{evidence_txt}",
                evidence_snippets=[ev.excerpt for ev in research_out.findings],
            )
            exec_summary = res.text
        else:
            if research_out.findings:
                exec_summary = (
                    f"Investigated '{query}' across {len(research_out.findings)} local knowledge-base passages "
                    f"covering {len(planner_out.subtasks)} planned subtasks. Verification achieved "
                    f"{verification_out.overall_verification_rate * 100:.1f}% claim support. "
                    + (analysis_out.key_insights[0] if analysis_out.key_insights else "")
                )
            else:
                exec_summary = (
                    f"No local knowledge-base documents matched '{query}'. {research_out.external_search_note}"
                )

        table_rows: List[str] = []
        for cc in analysis_out.category_comparisons:
            for filename in cc.sources:
                recs = [r for r in cc.recommendations if r.filename == filename]
                findings = [f for f in cc.findings if f.filename == filename]
                finding_text = "<br>".join(
                    f"{f.finding} [{f.evidence_id}; `{f.filename}`, p.{f.page_number}]"
                    for f in findings
                )
                recommendation_text = "<br>".join(
                    f"{r.recommendation} [{r.evidence_id}; `{r.filename}`, p.{r.page_number}]"
                    for r in recs
                )
                evidence_text = "<br>".join(
                    item for item in (finding_text, recommendation_text) if item
                ) or "No topic evidence retrieved"
                evidence_ids = ", ".join(
                    sorted(
                        {f.evidence_id for f in findings}
                        | {r.evidence_id for r in recs}
                    )
                ) or "None"
                relation_items = cc.agreements + cc.differences
                relation_text = (
                    "<br>".join(relation_items[:3])
                    if relation_items
                    else (
                        "No cross-source comparison; only one source was retrieved."
                        if len(cc.sources) == 1
                        else "No supported agreement or difference was established."
                    )
                )
                table_rows.append(
                    f"| {cc.category} | `{filename}` | {evidence_text.replace('|', '\\|')} | {evidence_ids} | {relation_text.replace('|', '\\|')} |"
                )

        table = (
            "| Topic / category | Source document | Findings and recommendations | Evidence IDs | Agreement or difference |\n"
            "|---|---|---|---|---|\n"
            + "\n".join(table_rows)
            if table_rows
            else "| Topic / category | Source document | Findings and recommendations | Evidence IDs | Agreement or difference |\n|---|---|---|---|---|\n| None | No retrieved sources | No evidence | None | No comparison possible |"
        )

        category_bodies: Dict[str, str] = {}
        for cc in analysis_out.category_comparisons:
            finding_lines = [
                f"- {f.finding} [{f.evidence_id}; `{f.filename}`, p.{f.page_number}]"
                for f in cc.findings
            ]
            additional_recommendation_texts = {
                match.group(1)
                for item in cc.additional_recommendations
                if (match := re.search(r' additionally recommends: "(.*)"$', item))
            }
            explicit_recommendations = [
                recommendation
                for recommendation in cc.recommendations
                if recommendation.recommendation not in additional_recommendation_texts
            ]
            rec_lines = [
                f"- {r.recommendation} [{r.evidence_id}; `{r.filename}`, p.{r.page_number}]"
                for r in explicit_recommendations
            ]
            recommendation_sources = sorted({r.filename for r in cc.recommendations})
            if len(recommendation_sources) == 1 and cc.missing_evidence:
                source_summary = (
                    f"Only `{recommendation_sources[0]}` provided a retrieved recommendation. "
                    "The other listed source(s) have no category passage in the retrieved evidence; "
                    "this does not confirm that their complete documents omit the topic."
                )
            elif recommendation_sources:
                source_summary = (
                    "Retrieved recommendation sources: "
                    + ", ".join(f"`{filename}`" for filename in recommendation_sources)
                    + "."
                )
            else:
                source_summary = "No source provided a retrieved recommendation for this category."
            missing_lines = [f"- {m}" for m in cc.missing_evidence] or ["- No explicit missing-evidence item was identified."]
            category_bodies[cc.category] = (
                f"{source_summary}\n\n**Key findings and trade-offs**\n"
                + ("\n".join(finding_lines) if finding_lines else "- No descriptive findings were extracted.")
                + "\n\n**Explicit recommendations**\n"
                + ("\n".join(rec_lines) if rec_lines else "- No explicit recommendation was present in the retrieved evidence.")
                + "\n\n**Direct agreements**\n"
                + ("\n".join(f"- {x}" for x in cc.agreements)
                   if cc.agreements else "- No cross-source agreement was established.")
                + "\n\n**Additional recommendations**\n"
                + ("\n".join(f"- {x}" for x in cc.additional_recommendations) if cc.additional_recommendations else "- None established.")
                + "\n\n**Operational differences**\n"
                + ("\n".join(f"- {x}" for x in cc.differences)
                   if cc.differences else "- No supported operational difference was established.")
                + "\n\n**Direct contradictions**\n"
                + ("\n".join(f"- {x}" for x in cc.contradictions) if cc.contradictions else "- None established from the retrieved claims.")
                + "\n\n**Missing evidence**\n" + "\n".join(missing_lines)
                + f"\n\n**Method limitation:** {cc.limitations}"
            )

        incident_heading_names = {
            "Database Connection Pool Exhaustion": "4. Database Connection Pool Exhaustion Comparison",
            "Inference Worker Memory Leak": "5. Inference Worker Memory Leak Comparison",
            "API Gateway CPU Throttling": "6. API Gateway CPU Throttling Comparison",
        }
        topic_sections: List[ReportSection] = []
        for index, comparison in enumerate(analysis_out.category_comparisons):
            heading = incident_heading_names.get(
                comparison.category,
                f"{index + 4}. {comparison.category} Comparison",
            )
            topic_sections.append(
                ReportSection(
                    heading=heading,
                    body=category_bodies.get(comparison.category, "- No evidence retrieved for this topic."),
                )
            )

        next_section_number = 4 + len(topic_sections)
        sections = [
            ReportSection(
                heading="1. Executive Summary",
                body=exec_summary,
            ),
            ReportSection(
                heading="2. Research Scope and Methodology",
                body=(
                    f"- Query: {query}\n"
                    f"- Local evidence passages retrieved: {len(research_out.findings)}\n"
                    f"- Retrieved source documents: {len({e.filename for e in research_out.findings})}\n"
                    f"- Comparison method: `{analysis_out.comparison_method}`\n"
                    f"- Scope note: {research_out.external_search_note}\n"
                    "- Missing evidence means no matching passage was retrieved; it does not prove a source lacks the topic."
                ),
            ),
            ReportSection(
                heading="3. Research Plan and Subtasks",
                body="\n".join(f"- **{st.subtask_id} ({st.title})**: {st.rationale}" for st in planner_out.subtasks),
            ),
            *topic_sections,
            ReportSection(
                heading=f"{next_section_number}. Agreements Across Sources",
                body="\n".join(f"- {x}" for x in analysis_out.agreements) if analysis_out.agreements else "- No agreement established.",
            ),
            ReportSection(
                heading=f"{next_section_number + 1}. Differences and Additional Recommendations",
                body=(
                    "**Additional recommendations**\n"
                    + ("\n".join(f"- {x}" for x in analysis_out.additional_recommendations)
                       if analysis_out.additional_recommendations else "- None established.")
                    + "\n\n**Operational differences**\n"
                    + ("\n".join(f"- {x}" for x in analysis_out.differences)
                       if analysis_out.differences else "- No operational difference established.")
                ),
            ),
            ReportSection(
                heading=f"{next_section_number + 2}. Direct Contradictions",
                body="\n".join(f"- {x}" for x in analysis_out.direct_contradictions) if analysis_out.direct_contradictions else "- No direct contradiction established.",
            ),
            ReportSection(
                heading=f"{next_section_number + 3}. Missing Evidence and Limitations",
                body=("\n".join(f"- {x}" for x in analysis_out.missing_evidence)
                      if analysis_out.missing_evidence else "- No missing-evidence item was recorded.")
                     + "\n- Retrieval coverage does not establish the complete contents of each source document.",
            ),
            ReportSection(
                heading=f"{next_section_number + 4}. Verification and Citation Audit",
                body=(
                    f"- Claim support rate: **{verification_out.claim_support_rate * 100:.1f}%**\n"
                    f"- Citation validity: **{verification_out.citation_validity * 100:.1f}%**\n"
                    f"- Source coverage (topic/source slots): **{verification_out.source_coverage * 100:.1f}%**\n"
                    f"- Research completeness proxy: **{verification_out.research_completeness * 100:.1f}%**\n"
                    f"- Unsupported claim count: **{verification_out.unsupported_claim_count}**\n"
                    f"- Missing evidence count: **{verification_out.missing_evidence_count}**\n"
                    "- Completeness components:\n"
                    f"  - Evidence coverage: **{completeness_metrics['evidence_coverage'] * 100:.1f}%**\n"
                    f"  - Finding extraction: **{completeness_metrics['finding_coverage'] * 100:.1f}%**\n"
                    f"  - Requested-topic coverage: **{completeness_metrics['topic_coverage'] * 100:.1f}%**\n"
                    f"  - Recommendation coverage where applicable: **{completeness_metrics['recommendation_coverage'] * 100:.1f}%**\n"
                    f"  - Multi-source comparison coverage: **{completeness_metrics['comparison_coverage'] * 100:.1f}%**\n"
                    f"  - Unanswered requested areas: **{completeness_metrics['unanswered_coverage'] * 100:.1f}%**\n"
                    "- Research completeness is not implied by claim support or source coverage alone."
                ),
            ),
        ]

        citations_md = "\n".join(
            f"- **[{c['evidence_id']}]** `{c['filename']}` (p.{c['page_number']}, score {c['relevance_score']:.3f}): \"{c['excerpt']}\""
            for c in citations
        ) or "- No citations available."

        md = (
            f"# {title}\n\n"
            f"## Executive Summary\n{exec_summary}\n\n"
            + "\n\n".join(f"## {s.heading}\n{s.body}" for s in sections)
            + f"\n\n## Comparison Table\n{table}\n"
            + f"\n\n## Citations\n{citations_md}\n"
        )

        return ReportOutput(
            title=title,
            executive_summary=exec_summary,
            sections=sections,
            citations=citations,
            markdown_content=md,
        )


def run_research_pipeline(
    *,
    db: Session,
    user_id: str,
    user_role: str,
    payload: CreateResearchRequest,
    fault_agent: Optional[str] = None,
) -> ResearchTask:
    """Execute the full 5-agent CortexAI research pipeline with explicit state persistence."""
    pipeline_start = time.perf_counter()
    task = ResearchTask(
        user_id=user_id,
        query=payload.query,
        status="running",
        current_stage="planner",
        max_iterations=payload.max_iterations,
        timeout_seconds=payload.timeout_seconds,
    )
    db.add(task)
    db.commit()
    db.refresh(task)

    state = ResearchPipelineState(
        task_id=task.id,
        query=payload.query,
        current_stage="planner",
        max_iterations=payload.max_iterations,
    )

    pool = load_user_chunk_candidates(
        db, user_id=user_id, user_role=user_role, document_ids=payload.document_ids
    )

    planner = PlannerAgent()
    researcher = ResearchAgent()
    analyst = AnalysisAgent()
    verifier = VerificationAgent()
    reporter = ReportAgent()

    step_order = 1

    def _record_step(agent_name: str, status_val: str, attempts: int, duration_ms: float, summary: str, out_dict: Dict, err: Optional[str] = None):
        nonlocal step_order
        db.add(
            AgentStepTrace(
                task_id=task.id,
                step_order=step_order,
                agent_name=agent_name,
                status=status_val,
                attempts=attempts,
                duration_ms=duration_ms,
                input_summary=summary,
                output_payload=out_dict,
                error=err,
            )
        )
        step_order += 1

    try:
        # 1. Planner
        state.current_stage = "planner"
        state.iteration = 1
        if fault_agent == "PlannerAgent":
            raise RuntimeError("Simulated PlannerAgent failure")
        plan_out, att, dur = execute_with_retry_and_timeout(
            lambda: planner.run(payload.query, payload.max_iterations),
            timeout_seconds=float(payload.timeout_seconds),
        )
        state.planner = plan_out
        _record_step(planner.name, "completed", att, dur, f"Query: {payload.query[:120]}", plan_out.model_dump())

        # 2. Research
        state.current_stage = "research"
        state.iteration = 2
        if fault_agent == "ResearchAgent":
            raise RuntimeError("Simulated ResearchAgent failure")
        res_out, att, dur = execute_with_retry_and_timeout(
            lambda: researcher.run(planner_out=plan_out, pool=pool, top_k_per_subtask=payload.top_k_per_subtask),
            timeout_seconds=float(payload.timeout_seconds),
        )
        state.research = res_out
        _record_step(
            researcher.name,
            "completed",
            att,
            dur,
            f"Subtasks: {len(plan_out.subtasks)}, Pool size: {len(pool)}",
            res_out.model_dump(),
        )

        # 3. Analysis
        state.current_stage = "analysis"
        state.iteration = 3
        if fault_agent == "AnalysisAgent":
            raise RuntimeError("Simulated AnalysisAgent failure")
        ana_out, att, dur = execute_with_retry_and_timeout(
            lambda: analyst.run(payload.query, res_out),
            timeout_seconds=float(payload.timeout_seconds),
        )
        state.analysis = ana_out
        _record_step(
            analyst.name,
            "completed",
            att,
            dur,
            f"Evidence items: {res_out.total_evidence_count}",
            ana_out.model_dump(),
        )

        # 4. Verification
        state.current_stage = "verification"
        state.iteration = 4
        if fault_agent == "VerificationAgent":
            raise RuntimeError("Simulated VerificationAgent failure")
        ver_out, att, dur = execute_with_retry_and_timeout(
            lambda: verifier.run(ana_out, res_out),
            timeout_seconds=float(payload.timeout_seconds),
        )
        state.verification = ver_out
        _record_step(
            verifier.name,
            "completed",
            att,
            dur,
            f"Claims evaluated: {len(ana_out.key_insights)}",
            ver_out.model_dump(),
        )

        # 5. Report
        state.current_stage = "report"
        state.iteration = 5
        if fault_agent == "ReportAgent":
            raise RuntimeError("Simulated ReportAgent failure")
        rep_out, att, dur = execute_with_retry_and_timeout(
            lambda: reporter.run(
                query=payload.query,
                planner_out=plan_out,
                research_out=res_out,
                analysis_out=ana_out,
                verification_out=ver_out,
            ),
            timeout_seconds=float(payload.timeout_seconds),
        )
        state.report = rep_out
        _record_step(
            reporter.name,
            "completed",
            att,
            dur,
            "Synthesizing final Markdown report and citations",
            {"title": rep_out.title, "sections": len(rep_out.sections), "citations": len(rep_out.citations)},
        )

        report_row = ResearchReport(
            task_id=task.id,
            title=rep_out.title,
            executive_summary=rep_out.executive_summary,
            markdown_content=rep_out.markdown_content,
            structured_sections=[s.model_dump() for s in rep_out.sections],
            citations=rep_out.citations,
            verification_summary={
                "verification_rate": ver_out.overall_verification_rate,
                "claim_support_rate": ver_out.claim_support_rate,
                "citation_validity": ver_out.citation_validity,
                "source_coverage": ver_out.source_coverage,
                "research_completeness": ver_out.research_completeness,
                "unsupported_claim_count": ver_out.unsupported_claim_count,
                "missing_evidence_count": ver_out.missing_evidence_count,
                "flagged_unsupported": ver_out.flagged_unsupported,
                "verified_claims": [vc.model_dump() for vc in ver_out.verified_claims],
            },
        )
        db.add(report_row)

        task.status = "completed"
        task.current_stage = "completed"
        task.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
        task.completed_at = datetime.now(timezone.utc)
        task.state_snapshot = state.model_dump()
        db.commit()
        db.refresh(task)

        record_activity(
            db,
            module="cortex",
            action="complete_research",
            detail=f"Completed 5-agent research '{payload.query[:70]}' ({res_out.total_evidence_count} evidence items).",
            user_id=user_id,
        )
        return task
    except Exception as exc:
        _record_step(
            fault_agent or state.current_stage,
            "failed",
            1,
            round((time.perf_counter() - pipeline_start) * 1000, 2),
            f"Stage: {state.current_stage}",
            {},
            err=str(exc),
        )
        task.status = "failed"
        task.error_message = str(exc)
        task.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
        task.completed_at = datetime.now(timezone.utc)
        task.state_snapshot = state.model_dump()
        db.commit()
        db.refresh(task)

        record_activity(
            db,
            module="cortex",
            action="research_failed",
            detail=f"Research task failed at stage '{state.current_stage}': {exc}",
            user_id=user_id,
            status="failed",
        )
        return task
