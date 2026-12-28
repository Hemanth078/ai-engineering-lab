"""Automated tests for CortexAI multi-agent execution, failure handling, and report export."""

from unittest.mock import patch

from app.database.session import SessionLocal
from app.modules.cortex.agents import AnalysisAgent, ReportAgent, ResearchAgent, VerificationAgent, run_research_pipeline
from app.modules.cortex.schemas import (
    AnalysisOutput,
    CreateResearchRequest,
    EvidenceItem,
    PlannerOutput,
    ResearchOutput,
    ResearchSubtask,
)
from app.services.llm_provider import LLMResult
from app.modules.trustlens.retriever import ChunkCandidate
from app.modules.trustlens.service import ingest_document
from tests.conftest import register_and_get_headers


def test_cortex_full_5_agent_research_and_markdown_export(client):
    headers = register_and_get_headers(client, "cx_tester", "cx@example.com")

    # Seed knowledge base document in TrustLens
    up = client.post(
        "/api/trustlens/documents/upload",
        headers=headers,
        files={
            "file": (
                "platform_notes.md",
                (
                    b"# AI Platform Design\n"
                    b"Hybrid retrieval improves recall over standalone BM25 on technical queries.\n"
                    b"However, cross-encoder reranking increases latency compared to single-stage retrieval.\n"
                    b"Claim verification detects unsupported statements to reduce hallucination risk.\n"
                ),
                "text/markdown",
            )
        },
    )
    assert up.status_code == 201

    res = client.post(
        "/api/cortex/research",
        headers=headers,
        json={
            "query": "Compare hybrid retrieval vs BM25 and explain latency trade-offs",
            "max_iterations": 4,
            "timeout_seconds": 30,
            "top_k_per_subtask": 3,
        },
    )
    assert res.status_code == 201, res.text
    task = res.json()
    assert task["status"] == "completed"
    assert len(task["steps"]) == 5
    agent_names = [s["agent_name"] for s in task["steps"]]
    assert agent_names == [
        "PlannerAgent",
        "ResearchAgent",
        "AnalysisAgent",
        "VerificationAgent",
        "ReportAgent",
    ]
    assert task["report"] is not None
    report_id = task["report"]["id"]
    assert task["report"]["verification_summary"]["verification_rate"] >= 0.0

    # Export Markdown report
    export = client.get(f"/api/cortex/reports/{report_id}/export", headers=headers)
    assert export.status_code == 200
    assert "# Research Brief:" in export.text


def test_cortex_agent_failure_persists_failed_trace(client):
    headers = register_and_get_headers(client, "cx_fail", "cx_fail@example.com")
    me = client.get("/api/auth/me", headers=headers).json()

    db = SessionLocal()
    try:
        ingest_document(
            db=db,
            owner_id=me["id"],
            filename="seed.txt",
            raw_bytes=b"Telemetry monitoring relies on Isolation Forest anomaly scoring.",
        )
        failed_task = run_research_pipeline(
            db=db,
            user_id=me["id"],
            user_role=me["role"],
            payload=CreateResearchRequest(query="Analyze anomaly detection latency"),
            fault_agent="AnalysisAgent",
        )
        assert failed_task.status == "failed"
        assert "Simulated AnalysisAgent failure" in (failed_task.error_message or "")
        assert any(step.status == "failed" for step in failed_task.steps)
    finally:
        db.close()


def _evidence(evidence_id, filename, excerpt, page=1, document_id=None):
    return EvidenceItem(
        evidence_id=evidence_id,
        subtask_id="ST-1",
        source_type="local_knowledge_base",
        document_id=document_id or filename,
        filename=filename,
        page_number=page,
        relevance_score=0.9,
        excerpt=excerpt,
    )


def _research(*findings):
    return ResearchOutput(
        findings=list(findings),
        tools_used=["trustlens_hybrid_retriever"],
        external_search_configured=False,
        external_search_note="No external web search provider is configured.",
        total_evidence_count=len(findings),
    )


def _chunk(chunk_id, *, score=0.9, document_id="doc-1", filename="source.txt"):
    return ChunkCandidate(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=filename,
        page_number=1,
        chunk_index=int(chunk_id.split("-")[-1]),
        content=f"Evidence from {chunk_id}",
        embedding=[],
        combined_score=score,
    )


def _planner(*queries):
    return PlannerOutput(
        goal="Retrieve evidence",
        subtasks=[
            ResearchSubtask(
                subtask_id=f"ST-{index}",
                title=f"Subtask {index}",
                search_query=query,
                rationale="Retrieve relevant evidence",
            )
            for index, query in enumerate(queries, start=1)
        ],
        strategy_notes="test",
    )


def test_cortex_research_agent_retains_up_to_five_unique_chunks_per_subtask():
    chunks = [_chunk(f"chunk-{index}", score=0.9 - index * 0.01) for index in range(5)]
    planner = _planner("memory leak")

    with patch("app.modules.cortex.agents.retrieve_chunks", return_value=(chunks, "test")) as retrieve:
        output = ResearchAgent().run(
            planner_out=planner,
            pool=chunks,
            top_k_per_subtask=5,
        )

    assert len(output.findings) == 5
    assert [finding.evidence_id for finding in output.findings] == [
        "EV-1",
        "EV-2",
        "EV-3",
        "EV-4",
        "EV-5",
    ]
    assert len({finding.evidence_id for finding in output.findings}) == 5
    assert retrieve.call_args.kwargs["top_k"] == 5


def test_cortex_research_agent_deduplicates_chunk_ids_across_subtasks():
    shared = _chunk("chunk-1")
    unique = _chunk("chunk-2")
    planner = _planner("first query", "second query")

    with patch(
        "app.modules.cortex.agents.retrieve_chunks",
        side_effect=[
            ([shared], "test"),
            ([shared, unique], "test"),
        ],
    ):
        output = ResearchAgent().run(
            planner_out=planner,
            pool=[shared, unique],
            top_k_per_subtask=5,
        )

    assert [finding.evidence_id for finding in output.findings] == ["EV-1", "EV-2"]
    assert [finding.document_id for finding in output.findings] == ["doc-1", "doc-1"]
    assert output.total_evidence_count == 2


def test_cortex_research_agent_excludes_chunks_at_or_below_relevance_threshold():
    chunks = [
        _chunk("chunk-1", score=0.051),
        _chunk("chunk-2", score=0.05),
        _chunk("chunk-3", score=0.049),
    ]
    planner = _planner("threshold")

    with patch("app.modules.cortex.agents.retrieve_chunks", return_value=(chunks, "test")):
        output = ResearchAgent().run(
            planner_out=planner,
            pool=chunks,
            top_k_per_subtask=5,
        )

    assert [finding.evidence_id for finding in output.findings] == ["EV-1"]
    assert output.findings[0].relevance_score == 0.051
    assert output.total_evidence_count == 1


def test_cortex_create_research_request_defaults_to_five_chunks_per_subtask():
    assert CreateResearchRequest(query="Retrieve evidence").top_k_per_subtask == 5


def test_cortex_agreement_and_compatible_difference_detection():
    research = _research(
        _evidence("EV-1", "pool-a.txt", "For database connection pool exhaustion, increase the pool size and monitor acquisition latency."),
        _evidence("EV-2", "pool-b.txt", "For database connection pool exhaustion, increase the pool size and monitor acquisition latency."),
    )
    analysis = AnalysisAgent().run("connection pool", research)
    pool = next(x for x in analysis.category_comparisons if x.category == "Database Connection Pool Exhaustion")
    assert len(pool.recommendations) >= 2
    assert pool.agreements
    assert any(
        "EV-1" in item and "EV-2" in item and "connection pool capacity" in item
        for item in pool.agreements
    )
    assert analysis.comparison_method == "deterministic_demo_rule_based"


def test_cortex_agreements_require_distinct_source_documents():
    research = _research(
        _evidence(
            "EV-1",
            "shared-name.txt",
            "For database connection pool exhaustion, increase the pool size and monitor acquisition latency.",
            document_id="doc-a",
        ),
        _evidence(
            "EV-2",
            "shared-name.txt",
            "For database connection pool exhaustion, increase the pool size and monitor acquisition latency.",
            document_id="doc-b",
        ),
    )
    analysis = AnalysisAgent().run("connection pool", research)
    pool = next(x for x in analysis.category_comparisons if x.category == "Database Connection Pool Exhaustion")

    assert pool.agreements
    assert all("EV-1" in item and "EV-2" in item for item in pool.agreements)


def test_cortex_database_retry_backoff_agreement_is_specific():
    research = _research(
        _evidence(
            "EV-1",
            "playbook.txt",
            "For database connection pool exhaustion, configure bounded client retries with jittered backoff.",
        ),
        _evidence(
            "EV-2",
            "alternative.txt",
            "For database connection pool exhaustion, apply exponential backoff to retry operations.",
        ),
    )

    analysis = AnalysisAgent().run("Compare database retry guidance", research)
    database = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Database Connection Pool Exhaustion"
    )

    assert any(
        "EV-1" in item
        and "EV-2" in item
        and "retry/backoff behavior" in item
        for item in database.agreements
    )


def test_cortex_duplicate_agreement_statements_are_deduplicated():
    research = _research(
        _evidence(
            "EV-4",
            "alternative.txt",
            (
                "## Inference Worker Memory Leak\n"
                "Restart unhealthy workers.\n"
                "Restart unhealthy worker instances."
            ),
        ),
        _evidence(
            "EV-5",
            "playbook.txt",
            (
                "## Inference Worker Memory Leak\n"
                "Enforce graceful worker recycling thresholds."
            ),
        ),
    )

    analysis = AnalysisAgent().run("Compare worker recycling guidance", research)
    memory = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Inference Worker Memory Leak"
    )

    assert len(memory.agreements) == 1
    assert memory.agreements[0].count("EV-4") == 1
    assert memory.agreements[0].count("EV-5") == 1


def test_cortex_different_compatible_recommendations_are_not_contradictions():
    relation = AnalysisAgent._deterministic_relation(
        "Increase the connection pool and add an alert.",
        "Reduce connection churn by rotating database credentials.",
    )
    assert relation in ("difference", None)


def test_cortex_genuine_contradiction_detection():
    relation = AnalysisAgent._deterministic_relation(
        "Enable retry after connection failure.",
        "Disable retry after connection failure.",
    )
    assert relation == "contradiction"


def test_cortex_missing_source_evidence_is_explicit():
    research = _research(
        _evidence("EV-1", "playbook.txt", "Connection pool exhaustion should increase the pool size and monitor acquisition latency."),
    )
    analysis = AnalysisAgent().run("connection pool", research)
    assert not analysis.missing_evidence
    assert analysis.category_comparisons[0].sources == ["playbook.txt"]


def test_cortex_missing_category_source_evidence_is_counted_and_not_confirmed_absence():
    research = _research(
        _evidence(
            "EV-1",
            "incident_response_playbook.txt",
            (
                "## Database Connection Pool Exhaustion\n"
                "Immediate Mitigations: Configure bounded client retries with jittered backoff.\n"
                "## Inference Worker Memory Leak\n"
                "Symptoms: Memory utilization climbs steadily.\n"
                "Immediate Mitigations: Capture heap snapshots and enforce graceful worker recycling thresholds.\n"
                "## API Gateway CPU Throttling\n"
                "Immediate Mitigations: Scale horizontal replicas."
            ),
        ),
        _evidence(
            "EV-2",
            "incident_response_alternative.txt.txt",
            (
                "## Database Connection Pool Exhaustion\n"
                "Mitigations: Apply exponential backoff to retry operations.\n"
                "## API Gateway CPU Throttling\n"
                "Mitigations: Scale gateway instances horizontally."
            ),
        ),
    )

    analysis = AnalysisAgent().run("Compare incident response recommendations", research)
    by_category = {comparison.category: comparison for comparison in analysis.category_comparisons}
    memory = by_category["Inference Worker Memory Leak"]
    verification = VerificationAgent().run(analysis, research)

    assert {recommendation.filename for recommendation in memory.recommendations} == {
        "incident_response_playbook.txt"
    }
    assert any(
        "incident_response_alternative.txt.txt" in item
        and "missing retrieved evidence" in item
        and "not confirmation" in item
        for item in memory.missing_evidence
    )
    assert verification.missing_evidence_count == 1
    planner = PlannerOutput(
        goal="Compare incident response recommendations",
        subtasks=[
            ResearchSubtask(
                subtask_id="ST-1",
                title="Core",
                search_query="incident response",
                rationale="Retrieve evidence",
            )
        ],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query="Compare incident response recommendations",
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    memory_section = next(
        section
        for section in report.sections
        if section.heading == "5. Inference Worker Memory Leak Comparison"
    )
    assert "Only `incident_response_playbook.txt` provided a retrieved recommendation." in memory_section.body
    assert "does not confirm that their complete documents omit the topic" in memory_section.body


def test_cortex_preserves_complete_evidence_and_recommendation_excerpts():
    recommendation = (
        "For database connection pool exhaustion, increase the pool size and monitor acquisition latency "
        "while reviewing every long-running lock and preserving the complete operational context for the incident."
    )
    excerpt = f"{recommendation} " + ("Additional source evidence " * 40)
    research = _research(_evidence("EV-1", "pool.txt", excerpt))

    analysis = AnalysisAgent().run("connection pool", research)
    pool = next(x for x in analysis.category_comparisons if x.category == "Database Connection Pool Exhaustion")

    assert pool.recommendations[0].recommendation == recommendation
    verification = VerificationAgent().run(analysis, research)
    planner = PlannerOutput(
        goal="Compare connection pool behavior",
        subtasks=[ResearchSubtask(subtask_id="ST-1", title="Core", search_query="connection pool", rationale="Retrieve evidence")],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query="connection pool",
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    assert report.citations[0]["excerpt"] == excerpt
    assert excerpt in report.markdown_content


def test_cortex_citation_validation_rejects_wrong_filename_and_page():
    research = _research(_evidence("EV-1", "correct.txt", "Monitor connection pool acquisition latency.", page=3))
    analysis = AnalysisOutput(
        key_insights=["Monitor connection pool acquisition latency. [EV-1: wrong.txt p.99]."],
        comparisons=[],
        contradictions=[],
        confidence_notes="test",
        missing_evidence=[],
    )
    verification = VerificationAgent().run(analysis, research)
    assert verification.citation_validity == 0.0


def test_cortex_empty_retrieval_results():
    research = _research()
    analysis = AnalysisAgent().run("connection pool", research)
    verification = VerificationAgent().run(analysis, research)
    assert analysis.comparison_method == "empty_retrieval"
    assert verification.research_completeness == 0.0
    assert verification.missing_evidence_count == 0


def test_cortex_deterministic_demo_mode_is_labeled():
    research = _research(_evidence("EV-1", "demo.txt", "Monitor API gateway CPU utilization and enable CPU throttling."))
    analysis = AnalysisAgent().run("CPU throttling", research)
    assert analysis.comparison_method == "deterministic_demo_rule_based"


def test_cortex_real_llm_mode_uses_only_validated_evidence_ids():
    research = _research(
        _evidence("EV-1", "a.txt", "API gateway CPU throttling should enable throttling."),
        _evidence("EV-2", "b.txt", "API gateway CPU throttling should enable throttling."),
    )
    llm_response = LLMResult(
        text='{"agreements":["[EV-1] and [EV-2] agree"],"differences":[],"contradictions":["[EV-999] fabricated contradiction"]}',
        provider="openai_compatible",
        model="test-model",
        is_demo_mode=False,
        latency_ms=1.0,
    )
    with patch("app.modules.cortex.agents.LLMProviderService.generate", return_value=llm_response):
        analysis = AnalysisAgent().run("CPU throttling", research)
    assert analysis.comparison_method == "llm_validated"
    assert analysis.agreements
    assert not any("EV-999" in item for item in analysis.direct_contradictions)


def test_cortex_invalid_llm_evidence_ids_fall_back_to_deterministic_mode():
    research = _research(
        _evidence("EV-1", "a.txt", "API gateway CPU throttling should enable throttling."),
        _evidence("EV-2", "b.txt", "API gateway CPU throttling should enable throttling."),
    )
    llm_response = LLMResult(
        text='{"agreements":["[EV-999] agrees"],"differences":[],"contradictions":[]}',
        provider="openai_compatible",
        model="test-model",
        is_demo_mode=False,
        latency_ms=1.0,
    )
    with patch("app.modules.cortex.agents.LLMProviderService.generate", return_value=llm_response):
        analysis = AnalysisAgent().run("CPU throttling", research)

    assert analysis.comparison_method == "deterministic_demo_rule_based"
    assert not any("EV-999" in item for item in analysis.agreements)


def test_cortex_llm_is_not_called_without_sufficient_cross_source_recommendations():
    research = _research(
        _evidence("EV-1", "a.txt", "API gateway CPU throttling should enable throttling."),
        _evidence("EV-2", "b.txt", "API gateway CPU throttling has a risk."),
    )

    with patch("app.modules.cortex.agents.LLMProviderService.generate") as generate:
        analysis = AnalysisAgent().run("CPU throttling", research)

    generate.assert_not_called()
    assert analysis.comparison_method == "deterministic_demo_rule_based"


def test_cortex_report_completeness_and_metrics():
    research = _research(_evidence("EV-1", "playbook.txt", "Connection pool should increase pool size.", page=2))
    analysis = AnalysisAgent().run("connection pool", research)
    verification = VerificationAgent().run(analysis, research)
    planner = PlannerOutput(
        goal="Compare connection pool behavior",
        subtasks=[ResearchSubtask(subtask_id="ST-1", title="Core", search_query="connection pool", rationale="Retrieve evidence")],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query="Compare connection pool behavior",
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    for heading in (
        "Executive Summary", "Research Scope and Methodology", "Research Plan and Subtasks",
        "Database Connection Pool Exhaustion Comparison", "Agreements Across Sources",
        "Differences and Additional Recommendations",
        "Direct Contradictions", "Missing Evidence and Limitations", "Verification and Citation Audit",
        "Comparison Table",
    ):
        assert heading in report.markdown_content
    assert "Claim support rate" in report.markdown_content
    assert "Research completeness proxy" in report.markdown_content


def test_cortex_unsupported_claim_is_flagged():
    research = _research(_evidence("EV-1", "pool.txt", "Connection pool capacity should be monitored."))
    analysis = AnalysisOutput(
        key_insights=["Quantum teleportation will replace database pooling. [EV-1: pool.txt p.1]."],
        comparisons=[],
        contradictions=[],
        confidence_notes="test",
        missing_evidence=[],
    )
    verification = VerificationAgent().run(analysis, research)
    assert verification.unsupported_claim_count == 1
    assert verification.flagged_unsupported == analysis.key_insights


def test_cortex_two_document_incident_response_scenario():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    playbook = (root / "sample_documents" / "incident_response_playbook.txt").read_text(encoding="utf-8")
    alternative = (root / "sample_documents" / "incident_response_alternative.txt.txt").read_text(encoding="utf-8")

    research = _research(
        _evidence("EV-1", "incident_response_playbook.txt", playbook, page=1),
        _evidence("EV-2", "incident_response_alternative.txt.txt", alternative, page=1),
    )
    analysis = AnalysisAgent().run("Compare incident response recommendations", research)
    verification = VerificationAgent().run(analysis, research)

    assert {c.category for c in analysis.category_comparisons} == {
        "Database Connection Pool Exhaustion",
        "Inference Worker Memory Leak",
        "API Gateway CPU Throttling",
    }
    assert all(r.evidence_id in {"EV-1", "EV-2"} for c in analysis.category_comparisons for r in c.recommendations)
    assert verification.citation_validity >= 0.0


def test_cortex_database_evidence_is_not_assigned_to_memory_or_gateway():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    playbook = (root / "sample_documents" / "incident_response_playbook.txt").read_text(encoding="utf-8")
    evidence = _evidence("EV-DB", "incident_response_playbook.txt", playbook, page=1)

    classified = AnalysisAgent._classified_segments(evidence)
    database_segments = [text for category, text in classified if category == "Database Connection Pool Exhaustion"]
    memory_segments = [text for category, text in classified if category == "Inference Worker Memory Leak"]
    gateway_segments = [text for category, text in classified if category == "API Gateway CPU Throttling"]

    assert database_segments
    assert not any("PgBouncer" in text or "pool" in text.lower() for text in memory_segments)
    assert not any("PgBouncer" in text or "pool" in text.lower() for text in gateway_segments)


def test_cortex_two_documents_have_expected_category_agreements_and_grouping():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    playbook = (root / "sample_documents" / "incident_response_playbook.txt").read_text(encoding="utf-8")
    alternative = (root / "sample_documents" / "incident_response_alternative.txt.txt").read_text(encoding="utf-8")
    research = _research(
        _evidence("EV-1", "incident_response_playbook.txt", playbook, page=1),
        _evidence("EV-2", "incident_response_alternative.txt.txt", alternative, page=1),
    )

    analysis = AnalysisAgent().run("Compare the two incident response guides", research)
    by_category = {cc.category: cc for cc in analysis.category_comparisons}

    database = by_category["Database Connection Pool Exhaustion"]
    memory = by_category["Inference Worker Memory Leak"]
    gateway = by_category["API Gateway CPU Throttling"]

    assert database.recommendations
    assert memory.recommendations
    assert gateway.recommendations
    assert all("pool" not in r.recommendation.lower() or r.filename for r in database.recommendations)
    assert all(r.filename in {"incident_response_playbook.txt", "incident_response_alternative.txt.txt"} for cc in by_category.values() for r in cc.recommendations)

    assert any(
        "monitor" in r.recommendation.lower() or "monitoring" in r.recommendation.lower()
        for r in memory.recommendations
    )
    assert any(
        "scale" in r.recommendation.lower() or "horizontal" in r.recommendation.lower()
        for r in gateway.recommendations
    )

    assert any("EV-1" in item or "EV-2" in item for item in analysis.agreements + analysis.additional_recommendations)

    verification = VerificationAgent().run(analysis, research)
    assert 0.0 <= verification.research_completeness < 1.0


def test_cortex_rag_architecture_topics_are_derived_from_retrieved_evidence():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    rag_text = (root / "sample_documents" / "rag_architecture_test.txt.txt").read_text(encoding="utf-8")
    research = _research(
        _evidence("EV-RAG", "rag_architecture_test.txt.txt", rag_text, page=1),
    )

    analysis = AnalysisAgent().run(
        "Compare vector indexing, embeddings, hybrid retrieval, reranking, evaluation, and hallucination prevention",
        research,
    )
    verification = VerificationAgent().run(analysis, research)
    topics = {comparison.category for comparison in analysis.category_comparisons}

    assert {
        "Vector Indexing",
        "Embedding Models",
        "Retrieval Strategies",
        "Hallucination Prevention",
        "Evaluation and Monitoring",
    }.issubset(topics)
    assert "Compare vector indexing, embeddings, hybrid retrieval, reranking, evaluation, and hallucination prevention" not in topics
    assert len(topics) == len({topic.lower() for topic in topics})
    assert all(
        finding.evidence_id == "EV-RAG"
        and finding.document_id == "rag_architecture_test.txt.txt"
        and finding.filename == "rag_architecture_test.txt.txt"
        for comparison in analysis.category_comparisons
        for finding in comparison.findings
    )
    assert all(
        not finding.finding.startswith("#")
        and not finding.finding.startswith("Vector Database Selection")
        for comparison in analysis.category_comparisons
        for finding in comparison.findings
    )
    assert any(
        finding.finding.startswith("HNSW indexing")
        for comparison in analysis.category_comparisons
        if comparison.category == "Vector Indexing"
        for finding in comparison.findings
    )
    assert 0.75 <= verification.research_completeness < 0.8

    planner = PlannerOutput(
        goal="Compare RAG architecture",
        subtasks=[
            ResearchSubtask(
                subtask_id="ST-1",
                title="Core",
                search_query="RAG architecture",
                rationale="Retrieve evidence",
            )
        ],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query="Compare vector indexing, embeddings, hybrid retrieval, reranking, evaluation, and hallucination prevention",
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    assert "HNSW indexing" in report.markdown_content
    assert "EV-RAG" in report.markdown_content
    assert "| Vector Indexing | `rag_architecture_test.txt.txt` |" in report.markdown_content
    assert "No cross-source comparison; only one source was retrieved." in report.markdown_content
    assert "No recommendation was extracted from retrieved passages." not in report.markdown_content


def test_cortex_actual_rag_chunks_preserve_complete_findings_and_topic_boundaries():
    from pathlib import Path

    from app.modules.trustlens.chunker import chunk_pages
    from app.modules.trustlens.parser import parse_document_bytes

    root = Path(__file__).resolve().parents[2]
    document_path = root / "sample_documents" / "rag_architecture_test.txt.txt"
    chunks = chunk_pages(
        parse_document_bytes(document_path.name, document_path.read_bytes()).pages
    )
    evidence_ids = ["EV-1", "EV-4", "EV-2", "EV-3", "EV-5", "EV-6", "EV-7", "EV-8"]
    research = _research(
        *[
            _evidence(
                evidence_ids[index],
                document_path.name,
                chunk.content,
                page=chunk.page_number,
                document_id="rag-document",
            )
            for index, chunk in enumerate(chunks)
        ]
    )
    query = (
        "Compare vector indexing, embeddings, hybrid retrieval, reranking, "
        "evaluation, and hallucination prevention"
    )

    analysis = AnalysisAgent().run(query, research)
    verification = VerificationAgent().run(analysis, research)
    by_topic = {comparison.category: comparison for comparison in analysis.category_comparisons}

    vector = by_topic["Vector Indexing"]
    metadata = by_topic["Metadata Filtering"]
    embedding = by_topic["Embedding Models"]
    chunking = by_topic["Chunking"]
    evaluation = by_topic["Evaluation and Monitoring"]

    assert {finding.evidence_id for finding in vector.findings} >= {"EV-4"}
    assert any("HNSW indexing" in finding.finding for finding in vector.findings)
    assert any("IVF-based indexing" in finding.finding for finding in vector.findings)
    assert any("Exact nearest-neighbor search" in finding.finding for finding in vector.findings)
    assert all("Metadata filtering" not in finding.finding for finding in vector.findings)
    assert len(metadata.findings) == 1
    assert "Metadata filtering" in metadata.findings[0].finding
    assert len(embedding.findings) == 3
    assert len(chunking.findings) == 1
    assert len(evaluation.findings) == 5
    assert any(finding.evidence_id == "EV-6" for finding in evaluation.findings)

    all_statements = [
        finding.finding
        for comparison in analysis.category_comparisons
        for finding in comparison.findings
    ] + [
        recommendation.recommendation
        for comparison in analysis.category_comparisons
        for recommendation in comparison.recommendations
    ]
    assert not any(
        statement.lower().startswith(fragment)
        for statement in all_statements
        for fragment in (
            "ove recall",
            "on latency should",
            "stion.",
        )
    )
    assert all(
        finding.document_id == "rag-document"
        and finding.filename == document_path.name
        and finding.page_number == 1
        for comparison in analysis.category_comparisons
        for finding in comparison.findings
    )
    assert verification.source_coverage == 1.0
    assert verification.missing_evidence_count == 0
    assert 0.75 <= verification.research_completeness < 0.8

    planner = PlannerOutput(
        goal="Compare RAG architecture",
        subtasks=[
            ResearchSubtask(
                subtask_id="ST-1",
                title="Core",
                search_query="RAG architecture",
                rationale="Retrieve evidence",
            )
        ],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query=query,
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    vector_section = next(
        section for section in report.sections if section.heading == "4. Vector Indexing Comparison"
    )
    evaluation_section = next(
        section
        for section in report.sections
        if section.heading == "10. Evaluation and Monitoring Comparison"
    )
    assert "EV-4" in vector_section.body
    assert "EV-6" in evaluation_section.body
    assert "No cross-source comparison; only one source was retrieved." in report.markdown_content
    assert "Source coverage (topic/source slots): **100.0%**" in report.markdown_content


def test_cortex_topic_extraction_rejects_query_and_passage_fragments():
    evidence = _evidence(
        "EV-FRAGMENT",
        "rag.txt",
        (
            "recall depends on index configuration and search parameters. "
            "Finally, compare abstention. "
            "## Vector Indexing\n"
            "HNSW indexing provides fast approximate nearest-neighbor search."
        ),
    )
    query = "Compare vector indexing, recall, and abstention. Finally, evaluate evaluation."

    topics = AnalysisAgent._topics_for_query(query, _research(evidence))

    assert "Vector Indexing" in topics
    assert "recall" not in topics
    assert "abstention" not in topics
    assert "Finally" not in topics
    assert query not in topics
    assert all(
        not topic.lower().startswith(("recall ", "abstention ", "finally "))
        for topic in topics
    )


def test_cortex_descriptive_rag_claims_are_findings_not_recommendations():
    evidence = _evidence(
        "EV-4",
        "rag_architecture_test.txt.txt",
        (
            "## 1. Vector Database Selection\n"
            "- HNSW indexing can provide fast approximate nearest-neighbor search, but uses additional memory.\n"
            "- IVF-based indexing can reduce search work by partitioning vectors into clusters, "
            "but recall depends on index configuration and search parameters.\n"
            "- Exact nearest-neighbor search provides accurate results but can become expensive as the dataset grows.\n"
            "- Metadata filtering helps restrict retrieval to relevant documents, tenants, or categories."
        ),
    )

    analysis = AnalysisAgent().run("Analyze vector indexing", _research(evidence))
    vector = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Vector Indexing"
    )

    assert len(vector.findings) == 3
    assert {finding.evidence_id for finding in vector.findings} == {"EV-4"}
    assert not vector.recommendations
    assert any("HNSW indexing" in finding.finding for finding in vector.findings)
    assert any("IVF-based indexing" in finding.finding for finding in vector.findings)
    assert any("Exact nearest-neighbor search" in finding.finding for finding in vector.findings)
    metadata = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Metadata Filtering"
    )
    assert len(metadata.findings) == 1
    assert "Metadata filtering" in metadata.findings[0].finding


def test_cortex_evaluation_passage_preserves_all_findings_and_citations():
    evidence = _evidence(
        "EV-6",
        "rag_architecture_test.txt.txt",
        (
            "## 5. Evaluation and Monitoring\n"
            "- Recall@K measures whether relevant documents appear in the top K retrieved results.\n"
            "- Precision@K measures how many retrieved results are relevant.\n"
            "- Mean Reciprocal Rank evaluates the position of the first relevant result.\n"
            "- Faithfulness evaluates whether generated answers are supported by retrieved context.\n"
            "- Answer relevance measures whether the response addresses the user's question.\n"
            "- Retrieval latency and generation latency should be measured separately."
        ),
        page=2,
    )

    analysis = AnalysisAgent().run("Evaluate RAG quality", _research(evidence))
    evaluation = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Evaluation and Monitoring"
    )

    assert len(evaluation.findings) == 5
    assert len(evaluation.recommendations) == 1
    assert {finding.finding for finding in evaluation.findings} >= {
        "Recall@K measures whether relevant documents appear in the top K retrieved results.",
        "Precision@K measures how many retrieved results are relevant.",
        "Mean Reciprocal Rank evaluates the position of the first relevant result.",
        "Faithfulness evaluates whether generated answers are supported by retrieved context.",
        "Answer relevance measures whether the response addresses the user's question.",
    }
    assert all(
        finding.evidence_id == "EV-6"
        and finding.document_id == "rag_architecture_test.txt.txt"
        and finding.filename == "rag_architecture_test.txt.txt"
        and finding.page_number == 2
        for finding in evaluation.findings
    )


def test_cortex_single_source_recommendation_is_not_repeated_as_additional():
    evidence = _evidence(
        "EV-REC",
        "rag.txt",
        (
            "## Hallucination Prevention\n"
            "Generated claims should be grounded in retrieved evidence."
        ),
    )

    analysis = AnalysisAgent().run("Prevent hallucinations", _research(evidence))
    hallucination = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Hallucination Prevention"
    )

    assert len(hallucination.recommendations) == 1
    assert hallucination.additional_recommendations == []
    assert not any(
        "Generated claims should be grounded" in item
        for item in analysis.additional_recommendations
    )


def test_cortex_partial_query_reports_unanswered_topics_without_inventing_evidence():
    research = _research(
        _evidence(
            "EV-PARTIAL",
            "vector_indexing.txt",
            (
                "## Vector Indexing\n"
                "HNSW indexing provides fast approximate nearest-neighbor search but uses additional memory."
            ),
        ),
    )

    analysis = AnalysisAgent().run(
        "Compare vector indexing, embeddings, and hybrid retrieval",
        research,
    )
    verification = VerificationAgent().run(analysis, research)

    assert verification.source_coverage == 1.0
    assert verification.missing_evidence_count == 2
    assert verification.research_completeness < 0.99
    assert analysis.missing_evidence
    assert any("embeddings" in item for item in analysis.missing_evidence)
    assert any("hybrid retrieval" in item for item in analysis.missing_evidence)
    assert not any(
        recommendation.evidence_id == "EV-PARTIAL"
        and "embedding" in recommendation.recommendation.lower()
        for comparison in analysis.category_comparisons
        for recommendation in comparison.recommendations
    )
    assert all(
        recommendation.evidence_id == "EV-RAG"
        for comparison in analysis.category_comparisons
        for recommendation in comparison.recommendations
    )


def test_cortex_ai_ml_deployment_topics_are_derived_from_headings():
    deployment_text = (
        "# AI/ML Deployment Runbook\n\n"
        "## Model Serving\n"
        "Deploy the model behind autoscaled inference endpoints.\n\n"
        "## GPU Capacity\n"
        "Monitor GPU utilization and set resource limits.\n\n"
        "## Canary Rollout\n"
        "Roll out new model versions progressively and compare error rates.\n\n"
        "## Observability\n"
        "Alert on latency, throughput, and model drift."
    )
    research = _research(
        _evidence("EV-DEPLOY", "ml_deployment.txt", deployment_text, page=1),
    )

    analysis = AnalysisAgent().run(
        "Analyze AI/ML deployment, capacity, rollout, and observability",
        research,
    )
    verification = VerificationAgent().run(analysis, research)
    topics = {comparison.category for comparison in analysis.category_comparisons}

    assert {"Model Serving", "GPU Capacity", "Canary Rollout", "Observability"}.issubset(topics)
    assert verification.source_coverage == 1.0
    assert verification.missing_evidence_count == 0
    assert all(
        recommendation.evidence_id == "EV-DEPLOY"
        for comparison in analysis.category_comparisons
        for recommendation in comparison.recommendations
    )


def test_cortex_memory_recommendations_from_both_sources_and_metrics_match_report():
    from pathlib import Path

    from app.modules.trustlens.chunker import chunk_pages
    from app.modules.trustlens.parser import parse_document_bytes

    root = Path(__file__).resolve().parents[2]
    alternative_path = root / "sample_documents" / "incident_response_alternative.txt.txt"
    playbook_path = root / "sample_documents" / "incident_response_playbook.txt"
    alternative_chunks = chunk_pages(
        parse_document_bytes(alternative_path.name, alternative_path.read_bytes()).pages
    )
    playbook_chunks = chunk_pages(
        parse_document_bytes(playbook_path.name, playbook_path.read_bytes()).pages
    )
    ev4_excerpt = next(
        chunk.content for chunk in alternative_chunks if "Profile memory allocations." in chunk.content
    )
    ev5_excerpt = next(
        chunk.content for chunk in playbook_chunks if "Capture heap snapshots" in chunk.content
    )
    research = _research(
        _evidence(
            "EV-4",
            "incident_response_alternative.txt.txt",
            ev4_excerpt,
            page=1,
        ),
        _evidence(
            "EV-5",
            "incident_response_playbook.txt",
            ev5_excerpt,
            page=1,
        ),
    )

    analysis = AnalysisAgent().run("Compare memory leak recommendations", research)
    memory = next(
        comparison
        for comparison in analysis.category_comparisons
        if comparison.category == "Inference Worker Memory Leak"
    )
    verification = VerificationAgent().run(analysis, research)

    assert {recommendation.evidence_id for recommendation in memory.recommendations} >= {"EV-4", "EV-5"}
    ev4_recommendations = {
        recommendation.recommendation
        for recommendation in memory.recommendations
        if recommendation.evidence_id == "EV-4"
    }
    assert ev4_recommendations == {
        "Profile memory allocations.",
        "Release unused objects and resources.",
        "Restart unhealthy workers.",
        "Configure memory limits and monitoring alerts.",
    }
    assert {recommendation.filename for recommendation in memory.recommendations} == {
        "incident_response_alternative.txt.txt",
        "incident_response_playbook.txt",
    }
    assert len(memory.recommendations) == 7
    assert len(memory.agreements) == 1
    assert "EV-4" in memory.agreements[0]
    assert "EV-5" in memory.agreements[0]
    assert "restart or recycle unhealthy workers" in memory.agreements[0]
    assert not any(
        "profile memory allocations" in item
        or "capture heap snapshots" in item
        or "bound memory allocation" in item
        or "release unused objects" in item
        for item in memory.agreements
    )
    assert not any(
        "incident_response_alternative.txt.txt" in item
        and "missing retrieved evidence" in item
        for item in memory.missing_evidence
    )
    assert verification.missing_evidence_count == 1
    assert verification.source_coverage == 0.75

    planner = PlannerOutput(
        goal="Compare memory leak recommendations",
        subtasks=[
            ResearchSubtask(
                subtask_id="ST-1",
                title="Core",
                search_query="memory leak",
                rationale="Retrieve evidence",
            )
        ],
        strategy_notes="test",
    )
    report = ReportAgent().run(
        query="Compare memory leak recommendations",
        planner_out=planner,
        research_out=research,
        analysis_out=analysis,
        verification_out=verification,
    )
    memory_section = next(
        section
        for section in report.sections
        if section.heading == "5. Inference Worker Memory Leak Comparison"
    )
    assert "EV-4" in memory_section.body
    assert "EV-5" in memory_section.body
    for recommendation in ev4_recommendations:
        assert recommendation in memory_section.body
        assert recommendation in report.markdown_content
    assert "EV-4" in report.markdown_content
    assert "EV-5" in report.markdown_content
    assert "| Inference Worker Memory Leak | `incident_response_alternative.txt.txt` |" in report.markdown_content
    assert "| Inference Worker Memory Leak | `incident_response_playbook.txt` |" in report.markdown_content
    assert "Missing evidence count: **1**" in report.markdown_content
    assert "Source coverage (topic/source slots): **75.0%**" in report.markdown_content
    missing_section = next(
        section
        for section in report.sections
        if section.heading == "9. Missing Evidence and Limitations"
    )
    assert sum(line.startswith("- No ") for line in missing_section.body.splitlines()) == 1
    assert not any(
        "Inference Worker Memory Leak" in line
        and "incident_response_alternative.txt.txt" in line
        for line in missing_section.body.splitlines()
    )
