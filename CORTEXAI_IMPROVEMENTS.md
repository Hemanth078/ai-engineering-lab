# CortexAI Improvements

## Implemented

- Preserved the five-agent CortexAI pipeline and existing Pydantic/API contracts.
- Added source-specific recommendation extraction for each incident category.
- Added deterministic demo-mode agreement, difference, and direct-opposition detection.
- Added optional real-LLM comparison with JSON parsing and evidence-ID validation.
- Invalid or fabricated evidence IDs returned by an LLM are excluded.
- Added explicit missing-evidence notes that never assert that a source lacks a topic.
- Added a structured Markdown report with methodology, three category comparisons, agreements, differences, contradictions, limitations, comparison table, and citation audit.
- Separated verification measurements: claim support, citation validity, source coverage, research completeness, unsupported claim count, and missing evidence count.
- Preserved legacy report fields and verification-rate compatibility where practical.

## Metrics

- **Claim support rate:** proportion of key claims supported or partially supported by retrieved passages.
- **Citation validity:** proportion of valid citations matching both evidence ID and exact filename/page in retrieved findings.
- **Source coverage:** proportion of category/source slots with a retrieved matching passage.
- **Research completeness:** conservative proxy combining category coverage and category/source coverage. It is not 1.0 merely because claim support is 1.0.
- **Unsupported claim count:** number of key claims that failed support checks.
- **Missing evidence count:** number of explicit retrieval gaps/limitations recorded by analysis.

## Safety and compatibility

- No authentication or Sentinel code was changed.
- TrustLens retrieval remains the evidence source.
- External LLM use is limited to configured OpenAI-compatible/local provider paths in the existing provider abstraction.
- Demo behavior is explicitly identified as deterministic rule-based processing.
- Existing `overall_verification_rate` remains available as a backward-compatible claim support measurement.

## Validation

- Python compile validation passed.
- Backend suite: 23 tests passed.
- Frontend production build passed.
- The two-document incident-response comparison regression test passed.

## Remaining limitations

- Deterministic agreement/difference detection is rule-based and should not be interpreted as semantic LLM reasoning.
- Recommendation extraction depends on recognizable cues and sentence boundaries.
- LLM outputs are validated only for evidence-ID membership and JSON structure, not independently audited for every semantic paraphrase.
- Source coverage does not prove complete document coverage.
- Real provider behavior depends on configured credentials and reachable provider endpoints.
