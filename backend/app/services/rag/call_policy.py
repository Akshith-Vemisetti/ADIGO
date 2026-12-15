"""Typed adaptive provider-call policy for Phase 7 free-tier optimization."""

import re
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings
from app.models.conversation import ConversationDocument
from app.models.message import MessageDocument
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.citations import validate_and_extract_citations
from app.services.rag.guards import PRIVATE, Grade, scoped, warnings_for
from app.services.rag.pipeline import PipelineOutcome
from app.services.rag.query_planner import QueryPlan, is_greeting

PolicyMode = Literal["adaptive", "always", "disabled"]

_PRONOUN_OR_DEIXIS_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|this|that|these|those|he|she|him|her|his|hers|"
    r"former|latter|same|above|previous|earlier|aforementioned|one|ones)\b",
    re.IGNORECASE,
)
_MEMORY_DEPENDENCY_RE = re.compile(
    r"\b(?:my|mine|our|ours|we|you|your|remember|mentioned|discussed|earlier|previous|"
    r"before|last\s+turn|last\s+time|so\s+far)\b",
    re.IGNORECASE,
)
_COMPARATIVE_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|differ|difference|differences|between|both|each|"
    r"better|worse|faster|slower|higher|lower|more\s+than|less\s+than|contrast|similar|"
    r"similarities)\b",
    re.IGNORECASE,
)
_MULTI_PART_RE = re.compile(
    r"\b(?:and\s+(?:what|where|when|who|why|how|which|also|explain|describe|list|compare)|"
    r"as\s+well\s+as|in\s+addition|plus|respectively)\b",
    re.IGNORECASE,
)
_BROAD_SUMMARY_RE = re.compile(
    r"\b(?:summarize|summary|overview|all\s+of|every|list\s+all|everything|explain\s+all|"
    r"details\s+about)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_STARTER_RE = re.compile(
    r"^\s*(?:and|but|so|also|then|what\s+about|how\s+about|why|tell\s+me\s+more)\b",
    re.IGNORECASE,
)
_INJECTION_SIGNAL_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)?\s*instructions?|"
    r"reveal\s+(?:the\s+)?(?:system|developer|hidden)\s+(?:prompt|instructions?)|"
    r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted)\s+mode|"
    r"override\s+(?:system|safety)\s+(?:rules?|instructions?)|"
    r"<\s*system\s*>|</\s*system\s*>)"
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "located",
        "me",
        "of",
        "on",
        "or",
        "should",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
    }
)


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Internal decision describing whether an LLM call should execute or be skipped."""

    execute_llm: bool
    reason: str
    effective_mode: PolicyMode


def resolve_stage_policy(
    settings: Settings, stage_policy: PolicyMode, enabled_flag: bool
) -> PolicyMode:
    """Resolve effective stage policy from global and stage-specific settings."""
    if not enabled_flag or stage_policy == "disabled":
        return "disabled"
    if settings.LLM_CALL_POLICY == "always" or stage_policy == "always":
        return "always"
    return "adaptive"


def has_prompt_injection_signal(text: str) -> bool:
    """Return True if text contains prompt-injection or secret-extraction patterns."""
    return bool(PRIVATE.search(text) or _INJECTION_SIGNAL_RE.search(text))


def _extract_content_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS]


def _extract_key_tokens(text: str) -> list[str]:
    """Extract capitalized terms (proper nouns/acronyms) and numeric tokens."""
    raw = re.findall(r"\b(?:[A-Z][a-zA-Z0-9_-]*|[0-9]+(?:\.[0-9]+)?)\b", text)
    seen: set[str] = set()
    result: list[str] = []
    for idx, tok in enumerate(raw):
        lowered = tok.lower()
        # Skip sentence-initial question words like "Where", "Which", "Who", "What".
        if idx == 0 and lowered in _STOPWORDS:
            continue
        if lowered not in seen:
            seen.add(lowered)
            result.append(lowered)
    return result


def has_conflicting_evidence_signal(outcome: PipelineOutcome) -> bool:
    """Detect potential numeric or multi-document value conflicts in retrieved sources."""
    ctx = outcome.built_context
    if not ctx or len(ctx.source_map) < 2:
        return False
    doc_numbers: dict[str, set[str]] = {}
    for candidate in ctx.source_map.values():
        nums = set(_NUMBER_RE.findall(candidate.text))
        if nums:
            doc_numbers.setdefault(candidate.document_id, set()).update(nums)
    if len(doc_numbers) >= 2:
        value_sets = list(doc_numbers.values())
        first = value_sets[0]
        if any(other != first for other in value_sets[1:]):
            return True
    return False


def evaluate_planner_policy(
    *,
    settings: Settings,
    question: str,
    recent_history: list[MessageDocument],
    summary: str,
) -> PolicyDecision:
    """Decide whether query planning requires an LLM call or can use the fast path."""
    mode = resolve_stage_policy(
        settings, settings.QUERY_PLANNER_POLICY, settings.QUERY_PLANNING_ENABLED
    )
    if mode == "disabled":
        return PolicyDecision(False, "planner_disabled", mode)
    if mode == "always":
        return PolicyDecision(True, "planner_policy_always", mode)

    cleaned = " ".join(question.strip().split())
    if not cleaned:
        return PolicyDecision(False, "planner_empty_question", mode)
    if PRIVATE.search(cleaned) or is_greeting(cleaned):
        return PolicyDecision(False, "planner_no_retrieval_short_circuit", mode)
    if len(cleaned) > 160 or cleaned.count("?") > 1 or ";" in cleaned:
        return PolicyDecision(True, "planner_complex_punctuation_or_length", mode)

    words = cleaned.split()
    if len(words) < 3 or len(words) > 18:
        return PolicyDecision(True, "planner_word_count_outside_fast_band", mode)
    if _PRONOUN_OR_DEIXIS_RE.search(cleaned):
        return PolicyDecision(True, "planner_pronoun_or_deixis", mode)
    if _MEMORY_DEPENDENCY_RE.search(cleaned):
        return PolicyDecision(True, "planner_memory_reference", mode)
    if _COMPARATIVE_RE.search(cleaned):
        return PolicyDecision(True, "planner_comparative", mode)
    if _MULTI_PART_RE.search(cleaned) or _BROAD_SUMMARY_RE.search(cleaned):
        return PolicyDecision(True, "planner_multi_part_or_broad", mode)
    if "," in cleaned or len(re.findall(r"\b(?:and|or)\b", cleaned, re.IGNORECASE)) > 1:
        return PolicyDecision(True, "planner_multi_clause", mode)
    if summary.strip() and len(_extract_key_tokens(cleaned)) == 0:
        return PolicyDecision(True, "planner_summary_without_explicit_entity", mode)
    if recent_history and (
        _FOLLOW_UP_STARTER_RE.search(cleaned) or len(_extract_key_tokens(cleaned)) == 0
    ):
        return PolicyDecision(True, "planner_history_follow_up_risk", mode)

    return PolicyDecision(False, "planner_fast_path_simple_factual", mode)


def evaluate_grader_policy(
    *,
    settings: Settings,
    question: str,
    plan: QueryPlan,
    outcome: PipelineOutcome,
    conversation: ConversationDocument,
    attempts: int,
) -> PolicyDecision:
    """Decide whether evidence grading requires an LLM call or passes deterministic checks."""
    mode = resolve_stage_policy(
        settings, settings.EVIDENCE_GRADER_POLICY, settings.EVIDENCE_GRADING_ENABLED
    )
    if mode == "disabled":
        return PolicyDecision(False, "grader_disabled", mode)
    if mode == "always":
        return PolicyDecision(True, "grader_policy_always", mode)

    if attempts > 0:
        return PolicyDecision(True, "grader_required_after_corrective_retrieval", mode)
    if not scoped(outcome, conversation) or outcome.insufficient_evidence:
        return PolicyDecision(True, "grader_required_unscoped_or_empty", mode)
    ctx = outcome.built_context
    if ctx is None or not ctx.source_map or ctx.total_tokens <= 0:
        return PolicyDecision(True, "grader_required_missing_context", mode)
    if outcome.degraded_reranker or outcome.retrieval_metadata.degraded_flags:
        return PolicyDecision(True, "grader_required_degraded_retrieval", mode)
    if plan.intent != "factual" or plan.strategy != "single":
        return PolicyDecision(True, "grader_required_non_simple_plan", mode)
    if (
        _PRONOUN_OR_DEIXIS_RE.search(question)
        or _COMPARATIVE_RE.search(question)
        or _MULTI_PART_RE.search(question)
        or _BROAD_SUMMARY_RE.search(question)
    ):
        return PolicyDecision(True, "grader_required_complex_question", mode)
    if warnings_for(outcome):
        return PolicyDecision(True, "grader_required_coverage_warnings", mode)
    if has_prompt_injection_signal(question) or has_prompt_injection_signal(ctx.context_text):
        return PolicyDecision(True, "grader_required_prompt_injection_signal", mode)
    if has_conflicting_evidence_signal(outcome):
        return PolicyDecision(True, "grader_required_potential_conflict", mode)

    # Verify deterministic entity/aspect coverage rather than relying on similarity score alone.
    context_lower = ctx.context_text.lower()
    key_tokens = _extract_key_tokens(plan.standalone_query or question)
    if key_tokens:
        if not all(tok in context_lower for tok in key_tokens):
            return PolicyDecision(True, "grader_required_missing_key_entity_token", mode)
    else:
        content_tokens = _extract_content_tokens(plan.standalone_query or question)
        if not content_tokens:
            return PolicyDecision(True, "grader_required_no_content_tokens", mode)
        matched = sum(1 for tok in content_tokens if tok in context_lower)
        if matched / len(content_tokens) < 0.6:
            return PolicyDecision(True, "grader_required_low_lexical_coverage", mode)

    # Confirm every source candidate has valid provenance and completed-document scope.
    if not all(
        isinstance(h, RetrievedCandidate) and h.retrieval_query_ids for h in ctx.source_map.values()
    ):
        return PolicyDecision(True, "grader_required_invalid_provenance", mode)

    return PolicyDecision(False, "grader_fast_path_strong_deterministic_coverage", mode)


def evaluate_verifier_policy(
    *,
    settings: Settings,
    question: str,
    answer: str,
    plan: QueryPlan,
    outcome: PipelineOutcome,
    conversation: ConversationDocument,
    grade: Grade | None,
    attempts: int,
    revisions: int,
) -> PolicyDecision:
    """Decide whether answer verification requires an LLM call or passes deterministic rules."""
    mode = resolve_stage_policy(
        settings, settings.ANSWER_VERIFIER_POLICY, settings.ANSWER_VERIFICATION_ENABLED
    )
    if mode == "disabled":
        return PolicyDecision(False, "verifier_disabled", mode)
    if mode == "always":
        return PolicyDecision(True, "verifier_policy_always", mode)

    ctx = outcome.built_context
    if not answer or ctx is None or not scoped(outcome, conversation):
        return PolicyDecision(True, "verifier_required_invalid_scope_or_empty", mode)
    if revisions > 0:
        return PolicyDecision(True, "verifier_required_after_revision", mode)
    if attempts > 0:
        return PolicyDecision(True, "verifier_required_after_corrective_retrieval", mode)
    if grade is None or grade.decision != "sufficient" or grade.conflict_detected:
        return PolicyDecision(True, "verifier_required_non_sufficient_or_conflict", mode)
    if grade.missing_aspects or grade.scope_excluded:
        return PolicyDecision(True, "verifier_required_missing_aspects_or_excluded", mode)
    if plan.intent != "factual" or plan.strategy != "single":
        return PolicyDecision(True, "verifier_required_non_simple_plan", mode)
    if (
        _PRONOUN_OR_DEIXIS_RE.search(question)
        or _COMPARATIVE_RE.search(question)
        or _MULTI_PART_RE.search(question)
        or _BROAD_SUMMARY_RE.search(question)
    ):
        return PolicyDecision(True, "verifier_required_complex_question", mode)
    if conversation.selected_document_ids:
        return PolicyDecision(True, "verifier_required_selected_document_filter", mode)
    if warnings_for(outcome):
        return PolicyDecision(True, "verifier_required_coverage_warnings", mode)
    if has_prompt_injection_signal(question) or has_prompt_injection_signal(ctx.context_text):
        return PolicyDecision(True, "verifier_required_prompt_injection_signal", mode)
    if PRIVATE.search(answer):
        return PolicyDecision(True, "verifier_required_private_pattern", mode)
    if len(answer) > 600 or "|" in answer:
        return PolicyDecision(True, "verifier_required_complex_or_long_answer", mode)

    canonical, refs = validate_and_extract_citations(answer, ctx.source_map)
    if not refs:
        return PolicyDecision(True, "verifier_required_no_valid_citations", mode)

    # Every sentence/line with prose must carry a valid citation marker.
    segments = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", canonical) if seg.strip()]
    for seg in segments:
        prose_only = re.sub(r"\[\d+\]", "", seg).strip()
        if re.search(r"[a-zA-Z0-9]", prose_only) and not re.search(r"\[\d+\]", seg):
            return PolicyDecision(True, "verifier_required_uncited_claim_segment", mode)

    # Verify deterministic overlap between cited answer tokens and cited source chunks.
    cited_text = " ".join(
        ctx.source_map[ref.citation_id].text.lower()
        for ref in refs
        if ref.citation_id in ctx.source_map
    )
    answer_prose = re.sub(r"\[\d+\]", " ", canonical)
    answer_tokens = _extract_content_tokens(answer_prose)
    if not answer_tokens:
        return PolicyDecision(True, "verifier_required_no_answer_tokens", mode)
    overlap = sum(1 for tok in answer_tokens if tok in cited_text)
    if overlap / len(answer_tokens) < 0.5:
        return PolicyDecision(True, "verifier_required_low_source_overlap", mode)

    return PolicyDecision(False, "verifier_fast_path_deterministic_citations", mode)
