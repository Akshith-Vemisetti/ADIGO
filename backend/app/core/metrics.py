"""Lightweight, cardinality-safe Prometheus text-format metrics for ADIGO Phase 7."""

import threading
from collections import defaultdict

_LOCK = threading.Lock()

# Strict allowlists for bounded metric cardinality. Never put user_id, collection_id,
# conversation_id, query text, filenames, or secrets in any metric label.
_ALLOWED_PROVIDERS = frozenset({"groq", "gemini", "unknown"})
_ALLOWED_OPERATIONS = frozenset({"plan", "grade", "generate", "verify", "memory", "complete"})
_ALLOWED_RESULTS = frozenset(
    {
        "ok",
        "rate_limited",
        "timeout",
        "auth_failed",
        "malformed",
        "unavailable",
        "cancelled",
        "budget_exceeded",
    }
)
_ALLOWED_CACHE_OUTCOMES = frozenset({"hit", "miss", "bypass", "error", "invalidated"})
_ALLOWED_RATE_DECISIONS = frozenset({"allowed", "denied", "fail_open", "fail_closed"})

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
_CANDIDATE_BUCKETS = (0, 1, 3, 5, 10, 15, 20, 30, 50)


def _norm(value: str, allowed: frozenset[str], default: str = "other") -> str:
    return value if value in allowed else default


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    pairs = ",".join(f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items()))
    return f"{{{pairs}}}"


class _MetricsRegistry:
    def __init__(self) -> None:
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]],
            dict[str, object],
        ] = {}
        self._help: dict[str, tuple[str, str]] = {}

    def _register_meta(self, name: str, kind: str, help_text: str) -> None:
        if name not in self._help:
            self._help[name] = (kind, help_text)

    def inc(
        self, name: str, help_text: str, labels: dict[str, str] | None = None, amount: float = 1.0
    ) -> None:
        key_labels = tuple(sorted((labels or {}).items()))
        with _LOCK:
            self._register_meta(name, "counter", help_text)
            self._counters[(name, key_labels)] += amount

    def set_gauge(
        self, name: str, help_text: str, value: float, labels: dict[str, str] | None = None
    ) -> None:
        key_labels = tuple(sorted((labels or {}).items()))
        with _LOCK:
            self._register_meta(name, "gauge", help_text)
            self._gauges[(name, key_labels)] = value

    def observe(
        self,
        name: str,
        help_text: str,
        value: float,
        *,
        labels: dict[str, str] | None = None,
        buckets: tuple[float | int, ...] = _LATENCY_BUCKETS,
    ) -> None:
        key_labels = tuple(sorted((labels or {}).items()))
        with _LOCK:
            self._register_meta(name, "histogram", help_text)
            entry = self._histograms.get((name, key_labels))
            if entry is None:
                entry = {
                    "buckets": buckets,
                    "counts": [0 for _ in buckets],
                    "sum": 0.0,
                    "count": 0,
                }
                self._histograms[(name, key_labels)] = entry
            counts: list[int] = entry["counts"]  # type: ignore[assignment]
            for idx, bound in enumerate(buckets):
                if value <= bound:
                    counts[idx] += 1
            entry["sum"] = float(entry["sum"]) + float(value)  # type: ignore[arg-type]
            entry["count"] = int(entry["count"]) + 1  # type: ignore[call-overload]

    def reset(self) -> None:
        with _LOCK:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with _LOCK:
            emitted_headers: set[str] = set()
            for (name, key_labels), val in sorted(self._counters.items()):
                if name not in emitted_headers:
                    kind, help_text = self._help[name]
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} {kind}")
                    emitted_headers.add(name)
                lbl = _format_labels(dict(key_labels))
                lines.append(f"{name}{lbl} {val}")

            for (name, key_labels), val in sorted(self._gauges.items()):
                if name not in emitted_headers:
                    kind, help_text = self._help[name]
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} {kind}")
                    emitted_headers.add(name)
                lbl = _format_labels(dict(key_labels))
                lines.append(f"{name}{lbl} {val}")

            for (name, key_labels), entry in sorted(self._histograms.items()):
                if name not in emitted_headers:
                    kind, help_text = self._help[name]
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} {kind}")
                    emitted_headers.add(name)
                base_labels = dict(key_labels)
                buckets: tuple[float | int, ...] = entry["buckets"]  # type: ignore[assignment]
                counts: list[int] = entry["counts"]  # type: ignore[assignment]
                for bound, count in zip(buckets, counts, strict=True):
                    lbl = _format_labels({**base_labels, "le": str(bound)})
                    lines.append(f"{name}_bucket{lbl} {count}")
                inf_lbl = _format_labels({**base_labels, "le": "+Inf"})
                lines.append(f"{name}_bucket{inf_lbl} {entry['count']}")
                base_lbl = _format_labels(base_labels)
                lines.append(f"{name}_sum{base_lbl} {entry['sum']:.6f}")
                lines.append(f"{name}_count{base_lbl} {entry['count']}")
        return "\n".join(lines) + ("\n" if lines else "")


registry = _MetricsRegistry()


def record_http_request(method: str, route: str, status_code: int, duration_seconds: float) -> None:
    safe_method = (
        method
        if method in {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}
        else "OTHER"
    )
    safe_route = route[:80] if route.startswith("/") else "/other"
    safe_status = str(status_code) if 100 <= status_code <= 599 else "500"
    registry.inc(
        "adigo_http_requests_total",
        "Total HTTP requests processed by ADIGO API.",
        {"method": safe_method, "route": safe_route, "status_code": safe_status},
    )
    registry.observe(
        "adigo_http_request_duration_seconds",
        "HTTP request latency in seconds.",
        duration_seconds,
        labels={"method": safe_method, "route": safe_route},
    )


def record_chat_turn(provider: str, final_decision: str) -> None:
    safe_decision = (
        final_decision
        if final_decision
        in {"supported", "partial", "insufficient", "conversation", "error", "cancelled"}
        else "other"
    )
    registry.inc(
        "adigo_chat_turns_total",
        "Total chat turns completed by final decision.",
        {"provider": _norm(provider, _ALLOWED_PROVIDERS), "final_decision": safe_decision},
    )


def record_provider_call(provider: str, operation: str, result: str) -> None:
    registry.inc(
        "adigo_provider_calls_total",
        "Total LLM provider calls by provider, operation, and result.",
        {
            "provider": _norm(provider, _ALLOWED_PROVIDERS),
            "operation": _norm(operation, _ALLOWED_OPERATIONS),
            "result": _norm(result, _ALLOWED_RESULTS),
        },
    )


def record_provider_error(provider: str, error_code: str) -> None:
    safe_code = (
        error_code
        if error_code.startswith("PROVIDER_") or error_code == "DAILY_QUOTA_EXCEEDED"
        else "PROVIDER_OTHER"
    )
    registry.inc(
        "adigo_provider_errors_total",
        "Total LLM provider errors by provider and normalized error code.",
        {"provider": _norm(provider, _ALLOWED_PROVIDERS), "error_code": safe_code},
    )


def record_retrieval_cache(outcome: str) -> None:
    registry.inc(
        "adigo_retrieval_cache_total",
        "Redis retrieval cache outcomes.",
        {"outcome": _norm(outcome, _ALLOWED_CACHE_OUTCOMES)},
    )


def record_retrieval_metrics(
    *, duration_seconds: float, cache_status: str, dense_count: int, sparse_count: int
) -> None:
    registry.observe(
        "adigo_retrieval_duration_seconds",
        "Hybrid retrieval latency in seconds.",
        duration_seconds,
        labels={"cache_status": _norm(cache_status, _ALLOWED_CACHE_OUTCOMES)},
    )
    registry.observe(
        "adigo_retrieval_candidates",
        "Candidate counts returned by dense and sparse retrievers.",
        dense_count,
        labels={"stage": "dense"},
        buckets=_CANDIDATE_BUCKETS,
    )
    registry.observe(
        "adigo_retrieval_candidates",
        "Candidate counts returned by dense and sparse retrievers.",
        sparse_count,
        labels={"stage": "sparse"},
        buckets=_CANDIDATE_BUCKETS,
    )


def record_workflow_node_duration(stage: str, duration_seconds: float) -> None:
    allowed_stages = frozenset(
        {
            "loading_memory",
            "planning",
            "search",
            "grading_evidence",
            "refining_search",
            "building_context",
            "generating_answer",
            "verifying_answer",
            "revising_answer",
            "abstain",
            "finish",
        }
    )
    registry.observe(
        "adigo_langgraph_node_duration_seconds",
        "LangGraph node latency in seconds.",
        duration_seconds,
        labels={"stage": _norm(stage, allowed_stages)},
    )


def record_corrective_retrieval(outcome: str) -> None:
    registry.inc(
        "adigo_corrective_retrieval_total",
        "Corrective retrieval attempts by outcome.",
        {
            "outcome": outcome
            if outcome in {"triggered", "succeeded", "partial", "insufficient"}
            else "other"
        },
    )


def record_abstention(reason: str) -> None:
    registry.inc(
        "adigo_abstentions_total",
        "Total grounded abstentions by category.",
        {
            "reason": reason
            if reason in {"insufficient_evidence", "private_or_unsafe", "scope_changed", "degraded"}
            else "other"
        },
    )


def record_answer_revision(outcome: str) -> None:
    registry.inc(
        "adigo_answer_revisions_total",
        "Total answer revision attempts by outcome.",
        {"outcome": outcome if outcome in {"triggered", "valid", "failed"} else "other"},
    )


def record_citation_validation_failure() -> None:
    registry.inc(
        "adigo_citation_validation_failures_total",
        "Total deterministic citation validation failures.",
    )


def record_ingestion_job(status: str) -> None:
    registry.inc(
        "adigo_ingestion_jobs_total",
        "Document ingestion outcomes.",
        {"status": status if status in {"queued", "completed", "failed"} else "other"},
    )


def set_worker_jobs_active(count: int) -> None:
    registry.set_gauge(
        "adigo_worker_jobs_active",
        "Currently active ingestion worker jobs in this process.",
        float(max(0, count)),
    )


def record_rate_limit(scope: str, decision: str) -> None:
    registry.inc(
        "adigo_rate_limit_decisions_total",
        "Rate-limit and quota check outcomes.",
        {"scope": scope[:32], "decision": _norm(decision, _ALLOWED_RATE_DECISIONS)},
    )
