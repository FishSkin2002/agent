"""Derive CompLit diagnostics from timestamped Agent events and saved answers."""

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean, median
from urllib.parse import urlsplit

from .agent import SEARCH_RETRIES_EXHAUSTED
from .llm import JsonObject
from .observability import tool_content_digest
from .tools.arxiv import SEARCH_ARXIV
from .tools.arxiv_fulltext import READ_ARXIV, parse_arxiv_id, version_info
from .tools.google import SEARCH_GOOGLE
from .tools.rag import SEARCH_KNOWLEDGE
from .tools.task_knowledge import RELEASE_KNOWLEDGE, RETAIN_KNOWLEDGE


SETTINGS = ("standard", "implicit", "cumulative", "unmet")
DOMAINS = ("cs", "econ", "eess", "math", "physics", "q-bio", "q-fin", "stat")
SEARCH_TOOLS = {SEARCH_ARXIV, SEARCH_GOOGLE, SEARCH_KNOWLEDGE}
RETRIEVAL_TOOLS = SEARCH_TOOLS | {READ_ARXIV}
CUTOFFS = (1, 3, 5, 10)
BOOTSTRAP_RESAMPLES = 1000


def normalize_arxiv(value: object) -> str:
    if not isinstance(value, str):
        return ""
    identifier = re.sub(r"^arxiv:\s*", "", value.strip().lower())
    try:
        if identifier.startswith(("https://", "http://")):
            url = urlsplit(identifier)
            folder, _, identifier = url.path.lstrip("/").partition("/")
            if url.hostname not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"} or folder not in {
                "abs", "pdf", "html",
            }:
                return ""
        return version_info(parse_arxiv_id(identifier.removesuffix(".pdf")))[0]
    except ValueError:
        return ""


def _paper_id(row: JsonObject) -> str:
    for key in ("arxiv_id", "paper_id", "url"):
        if identifier := normalize_arxiv(row.get(key)):
            return identifier
    return ""


def _paper_ranking(identifiers) -> list[str | None]:
    """Rank distinct identified papers and keep the position of unidentifiable results."""
    ordered = []
    seen = set()
    for value in identifiers:
        identifier = normalize_arxiv(value)
        if not identifier or identifier not in seen:
            ordered.append(identifier or None)
        if identifier:
            seen.add(identifier)
    return ordered


def _rank(target: str, candidates: list) -> int | None:
    return candidates.index(target) + 1 if target in candidates else None


def rank_metrics(rank: int | None) -> JsonObject:
    in_top_ten = rank is not None and rank <= 10
    return {
        **{f"recall_at_{k}": int(rank is not None and rank <= k) for k in CUTOFFS},
        "mrr_at_10": 1 / rank if in_top_ten else 0.0,
        "ndcg_at_10": 1 / math.log2(rank + 1) if in_top_ten else 0.0,
    }


@dataclass
class ToolRun:
    start: JsonObject
    finish: JsonObject | None = None
    events: list[JsonObject] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.start["name"]

    @property
    def result(self) -> JsonObject:
        return self.finish["result"] if self.finish else {}

    @property
    def source(self) -> str:
        if self.name == SEARCH_ARXIV:
            return "arxiv"
        if self.name == SEARCH_GOOGLE:
            return "google"
        collection = self.result.get("collection") or self.arguments.get("collection") or self.arguments.get("level")
        return "rag:" + (collection if collection in ("general", "paper_metadata", "paper_fulltext") else "unknown")

    @property
    def arguments(self) -> JsonObject:
        try:
            value = json.loads(self.start.get("arguments") or "{}")
        except (TypeError, ValueError, RecursionError):
            return {}
        return value if isinstance(value, dict) else {}

    @property
    def failed(self) -> bool:
        return self.finish is None or bool(self.result.get("error")) or self.result.get("status") == "unavailable"

    @property
    def linked_lookup(self) -> bool:
        if self.name != SEARCH_KNOWLEDGE:
            return False
        arguments = self.arguments
        return arguments.get("query") is None and bool(arguments.get("paper_ids"))

    @property
    def returned(self) -> list:
        return _paper_ranking(_paper_id(row) for row in self.result.get("papers", self.result.get("results", [])))

    def matching(self, event: str) -> list[JsonObject]:
        return [item for item in self.events if item["event"] == event]


@dataclass
class ExecutionTrace:
    events: list[JsonObject]
    tools: list[ToolRun] = field(init=False)
    model_calls: list[JsonObject] = field(init=False)
    submitted_tools: set[tuple[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        self.tools = []
        self.model_calls = []
        self.submitted_tools = set()
        active = None
        concurrent: dict[tuple[int, int], ToolRun] = {}
        current_request = None
        for item in self.events:
            kind = item["event"]
            run_id = item.get("tool_run_id")
            if kind == "tool_call":
                tool = ToolRun(item)
                self.tools.append(tool)
                if run_id is None:
                    active = tool
                else:
                    concurrent[item["turn"], run_id] = tool
            elif run_id is not None:
                key = (item["turn"], run_id)
                if kind == "tool_result":
                    concurrent.pop(key).finish = item
                else:
                    concurrent[key].events.append(item)
            elif kind == "tool_result" and active is not None:
                active.finish = item
                active = None
            elif active is not None:
                active.events.append(item)

            if kind == "model_request":
                current_request = {**item, "usage": {}}
                self.model_calls.append(current_request)
            elif kind == "model_usage" and current_request is not None:
                current_request["usage"].update(
                    {key: item[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in item}
                )
            elif kind == "model_request_completed" and current_request and current_request["phase"] == "agent":
                self.submitted_tools.update(
                    (tool["id"], tool["digest"]) for tool in current_request.get("tool_inputs", [])
                )
                current_request = None

    def turn_failure(self, turn: int) -> bool:
        if any(item["event"] == "background_idle_timeout" and item["turn"] == turn and item["retrieval_count"]
               for item in self.events):
            return True
        errors = {}
        for tool in self.tools:
            if tool.start["turn"] == turn and tool.name in RETRIEVAL_TOOLS and tool.start.get("executed", True):
                errors[tool.name] = tool.failed
        return any(errors.values())

    def _was_submitted(self, tool: ToolRun) -> bool:
        if tool.finish is None or "id" not in tool.start:
            return False
        digest = tool_content_digest(json.dumps(tool.result, ensure_ascii=False))
        return (tool.start["id"], digest) in self.submitted_tools

    def retrieval(self, target: str, prediction: str) -> JsonObject:
        calls = Counter(tool.name for tool in self.tools)
        executed = [tool for tool in self.tools if tool.start.get("executed", True)]
        searches = [tool for tool in executed if tool.name in SEARCH_TOOLS and not tool.linked_lookup]
        lookups = [tool for tool in executed if tool.linked_lookup]
        reads = [tool for tool in executed if tool.name == READ_ARXIV]
        reads.extend(tool for tool in lookups if tool.source == "rag:paper_fulltext")
        requests = Counter(item["service"] for item in self.events if item["event"] == "retrieval_request")
        http_requests = Counter(
            item["service"] for item in self.events if item["event"] in {"http_request", "retrieval_request"}
        )
        first_by_source = {}
        candidates = set()
        returned = set()
        exposed = set()
        read_papers = set()
        first_discovery = None
        per_search = []
        reranks = []
        search_timeline = []
        retries = []
        for index, tool in enumerate(searches, start=1):
            source = tool.source
            raw_lists = tool.matching("search_candidates")
            raw_rankings = [_paper_ranking(item["candidates"]) for item in raw_lists]
            returned_list = tool.returned
            for item, raw_ids in zip(raw_lists, raw_rankings, strict=True):
                candidates.update(filter(None, raw_ids))
                if target and target in raw_ids and (first_discovery is None or item["elapsed"] < first_discovery):
                    first_discovery = item["elapsed"]
            candidates.update(filter(None, returned_list))
            returned.update(filter(None, returned_list))
            if self._was_submitted(tool):
                exposed.update(filter(None, returned_list))
            if target and target in returned_list and (first_discovery is None or tool.finish["elapsed"] < first_discovery):
                first_discovery = tool.finish["elapsed"]
            observed_rank = _rank(target, returned_list) if target else None
            if target:
                first_by_source.setdefault(source, rank_metrics(observed_rank))
            searches_issued = tool.matching("search_query")
            ended = tool.finish or next(iter(tool.matching("turn_error")), None)
            if searches_issued:
                search_timeline.append((tool.start["elapsed"], "start", source, False))
            if ended:
                search_timeline.append((ended["elapsed"], "finish", source, tool.failed))
            per_search.append({
                "source": source, "turn": tool.start["turn"], "logical_search_number": index,
                "retrieval_plans": tool.matching("search_plan"), "queries": searches_issued,
                "raw_candidate_rankings": raw_rankings,
                "raw_candidate_counts": [item["raw_count"] for item in raw_lists] or (
                    [len(tool.result.get("papers", tool.result.get("results", [])))] if not tool.failed else []
                ),
                "returned_paper_ids": returned_list, "target_rank": observed_rank,
                "status": "failed" if tool.failed else "ok" if returned_list else "empty",
                "elapsed_seconds": ended["elapsed"] - tool.start["elapsed"] if ended else None,
            })
            rerank_events = tool.matching("rerank")
            if not rerank_events and tool.matching("rerank_setup"):
                rerank_events = [{**tool.matching("rerank_setup")[-1], "status": "search_failed"}]
            for event in rerank_events:
                before, after = event.get("before"), event.get("after")
                pre_rank = _rank(target, _paper_ranking(before)) if before is not None and target else None
                post_rank = _rank(target, _paper_ranking(after)) if after is not None and target else None
                same_pool = before is not None and after is not None and Counter(before) == Counter(after)
                compared = bool(target) and event["method"] == "hyde" and event["status"] == "applied" and same_pool
                pre = rank_metrics(pre_rank) if compared else None
                post = rank_metrics(post_rank) if compared else None
                reranks.append({
                    **event, "logical_search_number": index, "pre_rank": pre_rank, "post_rank": post_rank,
                    "same_candidate_pool": same_pool if after is not None else None,
                    "target_rank_improvement": pre_rank - post_rank if compared and pre_rank and post_rank else None,
                    "pre": pre, "post": post, "change": {key: post[key] - pre[key] for key in pre} if compared else None,
                    "pool_recall_at_20": int(pre_rank is not None)
                    if target and event["method"] == "hyde" and before is not None and len(before) == 20 else None,
                    "eligible_for_drop": bool(target and pre_rank and event["status"] == "applied"),
                    "dropped_from_returned": bool(target and pre_rank and event["status"] == "applied"
                                                  and target not in returned_list),
                })

            retried = (
                any(event["retryable"] for event in tool.matching("search_error"))
                or bool(tool.matching("search_retry") or tool.matching("request_retry"))
            )
            exhausted = (
                tool.result.get("status") == SEARCH_RETRIES_EXHAUSTED
                or bool(tool.matching("request_retries_exhausted"))
            )
            retries.append((retried, not tool.failed and not exhausted, exhausted))

        failed_source = None
        fallback_count = 0
        for _, stage, source, failed in sorted(search_timeline, key=lambda item: item[0]):
            if stage == "start" and failed_source and failed_source != source:
                fallback_count += 1
                failed_source = None
            elif stage == "finish":
                if failed:
                    failed_source = source
                elif failed_source == source:
                    failed_source = None

        network_retries = 0
        for tool in executed:
            after_retry = False
            retry_service = None
            for event in tool.events:
                if event["event"] == "search_retry":
                    after_retry = True
                elif event["event"] == "request_retry":
                    retry_service = event["service"]
                elif event["event"] == "retrieval_request":
                    network_retries += after_retry or retry_service == event["service"]
                    if retry_service == event["service"]:
                        retry_service = None

        target_read_after_recall = False
        target_read_failed_for_network = False
        for tool in lookups:
            if not tool.failed:
                returned.update(filter(None, tool.returned))
                if self._was_submitted(tool):
                    exposed.update(filter(None, tool.returned))

        for tool in reads:
            if not tool.failed and (tool.result.get("fulltext") or tool.result.get("results")):
                identifiers = set(filter(None, tool.returned)) if tool.linked_lookup else {
                    _paper_id(tool.result.get("paper", {})),
                } - {""}
                if identifiers:
                    read_papers.update(identifiers)
                    if self._was_submitted(tool):
                        exposed.update(identifiers)
                    if target in identifiers and first_discovery is not None and tool.start["elapsed"] >= first_discovery:
                        target_read_after_recall = True
            elif target and normalize_arxiv(tool.arguments.get("arxiv_id")) == target:
                target_read_failed_for_network |= any(event["kind"] in {
                    "connection_error", "timeout", "http_error", "rate_limit", "quota", "service_busy",
                } for event in tool.matching("service_error"))

        search_errors = [item for item in self.events if item["event"] in {"search_error", "tool_error", "service_error"}]
        # Fold repeated transport attempts in a turn before counting later turns.
        queries_seen = {}
        repeated = 0
        issued = 0
        for turn, source, query in dict.fromkeys(
            (item["turn"], item["source"], " ".join(item["query"].split()).casefold())
            for item in self.events if item["event"] == "search_query"
        ):
            issued += 1
            repeated += (source, query) in queries_seen and queries_seen[(source, query)] < turn
            queries_seen.setdefault((source, query), turn)

        failures = Counter(tool.name for tool in executed if tool.name in RETRIEVAL_TOOLS and tool.failed)
        target_recalled = target in candidates if target else None
        target_exposed = target in exposed if target else None
        search_times = [item["elapsed_seconds"] for item in per_search]
        return {
            "tool_calls": dict(calls),
            "logical_tool_calls": sum(calls.values()),
            "logical_retrieval_calls": sum(tool.name in RETRIEVAL_TOOLS for tool in executed),
            "search_calls": len(searches), "paper_read_calls": len(reads),
            "network_requests": sum(requests.values()), "requests_by_service": dict(requests),
            "http_requests": sum(http_requests.values()), "http_requests_by_service": dict(http_requests),
            "network_retries": network_retries,
            "search_retries": sum(len(tool.matching("search_retry")) for tool in searches),
            "tool_retries": sum(item["event"] == "search_retry" for item in self.events),
            "request_retries": sum(item["event"] == "request_retry" for item in self.events),
            "request_retries_exhausted": sum(item["event"] == "request_retries_exhausted" for item in self.events),
            "retry_triggered_calls": sum(triggered for triggered, _, _ in retries),
            "retry_recovered_calls": sum(triggered and success for triggered, success, _ in retries),
            "retries_exhausted": sum(exhausted for _, _, exhausted in retries),
            "retryable_search_calls": len(searches),
            "non_retryable_errors": sum(
                event.get("retryable") is False or event["event"] == "tool_error"
                for event in search_errors
            ),
            "errors_by_kind": dict(Counter(event["kind"] for event in search_errors)),
            "empty_searches": sum(item["status"] == "empty" for item in per_search),
            "retrieval_errors": dict(failures),
            "tool_disables": sum(item["event"] == "tool_disabled" for item in self.events),
            "cross_source_fallbacks": fallback_count,
            "retry_wait_seconds": sum(item["seconds"] for item in self.events if item["event"] == "retry_wait"),
            "search_seconds": sum(search_times) if None not in search_times else None,
            "reference_recalled": target_recalled, "final_reference_hit": target == prediction if target else None,
            "target_exposed": target_exposed,
            "target_read": target in read_papers if target else None,
            "target_read_after_recall": target_read_after_recall if target else None,
            "target_discovery_calls": sum(tool.start["elapsed"] <= first_discovery for tool in searches)
            if first_discovery is not None else None,
            "target_discovery_seconds": first_discovery,
            "unique_candidates": len(candidates) if target else None,
            "candidate_ids": sorted(candidates), "returned_ids": sorted(returned),
            "exposed_ids": sorted(exposed), "read_ids": sorted(read_papers),
            "unsupported_answer": prediction not in returned and prediction not in read_papers if prediction else None,
            "rankings_by_source": first_by_source,
            "first_search_ranking": rank_metrics(per_search[0]["target_rank"] if per_search else None) if target else None,
            "searches": per_search, "reranks": reranks,
            "hyde_recall_stages": [event["status"] for event in self.events if event["event"] == "hyde_recall"],
            "issued_queries": issued, "repeated_cross_turn_queries": repeated,
            "target_evidence_unavailable": bool(target) and any(
                item["event"] == "paper_evidence_unavailable" and normalize_arxiv(item["identifier"]) == target
                for item in self.events
            ),
            "target_read_failed_for_network": target_read_failed_for_network,
            "knowledge_retains": sum(tool.name == RETAIN_KNOWLEDGE and tool.result.get("status") in
                                     {"retained", "already_retained"}
                                     for tool in self.tools),
            "knowledge_created": sum(tool.name == RETAIN_KNOWLEDGE and tool.result.get("status") == "retained"
                                     for tool in self.tools),
            "knowledge_releases": sum(tool.name == RELEASE_KNOWLEDGE and tool.result.get("status") == "released"
                                      for tool in self.tools),
        }

    def context(self) -> JsonObject:
        attempts = []
        overflow_count = episodes = recovered = continuations = 0
        pending_turn = None
        for item in self.events:
            kind = item["event"]
            if kind == "compression_started":
                limit = item["limit"]
                attempts.append({**item, "occupancy_before": item["tokens_before"] / limit if limit else None})
            elif kind == "compression_applied":
                attempts[-1].update({key: item[key] for key in (
                    "tokens_after", "history_reduced", "current_reduced", "tool_results_compressed",
                    "summary_refinements", "protected_turns_before", "protected_turns_after",
                ) if key in item})
                before, after = attempts[-1]["tokens_before"], item["tokens_after"]
                limit = attempts[-1]["limit"]
                attempts[-1].update(
                    compression_ratio=after / before if before else None,
                    token_reduction_rate=1 - after / before if before else None,
                    occupancy_after=after / limit if limit else None,
                )
            elif kind == "compression_finished":
                attempts[-1]["seconds"] = item["elapsed"] - attempts[-1]["elapsed"]
            elif kind == "context_overflow":
                overflow_count += 1
                if pending_turn != item["turn"]:
                    episodes += 1
                    pending_turn = item["turn"]
            elif kind == "model_request_completed" and pending_turn == item["turn"]:
                recovered += 1
                continuations += bool(item.get("continued"))
                pending_turn = None
        return {
            "compression_triggered": bool(attempts), "compression_attempts": len(attempts),
            "compression_count": sum("tokens_after" in item for item in attempts),
            "history_compressions": sum(bool(item.get("history_reduced")) for item in attempts),
            "current_compressions": sum(bool(item.get("current_reduced")) for item in attempts),
            "tool_results_compressed": sum(item.get("tool_results_compressed", 0) for item in attempts),
            "summary_refinements": sum(item.get("summary_refinements", 0) for item in attempts),
            "compression_seconds": sum(item.get("seconds", 0) for item in attempts),
            "compressions": attempts, "overflow_count": overflow_count,
            "overflow_episodes": episodes, "overflow_recovered": recovered, "continuation_recoveries": continuations,
        }

    def model(self) -> JsonObject:
        totals = {}
        for phase in ("agent", "compression"):
            usage = [item["usage"] for item in self.model_calls if item["phase"] == phase]
            result = {"calls": len(usage), "calls_with_usage": sum(bool(record) for record in usage)}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                observed = [record[key] for record in usage if key in record]
                result[key] = sum(observed) if len(observed) == len(usage) else None
                result[key + "_observed_calls"] = len(observed)
            totals[phase] = result
        return totals


def failure_stage(row: JsonObject) -> str | None:
    if row["correct"]:
        return None
    failure = row["failure_type"]
    if failure == "context_limit":
        return "context_overflow"
    if failure == "tool_failure":
        return "network_or_tool_failure"
    if failure == "model_failure":
        return "model_execution_failure"
    if failure == "model_refusal" or row.get("answered_with_abstention"):
        return "incorrect_abstention"
    if failure in {"invalid_answer", "missing_arxiv_id"}:
        return "answer_format"
    if failure == "unsuitable_paper":
        return "unmet_recommendation"
    if failure != "wrong_paper":
        return "unknown"

    retrieval = row["retrieval"]
    if retrieval["target_read_failed_for_network"] and not retrieval["target_read"]:
        return "network_or_tool_failure"
    if retrieval["target_evidence_unavailable"] and not retrieval["target_read"]:
        return "evidence_unavailable"
    if retrieval["target_exposed"]:
        return "selection_error"
    if any(event["dropped_from_returned"] for event in retrieval["reranks"]) and (
        "arxiv_id" in (row["gold"] or {}) and row["gold"]["arxiv_id"] not in retrieval["returned_ids"]
    ):
        return "rerank_drop"
    if not retrieval["reference_recalled"] and any(search["status"] != "failed" for search in retrieval["searches"]):
        return "retrieval_miss"
    return "unknown"


def _rate(numerator: int, denominator: int) -> JsonObject:
    return {"value": numerator / denominator if denominator else None, "numerator": numerator, "n": denominator}


def _interval(estimates: list[float]) -> list[float]:
    estimates.sort()
    return [estimates[math.ceil(p * len(estimates)) - 1] for p in (0.025, 0.975)]


def _average(values: list, seed: int | None = None) -> JsonObject:
    total = sum(values)
    result = {"value": total / len(values) if values else None, "numerator": total, "n": len(values)}
    if seed is not None:
        interval = None
        if values:
            if min(values) == max(values):
                interval = [values[0], values[0]]
            else:
                rng = random.Random(seed)
                size = len(values)
                interval = _interval([sum(rng.choices(values, k=size)) / size for _ in range(BOOTSTRAP_RESAMPLES)])
        result["ci95"] = interval
    return result


def _macro_accuracy(rows: list[JsonObject], seed: int) -> JsonObject:
    subsets = [[row["correct"] for row in rows if row["setting"] == setting] for setting in SETTINGS]
    if not all(subsets):
        return {"value": None, "n": sum(bool(subset) for subset in subsets), "ci95": None}
    rng = random.Random(seed)
    estimates = [
        mean(sum(rng.choices(subset, k=len(subset))) / len(subset) for subset in subsets)
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    return {"value": mean(mean(subset) for subset in subsets), "n": len(subsets), "ci95": _interval(estimates)}


def _distribution(values) -> JsonObject:
    ordered = sorted(value for value in values if value is not None)
    return {
        "n": len(ordered), "total": sum(ordered) if ordered else None,
        "mean": mean(ordered) if ordered else None, "median": median(ordered) if ordered else None,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def _ranking_summary(ranks: list[JsonObject], seed: int, *, intervals: bool = True) -> JsonObject:
    return {
        key: _average([row[key] for row in ranks], seed if intervals and key.startswith("recall") else None)
        for key in rank_metrics(None)
    }


def _paired(rows: list[JsonObject], seed: int) -> JsonObject:
    implicit = {row["id"].removeprefix("implicit-"): row for row in rows if row["setting"] == "implicit"}
    pairs = [
        (other["correct"], row["correct"]) for row in rows if row["setting"] == "cumulative"
        and (other := implicit.get(row["id"].removeprefix("cumulative-")))
        and other["gold"]["arxiv_id"] == row["gold"]["arxiv_id"] and other["domain"] == row["domain"]
    ]
    return {
        "n": len(pairs),
        "implicit_accuracy": _average([left for left, _ in pairs], seed),
        "cumulative_accuracy": _average([right for _, right in pairs], seed),
        "accuracy_gap": _average([int(right) - int(left) for left, right in pairs], seed),
        "correct_to_incorrect_rate": _rate(sum(left and not right for left, right in pairs), len(pairs)),
        "incorrect_to_correct_rate": _rate(sum(not left and right for left, right in pairs), len(pairs)),
    }


def _summarize_group(rows: list[JsonObject], planned: int, seed: int) -> JsonObject:
    unmet = [row for row in rows if row["setting"] == "unmet"]
    cumulative = [row for row in rows if row["setting"] == "cumulative"]
    answerable = [row["retrieval"] for row in rows if row["answerable"]]
    retrieval = [row["retrieval"] for row in rows]
    context = [row["context"] for row in rows]
    recovered = [row for row in rows if row["context"]["overflow_recovered"]]
    recalled = [item for item in answerable if item["reference_recalled"]]
    exposed = [row for row in rows if row["answerable"] and row["retrieval"]["target_exposed"]]
    supported = [item for item in retrieval if item["unsupported_answer"] is not None]
    reranks = [item for trace in retrieval for item in trace["reranks"]]
    hyde = [item for item in reranks if item["method"] == "hyde"]
    comparable = [item for item in hyde if item["pre"] is not None]
    pools_of_20 = [item["pool_recall_at_20"] for item in hyde if item["pool_recall_at_20"] is not None]
    drop_cases = [item for item in reranks if item["eligible_for_drop"]]
    compressions = [item for sample in context for item in sample["compressions"]]
    applied = [item for item in compressions if "tokens_after" in item]

    def retrieval_total(key: str) -> int:
        return sum(row[key] for row in retrieval)

    def context_total(key: str) -> int:
        return sum(row[key] for row in context)

    ranking_sources = sorted({source for item in answerable for source in item["rankings_by_source"]})
    errors = Counter()
    services = Counter()
    for item in retrieval:
        errors.update(item["errors_by_kind"])
        services.update(item["http_requests_by_service"])
    turn_numbers = sorted({index for row in cumulative for index in range(1, len(row["turns"]) + 1)})

    usage = {}
    for phase in ("agent", "compression"):
        usage[phase] = {key: _distribution(row["model"][phase][key] for row in rows) for key in (
            "calls", "prompt_tokens", "completion_tokens", "total_tokens",
        )}
        usage[phase]["calls_with_usage"] = sum(row["model"][phase]["calls_with_usage"] for row in rows)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[phase][key]["calls_observed"] = sum(row["model"][phase][key + "_observed_calls"] for row in rows)

    combined_usage = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [(row["model"]["agent"][key], row["model"]["compression"][key]) for row in rows]
        combined_usage[key] = _distribution(
            normal + compression if normal is not None and compression is not None else None
            for normal, compression in values
        )

    return {
        "samples": {"planned": planned, "completed": len(rows), "pending": planned - len(rows)},
        "accuracy": _average([row["correct"] for row in rows], seed),
        "macro_accuracy": _macro_accuracy(rows, seed),
        "strict_abstention_accuracy": _average([row["strict_abstention"] for row in unmet], seed),
        "invalid_answer_rate": _rate(sum(not row["valid_answer"] for row in rows), len(rows)),
        "execution_failure_rate": _rate(sum(row["execution_failed"] for row in rows), len(rows)),
        "failure_stages": dict(Counter(row["failure_stage"] for row in rows if row["failure_stage"])),
        "unmet_outcomes": dict(Counter(row["unmet_outcome"] for row in unmet)),
        "retrieval": {
            "first_search": _ranking_summary(
                [item["first_search_ranking"] for item in answerable if item["first_search_ranking"] is not None], seed,
            ),
            "first_by_source": {
                source: _ranking_summary(
                    [item["rankings_by_source"][source] for item in answerable if source in item["rankings_by_source"]],
                    seed,
                ) for source in ranking_sources
            },
            "candidate_recall": _average([item["reference_recalled"] for item in answerable], seed),
            "unique_candidates": _distribution(item["unique_candidates"] for item in answerable),
            "target_discovery_calls": _distribution(item["target_discovery_calls"] for item in recalled),
            "target_discovery_seconds": _distribution(item["target_discovery_seconds"] for item in recalled),
        },
        "hyde": {
            "statuses": dict(Counter(item["status"] for item in hyde)),
            "enabled_samples": sum(item["hyde_enabled"] for item in retrieval),
            "rag_recall_statuses": dict(Counter(stage for item in retrieval for stage in item["hyde_recall_stages"])),
            "pre": _ranking_summary([item["pre"] for item in comparable], seed),
            "post": _ranking_summary([item["post"] for item in comparable], seed),
            "change": _ranking_summary([item["change"] for item in comparable], seed, intervals=False),
            "target_rank_improvement": _distribution(item["target_rank_improvement"] for item in comparable),
            "pool_recall_at_20": _average(pools_of_20, seed),
        },
        "decision": {
            "selection_accuracy": _rate(sum(row["correct"] for row in exposed), len(exposed)),
            "selection_error_rate": _rate(sum(row["failure_type"] == "wrong_paper" for row in exposed), len(exposed)),
            "target_read_rate": _rate(sum(item["target_read_after_recall"] for item in recalled), len(recalled)),
            "retrieval_miss_rate": _rate(len(answerable) - len(recalled), len(answerable)),
            "rerank_drop_rate": _rate(sum(item["dropped_from_returned"] for item in drop_cases), len(drop_cases)),
            "unsupported_answer_rate": _rate(sum(item["unsupported_answer"] for item in supported), len(supported)),
        },
        "cumulative": {
            "final_turn_accuracy": _average([row["correct"] for row in cumulative], seed),
            "per_turn_target_hit": {
                str(index): _average([row["turns"][index - 1]["target_hit"] for row in cumulative
                                      if len(row["turns"]) >= index])
                for index in turn_numbers
            },
            "cross_turn_candidate_recall": _average([row["retrieval"]["reference_recalled"] for row in cumulative], seed),
            "repeated_search_rate": _rate(
                sum(row["retrieval"]["repeated_cross_turn_queries"] for row in cumulative),
                sum(row["retrieval"]["issued_queries"] for row in cumulative),
            ),
            "retained_knowledge_count": _distribution(turn["retained_knowledge_count"] for row in cumulative
                                                      for turn in row["turns"]),
            "knowledge_retain_count": sum(row["retrieval"]["knowledge_retains"] for row in cumulative),
            "knowledge_created_count": sum(row["retrieval"]["knowledge_created"] for row in cumulative),
            "knowledge_release_count": sum(row["retrieval"]["knowledge_releases"] for row in cumulative),
            "paired_implicit_vs_cumulative": _paired(rows, seed),
        },
        "context": {
            "compression_trigger_rate": _rate(sum(row["compression_triggered"] for row in context), len(context)),
            **{key: context_total(key) for key in (
                "compression_attempts", "compression_count", "history_compressions", "current_compressions",
                "tool_results_compressed", "summary_refinements", "overflow_count", "overflow_episodes",
                "continuation_recoveries", "overflow_recovered",
            )},
            **{key: _distribution(item.get(key) for item in applied) for key in (
                "tokens_after", "compression_ratio", "token_reduction_rate",
                "occupancy_after", "protected_turns_before", "protected_turns_after",
            )},
            "tokens_before": _distribution(item["tokens_before"] for item in compressions),
            "occupancy_before": _distribution(item["occupancy_before"] for item in compressions),
            "compression_latency": _distribution(item.get("seconds") for item in compressions),
            "context_recovery_rate": _rate(context_total("overflow_recovered"), context_total("overflow_episodes")),
            "post_recovery_task_accuracy": _average([row["correct"] for row in recovered], seed),
            "compression_tokens": _distribution(row["model"]["compression"]["total_tokens"] for row in rows
                                                 if row["context"]["compression_triggered"]),
        },
        "network": {
            **{key: retrieval_total(key) for key in (
                "logical_tool_calls", "http_requests", "network_requests", "network_retries", "search_retries",
                "tool_retries", "request_retries", "request_retries_exhausted",
                "non_retryable_errors", "empty_searches", "tool_disables", "cross_source_fallbacks",
            )},
            "retry_trigger_rate": _rate(retrieval_total("retry_triggered_calls"), retrieval_total("retryable_search_calls")),
            "retry_recovery_rate": _rate(retrieval_total("retry_recovered_calls"), retrieval_total("retry_triggered_calls")),
            "retry_exhaustion_rate": _rate(retrieval_total("retries_exhausted"), retrieval_total("retryable_search_calls")),
            "errors_by_kind": dict(errors),
            "http_requests_by_service": dict(services),
            "retry_wait_seconds": retrieval_total("retry_wait_seconds"),
        },
        "resources": {
            "usage_by_phase": usage, "actual_usage": combined_usage,
            "token_budget_checks": {
                source: _distribution(count for row in rows for count in row["token_budget_checks"][source])
                for source in ("tokenizer", "estimate")
            },
            "model_calls": _distribution(row["model"]["agent"]["calls"] + row["model"]["compression"]["calls"] for row in rows),
            "search_calls": _distribution(item["search_calls"] for item in retrieval),
            "paper_read_calls": _distribution(item["paper_read_calls"] for item in retrieval),
            "end_to_end_seconds": _distribution(row["elapsed_seconds"] for row in rows),
            "search_seconds": _distribution(item["search_seconds"] for item in retrieval),
            "compression_seconds": _distribution(item["compression_seconds"] for item in context
                                                  if item["compression_triggered"]),
            "retry_wait_seconds": _distribution(item["retry_wait_seconds"] for item in retrieval
                                                 if item["tool_retries"] or item["request_retries"]),
        },
    }


def summarize_metrics(rows: list[JsonObject], planned: list, seed: int) -> JsonObject:
    overall = _summarize_group(rows, len(planned), seed)
    by_setting = {
        setting: _summarize_group([row for row in rows if row["setting"] == setting],
                                  sum(sample.setting == setting for sample in planned), seed)
        for setting in SETTINGS
    }
    by_domain = {
        domain: _summarize_group([row for row in rows if row["domain"] == domain],
                                 sum(sample.domain == domain for sample in planned), seed)
        for domain in DOMAINS
    }
    return {
        "bootstrap": {"seed": seed, "resamples": BOOTSTRAP_RESAMPLES, "confidence": 0.95},
        "overall": overall, "by_setting": by_setting, "by_domain": by_domain,
    }
