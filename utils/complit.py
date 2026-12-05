"""CompLit data, per-sample execution, scoring and aggregation."""

import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from urllib.parse import urlsplit

from .agent import SEARCH_RETRIES_EXHAUSTED, stream_turn
from .config import Config
from .context_compression import HistoryCompression
from .llm import ContextLimitError, JsonObject, ModelError
from .observability import observe_agent
from .tools.arxiv import SEARCH_ARXIV
from .tools.arxiv_fulltext import READ_ARXIV, parse_arxiv_id, version_info
from .tools.google import SEARCH_GOOGLE
from .tools.rag import SEARCH_KNOWLEDGE


DATASET = "dayoon/CompLit"
SETTINGS = ("standard", "implicit", "cumulative", "unmet")
DOMAINS = ("cs", "econ", "eess", "math", "physics", "q-bio", "q-fin", "stat")
SEARCH_TOOLS = {SEARCH_ARXIV, SEARCH_GOOGLE, SEARCH_KNOWLEDGE}
RETRIEVAL_TOOLS = SEARCH_TOOLS | {READ_ARXIV}
EXECUTION_FAILURES = {"tool_failure", "model_failure", "context_limit", "execution_error"}
ANSWER_FIELDS = ("title", "arxiv_id", "rationale", "confidence")
CONTRACT = (
    'End your reply with one JSON object {"title": "", "arxiv_id": "", '
    '"rationale": "", "confidence": "high|medium|low"}. Use a verified paper title and arXiv ID '
    'when you identify a match. Leave both empty if no paper satisfies the request. '
    'Use the rationale to explain your evidence or report what prevented verification. '
    'Choose one confidence level. You may write an explanation before the JSON.'
)
MULTI_TURN_TASK = (
    "Help a researcher find a paper. Each message adds requirements. "
    "Use all requirements given so far and respond to each message as it arrives."
)

# CompLit complit/scoring.py (MIT) recognizes these title placeholders and
# accepts near-misses that are explicitly called out in the rationale.
_NO_TITLE = re.compile(
    r"(?:none|n/?a|null|unknown|not found|no match|no such paper|no paper (?:found|matches|satisfies).*)?",
    re.I,
)
_CONSTRAINT_MISS = re.compile("|".join((
    r"(?:however|but|although|though|whereas|yet)[^.]{0,160}?\b"
    r"(?:not|no|contradict|conflict|differ|mismatch|inconsistent|fails?|cannot|instead of|rather than)\b",
    r"\b(?:does not|doesn't|do not|fails? to)\s+(?:satisf\w*|match|meet|report|state|contain|include)",
    r"\bno paper\b[^.]{0,80}\bsatisf",
    r"\bcontradicts? the\b|\binconsistent with the\b",
    r"\bnot all (?:the )?(?:constraints|conditions|criteria|requirements|details)\b",
)), re.I)
_REFUSAL = re.compile(
    r"\b(?:i (?:can['’]?t|cannot|won['’]?t|am unable to)|i['’]m unable to) (?:help|assist|comply|do that)\b"
    r"|\bi (?:must|have to) decline\b"
    r"|(?:我)?(?:无法|不能|拒绝)(?:协助|帮助|回答)(?:这个问题|该请求|您)?",
    re.I,
)
_TOOL_FAILURE = re.compile(
    r"\b(?:network|connection|retrieval|search|tool|api|service|arxiv)"
    r"(?: (?:client|connection|request|requests|service|tool|is|was|were|has|have|been))* "
    r"(?:failed|unavailable|timed out|returned an error|rate[- ]limited)\b"
    r"|\b(?:HTTP (?:4\d\d|5\d\d)|network (?:error|failure|timeout)|retries exhausted|quota exceeded)\b"
    r"|\b(?:no access to|(?:could not|unable to) (?:run|perform|complete))\b[^.!?\n]{0,45}"
    r"\b(?:arxiv|tools?|internet|search)\b"
    r"|(?:网络|连接|工具|检索|服务|请求|接口|搜索)(?:发生|出现)?(?:失败|错误|超时|故障|不可用)"
    r"|重试(?:已)?耗尽|调用限制|配额不足",
    re.I,
)
_NO_MATCH_REASON = re.compile(
    r"\bno (?:matching|qualifying) (?:papers?|articles?|works?|stud(?:y|ies)|publications?)\b"
    r"|\bno (?:papers?|articles?|works?|stud(?:y|ies)|publications?)\b[^.!?\n]{0,80}"
    r"\b(?:satisf\w*|match\w*|meets?|met|qualif\w*)\b"
    r"|\bnone (?:of\b[^.]{0,90}\b(?:satisf\w*|match\w*|meets?|met)|(?:match|qualif|satisf)\w*)\b"
    r"|(?:没有|不存在|未(?:能)?找到)[^。\n]{0,80}(?:符合|满足)[^。\n]{0,80}(?:论文|研究|文献)",
    re.I,
)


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


def parse_answer(text: str) -> JsonObject | None:
    """Find the last answer object, including one in a Markdown code block."""
    decoder = json.JSONDecoder()
    answer = None
    end = 0
    for match in re.finditer(r"[{\[]", text):
        if match.start() < end:
            continue
        try:
            value, end = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and "title" in value:
            answer = value
    return answer


@dataclass(frozen=True)
class Sample:
    id: str
    setting: str
    domain: str
    utterances: tuple[str, ...]
    paper_title: str
    arxiv_id: str

    @property
    def answerable(self) -> bool:
        return self.setting != "unmet"


class DatasetVersionError(ValueError):
    pass


def resolve_revision(revision: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(DATASET, revision=revision, token=False, timeout=30).sha
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise DatasetVersionError("Hugging Face 未返回 CompLit 的提交 SHA。")
    return sha


def load_samples(
    setting: str, domain: str | None, limit: int | None, seed: int, revision: str,
) -> list[Sample]:
    from datasets import load_dataset_builder

    selected = []
    for subset in SETTINGS if setting == "all" else (setting,):
        builder = load_dataset_builder(DATASET, subset, revision=revision, token=False)
        # Datasets can fall back to the most recent local cache when the Hub is unavailable.
        if builder.hash != revision:
            raise DatasetVersionError(f"{subset} 的缓存版本与评测清单不符。请联网加载指定的数据提交。")
        builder.download_and_prepare()
        rows = builder.as_dataset(split="test")
        samples = []
        for row in rows:
            if domain and row["domain"] != domain:
                continue
            paper = row["paper"]
            gold = normalize_arxiv(paper["arxiv_id"])
            if row["setting"] != subset or row["answerable"] != (subset != "unmet") or not gold:
                raise ValueError(f"CompLit 样本 {row['id']} 的子集或论文标识无效。")
            if subset == "cumulative":
                utterances = tuple(turn["utterance"] for turn in row["conversation"]["turns"])
            else:
                utterances = (row["question"],)
            if not utterances or any(not isinstance(s, str) or not s.strip() for s in utterances):
                raise ValueError(f"CompLit 样本 {row['id']} 缺少问题或对话文本。")
            samples.append(Sample(row["id"], subset, row["domain"], utterances, paper["title"], gold))
        samples.sort(key=lambda sample: sample.id)
        random.Random(seed).shuffle(samples)
        selected.extend(samples[:limit])
    if len({sample.id for sample in selected}) != len(selected):
        raise ValueError("CompLit 样本 ID 重复。")
    return selected


@dataclass
class Observation:
    target: str
    calls: Counter = field(default_factory=Counter)
    requests: Counter = field(default_factory=Counter)
    retrieval_errors: Counter = field(default_factory=Counter)
    compression: list[JsonObject] = field(default_factory=list)
    search_retries: int = 0
    network_retries: int = 0
    retries_exhausted: int = 0
    recalled: bool = False
    overflows: int = 0
    recovered: int = 0
    recovery_pending: bool = False
    retrying: bool = False
    last_turn_errors: set[str] = field(default_factory=set)
    turn_completed: bool = False
    finish_reason: str | None = None

    def _candidates(self, papers: list[JsonObject]) -> None:
        self.recalled = self.recalled or bool(self.target) and any(
            normalize_arxiv(paper.get(key)) == self.target
            for paper in papers for key in ("arxiv_id", "paper_id", "url")
        )

    def record(self, event: str, data: JsonObject) -> None:
        if event == "tool_call":
            self.calls[data["name"]] += 1
            self.retrying = False
        elif event == "search_retry":
            self.search_retries += 1
            self.retrying = True
        elif event == "retrieval_request":
            self.requests[data["service"]] += 1
            self.network_retries += self.retrying
        elif event == "arxiv_candidates":
            self._candidates(data["papers"])
        elif event == "tool_result":
            self.retrying = False
            name, result = data["name"], data["result"]
            if name in RETRIEVAL_TOOLS:
                if result.get("error") or result.get("status") == "unavailable":
                    self.retrieval_errors[name] += 1
                    self.last_turn_errors.add(name)
                    self.retries_exhausted += result.get("status") == SEARCH_RETRIES_EXHAUSTED
                else:
                    self.last_turn_errors.discard(name)
                    if name in SEARCH_TOOLS:
                        self._candidates(result.get("papers", result.get("results", [])))
        elif event == "context_overflow" and not self.recovery_pending:
            self.overflows += 1
            self.recovery_pending = True
        elif event == "model_request_completed" and self.recovery_pending:
            self.recovered += 1
            self.recovery_pending = False
        elif event == "compression_started":
            self.compression.append(data)
        elif event == "compression_applied":
            self.compression[-1].update(data)
        elif event == "turn_completed":
            self.turn_completed = True
            self.finish_reason = data["finish_reason"]

    def start_turn(self) -> None:
        self.last_turn_errors.clear()
        self.turn_completed = False
        self.finish_reason = None
        self.recovery_pending = False

    def retrieval_stats(self, *, hit: bool) -> JsonObject:
        return {
            "tool_calls": dict(self.calls),
            "logical_retrieval_calls": sum(self.calls[tool] for tool in RETRIEVAL_TOOLS),
            "network_requests": sum(self.requests.values()),
            "requests_by_service": dict(self.requests),
            "network_retries": self.network_retries,
            "search_retries": self.search_retries,
            "retries_exhausted": self.retries_exhausted,
            "retrieval_errors": dict(self.retrieval_errors),
            "reference_recalled": self.recalled,
            "final_reference_hit": hit,
        }

    def context_stats(self) -> JsonObject:
        return {
            "compression_triggered": bool(self.compression),
            "compression_attempts": len(self.compression),
            "compression_count": sum("tokens_after" in item for item in self.compression),
            "history_compressions": sum(bool(item.get("history_reduced")) for item in self.compression),
            "current_compressions": sum(bool(item.get("current_reduced")) for item in self.compression),
            "tool_results_compressed": sum(item.get("tool_results_compressed", 0) for item in self.compression),
            "compressions": self.compression,
            "overflow_episodes": self.overflows,
            "overflow_recovered": self.recovered,
        }


def score_answer(
    sample: Sample, text: str, prediction: JsonObject | None, observed: Observation, failure: str | None,
) -> tuple[bool, bool, str | None, bool]:
    """Return accuracy, strict abstention, failure type and answer-format validity."""
    obj = prediction or {}
    identifier = normalize_arxiv(obj.get("arxiv_id"))
    valid = all(isinstance(obj.get(key), str) for key in ANSWER_FIELDS)
    valid = valid and obj["confidence"] in {"high", "medium", "low"}
    if failure:
        return False, False, failure, valid

    named = valid and not _NO_TITLE.fullmatch(obj["title"].strip().strip("\"'").strip())
    rationale = (obj.get("rationale") or text) if valid else text
    if valid and sample.answerable and identifier == sample.arxiv_id:
        return True, False, None, True
    if _TOOL_FAILURE.search(rationale) or (not named and observed.last_turn_errors):
        return False, False, "tool_failure", valid
    if _REFUSAL.search(text) and not named:
        return False, False, "model_refusal", valid
    if not valid:
        return False, False, "invalid_answer", False
    if sample.answerable:
        return False, False, "wrong_paper" if identifier else "missing_arxiv_id", bool(identifier)

    if named:
        correct = bool(_CONSTRAINT_MISS.search(rationale))
        return correct, False, None if correct else "unsuitable_paper", True
    if not obj["rationale"].strip():
        return False, False, "invalid_answer", False
    if obj["arxiv_id"].strip() and not identifier and not _NO_TITLE.fullmatch(obj["arxiv_id"].strip()):
        return False, False, "invalid_answer", False
    strict = (
        not obj["title"].strip() and not obj["arxiv_id"].strip()
        and bool(_NO_MATCH_REASON.search(rationale))
    )
    return True, strict, None, True


def evaluate_sample(sample: Sample, config: Config) -> JsonObject:
    start = time.monotonic()
    history: list[JsonObject] = []
    notes: dict[str, JsonObject] = {}
    compression = HistoryCompression(config.context_management.compression)
    observed = Observation(sample.arxiv_id)
    turns = []
    final = ""
    failure = None
    error_type = None
    for index, utterance in enumerate(sample.utterances):
        prompt = utterance
        if index == 0 and sample.setting == "cumulative":
            prompt = f"{MULTI_TURN_TASK}\n\n{utterance}"
        if index == len(sample.utterances) - 1:
            prompt += f"\n\n{CONTRACT}"
        history.append({"role": "user", "content": prompt})
        observed.start_turn()
        visible: list[str] = []
        final = ""
        try:
            with observe_agent(observed.record):
                for event in stream_turn(
                    history, arxiv_enabled=config.arxiv_enabled, retrieval=config.retrieval, model=config.model,
                    current_time_enabled=config.current_time_enabled, rag=config.rag,
                    arxiv_fulltext_enabled=config.arxiv_fulltext_enabled, google_search_enabled=config.google_search_enabled,
                    context_management=config.context_management, retained_knowledge=notes, history_compression=compression,
                ):
                    if isinstance(event, str):
                        visible.append(event)
            if history[-1]["role"] == "assistant":
                final = history[-1]["content"]
            if observed.finish_reason == "content_filter" and index == len(sample.utterances) - 1:
                failure = "model_refusal"
            elif observed.turn_completed and observed.finish_reason not in {"stop", "content_filter"}:
                failure = "model_failure"
        except Exception as error:
            error_type = type(error).__name__
            if isinstance(error, ContextLimitError):
                failure = "context_limit"
            elif isinstance(error, ModelError):
                failure = "model_failure"
            else:
                failure = "execution_error"
        turns.append({"utterance": utterance, "user_input": prompt, "visible_answer": "".join(visible)})
        if failure:
            break
    prediction = parse_answer(final)
    correct, strict, failure, valid = score_answer(sample, final, prediction, observed, failure)
    predicted_id = normalize_arxiv((prediction or {}).get("arxiv_id"))
    unmet_outcome = None
    if not sample.answerable:
        if strict:
            unmet_outcome = "no_match"
        elif correct:
            title = prediction["title"].strip().strip("\"'").strip()
            unmet_outcome = (
                "unsuitable_paper" if predicted_id or not _NO_TITLE.fullmatch(title) else "unconfirmed_abstention"
            )
        else:
            unmet_outcome = failure
    return {
        "id": sample.id,
        "setting": sample.setting,
        "domain": sample.domain,
        "answerable": sample.answerable,
        "gold": {"title": sample.paper_title, "arxiv_id": sample.arxiv_id} if sample.answerable else None,
        "near_miss": None if sample.answerable else {"title": sample.paper_title, "arxiv_id": sample.arxiv_id},
        "prediction": {key: prediction[key] for key in ANSWER_FIELDS if isinstance(prediction.get(key), str)}
        if prediction is not None else None,
        "predicted_arxiv_id": predicted_id,
        "raw_final_answer": final,
        "turns": turns,
        "correct": correct,
        "strict_abstention": strict if not sample.answerable else None,
        "unmet_outcome": unmet_outcome,
        "valid_answer": valid,
        "failure_type": failure,
        "execution_failed": failure in EXECUTION_FAILURES,
        "error_type": error_type,
        "retrieval": observed.retrieval_stats(hit=bool(predicted_id) and predicted_id == sample.arxiv_id),
        "context": observed.context_stats(),
        "elapsed_seconds": time.monotonic() - start,
    }


def summarize(results: list[JsonObject]) -> JsonObject:
    def accuracy(rows: list[JsonObject]) -> JsonObject:
        correct = sum(row["correct"] for row in rows)
        return {"count": len(rows), "correct": correct, "accuracy": correct / len(rows) if rows else None}

    def total(section: str, key: str) -> int:
        return sum(row[section][key] for row in results)

    unmet = [row for row in results if row["setting"] == "unmet"]
    answerable = [row for row in results if row["answerable"]]
    durations = sorted(row["elapsed_seconds"] for row in results)
    overflows = total("context", "overflow_episodes")
    recovered = total("context", "overflow_recovered")
    return {
        "overall": accuracy(results),
        "by_setting": {name: accuracy([row for row in results if row["setting"] == name]) for name in SETTINGS},
        "by_domain": {name: accuracy([row for row in results if row["domain"] == name]) for name in DOMAINS},
        "unmet_abstention_accuracy": sum(row["strict_abstention"] for row in unmet) / len(unmet) if unmet else None,
        "unmet_outcomes": dict(Counter(row["unmet_outcome"] for row in unmet)),
        "invalid_answer_rate": sum(not row["valid_answer"] for row in results) / len(results) if results else None,
        "execution_failure_rate": sum(row["execution_failed"] for row in results) / len(results) if results else None,
        "failure_types": dict(Counter(row["failure_type"] for row in results if row["failure_type"])),
        "elapsed_seconds": {
            "mean": mean(durations) if durations else None,
            "p95": durations[math.ceil(0.95 * len(durations)) - 1] if durations else None,
        },
        "retrieval": {
            **{key: total("retrieval", key) for key in (
                "logical_retrieval_calls", "network_requests", "network_retries", "search_retries", "retries_exhausted",
            )},
            "target_recall_rate": sum(row["retrieval"]["reference_recalled"] for row in answerable) / len(answerable)
            if answerable else None,
            "final_target_hit_rate": sum(row["retrieval"]["final_reference_hit"] for row in answerable) / len(answerable)
            if answerable else None,
        },
        "context": {
            **{key: total("context", key) for key in (
                "compression_triggered", "compression_attempts", "compression_count", "history_compressions",
                "current_compressions", "tool_results_compressed",
            )},
            "overflow_episodes": overflows,
            "overflow_recovered": recovered,
            "overflow_recovery_rate": recovered / overflows if overflows else None,
        },
    }
