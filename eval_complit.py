import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, quote_plus

from filelock import FileLock, Timeout

from utils.complit import (
    DATASET, DOMAINS, SETTINGS, CheckpointError, DatasetVersionError, evaluate_sample, load_samples, resolve_revision,
    summarize,
)
from utils.complit_metrics import summarize_metrics
from utils.config import PROJECT_ROOT, Config, ConfigError, load_config, read_env
from utils.llm import JsonObject
from utils.rag.vectorization import resume_vectorization
from utils.retry import retry_notices
from utils.terminal import run_cli


PROTOCOL_VERSION = 7
CHECKPOINT_VERSION = 1
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / ".complit"
CREDENTIALS = ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "QDRANT_API_KEY", "SERPAPI_API_KEY", "HF_TOKEN")


class RunError(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, value: JsonObject) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _csv_metrics(section: JsonObject, prefix: str = ""):
    for key, value in section.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if "value" in value:
                low, high = value.get("ci95") or (None, None)
                yield name, value["value"], value.get("n"), value.get("numerator"), low, high
            elif "p95" in value:
                for stat in ("total", "mean", "median", "p95", "calls_observed"):
                    if stat in value:
                        yield f"{name}.{stat}", value[stat], value["n"], None, None, None
            else:
                yield from _csv_metrics(value, name)
        else:
            yield name, value, None, None, None, None


def _write_csv(path: Path, summary: JsonObject, experiment_id: str) -> None:
    temporary = path.with_suffix(".csv.tmp")
    experiment = summary["experiment"]
    identifier = (experiment_id, experiment["config_name"], experiment["config"]["model"]["name"],
                  summary["dataset_revision"], experiment["seed"])
    groups = summary["metrics"]
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment_id", "config", "model", "dataset_revision", "seed", "group", "name",
                         "metric", "value", "n", "numerator", "ci95_low", "ci95_high"))
        for group, sections in (
            ("overall", {"all": groups["overall"]}), ("setting", groups["by_setting"]), ("domain", groups["by_domain"]),
        ):
            for name, section in sections.items():
                for metric, value, *denominator in _csv_metrics(section):
                    writer.writerow((*identifier, group, name, metric, "N/A" if value is None else value, *denominator))
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _read_progress(file, ids: set[str]) -> dict[str, JsonObject]:
    latest = {}
    file.seek(0)
    while True:
        offset = file.tell()
        line = file.readline()
        if not line:
            return latest
        if not line.endswith(b"\n"):
            # A terminated process may have written part of the last record.
            file.truncate(offset)
            return latest
        try:
            row = json.loads(line)
            previous = latest.get(row["id"])
            if row["id"] not in ids or row["attempt"] != (previous["attempt"] + 1 if previous else 1):
                raise ValueError
            # Keep only the data needed by the report while reading the potentially large evidence journal.
            for key in ("events", "raw_final_answer", "prediction"):
                row.pop(key, None)
            for turn in row["turns"]:
                row_hit, notes = turn["target_hit"], turn["retained_knowledge_count"]
                turn.clear()
                turn.update(target_hit=row_hit, retained_knowledge_count=notes)
            row["retrieval"].pop("searches", None)
            latest[row["id"]] = row
        except (ValueError, TypeError, KeyError) as error:
            raise RunError("results.jsonl 中有损坏记录或样本与清单不符。") from error


def _read_checkpoint(path: Path, ids: set[str], latest: dict[str, JsonObject]) -> JsonObject | None:
    if not path.exists():
        return None
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        sample_id = checkpoint["id"]
        attempt = checkpoint["attempt"]
        if (checkpoint["version"] != CHECKPOINT_VERSION or sample_id not in ids
                or type(attempt) is not int or not isinstance(checkpoint["state"], dict)):
            raise ValueError
        previous = latest.get(sample_id)
        recorded_attempt = previous["attempt"] if previous else 0
        if 0 < attempt <= recorded_attempt:
            # The last result was committed before its checkpoint could be removed.
            return None
        if attempt != recorded_attempt + 1 or (previous and not previous["execution_failed"]):
            raise ValueError
        return checkpoint
    except (KeyError, TypeError, ValueError) as error:
        raise RunError("checkpoint.json 中的续跑进度与实验记录不符。") from error


def _redact(value, pattern: re.Pattern | None):
    if pattern is not None and isinstance(value, str):
        return pattern.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [_redact(item, pattern) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item, pattern) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run(args: argparse.Namespace, config: Config) -> Path:
    secrets = set()
    for name in CREDENTIALS:
        if secret := read_env(name):
            secrets.update((secret, quote(secret, safe=""), quote_plus(secret), json.dumps(secret, ensure_ascii=False)[1:-1]))
    redaction = re.compile("|".join(map(re.escape, sorted(secrets, key=len, reverse=True)))) if secrets else None
    identity = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": DATASET,
        "requested_revision": args.revision,
        "setting": args.setting,
        "domain": args.domain,
        "limit": args.limit,
        "seed": args.seed,
        "config_name": args.config,
        "config": asdict(config),
        "dashscope_base_url": read_env("DASHSCOPE_BASE_URL") or None,
    }
    encoded = json.dumps(identity, default=str, sort_keys=True)
    run_dir = Path(args.output_dir).expanduser().resolve() / hashlib.sha256(encoded.encode()).hexdigest()[:20]
    metadata = json.loads(encoded)
    for key in ("config", "config_name", "dashscope_base_url", "requested_revision"):
        metadata[key] = _redact(metadata[key], redaction)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(run_dir / ".lock", timeout=0):
            _run_locked(run_dir, args, config, metadata, redaction)
    except Timeout as error:
        raise RunError("此实验目录已有评测进程在运行。") from error
    return run_dir


def _run_locked(
    directory: Path, args: argparse.Namespace, config: Config, metadata: JsonObject, redaction: re.Pattern | None,
) -> None:
    manifest_path = directory / "run.json"
    results_path = directory / "results.jsonl"
    checkpoint_path = directory / "checkpoint.json"
    if manifest_path.exists():
        if not args.resume:
            raise RunError(f"实验已存在于 {directory}。请用 --resume 续跑，或选择新的 --output-dir。")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["experiment"] != metadata:
            raise RunError("已有实验的配置与本次运行不一致。")
        revision = manifest["dataset_revision"]
    else:
        if results_path.exists():
            raise RunError("实验清单缺失，无法继续写入已有结果。")
        if args.resume:
            raise RunError("未找到匹配的实验。请核对参数及配置，首次运行请省略 --resume。")
        revision = resolve_revision(args.revision)
        manifest = {"experiment": metadata, "dataset_revision": revision, "started_at": _now()}

    samples = load_samples(args.setting, args.domain, args.limit, args.seed, revision)
    if not samples:
        raise RunError("没有符合筛选条件的 CompLit 样本。")
    ids = [sample.id for sample in samples]
    if manifest_path.exists():
        if manifest["sample_ids"] != ids:
            raise RunError("样本选择与已有实验不一致。")
    else:
        manifest["sample_ids"] = ids
        _write_json(manifest_path, manifest)

    resume_vectorization(config.rag)
    print(f"CompLit {revision[:12]}，共 {len(samples)} 个样本。结果目录 {directory}", flush=True)
    with results_path.open("a+b") as file:
        sample_ids = set(ids)
        latest = _read_progress(file, sample_ids)
        checkpoint = _read_checkpoint(checkpoint_path, sample_ids, latest)
        ordered_samples = list(enumerate(samples, start=1))
        if checkpoint is None:
            checkpoint_path.unlink(missing_ok=True)
        else:
            # Finish the interrupted sample before retrying other failed samples.
            ordered_samples.sort(key=lambda indexed: indexed[1].id != checkpoint["id"])
        invocation_started = _now()
        try:
            for index, sample in ordered_samples:
                previous = latest.get(sample.id)
                if previous and not previous["execution_failed"]:
                    continue
                attempt = previous["attempt"] + 1 if previous else 1
                state = checkpoint["state"] if checkpoint is not None and checkpoint["id"] == sample.id else None

                def save_checkpoint(progress: JsonObject) -> None:
                    try:
                        _write_json(checkpoint_path, {
                            "version": CHECKPOINT_VERSION, "id": sample.id, "attempt": attempt,
                            "state": _redact(progress, redaction),
                        })
                    except (OSError, ValueError) as error:
                        raise CheckpointError("无法保存样本的续跑进度。") from error

                with retry_notices(lambda message: print(message, file=sys.stderr, flush=True)):
                    row = evaluate_sample(sample, config, checkpoint=state, save_checkpoint=save_checkpoint)
                row["attempt"] = attempt
                row["recorded_at"] = _now()
                for key in ("prediction", "predicted_arxiv_id", "raw_final_answer", "turns", "events", "context", "retrieval"):
                    row[key] = _redact(row[key], redaction)
                line = json.dumps(row, ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n"
                file.write(line)
                file.flush()
                os.fsync(file.fileno())
                checkpoint_path.unlink(missing_ok=True)
                print(f"[{index}/{len(samples)}] {sample.id}  {row['failure_type'] or 'correct'}", flush=True)
        finally:
            latest = _read_progress(file, sample_ids)
            summary = summarize(list(latest.values()))
            summary.update(
                experiment=metadata, dataset_revision=revision, started_at=manifest["started_at"],
                last_invocation_started_at=invocation_started, updated_at=_now(), selected_samples=len(samples),
                samples_with_results=len(latest), pending_samples=len(samples) - len(latest),
                complete=len(latest) == len(samples), metrics=summarize_metrics(list(latest.values()), samples, args.seed),
            )
            _write_json(directory / "summary.json", summary)
            _write_csv(directory / "metrics.csv", summary, directory.name)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请填写正整数。")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用论文检索 Agent 评测 CompLit。")
    parser.add_argument("--setting", choices=(*SETTINGS, "all"), required=True, help="要评测的子集")
    parser.add_argument("--config", default="default", help="configs/ 下的 YAML 配置名称（默认 default）")
    parser.add_argument("--domain", choices=DOMAINS, help="按 arXiv 学科筛选")
    parser.add_argument("--limit", type=_positive_int, help="每个子集的最大样本数")
    parser.add_argument("--seed", type=int, default=0, help="抽样种子（默认 0）")
    parser.add_argument("--revision", default="main", help="CompLit 的分支、标签或提交（默认 main）")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="实验目录的上级目录（默认 .complit/）")
    parser.add_argument("--resume", action="store_true", help="恢复中断的工具调用，并继续未完成或执行失败的样本")
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)

    try:
        directory = run(args, load_config(args.config))
    except KeyboardInterrupt:
        print("\n评测已中断，可用 --resume 继续未完成的样本。", file=sys.stderr, flush=True)
        return 130
    except (CheckpointError, ConfigError, DatasetVersionError, RunError) as error:
        print(error, file=sys.stderr)
        return 1
    except ImportError:
        print("缺少评测依赖，请安装 requirements.txt。", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"评测无法继续（{type(error).__name__}）。请检查数据版本、网络或输出目录。", file=sys.stderr)
        return 1
    print(f"统计报告 {directory / 'summary.json'}，指标表 {directory / 'metrics.csv'}")
    return 0


if __name__ == "__main__":
    run_cli(main)
