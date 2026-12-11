"""Apply the existing STR rubric to the archived Sol and C reports with Claude Code."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import compare_str_reports as judge
from normalize_scores import normalize


ROOT = Path(__file__).resolve().parent
RUBRIC_VERSION = "str-paired-v2"
SCHEMA = json.dumps(judge.Review.model_json_schema(), ensure_ascii=False)


@dataclass(frozen=True)
class Pair:
    target: str
    source: Path
    baseline: Path
    candidate: Path

    def path(self, method):
        return self.baseline if method == "baseline" else self.candidate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_pairs(dataset):
    pairs = []
    seen = set()
    for entry in read_json(dataset / "manifest.json"):
        source = dataset / entry["input"]
        data = judge.ReportInput.model_validate(judge.read_json(source))
        target = data.target_transaction_id
        if target in seen or target != entry["target"]:
            raise ValueError(f"거래 ID 중복 또는 불일치 ({target})")
        seen.add(target)
        paths = {method: dataset / entry[method] for method in judge.METHODS}
        if paths["baseline"].resolve() == paths["candidate"].resolve():
            raise ValueError(f"두 보고서 경로가 같습니다 ({target})")
        for method, path in paths.items():
            content = path.read_bytes()
            if sha256(content).hexdigest() != entry[f"{method}_sha256"]:
                raise ValueError(f"보고서 해시가 다릅니다 ({target}, {method})")
            judge.read_report(path, target)
        if sha256(source.read_bytes()).hexdigest() != entry["input_sha256"]:
            raise ValueError(f"원본 입력 해시가 다릅니다 ({target})")
        pairs.append(Pair(target=target, source=source, **paths))
    if len(pairs) != 50:
        raise ValueError(f"보고서 50쌍이 필요합니다. 현재 {len(pairs)}쌍입니다.")
    return pairs


class ClaudeInvocationError(RuntimeError):
    pass


class ClaudeReviewer:
    def __init__(self, executable, model, timeout):
        self.executable = executable
        self.model = model
        self.timeout = timeout
        self.metadata = {}

    def invoke(self, messages):
        # Use stdin for report data because full reports can exceed Windows command-line length.
        (system_role, rubric), (user_role, report_data) = messages
        if (system_role, user_role) != ("system", "user"):
            raise ValueError("채점 프롬프트 구성이 올바르지 않습니다.")
        command = [
            self.executable, "--print", "--safe-mode", "--no-chrome", "--no-session-persistence",
            "--strict-mcp-config", "--tools", "", "--disallowed-tools", "mcp__*",
            "--model", self.model, "--output-format", "json", "--json-schema", SCHEMA,
            "--system-prompt", rubric,
        ]
        process = subprocess.run(
            command, input=report_data, encoding="utf-8", capture_output=True, timeout=self.timeout,
        )
        try:
            result = json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            self.metadata = {"exit_code": process.returncode}
            raise ClaudeInvocationError(
                f"Claude Code JSON 응답이 없습니다. 종료 코드 {process.returncode}."
            ) from exc
        if not isinstance(result, dict):
            raise ClaudeInvocationError("Claude Code 응답 형식이 올바르지 않습니다.")
        self.metadata = {
            "exit_code": process.returncode,
            "subtype": result.get("subtype"),
            "model_usage": result.get("modelUsage"),
            "usage": result.get("usage"),
        }
        if process.returncode or result.get("is_error") or "structured_output" not in result:
            raise ClaudeInvocationError("Claude Code가 구조화된 판정을 반환하지 않았습니다.")
        return judge.Review.model_validate(result["structured_output"])


def grade(pair, method, executable, args, fingerprint):
    path = args.output / "grades" / pair.target / f"{method}.json"
    if path.is_file():
        cached = read_json(path)
        if cached["fingerprint"] == fingerprint and cached["grade"]["status"] == "graded":
            return cached["grade"]
    reports = {key: pair.path(key) if key == method else None for key in judge.METHODS}
    retry_errors = []
    for _ in range(args.attempts):
        reviewer = ClaudeReviewer(executable, args.model, args.timeout)
        case = judge.evaluate([(pair.source, reports)], lambda: reviewer)["cases"][0]
        row = case[method]
        if row["status"] != "judge_error":
            break
        retry_errors.append(row.get("detail") or row["error_type"])
    row.update(claude_response=reviewer.metadata, judge_retry_errors=retry_errors)
    save_json(path, dict(fingerprint=fingerprint, grade=row))
    print(pair.target, method, row["status"], ", ".join(retry_errors), flush=True)
    return row


def aggregate(cases):
    return {method: judge.aggregate([case[method] for case in cases]) for method in judge.METHODS}


def scope_breakdown(cases):
    result = {}
    for method in judge.METHODS:
        checked, passed = Counter(), Counter()
        for case in cases:
            for key, value in case[method].get("scope_checks", {}).items():
                checked[key] += 1
                passed[key] += value["passed"]
        result[method] = {key: dict(passed=passed[key], checked=checked[key]) for key in checked}
    return result


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the dataset locally without calling Claude.")
    parser.add_argument("--model", help="Claude Code model alias or full model ID.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "claude_results")
    parser.add_argument("--limit", type=int, choices=range(1, 51), metavar="1–50", default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if not args.check and not args.model:
        parser.error("Claude 채점에는 --model을 지정하세요.")
    if min(args.workers, args.attempts, args.timeout) < 1:
        parser.error("workers, attempts, timeout은 1 이상이어야 합니다.")
    return args


def main():
    args = get_args()
    pairs = load_pairs(args.dataset)
    if args.check:
        print(f"입력 {len(pairs)}건과 비교 보고서 {len(pairs) * 2}건의 무결성을 확인했습니다.")
        return 0
    executable = shutil.which("claude.exe" if os.name == "nt" else "claude")
    if executable is None:
        raise SystemExit("PATH에서 Claude Code 실행 파일을 찾을 수 없습니다.")

    fingerprint = sha256()
    fingerprint.update(args.model.encode("utf-8"))
    for path in (args.dataset / "manifest.json", Path(judge.__file__), Path(__file__),
                 ROOT / "str_report.py", ROOT / "normalize_scores.py"):
        fingerprint.update(path.read_bytes())
    cache_key = fingerprint.hexdigest()

    cases = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        submissions = [
            (pair, {method: executor.submit(grade, pair, method, executable, args, cache_key)
                    for method in judge.METHODS})
            for pair in pairs[:args.limit]
        ]
        for pair, futures in submissions:
            cases.append(dict(target_transaction_id=pair.target,
                              **{method: futures[method].result() for method in judge.METHODS}))

    corrected, changes = normalize(cases)
    result = dict(
        judge_provider="Claude Code", judge_model=args.model, baseline_model="gpt-6.1-sol",
        rubric_version=RUBRIC_VERSION, run_fingerprint=cache_key, cases=corrected,
        summary=aggregate(corrected), raw_summary=aggregate(cases),
        paired_outcomes=judge.paired_outcomes(corrected), raw_paired_outcomes=judge.paired_outcomes(cases),
        scope_breakdown=scope_breakdown(corrected), normalization_log=changes,
    )
    save_json(args.output / "judge_results.json", result)
    scores = judge.score_table(result["summary"])
    scores[0] = (scores[0][0], "GPT-6.1 Sol 베이스라인", "코드 C")
    report = judge.comparison_html(result, scores, judge.outcome_table(result["paired_outcomes"]))
    (args.output / "comparison.html").write_text(report, encoding="utf-8")
    print(judge.terminal_table(scores), flush=True)
    return int(result["paired_outcomes"]["judge_pending"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
