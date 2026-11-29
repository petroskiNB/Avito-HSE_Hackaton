"""Ask Qwen for contest inputs, check them locally, and report each feedback round."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from zipfile import BadZipFile, ZipFile

import client
from contest_evaluation import Evaluator
from contest_experiments import SIZED_KINDS, expand_experiment, experiment_options, split_experiment_input
from contest_history import compact_outcome, feedback_evidence, import_reports
from contest_queue import pending_exhaustive
from contest_review import approved_cases, review_cases, review_payload
from local_judge import (
    TaskDeadlineExceeded, bounded_timeout, discover_tasks, load_task, pack_task_directory, write_countertests,
)
from qwen_baseline import (
    MODEL, RetryableModelError, ask_qwen, curl_binary, feedback_payload, get_api_key, parse_reply,
    request_payload, token_usage_summary,
)


TERMINAL_STATES = {
    "done", "finished", "completed", "checked", "graded", "failed", "error",
    "rejected", "canceled", "cancelled",
}
RUN_ERRORS = (OSError, KeyError, ValueError, RuntimeError, BadZipFile, subprocess.TimeoutExpired)
CLI_ERRORS = (*RUN_ERRORS, EOFError)
SUBMIT_RESERVE_SECONDS = 35
REVIEW_RESERVE_SECONDS = 38


def save_report(path: Path, report: dict) -> None:
    with TemporaryDirectory(dir=path.parent, prefix="qwen-report-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", errors="backslashreplace")
        temporary.replace(path)


def summarize(rounds) -> dict:
    rounds = list(rounds)

    def group(selected):
        model_rounds = [r for r in selected if r["phase"] not in {"local_queue", "offline_plan"}]
        attempts = [item for r in model_rounds for item in r.get("transport_attempts", [{}])]
        stats = [r.get("model", {}) for r in model_rounds]
        errors = sum("error" in a for a in attempts)
        usage = token_usage_summary(stats)
        return {
            "confirmed": sum(len(r["new_findings"]) for r in selected),
            **usage,
            "transport_attempts": len(attempts),
            "transport_errors": errors,
            "usage_incomplete": errors > 0 or usage["total_tokens"] is None,
            "reported_usage": token_usage_summary(s for s in stats if s.get("usage")),
            "local_experiment_trials": sum(e["experiment_summary"]["evaluated"]
                                           for r in selected for e in r.get("experiments", [])
                                           if e["status"] == "experiment_checked"),
        }

    return {
        "first_request": group([r for r in rounds if r["phase"] == "first_request"]),
        "feedback": group([r for r in rounds if r["phase"] == "feedback"]),
        "local_queue": group([r for r in rounds if r["phase"] == "local_queue"]),
        "offline_plan": group([r for r in rounds if r["phase"] == "offline_plan"]),
        "total": group(rounds),
    }


def cleanup_task_directory(directory: TemporaryDirectory) -> str | None:
    # Windows can briefly hold an executable open after a timed-out run.
    last_error = None
    for delay in (0, 0.1, 0.2, 0.4, 0.8):
        if delay:
            sleep(delay)
        try:
            directory.cleanup()
        except PermissionError as error:
            last_error = str(error)
        except OSError as error:
            return str(error)
        else:
            return None
    return last_error


def ask_with_retries(payload, api_key, retries, attempts, *, timeout, deadline):
    for attempt in range(retries + 1):
        allowed = bounded_timeout(timeout, deadline)
        record = {"attempt": attempt + 1, "timeout_seconds": round(allowed, 3)}
        attempts.append(record)
        try:
            return ask_qwen(payload, api_key, timeout=allowed)
        except RuntimeError as error:
            record["error"] = str(error)
            if not isinstance(error, RetryableModelError) or attempt == retries:
                raise
            sleep(bounded_timeout(2 ** attempt, deadline))


def restore_evaluator(evaluator, entry):
    for round_info in entry["rounds"]:
        for outcome in round_info["outcomes"]:
            evaluator.restore_trial(outcome)


def record_outcome(current, entry, findings, outcome, found):
    index = len(current["outcomes"]) + 1
    current["outcomes"].append({"index": index, **outcome})
    for filename, (data, evidence) in found.items():
        findings[filename] = (data, evidence)
        entry["found"][filename] = {"round": current["number"], "input_index": index, **evidence}
        current["new_findings"].append(filename)


def compact_countertest(evaluator, experiment, target, command, outcome, found, deadline):
    """Try smaller halves after a batched WA, retaining the original if splitting loses it."""
    evidence = next(iter(found.values()))[1]
    if evidence["status"] != "wrong_answer":
        return outcome, found
    cases = split_experiment_input(evaluator.profile_name, experiment, outcome["stdin"])
    if len(cases) < 2:
        return outcome, found
    original_cases = len(cases)
    attempts = 0
    try:
        while len(cases) > 1 and attempts < 8 and monotonic() < deadline:
            middle = len(cases) // 2
            for subset in (cases[:middle], cases[middle:]):
                if attempts >= 8 or monotonic() >= deadline:
                    break
                data = f"{len(subset)}\n" + "".join(case.partition("\n")[2] for case in subset)
                evaluator.commands[target] = command
                attempts += 1
                shorter, smaller_found = evaluator.evaluate(data, only_target=target)
                if smaller_found:
                    outcome, found, cases = shorter, smaller_found, subset
                    break
            else:
                break
    except TaskDeadlineExceeded:
        pass
    finally:
        evaluator.commands.pop(target, None)
    outcome["batch_reduction"] = {"original_cases": original_cases, "remaining_cases": len(cases),
                                  "additional_checks": attempts}
    return outcome, found


def evaluate_experiment(evaluator, proposal, index, budget, deadline, record, *, queued=False):
    experiment = proposal["experiment"]
    target = proposal.get("target")
    hypothesis = proposal.get("hypothesis")
    feedback = {"proposal_index": index, "experiment": experiment,
                "target": target if isinstance(target, str) else None,
                "hypothesis": hypothesis[:300] if isinstance(hypothesis, str) else ""}
    try:
        if "recipe" in proposal or "stdin" in proposal:
            raise ValueError("Supply only one of experiment, recipe or stdin.")
        if not isinstance(target, str) or target not in evaluator.runnable:
            raise ValueError("An experiment needs a target that remains runnable.")
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError("State the hypothesis that the experiment should test.")
        count, variants = expand_experiment(evaluator.profile_name, experiment,
                                            template=evaluator.template_experiments)
    except ValueError as error:
        return {**feedback, "status": "experiment_error", "reason": str(error)}, 0

    statuses, results = Counter(), Counter()
    samples, sizes, checked_sizes = {}, set(), set()
    evaluated = cases_checked = 0
    stop_reason = "experiment_finished"
    for variation, stdin in variants:
        if evaluated >= budget or monotonic() >= deadline:
            stop_reason = "local_budget_exhausted"
            break
        command = evaluator.commands[target]
        try:
            outcome, found = evaluator.evaluate(stdin, only_target=target, retry_inconclusive=queued)
        except TaskDeadlineExceeded:
            stop_reason = "local_budget_exhausted"
            break
        if found:
            outcome, found = compact_countertest(evaluator, experiment, target, command, outcome, found, deadline)
        evaluated += 1
        status = outcome["status"]
        evidence = outcome["targets"].get(target, {})
        verdict = evidence.get("status", status)
        size_list = experiment.get("sizes") if experiment["kind"] in SIZED_KINDS else None
        tested_size = size_list[(variation - 1) % len(size_list)] if size_list else None
        variant_sizes = {tested_size} if tested_size is not None else set()
        variant_cases = 1
        if experiment["kind"] in {"arrays", "exhaustive_arrays"}:
            lines = stdin.splitlines()
            variant_cases = int(lines[0])
            variant_sizes.update(int(length) for length in lines[1::2])
        sizes.update(variant_sizes)
        if status == "checked" and evidence:
            checked_sizes.update(variant_sizes)
            cases_checked += variant_cases
        outcome.update(experiment_index=index, variation=variation, tested_size=tested_size)
        statuses[status] += 1
        results[verdict] += 1
        if (verdict not in samples and len(samples) < 5) or found or evidence.get("local_cpu_limit_exceeded"):
            samples[verdict] = compact_outcome(outcome, {target})
        keep_review_input = (verdict in {"unverified_mismatch", "unverified_runtime_error"}
                             and results[verdict] <= 2 and len(outcome.get("stdin", "")) <= 4000)
        keep_cpu_input = verdict == "local_wall_timeout" or evidence.get("local_cpu_limit_exceeded")
        if not (found or keep_cpu_input or keep_review_input):
            outcome.pop("stdin", None)
        record(outcome, found)
        if found:
            stop_reason = "countertest_found"
            break
        if status == "task_deadline":
            stop_reason = "task_deadline"
            break
    summary = {"planned": count, "evaluated": evaluated, "sizes_attempted": sorted(sizes),
               "sizes_checked": sorted(checked_sizes), "cases_checked": cases_checked,
               "statuses": dict(statuses), "target_statuses": dict(results),
               "samples": list(samples.values()), "stop_reason": stop_reason}
    if "size_boundary" in experiment:
        boundary = experiment["size_boundary"]
        summary["size_boundary_reached"] = {boundary, boundary + 1}.issubset(checked_sizes)
    return {**feedback, "status": "experiment_checked", "experiment_summary": summary}, evaluated


def check_round(args, evaluator, proposals, current, entry, findings, search_deadline):
    remaining_trials = args.experiment_trials
    deadline = min(monotonic() + args.experiment_seconds, search_deadline)

    def record(outcome, found):
        record_outcome(current, entry, findings, outcome, found)

    for index, proposal in enumerate(proposals, start=1):
        bounded_timeout(1, search_deadline)
        if isinstance(proposal, dict) and "experiment" in proposal:
            if args.experiment_kind and (not isinstance(proposal["experiment"], dict)
                                         or proposal["experiment"].get("kind") != args.experiment_kind):
                record({"proposal_index": index, "status": "experiment_required", "targets": {},
                        "reason": f"Use experiment kind {args.experiment_kind}."}, {})
                continue
            with evaluator.until(deadline):
                feedback, evaluated = evaluate_experiment(evaluator, proposal, index, remaining_trials, deadline,
                                                          record, queued=current["phase"] == "local_queue")
            current.setdefault("experiments", []).append(feedback)
            remaining_trials -= evaluated
            continue
        if args.experiment_only:
            record({"proposal_index": index, "status": "experiment_required", "targets": {},
                    "reason": 'Return an object with "target", "hypothesis", and "experiment".'}, {})
            continue
        outcome, found = evaluator.evaluate(proposal)
        record({"proposal_index": index, **outcome}, found)


def drain_local_queue(args, evaluator, entry, findings, checkpoint, deadline):
    if (evaluator.profile_name != "interesting segments" or not args.experiment_trials
            or args.experiment_kind not in (None, "exhaustive_arrays")):
        return
    rounds = entry["rounds"]
    attempted = set()
    while deadline - monotonic() > 1:
        work = pending_exhaustive(rounds, evaluator.runnable)
        for proposal in work:
            signature = json.dumps(proposal, sort_keys=True)
            if signature not in attempted:
                break
        else:
            return
        attempted.add(signature)
        current = {"number": len(rounds) + 1, "phase": "local_queue", "new_findings": [], "outcomes": [],
                   "planned_experiments": [{**proposal, "proposal_index": 1}]}
        rounds.append(current)
        entry["stage"] = "local_queue"
        try:
            check_round(args, evaluator, [proposal], current, entry, findings, deadline)
        finally:
            entry["remaining"] = current["remaining"] = evaluator.remaining
            checkpoint()


def review_remaining(task, evaluator, entry, key, deadline):
    cases = review_cases(entry["rounds"], evaluator.remaining)
    if not cases or deadline - monotonic() < 3:
        return
    review = {"considered": len(cases), "transport_attempts": []}
    entry["model_review"] = review
    try:
        reply, review["model"] = ask_with_retries(review_payload(task.statement, cases), key, 0,
                                                  review["transport_attempts"], timeout=35, deadline=deadline)
        review["reply"] = reply
        entry["model_review_candidates"] = approved_cases(reply, cases)
    except (RuntimeError, OSError, ValueError) as error:
        review["error"] = str(error)


def timeout_candidates(rounds):
    candidates = {}
    for current in rounds:
        for outcome in current["outcomes"]:
            for name, evidence in outcome["targets"].items():
                if not evidence.get("local_cpu_limit_exceeded"):
                    continue
                previous = candidates.get(name)
                if previous is None or previous["cpu_seconds"] < evidence["cpu_seconds"]:
                    candidates[name] = {"round": current["number"], "input_index": outcome["index"],
                                        "input_sha256": outcome["sha256"],
                                        "cpu_seconds": evidence["cpu_seconds"],
                                        "reference_cpu_seconds": evidence["reference_cpu_seconds"]}
    return candidates


def load_plan(path):
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("A plan must be a nonempty JSON array of proposals.")
    by_task = {}
    for entry in entries:
        target = entry.get("target") if isinstance(entry, dict) else None
        if not isinstance(target, str) or not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", target):
            raise ValueError("Each plan proposal needs a target ID like 4-5.")
        if not isinstance(entry.get("experiment"), dict):
            raise ValueError("Each plan proposal needs an experiment object.")
        task_id = int(target.split("-", 1)[0])
        by_task.setdefault(task_id, []).append(entry)
    return by_task


def run_task(args, task_id, workdir, api_key, entry, findings, checkpoint, deadline):
    entry["stage"] = "load"
    bounded_timeout(1, deadline)
    task = load_task(args.archive, task_id, workdir)
    skipped = set(entry["officially_covered"]) | {Path(name).stem for name in entry["found"]}
    plan = args.plan_proposals.get(task_id, [])
    if args.plan:
        requested = {proposal["target"] for proposal in plan}
        available = {source.stem for source in task.targets}
        if unknown := requested - available:
            raise ValueError(f"Unknown plan targets: {', '.join(sorted(unknown))}.")
        skipped.update(available - requested)
    entry["remaining"] = [p.stem for p in task.targets if p.stem not in skipped]
    if not entry["remaining"]:
        entry["stop_reason"] = "full_coverage"
        entry.pop("stage")
        return
    entry["stage"] = "prepare"
    evaluator = Evaluator(task_id, task, workdir, cxx=args.cxx, python=args.python,
                          public=task.public_task_id is not None, timeout=args.wall_timeout,
                          reference_timeout=args.reference_timeout,
                          skip=skipped, deadline=deadline)
    entry.update(policy=evaluator.policy, compile_errors=evaluator.compile_errors)
    needs_review = args.judge and not (evaluator.policy["input_validation_available"]
                                       and evaluator.policy["output_check_available"])
    search_deadline = deadline - REVIEW_RESERVE_SECONDS if needs_review else deadline
    if needs_review:
        evaluator.template_experiments = True
        evaluator.experiments = experiment_options(evaluator.profile_name, template=True)
        evaluator.policy["model_review_enabled"] = True
    evaluator.deadline = search_deadline
    entry["remaining"] = evaluator.remaining
    deadline_reached = False
    try:
        restore_evaluator(evaluator, entry)
        if args.plan:
            current = {"number": len(entry["rounds"]) + 1, "phase": "offline_plan",
                       "new_findings": [], "outcomes": []}
            entry["rounds"].append(current)
            entry["stage"] = "local_check"
            check_round(args, evaluator, [p for p in plan if p["target"] in evaluator.runnable],
                        current, entry, findings, search_deadline)
            current["remaining"] = evaluator.remaining
            checkpoint()
        elif not args.queue_only:
            search_rounds(args, task, task_id, evaluator, api_key, entry, findings, checkpoint, search_deadline)
    except RetryableModelError as error:
        entry["model_search_error"] = str(error)
        print(f"Task {task_id} (proxy): {error} Continuing queued local experiments.", file=sys.stderr, flush=True)
    except TaskDeadlineExceeded:
        deadline_reached = True
    finally:
        try:
            if not args.plan:
                drain_local_queue(args, evaluator, entry, findings, checkpoint, search_deadline)
        except TaskDeadlineExceeded:
            deadline_reached = True
        entry["remaining"] = evaluator.remaining
        if needs_review:
            review_remaining(task, evaluator, entry, api_key, deadline)

    if not entry["remaining"]:
        entry["stop_reason"] = "full_coverage"
    elif deadline_reached:
        entry["stop_reason"] = "task_deadline"
    elif not evaluator.runnable:
        entry["stop_reason"] = "no_runnable_targets"
    elif "model_search_error" in entry:
        entry["stop_reason"] = "proxy_error"
    elif args.queue_only:
        entry["stop_reason"] = "local_queue_finished"
    elif args.plan:
        entry["stop_reason"] = "offline_plan_finished"
    else:
        entry["stop_reason"] = "round_budget_exhausted"
    entry.pop("stage")


def search_rounds(args, task, task_id, evaluator, api_key, entry, findings, checkpoint, deadline):
    rounds = entry["rounds"]
    catalog = evaluator.experiments
    if args.experiment_kind:
        prefix = '{"kind":' + json.dumps(args.experiment_kind) + ','
        catalog = tuple(schema for schema in catalog if schema.startswith(prefix))
    if evaluator.runnable and args.experiment_only and not catalog:
        raise ValueError("No locally verifiable experiment tool is available for this task.")
    catalog = catalog if args.experiment_trials else ()
    initial = request_payload(task, max_tokens=args.max_output_tokens, recipes=evaluator.recipes,
                              candidates=evaluator.runnable,
                              experiments=catalog,
                              experiment_only=args.experiment_only)
    entry["model_context"] = initial["messages"][0]["content"]
    has_reply = any("reply" in r for r in rounds)
    for _ in range(args.feedback_rounds + (not has_reply)):
        if not evaluator.runnable:
            break
        bounded_timeout(1, deadline)
        number = len(rounds) + 1
        candidates = evaluator.runnable
        offset = 2 * sum("reply" in r for r in rounds) % len(candidates)
        focus = (candidates[offset:] + candidates[:offset])[:2]
        payload = initial
        if rounds:
            outcomes, history = feedback_evidence(rounds, candidates)
            payload = feedback_payload(initial, outcomes, candidates, history, focus,
                                       experiments=catalog,
                                       experiment_only=args.experiment_only)
        entry["stage"] = "model"
        current = {"number": number, "new_findings": [], "outcomes": [], "transport_attempts": [],
                   "phase": "feedback" if any("reply" in r for r in rounds) else "first_request",
                   "focus_candidates": focus if rounds else candidates, "prompt": payload["messages"][-1]["content"]}
        rounds.append(current)
        print(f"Task {task_id}, request {number}: {len(evaluator.runnable)} candidates.",
              file=sys.stderr, flush=True)
        queued = (args.experiment_kind in (None, "exhaustive_arrays")
                  and pending_exhaustive(rounds, evaluator.runnable))
        remote_deadline = deadline - 20 if queued else deadline
        reply, current["model"] = ask_with_retries(payload, api_key, args.transport_retries,
                                                   current["transport_attempts"],
                                                   timeout=args.model_timeout, deadline=remote_deadline)
        current["reply"] = reply
        entry["stage"] = "local_check"
        try:
            proposals = parse_reply(reply, finish_reason=current["model"].get("finish_reason"))
        except ValueError as error:
            current["parse_error"] = str(error)
        else:
            planned = [{**p, "proposal_index": index} for index, p in enumerate(proposals, 1)
                       if isinstance(p, dict) and isinstance(p.get("experiment"), dict)
                       and p["experiment"].get("kind") == "exhaustive_arrays"
                       and args.experiment_kind in (None, "exhaustive_arrays")]
            if planned:
                current["planned_experiments"] = planned
                checkpoint()
            check_round(args, evaluator, proposals, current, entry, findings, deadline)

        entry["remaining"] = evaluator.remaining
        current["remaining"] = list(entry["remaining"])
        checkpoint()

def run_batch(args, api_key: str, report_path: Path) -> dict:
    with args.archive.open("rb") as archive:
        digest = file_digest(archive, "sha256").hexdigest()
    tasks, findings, official = import_reports(args.resume_from, digest, args.tasks)
    official.update(args.skip_targets)
    report = {
        "input_archive": str(args.input_source), "input_sha256": digest, "model": MODEL,
        "max_feedback_rounds": args.feedback_rounds, "tasks_requested": args.tasks,
        "max_output_tokens": args.max_output_tokens, "transport_retries": args.transport_retries,
        "runtime_budget_seconds": args.runtime_budget, "task_budget_seconds": args.task_seconds,
        "judge_mode": args.judge,
        "experiment_trials": args.experiment_trials, "experiment_seconds": args.experiment_seconds,
        "experiment_only": args.experiment_only, "experiment_kind": args.experiment_kind,
        "queue_only": args.queue_only,
        "resumed_from": [str(path) for path in args.resume_from],
        "tasks": tasks, "verified": 0, "archive": str(args.output),
    }
    if args.plan:
        report["plan"] = str(args.plan)
    # Claim this output name before the first request, also for concurrent launches.
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    saved_count = -1

    def checkpoint():
        nonlocal saved_count
        if saved_count != len(findings):
            with TemporaryDirectory(dir=args.output.parent, prefix="qwen-zip-") as directory:
                temporary = Path(directory) / args.output.name
                write_countertests(temporary, findings)
                temporary.replace(args.output)
            saved_count = len(findings)
        report["verified"] = len(findings)
        for task in report["tasks"].values():
            task["summary"] = summarize(task["rounds"])
            task["local_tl_candidates"] = timeout_candidates(task["rounds"])
        report["summary"] = summarize(r for t in report["tasks"].values() for r in t["rounds"])
        report["new_run_summary"] = summarize(r for t in report["tasks"].values()
                                              for r in t["rounds"] if not r.get("imported"))
        save_report(report_path, report)

    checkpoint()
    reserved = SUBMIT_RESERVE_SECONDS if args.submit else 5
    work_deadline = args.deadline - reserved
    for index, task_id in enumerate(args.tasks):
        entry = tasks.setdefault(str(task_id), {"rounds": [], "found": {}})
        entry.update(stage="prepare",
                     officially_covered=sorted(name for name in official if name.startswith(f"{task_id}-")))
        directory = None
        try:
            now = monotonic()
            share = (work_deadline - now) / (len(args.tasks) - index)
            deadline = now + min(args.task_seconds, share)
            bounded_timeout(1, deadline)
            directory = TemporaryDirectory(prefix=f"qwen-task-{task_id}-")
            run_task(args, task_id, Path(directory.name).resolve(), api_key, entry, findings, checkpoint, deadline)
        except TaskDeadlineExceeded:
            entry["stop_reason"] = "task_deadline"
            entry.pop("stage", None)
        except RUN_ERRORS as error:
            entry.update(error=str(error), stop_reason="error")
            print(f"Task {task_id} ({entry['stage']}): {error}", file=sys.stderr, flush=True)
        finally:
            if directory is not None:
                warning = cleanup_task_directory(directory)
                if warning is not None:
                    entry["cleanup_warning"] = warning
            checkpoint()
        print(f"Task {task_id}: {len(entry['found'])} locally confirmed.", file=sys.stderr, flush=True)
    return report


def prepare_judge_submission(output, report):
    extras = {}
    with ZipFile(output) as archive:
        verified = {name: (archive.read(name), {}) for name in archive.namelist()}
    for entry in report["tasks"].values():
        skipped = set(entry.get("officially_covered", []))
        by_round = {current["number"]: current for current in entry["rounds"]}
        for target, evidence in entry.get("local_tl_candidates", {}).items():
            if target in skipped or f"{target}.in" in verified:
                continue
            first = by_round[evidence["round"]]
            outcome = next(o for o in first["outcomes"] if o["index"] == evidence["input_index"])
            data = outcome["stdin"].encode("utf-8")
            if sha256(data).hexdigest() == evidence["input_sha256"]:
                extras[f"{target}.in"] = (data, {"source": "local_cpu_candidate", **evidence})
        for target, case in entry.get("model_review_candidates", {}).items():
            name = f"{target}.in"
            if target not in skipped and name not in verified and name not in extras:
                extras[name] = (case["stdin"].encode("utf-8"), {"source": "model_review", **case})
    if not extras:
        return output, len(verified)
    submission_output = output.with_suffix(".submission.zip")
    write_countertests(submission_output, verified | extras)
    report["submission_candidates"] = {name: evidence for name, (_, evidence) in extras.items()}
    report["submission_archive"] = str(submission_output)
    return submission_output, len(verified) + len(extras)


def upload_and_wait(output: Path, api_key: str, report: dict, report_path: Path, *, deadline: float) -> None:
    submission = report.setdefault("submission", {})
    submission_id = submission.get("id")
    if not submission_id:
        response = client.submit(output, api_key, timeout=bounded_timeout(25, deadline))
        submission["response"] = response
        submission_id = client.submission_identifier(response)
        submission["id"] = submission_id
        save_report(report_path, report)
        if not submission_id:
            raise RuntimeError("Upload returned no recognizable submission ID. See the report for the response.")

    print(f"Submission ID: {submission_id}", file=sys.stderr, flush=True)
    last_phase = None
    while deadline - monotonic() > 2:
        try:
            response = client.status(submission_id, api_key, timeout=bounded_timeout(8, deadline - 1))
        except (OSError, RuntimeError) as error:
            submission["status_error"] = str(error)
            save_report(report_path, report)
            break
        record = client.submission_record(response)
        submission["status"] = response
        save_report(report_path, report)
        phase = str(record.get("status") or record.get("state") or "unknown").lower()
        if phase != last_phase:
            print(f"Platform status: {phase}", file=sys.stderr, flush=True)
            last_phase = phase
        if phase in TERMINAL_STATES or record.get("finished_at") or record.get("completed_at"):
            return
        sleep(min(4, max(0, deadline - monotonic() - 1)))
    print("The platform has the archive. Resume checking with --upload-only.", file=sys.stderr)


def main():
    started = monotonic()
    with ExitStack() as resources:
        return run_cli(started, resources)


def run_cli(started, resources):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", "--input", type=Path, default=Path("problems.zip"),
                        help="ZIP, single task directory, or extracted directory of numbered tasks.")
    parser.add_argument("--output", type=Path, default=Path("qwen-contest.zip"))
    parser.add_argument("--tasks", type=int, nargs="+", help="Task IDs (default: all tasks in the ZIP).")
    parser.add_argument("--feedback-rounds", type=int, default=8,
                        help="Feedback rounds per task in this invocation (0–20, default: 8).")
    parser.add_argument("--max-output-tokens", type=int, default=8192,
                        help="Maximum output tokens per model reply (1–8192, default: 8192).")
    parser.add_argument("--transport-retries", type=int, choices=range(3), default=2,
                        help="Retries of a transient model request (default: 2).")
    parser.add_argument("--experiment-trials", type=int, default=96,
                        help="Maximum generated local trials per round (0–256, default: 96).")
    parser.add_argument("--experiment-seconds", type=float, default=55,
                        help="Seconds allowed to start new experiment trials per round (default: 55).")
    parser.add_argument("--experiment-only", action="store_true",
                        help="Require model-directed batch experiments in every proposal.")
    parser.add_argument("--experiment-kind", metavar="KIND",
                        help="Require one available experiment kind, e.g. exhaustive_arrays.")
    parser.add_argument("--queue-only", action="store_true",
                        help="Continue saved exhaustive experiments without contacting Qwen.")
    parser.add_argument("--plan", type=Path, metavar="JSON",
                        help="Run a JSON array of target-scoped experiments locally without Qwen.")
    parser.add_argument("--resume-from", type=Path, nargs="+", default=[], metavar="REPORT",
                        help="Import findings and tried inputs from .report.json files for the same archive.")
    parser.add_argument("--skip-targets", nargs="+", default=[], metavar="TASK-SOLUTION",
                        help="Exclude solution IDs already accepted by the judge.")
    parser.add_argument("--wall-timeout", type=float, help="Local wall-clock seconds per run.")
    parser.add_argument("--reference-timeout", type=float, help="Separate local wall timeout for the reference.")
    parser.add_argument("--model-timeout", type=float, default=80,
                        help="Seconds per proxy attempt, bounded by the remaining task budget.")
    parser.add_argument("--task-seconds", type=float, default=350,
                        help="Search and review seconds per task (default: 350). Longer local research is allowed.")
    parser.add_argument("--runtime-budget", type=float,
                        help="Set the total wall-clock budget. Local research can use up to 1800 seconds.")
    parser.add_argument("--cxx", default="g++", help="GNU C++ compiler (default: g++).")
    parser.add_argument("--python", help="Python executable for contest solutions. Use Python 3.12.3 to match the judge.")
    parser.add_argument("--submit", action="store_true", help="Upload the verified ZIP and check its status.")
    parser.add_argument("--judge", action="store_true",
                        help="Unattended judging mode. Automatically submit via client.py within the time limits.")
    parser.add_argument("--upload-only", action="store_true",
                        help="Use a saved ZIP and report. A new upload also requires --submit.")
    args = parser.parse_args()
    if args.experiment_kind:
        args.experiment_only = True
    if args.judge:
        args.submit = True
    report_path = args.output.with_suffix(".report.json")

    try:
        if args.plan and (args.queue_only or args.submit or args.upload_only):
            parser.error("--plan is a local run and has its own experiment list.")
        if args.plan and not args.experiment_trials:
            parser.error("--plan requires a positive --experiment-trials.")
        args.plan_proposals = load_plan(args.plan) if args.plan else {}
        if args.queue_only and (args.judge or args.submit or args.upload_only or not args.resume_from):
            parser.error("--queue-only runs locally and requires --resume-from.")
        if args.upload_only:
            if not args.output.is_file() or not report_path.is_file():
                parser.error("The ZIP and its report are required for --upload-only.")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not report.get("submission", {}).get("id") and not args.submit:
                parser.error("Use --submit --upload-only to upload a saved ZIP.")
            if not report.get("verified") and not (report.get("submission_archive") or report.get("submission")):
                parser.error("The saved report has no locally confirmed countertests.")
            ceiling = 360
        else:
            if not 0 <= args.feedback_rounds <= 20:
                parser.error("--feedback-rounds must be between 0 and 20.")
            if not 1 <= args.max_output_tokens <= 8192:
                parser.error("--max-output-tokens must be between 1 and 8192.")
            if not 0 <= args.experiment_trials <= 256:
                parser.error("--experiment-trials must be between 0 and 256.")
            if args.experiment_only and not args.experiment_trials:
                parser.error("--experiment-only requires a positive --experiment-trials.")
            if not 0 < args.experiment_seconds <= 300:
                parser.error("--experiment-seconds must be greater than 0 and at most 300.")
            max_task_seconds = 350 if args.judge or args.submit else 1800
            if not 0 < args.model_timeout <= 120 or not 0 < args.task_seconds <= max_task_seconds:
                parser.error(f"--model-timeout must be in (0, 120] and --task-seconds in (0, {max_task_seconds}].")
            if any(not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", name) for name in args.skip_targets):
                parser.error("--skip-targets expects IDs like 4-4.")
            if args.output.exists() or report_path.exists() or args.output == report_path:
                parser.error("Output already exists or conflicts with the report. Use another --output.")
            if args.wall_timeout is not None and not (isfinite(args.wall_timeout) and args.wall_timeout > 0):
                parser.error("--wall-timeout must be a finite positive number.")
            if args.reference_timeout is not None and not (
                isfinite(args.reference_timeout) and args.reference_timeout > 0
            ):
                parser.error("--reference-timeout must be a finite positive number.")
            if not args.output.parent.is_dir():
                parser.error("Output directory does not exist.")
            args.input_source = args.archive
            if args.archive.is_dir():
                folder = Path(resources.enter_context(TemporaryDirectory(prefix="qwen-input-")))
                args.archive = pack_task_directory(args.archive, folder / "tasks.zip")
            available = discover_tasks(args.archive)
            args.tasks = list(dict.fromkeys(args.tasks or args.plan_proposals or available))
            if args.plan and set(args.tasks) - args.plan_proposals.keys():
                parser.error("Each selected task must have proposals in --plan.")
            missing = set(args.tasks).difference(available)
            if missing:
                parser.error(f"Unknown task IDs {sorted(missing)}. Available: {list(available)}.")
            ceiling = min(1800, 360 * len(args.tasks))
        args.runtime_budget = ceiling if args.runtime_budget is None else args.runtime_budget
        max_budget = ceiling if args.submit or args.upload_only else 1800
        if not 0 < args.runtime_budget <= max_budget:
            parser.error(f"--runtime-budget must be greater than 0 and at most {max_budget}.")
        args.deadline = started + args.runtime_budget
        if args.judge and curl_binary() is None:
            parser.error("Install curl for a bounded network transport in judging mode.")
        if ((args.judge and not args.upload_only) or args.plan) and args.output.with_suffix(".submission.zip").exists():
            parser.error("Submission ZIP already exists. Choose another --output.")

        api_key = "" if args.queue_only or args.plan else get_api_key(interactive=not args.judge)
        if not args.upload_only:
            report = run_batch(args, api_key, report_path)
        upload_path = Path(report.get("submission_archive", args.output))
        count = report.get("verified", 0)
        if (args.judge and not args.upload_only) or args.plan:
            upload_path, count = prepare_judge_submission(args.output, report)
        if (args.submit or args.upload_only) and (count or report.get("submission_archive")):
            try:
                upload_and_wait(upload_path, api_key, report, report_path, deadline=args.deadline - 2)
            except (OSError, ValueError, RuntimeError) as error:
                report.setdefault("submission", {})["error"] = str(error)
                save_report(report_path, report)
                raise
        report["elapsed_seconds"] = round(monotonic() - started, 3)
        save_report(report_path, report)
        print(json.dumps({
            "verified": report["verified"], "archive": str(args.output),
            "report": str(report_path), "summary": report.get("summary"),
            "new_run_summary": report.get("new_run_summary"),
            "elapsed_seconds": report["elapsed_seconds"],
            "submission_archive": report.get("submission_archive"),
            "submission": report.get("submission"),
        }, ensure_ascii=False, indent=2))
        if any(t.get("error") or t.get("compile_errors") for t in report["tasks"].values()):
            return 1
        return 0
    except CLI_ERRORS as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
