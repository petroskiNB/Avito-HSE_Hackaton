"""Recover findings and duplicate filters from compatible contest reports."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import re


def import_reports(paths, archive_digest, selected):
    tasks, findings, official = {}, {}, set()
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        report_id = sha256(raw).hexdigest()
        if report.get("input_sha256") != archive_digest:
            raise ValueError(f"Resume report was produced for a different archive: {path}")
        status = (report.get("submission") or {}).get("status") or {}
        results = status.get("submission", status).get("results", {})
        if isinstance(results, dict):
            official.update(name for name, verdict in results.items() if verdict == "HACKED")
        for task_id in map(str, selected):
            saved = report["tasks"].get(task_id)
            if not saved:
                continue
            official.update(saved.get("officially_covered", []))
            entry = tasks.setdefault(task_id, {"rounds": [], "found": {}})
            by_number = {}
            existing = {r["origin"]: r for r in entry["rounds"]}
            for previous in saved["rounds"]:
                origin = previous.get("origin", f"{report_id}:{task_id}:{previous['number']}")
                current = existing.get(origin)
                if current is None:
                    current = deepcopy(previous)
                    current.update(number=len(entry["rounds"]) + 1, imported=True,
                                   origin=origin, new_findings=[],
                                   phase=previous.get("phase", "first_request" if previous["number"] == 1 else "feedback"))
                    entry["rounds"].append(current)
                by_number[previous["number"]] = current

            for name, evidence in saved["found"].items():
                if name in findings:
                    continue
                if not re.fullmatch(rf"{task_id}-[1-9][0-9]*\.in", name):
                    raise ValueError(f"Invalid countertest name in {path}: {name}")
                current = by_number.get(evidence["round"])
                if current is None:
                    raise ValueError(f"Missing round for {name} in {path}")
                outcome = next((o for o in current["outcomes"] if o["index"] == evidence["input_index"]), {})
                data = outcome.get("stdin", "").encode("utf-8")
                if sha256(data).hexdigest() != evidence["input_sha256"]:
                    raise ValueError(f"Countertest digest does not match for {name} in {path}")
                record = {**evidence, "round": current["number"]}
                findings[name] = (data, record)
                entry["found"][name] = record
                current["new_findings"].append(name)
    return tasks, findings, official


def compact_outcome(outcome, remaining):
    summary = {key: outcome[key] for key in ("index", "status", "target", "hypothesis", "recipe",
                                              "variation", "tested_size", "sha256", "reason",
                                              "reference_stdout", "reference_wall_seconds") if key in outcome}
    if "stdin" in outcome and "recipe" not in outcome:
        stdin = outcome["stdin"]
        summary["stdin"] = stdin[:480] + ("…" if len(stdin) > 480 else "")
    summary["targets"] = {name: result for name, result in outcome["targets"].items() if name in remaining}
    return summary


def feedback_evidence(rounds, remaining):
    completed = [r for r in rounds if "reply" in r or r.get("phase") in {"local_queue", "offline_plan"}]
    if not completed:
        return {"message": "No model reply has been evaluated yet."}, []
    latest = completed[-1]
    summaries = []
    for previous in completed[-6:-1]:
        outcomes = [o for o in previous["outcomes"] if "experiment_index" not in o]
        experiments = previous.get("experiments", [])
        counts = Counter(outcome["status"] for outcome in outcomes)
        counts.update(experiment["status"] for experiment in experiments)
        counts.update(f"{name}: {result['status']}" for outcome in outcomes
                      for name, result in outcome["targets"].items() if name in remaining)
        summaries.append({"round": previous["number"], "statuses": dict(counts),
                          "hypotheses": list(dict.fromkeys(o["hypothesis"] for o in [*outcomes, *experiments]
                                                          if "hypothesis" in o)),
                          "experiments": [{"kind": e["experiment"].get("kind"),
                                           "target": e["target"],
                                           "checked": e["experiment_summary"]["target_statuses"]}
                                          for e in experiments if e["status"] == "experiment_checked"],
                          "parse_error": previous.get("parse_error")})
    if "parse_error" in latest:
        return {"response_error": latest["parse_error"]}, summaries
    return [*(compact_outcome(o, remaining) for o in latest["outcomes"] if "experiment_index" not in o),
            *latest.get("experiments", [])], summaries
