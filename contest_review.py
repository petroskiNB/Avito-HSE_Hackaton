"""Shortlist unverifiable local discrepancies for the official judge."""

import json

from qwen_baseline import MODEL


def review_cases(rounds, remaining):
    by_target = {name: [] for name in remaining}
    seen = set()
    for current in reversed(rounds):
        for outcome in current["outcomes"]:
            stdin = outcome.get("stdin")
            if stdin is None or len(stdin) > 4000 or not outcome.get("reference_stdout_complete"):
                continue
            for name, evidence in outcome["targets"].items():
                if name not in by_target or len(by_target[name]) >= 2:
                    continue
                status = evidence["status"]
                if status == "unverified_mismatch" and not evidence.get("stdout_complete"):
                    continue
                if status not in {"unverified_mismatch", "unverified_runtime_error"}:
                    continue
                key = (name, outcome.get("sha256"))
                if key in seen:
                    continue
                seen.add(key)
                by_target[name].append({
                    "target": name, "stdin": stdin, "reference_stdout": outcome["reference_stdout"],
                    "target_stdout": evidence.get("stdout", ""), "returncode": evidence["returncode"],
                    "local_status": status, "round": current["number"], "input_index": outcome["index"],
                })
    selected = [rows[rank] for rank in range(2) for rows in by_target.values() if rank < len(rows)][:8]
    return [{"id": i, **case} for i, case in enumerate(selected, 1)]


def review_payload(statement, cases):
    instructions = (
        "Independently review these observed runs using the task statement. Approve a case only if "
        "the complete input meets every stated constraint, and the target output necessarily violates "
        "the required answer or the target terminated with an error. If several answers are allowed, "
        "a difference from the reference is insufficient on its own. Reject uncertain cases. "
        'Return only {"approved":[{"id":1,"reason":"specific input and output argument"}]}. '
        "Use only supplied IDs and approve at most one case per solution."
    )
    message = instructions + "\n\nTask:\n" + statement + "\n\nObserved runs:\n" + json.dumps(cases, ensure_ascii=False)
    return {"model": MODEL, "max_tokens": 2048, "messages": [{"role": "user", "content": message}]}


def approved_cases(reply, cases):
    text = reply.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    result = json.loads(text)
    if not isinstance(result, dict) or not isinstance(result.get("approved"), list):
        raise ValueError("Expected a JSON object with an approved array.")
    by_id = {case["id"]: case for case in cases}
    chosen = {}
    for item in result["approved"]:
        if (not isinstance(item, dict) or type(item.get("id")) is not int
                or item["id"] not in by_id or not isinstance(item.get("reason"), str)
                or not item["reason"].strip()):
            continue
        case = by_id[item["id"]]
        chosen.setdefault(case["target"], {**case, "review_reason": item["reason"][:600]})
    return chosen
