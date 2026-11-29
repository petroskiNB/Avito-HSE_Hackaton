"""Evaluate model-proposed stdin, retaining evidence and coverage across rounds."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

from contest_cpu import cpu_seconds
from contest_experiments import MAX_EXPERIMENT_BYTES, experiment_options
from contest_profiles import statement_profile
from contest_recipes import MAX_RECIPE_BYTES, expand_recipe, recipe_options
from local_judge import Task, TaskDeadlineExceeded, bounded_timeout, prepare, run


MAX_INPUT_BYTES = 16_000
PREVIEW_BYTES = 350


def preview(data):
    prefix = data[:PREVIEW_BYTES].decode("utf-8", errors="replace")
    return prefix + ("…" if len(data) > PREVIEW_BYTES else "")


def preview_complete(data):
    return len(data) <= PREVIEW_BYTES and preview(data).encode("utf-8") == data


class Evaluator:
    def __init__(self, task_id: int, task: Task, workdir: Path, *, cxx="g++", python=None, public=False,
                 timeout=None, reference_timeout=None, skip=(), deadline: float | None = None):
        self.workdir = workdir.resolve()
        self.deadline = deadline
        bounded_timeout(60, self.deadline)
        self.seen = {}
        self.proposed = set()
        self.compile_errors = {}
        self.commands = {}
        self.profile = statement_profile(task.statement)
        self.profile_name = self.profile.name if self.profile else None
        self.recipes = recipe_options(self.profile_name)
        self.cpu_attempts = {}
        self.normalize = self.profile.normalize if self.profile else None
        self.local_checker = self.profile.accepts if self.profile else None
        default_timeout = 2.0
        validation = comparison = "unavailable"
        if self.profile:
            validation = comparison = f"local statement rules ({self.profile.name})"
        if public and task.public_task_id is not None:
            from public_search import CHECKERS, LOCAL_TIMEOUTS
            import qwen_numeric_inputs
            import qwen_structured_inputs

            public_id = task.public_task_id
            module = qwen_structured_inputs if public_id in {3, 7, 8, 10} else qwen_numeric_inputs
            self.normalize = lambda text: module.normalize(public_id, text)
            self.local_checker = CHECKERS.get(public_id, lambda _d, a, b: a.split() == b.split())
            default_timeout = LOCAL_TIMEOUTS.get(public_id, default_timeout)
            validation = f"local public input rules ({public_id})"
            comparison = ("local public semantic checker" if public_id in CHECKERS
                          else "token comparison for reviewed public task")

        self.timeout = default_timeout if timeout is None else timeout
        self.reference_timeout = self.timeout if reference_timeout is None else reference_timeout
        standard = "c++17"
        system_python = Path("/usr/bin/python3")
        if python is None:
            python = (str(system_python) if sys.platform.startswith("linux") and system_python.is_file()
                      else sys.executable)

        def prepare_program(source):
            return prepare(source, cxx, standard=standard, deadline=deadline, judge_python=python)

        self.validator = prepare_program(task.validator) if task.validator else None
        self.checker = prepare_program(task.checker) if task.checker else None
        self.reference = prepare_program(task.reference)
        for path in task.targets:
            if path.stem in skip:
                continue
            try:
                self.commands[path.stem] = prepare_program(path)
            except TaskDeadlineExceeded:
                raise
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                self.compile_errors[path.stem] = str(error)
        limit = re.search(r"(\d+(?:[.,]\d+)?)\s+секунд[а-я]*\s+CPU", task.statement)
        self.policy = {
            "input_validator": f"organizer: {task.validator.name}" if self.validator else validation,
            "output_checker": f"organizer: {task.checker.name}" if self.checker else comparison,
            "input_validation_available": bool(self.validator or self.normalize),
            "output_check_available": bool(self.checker or self.local_checker),
            "local_wall_timeout_seconds": self.timeout,
            "reference_wall_timeout_seconds": self.reference_timeout,
            "statement_cpu_limit_seconds": float(limit[1].replace(",", ".")) if limit else None,
            "cpu_time_measured": False,
            "cpp_standard": standard,
            "python_executable": python,
            "max_proposal_bytes": MAX_INPUT_BYTES,
        }
        self.template_experiments = (self.policy["input_validation_available"]
                                     and self.policy["output_check_available"])
        self.experiments = experiment_options(self.profile_name, template=self.template_experiments)

    @property
    def runnable(self):
        return list(self.commands)

    @property
    def remaining(self):
        return sorted(self.commands.keys() | self.compile_errors.keys())

    @contextmanager
    def until(self, deadline):
        previous_deadline = self.deadline
        if deadline is not None and (previous_deadline is None or deadline < previous_deadline):
            self.deadline = deadline
        try:
            yield
        finally:
            self.deadline = previous_deadline

    def run(self, command, data, *, timeout=None):
        return run(command, data, self.workdir, self.timeout if timeout is None else timeout,
                   deadline=self.deadline)

    def check_output(self, data, reference, output):
        bounded_timeout(self.timeout, self.deadline)
        if self.checker:
            paths = [self.workdir / f"judge-{name}.txt" for name in ("input", "output", "answer")]
            for path, content in zip(paths, (data, output, reference), strict=True):
                path.write_bytes(content)
            result = self.run((*self.checker, *map(str, paths)), b"")
            if result.returncode is None:
                raise RuntimeError("Organizer checker exceeded its local wall-clock limit.")
            message = preview(result.stderr or result.stdout)
            if result.returncode not in (0, 1, 2) or b"Traceback (most recent call last):" in result.stderr:
                raise RuntimeError(f"Checker failed with exit {result.returncode}. {message}")
            return result.returncode == 0, message
        if self.local_checker:
            return self.local_checker(data, reference, output), ""
        return None, "No output checker or reviewed output semantics."

    def measure_timeouts(self, feedback, data):
        limit = self.policy["statement_cpu_limit_seconds"]
        if not limit or not self.policy["input_validation_available"] or not self.policy["output_check_available"]:
            return
        reference_cpu = None
        wall_limit = max(self.timeout, 2 * limit)
        for name, evidence in feedback["targets"].items():
            slow_answer = (evidence["status"] in {"same_answer", "accepted_by_checker"}
                           and evidence.get("wall_seconds", 0) >= limit)
            if (not (slow_answer or evidence["status"] == "local_wall_timeout") or name not in self.commands
                    or "cpu_seconds" in evidence or self.cpu_attempts.get(name, 0) >= 2):
                continue
            try:
                # Reserve time for both measurements, and keep completed WA/RE
                # evidence even if the budget expires during optional CPU work.
                budget = wall_limit * (2 if reference_cpu is None else 1)
                if bounded_timeout(budget, self.deadline) < budget:
                    return
                self.cpu_attempts[name] = self.cpu_attempts.get(name, 0) + 1
                if reference_cpu is None:
                    reference_cpu = cpu_seconds(self.reference, data, self.workdir, wall_limit, deadline=self.deadline)
                measured = cpu_seconds(self.commands[name], data, self.workdir, wall_limit, deadline=self.deadline)
            except TaskDeadlineExceeded:
                return
            except (OSError, ImportError, NotImplementedError) as error:
                evidence["cpu_measurement_error"] = str(error)
                continue
            evidence.update(cpu_seconds=round(measured, 4),
                            reference_cpu_seconds=round(reference_cpu, 4),
                            local_cpu_limit_exceeded=measured > limit and reference_cpu < limit)
            self.policy["cpu_time_measured"] = True

    def restore_trial(self, outcome):
        scope = outcome.get("tested_target")
        if "proposal_sha256" in outcome:
            self.proposed.add((outcome["proposal_sha256"], scope))
        elif "stdin" in outcome and "sha256" not in outcome:
            self.proposed.add((sha256(outcome["stdin"].encode("utf-8")).hexdigest(), scope))
        if "sha256" in outcome:
            self.seen.setdefault(outcome["sha256"], set()).update(
                name for name, evidence in outcome["targets"].items() if evidence["status"] != "checker_error"
            )
        if outcome["status"] == "checked" and "stdin" in outcome:
            self.measure_timeouts(outcome, outcome["stdin"].encode("utf-8"))

    def evaluate(self, proposal, *, only_target=None, retry_inconclusive=False):
        bounded_timeout(self.timeout, self.deadline)
        feedback = {"targets": {}}
        findings = {}
        max_bytes = MAX_EXPERIMENT_BYTES if only_target else MAX_INPUT_BYTES
        if only_target:
            feedback["tested_target"] = only_target
        if isinstance(proposal, dict):
            for key, length in (("target", 60), ("hypothesis", 300)):
                if isinstance(proposal.get(key), str):
                    feedback[key] = proposal[key][:length]
            if "recipe" in proposal:
                feedback["recipe"] = proposal["recipe"]
                try:
                    if "stdin" in proposal:
                        raise ValueError("Supply either stdin or recipe.")
                    proposal = expand_recipe(self.profile_name, proposal["recipe"])
                    max_bytes = MAX_RECIPE_BYTES
                except ValueError as error:
                    return {**feedback, "status": "invalid_input", "reason": str(error)}, findings
            else:
                proposal = proposal.get("stdin")
        if not isinstance(proposal, str):
            return {**feedback, "status": "invalid_input", "reason": "A proposal must be a stdin string."}, findings
        try:
            text = proposal.replace("\r\n", "\n")
            if text and not text.endswith("\n"):
                text += "\n"
            data = text.encode("utf-8")
            if len(data) > max_bytes:
                return {**feedback, "status": "input_budget_exceeded", "bytes": len(data),
                        "reason": f"Local proposal budget is {max_bytes} bytes."}, findings
            feedback["stdin"] = text
            raw_digest = sha256(data).hexdigest()
            feedback["proposal_sha256"] = raw_digest
            proposal_key = (raw_digest, only_target)
            if not retry_inconclusive and proposal_key in self.proposed:
                return {**feedback, "status": "duplicate"}, findings
            self.proposed.add(proposal_key)
            if self.normalize and not self.validator:
                data = self.normalize(text)
                if data is None:
                    raise ValueError("Input rejected by the reviewed public parser or its compact-model bounds.")
                feedback["stdin"] = data.decode("utf-8")
        except ValueError as error:
            return {**feedback, "status": "invalid_input", "reason": str(error)}, findings

        digest = sha256(data).hexdigest()
        feedback["sha256"] = digest
        selected = {name: command for name, command in self.commands.items()
                    if only_target is None or name == only_target}
        if not selected:
            return {**feedback, "status": "no_runnable_targets"}, findings
        seen_targets = self.seen.setdefault(digest, set())
        pending = selected.keys() - seen_targets
        if not pending:
            return {**feedback, "status": "duplicate"}, findings
        if self.validator:
            try:
                result = self.run(self.validator, data)
            except TaskDeadlineExceeded:
                self.proposed.discard(proposal_key)
                raise
            if result.returncode is None:
                return {**feedback, "status": "validator_error", "reason": "Local validator wall timeout."}, findings
            if result.returncode != 0:
                return {**feedback, "status": "validator_rejected", "returncode": result.returncode,
                        "reason": preview(result.stderr or result.stdout)}, findings

        try:
            reference = self.run(self.reference, data, timeout=self.reference_timeout)
        except TaskDeadlineExceeded:
            self.proposed.discard(proposal_key)
            raise
        feedback["reference_stdout"] = preview(reference.stdout)
        feedback["reference_stdout_complete"] = preview_complete(reference.stdout)
        feedback["reference_wall_seconds"] = round(reference.seconds, 4)
        if reference.returncode != 0:
            status = "reference_wall_timeout" if reference.returncode is None else "reference_error"
            return {**feedback, "status": status, "returncode": reference.returncode,
                    "reason": preview(reference.stderr)}, findings

        checker_input = data
        try:
            if self.validator and self.profile and not self.checker:
                # The organizer validator received the exact bytes passed to each
                # solution. The local semantic checker expects canonical rows.
                checker_input = self.profile.normalize(text)
            accepted, reason = self.check_output(checker_input, reference.stdout, reference.stdout)
        except TaskDeadlineExceeded:
            self.proposed.discard(proposal_key)
            raise
        except (ValueError, OSError, RuntimeError) as error:
            return {**feedback, "status": "checker_error", "reason": str(error)}, findings
        if accepted is False:
            return {**feedback, "status": "checker_error",
                    "reason": f"Checker rejected the reference output. {reason}".strip()}, findings

        valid = self.policy["input_validation_available"]
        for name in selected:
            if name not in pending:
                continue
            try:
                result = self.run(selected[name], data)
            except TaskDeadlineExceeded as error:
                self.proposed.discard(proposal_key)
                feedback.pop("proposal_sha256", None)
                return {**feedback, "status": "task_deadline", "reason": str(error)}, findings
            evidence = {"returncode": result.returncode, "wall_seconds": round(result.seconds, 4)}
            if result.returncode is None:
                status = "local_wall_timeout"
            elif result.returncode != 0:
                status = "runtime_error" if valid else "unverified_runtime_error"
                evidence["stderr"] = preview(result.stderr)
            else:
                try:
                    accepted, reason = self.check_output(checker_input, reference.stdout, result.stdout)
                except TaskDeadlineExceeded as error:
                    self.proposed.discard(proposal_key)
                    feedback.pop("proposal_sha256", None)
                    return {**feedback, "status": "task_deadline", "reason": str(error)}, findings
                except (ValueError, OSError, RuntimeError) as error:
                    status = "checker_error"
                    evidence["reason"] = str(error)
                else:
                    if accepted is None:
                        status = "same_answer" if result.stdout == reference.stdout else "unverified_mismatch"
                    elif accepted:
                        status = "same_answer" if result.stdout == reference.stdout else "accepted_by_checker"
                    else:
                        status = "wrong_answer" if valid else "unverified_mismatch"
                    if reason:
                        evidence["reason"] = reason
            evidence["status"] = status
            if status not in {"same_answer", "accepted_by_checker"}:
                evidence["stdout"] = preview(result.stdout)
                evidence["stdout_complete"] = preview_complete(result.stdout)
            feedback["targets"][name] = evidence
            if status != "checker_error":
                seen_targets.add(name)
            if status in {"wrong_answer", "runtime_error"}:
                findings[f"{name}.in"] = (data, {**evidence, "expected": feedback["reference_stdout"],
                                                 "input_sha256": digest})
                del self.commands[name]
        self.measure_timeouts(feedback, data)
        return {**feedback, "status": "checked"}, findings
