"""Reconstruct bounded local exhaustive work from an agent report."""

from collections import defaultdict
from dataclasses import dataclass

from contest_experiments import MAX_VARIATIONS, number, numbers


COMPLETE_VERDICTS = {
    "same_answer", "accepted_by_checker", "wrong_answer", "runtime_error",
    "unverified_mismatch", "unverified_runtime_error", "local_wall_timeout",
}


@dataclass(frozen=True)
class ExhaustiveWork:
    target: str
    hypothesis: str
    lengths: tuple[int, ...]
    alphabet: tuple[int, ...]
    start: int
    stop: int
    batch_size: int

    @property
    def key(self) -> tuple:
        # Order matters for lengths because the generator traverses them in the given order.
        return self.target, self.lengths, self.alphabet

    def proposal(self, start: int, stop: int, slice_batches: int) -> dict:
        batch_size = min(self.batch_size, stop - start)
        return {
            "target": self.target,
            "hypothesis": self.hypothesis,
            "experiment": {
                "kind": "exhaustive_arrays",
                "lengths": list(self.lengths),
                "alphabet": list(self.alphabet),
                "offset": start,
                "batch_size": batch_size,
                "count": min(slice_batches, (stop - start) // batch_size),
            },
        }


def exhaustive_work(proposal: dict) -> ExhaustiveWork | None:
    if not isinstance(proposal, dict):
        return None
    spec = proposal.get("experiment")
    target = proposal.get("target")
    hypothesis = proposal.get("hypothesis")
    if (not isinstance(spec, dict) or spec.get("kind") != "exhaustive_arrays"
            or not isinstance(target, str) or not isinstance(hypothesis, str) or not hypothesis.strip()):
        return None

    try:
        lengths = tuple(dict.fromkeys(numbers(spec.get("lengths"), "lengths", 11, 2, 12)))
        alphabet = tuple(sorted(set(numbers(spec.get("alphabet"), "alphabet", 8, 0, 262143))))
        batch_size = number(spec, "batch_size", 1, 1024, 128)
        count = number(spec, "count", 1, MAX_VARIATIONS, 16)
        number(spec, "seed", 0, 2**32 - 1, 0)
        total = sum(len(alphabet) ** length for length in lengths)
        start = number(spec, "offset", 0, total - 1, 0)
    except ValueError:
        return None
    if "size_boundary" in spec:
        return None
    return ExhaustiveWork(target, hypothesis, lengths, alphabet, start,
                          min(total, start + count * batch_size), batch_size)


def missing_ranges(start, stop, covered):
    """Yield half-open gaps within one requested interval."""
    for left, right in sorted(covered):
        if right <= start:
            continue
        if left >= stop:
            break
        if left > start:
            yield start, left
        start = right
    if start < stop:
        yield start, stop


def verdict_is_complete(outcome, target):
    return (outcome.get("status") == "checked"
            and outcome.get("targets", {}).get(target, {}).get("status") in COMPLETE_VERDICTS)


def trial_digests(outcome):
    return tuple(digest for key in ("proposal_sha256", "sha256")
                 if isinstance(digest := outcome.get(key), str))


def covered_ranges(work, experiment, outcomes, successful_trials):
    summary = experiment.get("experiment_summary", {})
    proposal_index = experiment.get("proposal_index")
    matching = [outcome for outcome in outcomes if proposal_index is not None
                and outcome.get("experiment_index") == proposal_index]
    if matching:
        for outcome in matching:
            index = outcome.get("variation")
            if type(index) is not int or index <= 0:
                continue
            duplicate = (outcome.get("status") == "duplicate"
                         and any((work.target, digest) in successful_trials
                                 for digest in trial_digests(outcome)))
            if verdict_is_complete(outcome, work.target) or duplicate:
                start = work.start + (index - 1) * work.batch_size
                if start < work.stop:
                    yield start, min(work.stop, start + work.batch_size)
    else:
        # A compact historical summary can still prove a contiguous checked prefix.
        checked = summary.get("cases_checked")
        evaluated = summary.get("evaluated")
        target_statuses = summary.get("target_statuses", {})
        if (type(checked) is int and checked > 0 and type(evaluated) is int
                and summary.get("statuses") == {"checked": evaluated}
                and target_statuses.keys() <= COMPLETE_VERDICTS):
            yield work.start, min(work.stop, work.start + checked)


def pending_exhaustive(rounds, runnable, *, slice_batches=8) -> list[dict]:
    """Offer slices of requested exhaustive ranges that lack recorded coverage."""
    if type(slice_batches) is not int or not 1 <= slice_batches <= MAX_VARIATIONS:
        raise ValueError(f"slice_batches must be in 1..{MAX_VARIATIONS}.")
    targets = set(runnable)
    successful_trials = {
        (target, digest)
        for round_info in rounds
        for outcome in round_info.get("outcomes", ())
        for target in outcome.get("targets", {})
        if target in targets and verdict_is_complete(outcome, target)
        for digest in trial_digests(outcome)
    }
    requested, covered = [], defaultdict(list)
    for round_info in rounds:
        for proposal in round_info.get("planned_experiments", ()):
            work = exhaustive_work(proposal)
            if work and work.target in targets:
                requested.append(work)
                if "proposal_index" in proposal:
                    covered[work.key].extend(covered_ranges(
                        work, proposal, round_info.get("outcomes", ()), successful_trials,
                    ))
        for experiment in round_info.get("experiments", ()):
            if experiment.get("status") != "experiment_checked":
                continue
            work = exhaustive_work(experiment)
            if work and work.target in targets:
                requested.append(work)
                covered[work.key].extend(covered_ranges(
                    work, experiment, round_info.get("outcomes", ()), successful_trials,
                ))

    pending = []
    for work in requested:
        claimed = covered[work.key]
        for start, stop in tuple(missing_ranges(work.start, work.stop, claimed)):
            pending.append(work.proposal(start, stop, slice_batches))
            claimed.append((start, stop))
    return pending
