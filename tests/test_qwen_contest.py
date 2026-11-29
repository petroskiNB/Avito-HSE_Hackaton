"""End-to-end checks with real subprocesses and a scripted model transport."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import qwen_contest as contest
from local_judge import discover_tasks, pack_task_directory
from contest_experiments import MAX_EXPERIMENT_BYTES, expand_experiment
from contest_profiles import Profile, blocks, integer_answer, segments, towers, tree
from contest_recipes import expand_recipe
from qwen_baseline import RetryableModelError, parse_reply


class ContestTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.archive = root / "input.zip"
        self.output = root / "result.zip"
        self.report = self.output.with_suffix(".report.json")

    def make_task(self, with_tools=True):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("1/statement.md", "Read a digit x in 0..3. Print x or -x.")
            archive.writestr("1/1-correct.py", "print(int(input()))")
            for number in (1, 2):
                archive.writestr(f"1/1-{number}.py",
                                 f"x = int(input())\nprint(99 if x == {number} else -x)")
            if with_tools:
                archive.writestr("1/validator.py",
                                 "import sys\nsys.exit(0 if sys.stdin.read().strip() in list('0123') else 1)")
                archive.writestr("1/checker.py", """
from pathlib import Path
import sys
x, output, answer = (int(Path(p).read_text()) for p in sys.argv[1:])
sys.exit(0 if answer == x and abs(output) == x else 1)
""")

    def cli(self, *flags):
        argv = ["qwen_contest.py", "--archive", str(self.archive), "--output", str(self.output), *flags]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return contest.main()

    def read_report(self):
        return json.loads(self.report.read_text(encoding="utf-8"))

    def test_feedback_uses_real_outcomes_and_checkpoints_then_stops(self):
        self.make_task()
        replies = [json.dumps({"tests": ["invalid", "1", "1\r\n"]}),
                   json.dumps({"tests": ["1\n", "2"]})]
        stats = {"usage": {"prompt_tokens": 50, "completion_tokens": 10}}
        def model(payload, _key, *, timeout):
            messages = payload["messages"]
            if len(messages) == 1:
                return replies[0], stats
            self.assertEqual([m["role"] for m in messages], ["user", "user"])
            feedback = json.loads(messages[1]["content"].splitlines()[-1])
            self.assertEqual(feedback["remaining_candidates"], ["1-2"])
            first = self.read_report()["tasks"]["1"]["rounds"][0]
            self.assertEqual(feedback["focus_candidates"], ["1-2"])
            self.assertEqual(feedback["earlier_rounds"], [])
            self.assertEqual([o["status"] for o in feedback["outcomes"]],
                             [o["status"] for o in first["outcomes"]])
            self.assertNotIn("1-1", feedback["outcomes"][1]["targets"])
            self.assertEqual([o["status"] for o in first["outcomes"]], ["validator_rejected", "checked", "duplicate"])
            targets = first["outcomes"][1]["targets"]
            self.assertEqual(targets["1-1"]["status"], "wrong_answer")
            self.assertEqual(targets["1-2"]["status"], "accepted_by_checker")
            with ZipFile(self.output) as bundle:
                self.assertEqual(bundle.namelist(), ["1-1.in"])
                self.assertEqual(bundle.read("1-1.in"), b"1\n")
            return replies[1], stats

        with patch.object(contest, "ask_qwen", side_effect=model) as ask, \
             patch.object(contest, "get_api_key", return_value="fixture"), \
             patch.object(contest, "upload_and_wait") as upload:
            self.assertEqual(self.cli(), 0)
            self.assertEqual(ask.call_count, 2)
            upload.assert_not_called()
        report = self.read_report()
        task = report["tasks"]["1"]
        self.assertEqual(report["verified"], 2)
        self.assertEqual(task["stop_reason"], "full_coverage")
        self.assertEqual(task["rounds"][1]["outcomes"][0]["status"], "duplicate")
        for group in ("first_request", "feedback"):
            self.assertEqual(task["summary"][group]["confirmed"], 1)
            self.assertEqual(task["summary"][group]["total_tokens"], 60)
        self.assertEqual(report["summary"]["total"]["total_tokens"], 120)
        with ZipFile(self.output) as bundle:
            self.assertEqual(sorted(bundle.namelist()), ["1-1.in", "1-2.in"])
            self.assertEqual(bundle.read("1-2.in"), b"2\n")

    def test_unknown_problem_exhausts_budget_without_counting_stdout_mismatches(self):
        self.make_task(with_tools=False)
        with patch.object(contest, "ask_qwen", return_value=('{"tests": ["1"]}', {})) as ask, \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "2"), 0)
            self.assertEqual(ask.call_count, 3)
        report = self.read_report()
        task = report["tasks"]["1"]
        self.assertEqual(task["stop_reason"], "round_budget_exhausted")
        self.assertFalse(task["policy"]["input_validation_available"])
        self.assertFalse(task["policy"]["output_check_available"])
        targets = task["rounds"][0]["outcomes"][0]["targets"]
        self.assertEqual(targets["1-1"]["status"], "unverified_mismatch")
        self.assertEqual(report["verified"], 0)
        self.assertIsNone(report["summary"]["total"]["total_tokens"])
        with ZipFile(self.output) as bundle:
            self.assertEqual(bundle.namelist(), [])

    def test_saved_results_require_submit_for_first_upload(self):
        with ZipFile(self.output, "w") as bundle:
            bundle.writestr("1-1.in", "1\n")
        self.report.write_text('{"verified": 1}', encoding="utf-8")
        with patch.object(contest, "get_api_key") as key, patch.object(contest, "upload_and_wait") as upload:
            with self.assertRaises(SystemExit) as caught:
                self.cli("--upload-only")
            self.assertEqual(caught.exception.code, 2)
            key.assert_not_called()
            upload.assert_not_called()

    def test_offline_plan_checks_only_the_selected_target_without_network(self):
        self.make_task()
        plan = self.output.with_name("plan.json")
        plan.write_text(json.dumps([{
            "target": "1-1", "hypothesis": "The implementation mishandles 1.",
            "experiment": {"kind": "template", "stdin": "{{x}}\n", "variables": {"x": [0, 1]}},
        }]), encoding="utf-8")
        with patch.object(contest, "get_api_key") as key, patch.object(contest, "ask_qwen") as ask, \
             patch.object(contest, "upload_and_wait") as upload:
            self.assertEqual(self.cli("--plan", str(plan)), 0)
            key.assert_not_called()
            ask.assert_not_called()
            upload.assert_not_called()

        report = self.read_report()
        self.assertEqual(report["new_run_summary"]["offline_plan"]["local_experiment_trials"], 2)
        self.assertEqual(report["new_run_summary"]["total"]["transport_attempts"], 0)
        self.assertEqual(report["tasks"]["1"]["remaining"], [])
        with ZipFile(self.output) as bundle:
            self.assertEqual(bundle.namelist(), ["1-1.in"])
            self.assertEqual(bundle.read("1-1.in"), b"1\n")

    def test_resume_imports_findings_and_deduplicates_with_transient_retry(self):
        self.make_task()
        with patch.object(contest, "ask_qwen", return_value=('{"tests":["1"]}', {})), \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "0"), 0)
        saved = self.report.with_name("prior.report.json")
        shutil.move(self.report, saved)
        self.output = self.output.with_name("resumed.zip")
        self.report = self.output.with_suffix(".report.json")
        stats = {"usage": {"prompt_tokens": 4, "completion_tokens": 2}}
        recovered = '{"tests":["1",{"target":"1-2","hypothesis":"boundary","stdin":"2"}]}'
        with patch.object(contest, "ask_qwen",
                          side_effect=[RetryableModelError("timeout"), (recovered, stats)]) as ask, \
             patch.object(contest, "get_api_key", return_value="fixture"), patch.object(contest, "sleep"):
            self.assertEqual(self.cli("--resume-from", str(saved), "--feedback-rounds", "1",
                                      "--max-output-tokens", "8192"), 0)
            self.assertEqual(ask.call_args_list[0].args, ask.call_args_list[1].args)
            self.assertEqual(ask.call_args.args[0]["max_tokens"], 8192)
        result = self.read_report()
        self.assertEqual(result["verified"], 2)
        self.assertEqual(result["new_run_summary"]["feedback"]["confirmed"], 1)
        self.assertEqual(result["new_run_summary"]["total"]["transport_attempts"], 2)
        self.assertEqual(result["new_run_summary"]["total"]["transport_errors"], 1)
        round_info = result["tasks"]["1"]["rounds"][1]
        self.assertEqual(round_info["outcomes"][0]["status"], "duplicate")
        self.assertEqual(round_info["outcomes"][1]["hypothesis"], "boundary")

    def test_recipe_and_truncated_object(self):
        self.assertEqual(expand_recipe("interesting segments", {"kind": "array", "n": 5, "pattern": [9, 2]}),
                         "1\n5\n9 2 9 2 9\n")
        with self.assertRaises(ValueError):
            expand_recipe("interesting segments", {"kind": "array", "n": 100001, "pattern": [9]})
        self.assertEqual(parse_reply('{"tests":[{"stdin":"1"}, {"stdin":"', finish_reason="length"),
                         [{"stdin": "1"}])

    def test_model_experiment_feedback_and_target_scoped_deduplication(self):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("1/statement.md", "Read arrays and print the sum of each array.")
            archive.writestr("1/1-correct.py", "input()\ninput()\nprint(sum(map(int, input().split())))")
            candidate = "input()\nn = int(input())\nprint(sum(map(int, input().split())) + (n == 3))"
            archive.writestr("1/1-1.py", candidate)
            archive.writestr("1/1-2.py", candidate)

        def model(payload, _key, *, timeout):
            self.assertIn("Local experiment tool.", payload["messages"][0]["content"])
            experiment = {"kind": "arrays", "count": 3, "sizes": [2, 4, 5], "alphabet": [1]}
            proposal = {"target": "1-1", "hypothesis": "An off-by-one at length three.",
                        "experiment": experiment}
            if len(payload["messages"]) == 1:
                return json.dumps({"tests": [proposal]}), {}
            feedback = json.loads(payload["messages"][-1]["content"].splitlines()[-1])
            row = feedback["outcomes"][0]
            self.assertEqual(row["status"], "experiment_checked")
            summary = row["experiment_summary"]
            self.assertEqual(summary["sizes_attempted"], [2, 4])
            self.assertEqual(summary["target_statuses"], {"same_answer": 2})
            self.assertEqual(summary["stop_reason"], "local_budget_exhausted")
            experiment["sizes"] = [2, 3]
            return json.dumps({"tests": [proposal, "1\n3\n1 1 1\n"]}), {}

        profile = Profile("interesting segments", segments, integer_answer)
        with patch("contest_evaluation.statement_profile", return_value=profile), \
             patch.object(contest, "ask_qwen", side_effect=model) as ask, \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "1", "--experiment-trials", "2"), 0)
            self.assertEqual(ask.call_count, 2)
        report = self.read_report()
        self.assertEqual(report["verified"], 2)
        rounds = report["tasks"]["1"]["rounds"]
        self.assertNotIn("stdin", rounds[0]["outcomes"][0])
        self.assertEqual(rounds[1]["outcomes"][0]["status"], "duplicate")
        self.assertEqual(report["summary"]["total"]["local_experiment_trials"], 4)
        with ZipFile(self.output) as bundle:
            self.assertEqual(bundle.read("1-1.in"), bundle.read("1-2.in"))

        # The generated winning stdin must remain recoverable after report compaction.
        _, imported, _ = contest.import_reports([self.report], report["input_sha256"], [1])
        self.assertEqual(set(imported), {"1-1.in", "1-2.in"})

    def test_experiment_families_are_deterministic_and_pass_statement_validators(self):
        profiles = [
            ("radio towers", towers, {"kind": "points", "shape": "grid", "sizes": [3, 19]}),
            ("radio towers", towers, {"kind": "point_scales", "points": [[-1, -1], [0, 0], [1, 1]],
                                     "scales": [1, 10000]}),
            ("red-black tree", tree, {"kind": "trees", "shape": "random", "sizes": [1, 8]}),
            ("construction blocks", blocks, {"kind": "layers", "sizes": [2, 9], "holes": 2}),
            ("construction blocks", blocks, {"kind": "stacked_blocks", "sizes": [1, 1000]}),
            ("interesting segments", segments, {"kind": "arrays", "sizes": [2, 8], "cases": 3}),
            ("interesting segments", segments, {"kind": "segment_stress", "sizes": [7501, 7502],
                                                  "mode": "distant_witness"}),
            ("interesting segments", segments, {"kind": "segment_stress", "sizes": [766, 1024],
                                                  "mode": "decreasing_pivots"}),
            ("interesting segments", segments, {"kind": "segment_stress", "sizes": [7, 30],
                                                  "mode": "sparse_maximum"}),
        ]
        for name, validator, settings in profiles:
            with self.subTest(profile=name):
                spec = {"count": 4, "seed": 73, **settings}
                count, inputs = expand_experiment(name, spec)
                variants = list(inputs)
                self.assertEqual(len(variants), count)
                self.assertEqual(variants, list(expand_experiment(name, spec)[1]))
                for _, stdin in variants:
                    self.assertTrue(validator(stdin))

    def test_block_sweep_allows_touching_faces_and_rejects_overlap(self):
        self.assertTrue(blocks("3 3 3\n0 0 1 2 2 2\n2 0 0 3 2 2\n0 0 0 2 2 1\n"))
        with self.assertRaisesRegex(ValueError, "interiors"):
            blocks("3 3 3\n0 0 1 2 2 2\n2 0 0 3 2 2\n0 0 0 2 2 2\n")

    def test_generic_template_uses_only_model_supplied_values(self):
        spec = {"kind": "template", "stdin": "{{x}} {{x}} {{y}}\n",
                "variables": {"x": [2, 3], "y": [0, 1]}, "count": 10}
        count, inputs = expand_experiment(None, spec, template=True)
        self.assertEqual(count, 4)
        self.assertEqual([data for _, data in inputs], ["2 2 0\n", "2 2 1\n", "3 3 0\n", "3 3 1\n"])
        with self.assertRaises(ValueError):
            expand_experiment(None, spec)

    def test_boundary_must_be_reached_within_requested_variant_count(self):
        spec = {"kind": "arrays", "count": 2, "sizes": [2, 7, 8], "size_boundary": 7}
        with self.assertRaisesRegex(ValueError, "attempted sizes"):
            expand_experiment("interesting segments", spec)
        count, generated = expand_experiment("interesting segments", {**spec, "sizes": [7, 8]})
        self.assertEqual(count, 2)
        self.assertEqual([int(data.splitlines()[1]) for _, data in generated], [7, 8])

    def test_exhaustive_batch_is_reduced_to_a_confirmed_single_case(self):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("1/statement.md", "Read arrays and print the sum of each array.")
            reference = "for _ in range(int(input())):\n n=int(input())\n print(sum(map(int,input().split())))\n"
            candidate = reference.replace("sum(map(int,input().split()))", "sum(map(int,input().split()))+(n==3)")
            archive.writestr("1/1-correct.py", reference)
            archive.writestr("1/1-1.py", candidate)
        proposal = {"target": "1-1", "hypothesis": "Length three changes the sum.",
                    "experiment": {"kind": "exhaustive_arrays", "lengths": [3], "alphabet": [1, 2],
                                   "batch_size": 4, "count": 1}}
        profile = Profile("interesting segments", segments, integer_answer)
        with patch("contest_evaluation.statement_profile", return_value=profile), \
             patch.object(contest, "ask_qwen", return_value=(json.dumps({"tests": [proposal]}), {})), \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "0", "--experiment-only"), 0)
        report = self.read_report()
        outcome = report["tasks"]["1"]["rounds"][0]["outcomes"][0]
        self.assertEqual(outcome["batch_reduction"]["original_cases"], 4)
        self.assertEqual(outcome["batch_reduction"]["remaining_cases"], 1)
        experiment = report["tasks"]["1"]["rounds"][0]["experiments"][0]["experiment_summary"]
        self.assertEqual(experiment["sizes_checked"], [3])
        self.assertEqual(experiment["cases_checked"], 4)
        with ZipFile(self.output) as bundle:
            self.assertEqual(bundle.read("1-1.in").splitlines()[0], b"1")

    def test_task_deadlines_cap_real_reference_processes_and_continue(self):
        with ZipFile(self.archive, "w") as archive:
            for task in (1, 2):
                archive.writestr(f"{task}/statement.md", "Print one number.")
                archive.writestr(f"{task}/{task}-correct.py", "import time; time.sleep(5); print(0)")
                archive.writestr(f"{task}/{task}-1.py", "print(1)")
        started = monotonic()
        with patch.object(contest, "ask_qwen", return_value=('{"tests":["1"]}', {})) as ask, \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--task-seconds", "0.6"), 0)
        self.assertLess(monotonic() - started, 4)
        self.assertEqual(ask.call_count, 2)
        for entry in self.read_report()["tasks"].values():
            self.assertEqual(entry["stop_reason"], "task_deadline")

    def test_judge_sends_model_reviewed_candidate_without_calling_it_verified(self):
        self.make_task(with_tools=False)
        requests = []

        def model(payload, _key, *, timeout):
            requests.append(timeout)
            content = payload["messages"][0]["content"]
            if content.startswith("Independently review"):
                return '{"approved":[{"id":1,"reason":"Input 1 is permitted and 99 violates the required output."}]}', {}
            return '{"tests":["1"]}', {}

        def submit(archive, _key, *, timeout):
            self.assertLessEqual(timeout, 25)
            with ZipFile(archive) as bundle:
                self.assertEqual(bundle.namelist(), ["1-1.in"])
                self.assertEqual(bundle.read("1-1.in"), b"1\n")
            return {"submission_id": "mock-id"}

        with patch.object(contest, "ask_qwen", side_effect=model), \
             patch.object(contest, "get_api_key", return_value="fixture") as key, \
             patch.object(contest, "curl_binary", return_value=Path("curl")), \
             patch.object(contest.client, "submit", side_effect=submit) as upload, \
             patch.object(contest.client, "status", return_value={"status": "done"}) as status:
            self.assertEqual(self.cli("--judge", "--feedback-rounds", "0", "--model-timeout", "17"), 0)
            key.assert_called_once_with(interactive=False)
            upload.assert_called_once()
            status.assert_called_once()
        report = self.read_report()
        self.assertEqual(requests, [17, 35])
        self.assertEqual(report["verified"], 0)
        self.assertEqual(report["submission"]["id"], "mock-id")
        self.assertEqual(report["submission_candidates"]["1-1.in"]["source"], "model_review")
        self.assertLess(report["elapsed_seconds"], 360)

    def test_extracted_single_task_uses_reference_id_and_ignores_private_files(self):
        folder = self.archive.parent / "single"
        folder.mkdir()
        (folder / "statement.md").write_text("Print one number.", encoding="utf-8")
        (folder / "7-correct.py").write_text("print(1)", encoding="utf-8")
        (folder / "7-1.py").write_text("print(2)", encoding="utf-8")
        (folder / "private.txt").write_text("local file", encoding="utf-8")
        normalized = pack_task_directory(folder, self.archive)
        assert normalized == self.archive
        self.assertEqual(discover_tasks(normalized), (7,))
        with ZipFile(normalized) as bundle:
            self.assertNotIn("7/private.txt", bundle.namelist())
        with patch.object(contest, "ask_qwen", return_value=('{"tests":["1"]}', {})), \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--input", str(folder), "--feedback-rounds", "0"), 0)
        self.assertEqual(self.read_report()["input_archive"], str(folder))
        self.assertEqual(self.read_report()["tasks_requested"], [7])

    def test_proxy_failure_continues_model_plan_from_exact_offset(self):
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("1/statement.md", "Read arrays and print the sum of each array.")
            reference = "for _ in range(int(input())):\n input()\n print(sum(map(int,input().split())))\n"
            candidate = reference.replace("print(sum(map(int,input().split())))",
                                          "total=sum(map(int,input().split())); print(total+(total==2))")
            archive.writestr("1/1-correct.py", reference)
            archive.writestr("1/1-1.py", candidate)
        proposal = {"target": "1-1", "hypothesis": "Sum two is miscomputed.",
                    "experiment": {"kind": "exhaustive_arrays", "lengths": [2], "alphabet": [0, 1, 2],
                                   "batch_size": 2, "count": 3}}
        profile = Profile("interesting segments", segments, integer_answer)
        with patch("contest_evaluation.statement_profile", return_value=profile), \
             patch.object(contest, "ask_qwen", side_effect=[
                 (json.dumps({"tests": [proposal]}), {"usage": {"total_tokens": 10}}),
                 RetryableModelError("proxy timed out"),
             ]) as ask, patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "1", "--experiment-trials", "1",
                                      "--transport-retries", "0", "--experiment-kind", "exhaustive_arrays"), 0)
            self.assertEqual(ask.call_count, 2)
            initial = ask.call_args_list[0].args[0]["messages"][0]["content"]
            self.assertIn('"kind":"exhaustive_arrays"', initial)
            self.assertNotIn('"kind":"arrays"', initial)
        report = self.read_report()
        task = report["tasks"]["1"]
        self.assertEqual(task["model_search_error"], "proxy timed out")
        self.assertEqual(task["stop_reason"], "full_coverage")
        self.assertEqual(task["rounds"][2]["experiments"][0]["experiment"]["offset"], 2)
        self.assertEqual(report["new_run_summary"]["local_queue"]["requests"], 0)
        self.assertEqual(report["new_run_summary"]["local_queue"]["confirmed"], 1)
        self.assertEqual(report["new_run_summary"]["total"]["requests"], 2)
        paused = self.output.with_name("paused.report.json")
        first = task["rounds"][0]
        first.pop("experiments")  # Interrupted before the experiment summary was written.
        paused.write_text(json.dumps({"input_sha256": report["input_sha256"],
                                      "tasks": {"1": {"rounds": [first], "found": {}}}}), encoding="utf-8")
        self.output = self.output.with_name("offline.zip")
        self.report = self.output.with_suffix(".report.json")
        with patch("contest_evaluation.statement_profile", return_value=profile), \
             patch.object(contest, "ask_qwen") as ask, patch.object(contest, "get_api_key") as key:
            self.assertEqual(self.cli("--queue-only", "--resume-from", str(paused)), 0)
            ask.assert_not_called()
            key.assert_not_called()
        offline = self.read_report()
        self.assertEqual(offline["verified"], 1)
        self.assertEqual(offline["tasks"]["1"]["rounds"][1]["experiments"][0]["experiment"]["offset"], 2)

    def test_large_model_stress_accepts_the_full_array_bound(self):
        spec = {"kind": "arrays", "count": 1, "sizes": [200_000], "alphabet": [262143]}
        _, data = next(expand_experiment("interesting segments", spec)[1])
        self.assertLessEqual(len(data.encode("ascii")), MAX_EXPERIMENT_BYTES)
        self.assertTrue(segments(data))

    def test_local_research_can_exceed_six_minutes_without_affecting_judge_limits(self):
        self.make_task()
        with patch.object(contest, "ask_qwen", return_value=('{"tests":["1","2"]}', {})), \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--task-seconds", "900", "--runtime-budget", "920"), 0)
        self.assertEqual(self.read_report()["task_budget_seconds"], 900)
        self.output = self.output.with_name("judge.zip")
        with patch.object(contest, "get_api_key") as key, self.assertRaises(SystemExit):
            self.cli("--judge", "--task-seconds", "900", "--runtime-budget", "920")
            key.assert_not_called()

    def test_experiment_only_returns_action_error_then_runs_model_template(self):
        self.make_task()
        proposal = {"target": "1-1", "hypothesis": "The branch for one changes the answer.",
                    "experiment": {"kind": "template", "stdin": "{{value}}",
                                   "variables": {"value": [0, 1]}}}

        def model(payload, _key, *, timeout):
            if len(payload["messages"]) == 1:
                self.assertIn("Every test must be an object", payload["messages"][0]["content"])
                return '{"tests":["1"]}', {}
            feedback = json.loads(payload["messages"][-1]["content"].splitlines()[-1])
            self.assertEqual(feedback["outcomes"][0]["status"], "experiment_required")
            return json.dumps({"tests": [proposal]}), {}

        with patch.object(contest, "ask_qwen", side_effect=model), \
             patch.object(contest, "get_api_key", return_value="fixture"):
            self.assertEqual(self.cli("--feedback-rounds", "1", "--experiment-only"), 0)
        self.assertEqual(self.read_report()["verified"], 1)
        with ZipFile(self.output) as bundle:
            self.assertEqual(bundle.read("1-1.in"), b"1\n")
