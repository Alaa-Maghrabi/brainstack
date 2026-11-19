#!/usr/bin/env python3
"""Offline tests for the repo tooling: repo_lint, deps_lock, brainstack_log. Stdlib only.

No docker and no network: the image calls of deps_lock are replaced by fakes, and the
repo_lint checks run on throw-away git repos. Run: python3 scripts/test_repo_tools_offline.py
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brainstack_log  # noqa: E402
import deps_lock  # noqa: E402
import repo_lint  # noqa: E402

# Built by concatenation so this file carries no token-shaped literal of its own.
FAKE_HF_TOKEN = "hf_" + "a" * 36

GOOD_MAKEFILE = """.PHONY: help lint \\
        stack.build
help: ## list
\t@echo hi
lint: ## lint
\t@true
stack.build: ## build
\t@true
VAR := not-a-target
"""


class TempRepo(unittest.TestCase):
    """A scratch git repo that repo_lint is pointed at for the duration of a test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._root = repo_lint.REPO_ROOT
        repo_lint.REPO_ROOT = self.root
        self.git("init", "-q")
        self.write(".gitignore", ".env\n")
        self.write(".env.example", "HF_TOKEN=\nNAS_PROJECTS=/mnt/nas/x\n")
        self.write("Makefile", GOOD_MAKEFILE)

    def tearDown(self):
        repo_lint.REPO_ROOT = self._root
        self.tmp.cleanup()

    def git(self, *argv: str) -> None:
        subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.git("add", "-f", rel)

    def problems(self, check) -> list[str]:
        return check(repo_lint.tracked())[1]


class RepoLintSecretsTest(TempRepo):
    def test_clean_repo_passes(self):
        self.assertEqual(self.problems(repo_lint.check_secrets), [])

    def test_tracked_dotenv_fails(self):
        self.write(".env", "HF_TOKEN=\n")
        self.assertTrue(any(".env is tracked" in p for p in self.problems(repo_lint.check_secrets)))

    def test_gitignore_must_cover_dotenv(self):
        self.write(".gitignore", "*.pyc\n")
        self.assertIn(".gitignore does not cover .env", self.problems(repo_lint.check_secrets))

    def test_token_shape_is_reported_without_its_value(self):
        self.write("docs/notes.md", f"use {FAKE_HF_TOKEN} to log in\n")
        bad = self.problems(repo_lint.check_secrets)
        self.assertEqual(bad, ["docs/notes.md:1: hugging face token pattern"])
        self.assertNotIn(FAKE_HF_TOKEN, " ".join(bad))

    def test_credential_named_file_fails(self):
        self.write("deploy/server.pem", "not really a key\n")
        self.assertTrue(
            any("credential-named file" in p for p in self.problems(repo_lint.check_secrets))
        )

    def test_env_example_credential_with_value_fails(self):
        self.write(".env.example", "GITEA_TOKEN=abc123\nGITEA_USER=mag\n")
        bad = self.problems(repo_lint.check_secrets)
        self.assertEqual(len(bad), 1)
        self.assertIn("GITEA_TOKEN has a value", bad[0])

    def test_binary_file_is_skipped(self):
        (self.root / "blob.bin").write_bytes(b"\xff\xfe\x00" + FAKE_HF_TOKEN.encode())
        self.git("add", "blob.bin")
        self.assertEqual(self.problems(repo_lint.check_secrets), [])


class RepoLintShellTest(TempRepo):
    def test_syntax_error_is_caught(self):
        self.write("scripts/ok.sh", "#!/usr/bin/env bash\necho ok\n")
        self.write("scripts/bad.sh", "#!/usr/bin/env bash\nif true; then\n")
        bad = self.problems(repo_lint.check_shell)
        self.assertEqual(len(bad), 1)
        self.assertTrue(bad[0].startswith("scripts/bad.sh:"))


class RepoLintMakefileTest(TempRepo):
    def test_good_makefile(self):
        rules, documented, phony = repo_lint.makefile_targets()
        self.assertEqual(documented, {"help", "lint", "stack.build"})
        self.assertEqual(phony, documented)
        self.assertNotIn("VAR", rules)
        self.assertEqual(self.problems(repo_lint.check_makefile), [])

    def test_missing_phony_bad_name_and_ruleless_phony(self):
        self.write(
            "Makefile",
            ".PHONY: help ghost\nhelp: ## list\n\t@true\nStack.Build: ## build\n\t@true\n",
        )
        bad = self.problems(repo_lint.check_makefile)
        self.assertIn("Stack.Build: documented target missing from .PHONY", bad)
        self.assertIn("ghost: in .PHONY but has no rule", bad)
        self.assertIn("Stack.Build: target name is not lower-case stack.verb[.detail]", bad)


class RepoLintDocsTest(TempRepo):
    def test_missing_doc_fails(self):
        self.assertEqual(self.problems(repo_lint.check_docs), ["ARCHITECTURE.md is missing"])

    def test_existing_references_pass(self):
        self.write("scripts/run.sh", "echo\n")
        self.write(
            "ARCHITECTURE.md",
            "Run `make lint` then `make stack.build ARGS=x`; see `scripts/run.sh` "
            "and `scripts/`, image `brainstack-base:latest`, `/mnt/nas/x`, "
            "`make <stack>.build`, `scripts/<name>.sh`.\n",
        )
        summary, bad = repo_lint.check_docs(repo_lint.tracked())
        self.assertEqual(bad, [])
        self.assertIn("2 repo paths and 2 make targets", summary)

    def test_stale_path_and_target_fail(self):
        self.write("scripts/run.sh", "echo\n")
        self.write("ARCHITECTURE.md", "`scripts/gone.py` and `make no.such`\n")
        bad = self.problems(repo_lint.check_docs)
        self.assertEqual(
            sorted(bad),
            [
                "ARCHITECTURE.md:1: `make no.such` is not a Makefile target",
                "ARCHITECTURE.md:1: `scripts/gone.py` does not exist in the repo",
            ],
        )


class RepoLintCliTest(unittest.TestCase):
    def test_unknown_check_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(repo_lint.main(["--only", "bogus"]), 2)
        self.assertIn("unknown check(s): bogus", err.getvalue())

    def test_this_repo_makefile_is_consistent(self):
        self.assertEqual(repo_lint.check_makefile([])[1], [])


class DepsLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._saved = (deps_lock.REPO_ROOT, deps_lock.inspect, deps_lock.freeze, deps_lock.LOCKS)
        deps_lock.REPO_ROOT = Path(self.tmp.name)
        deps_lock.LOCKS = {**deps_lock.LOCKS, "models": ("models.lock", [], [], True)}
        deps_lock.inspect = lambda tag: {"Id": "sha256:x"}
        self.pins = ["PyYAML==6.0.2", "anyio==4.16.0"]
        deps_lock.freeze = lambda name: list(self.pins)

    def tearDown(self):
        deps_lock.REPO_ROOT, deps_lock.inspect, deps_lock.freeze, deps_lock.LOCKS = self._saved
        self.tmp.cleanup()

    def run_main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = deps_lock.main(list(argv))
        return rc, out.getvalue()

    def test_every_smoke_image_has_a_lock_entry(self):
        self.assertEqual(set(self._saved[3]), set(deps_lock.IMAGES))

    def test_write_then_check_round_trip(self):
        rc, out = self.run_main("--only", "models")
        self.assertEqual(rc, 0)
        text = (Path(self.tmp.name) / "models.lock").read_text()
        self.assertTrue(text.startswith("# models.lock"))
        self.assertIn("CONSUMED", text)
        self.assertEqual(deps_lock.read_lock("models"), self.pins)
        rc, out = self.run_main("--check", "--only", "models")
        self.assertEqual(rc, 0)
        self.assertIn("1 PASS, 0 FAIL, 0 SKIP", out)

    def test_drift_fails_and_names_both_sides(self):
        self.run_main("--only", "models")
        self.pins = ["PyYAML==6.0.3", "anyio==4.16.0"]
        rc, out = self.run_main("--check", "--only", "models")
        self.assertEqual(rc, 1)
        self.assertIn("lock only : PyYAML==6.0.2", out)
        self.assertIn("image only: PyYAML==6.0.3", out)

    def test_check_without_a_lock_fails(self):
        rc, out = self.run_main("--check", "--only", "models")
        self.assertEqual(rc, 1)
        self.assertIn("models.lock missing", out)

    def test_unbuilt_image_is_a_skip_not_a_failure(self):
        deps_lock.inspect = lambda tag: None
        rc, out = self.run_main("--check", "--only", "models")
        self.assertEqual(rc, 0)
        self.assertIn("0 PASS, 0 FAIL, 1 SKIP", out)

    def test_unlistable_image_fails(self):
        deps_lock.freeze = lambda name: None
        rc, _ = self.run_main("--only", "models")
        self.assertEqual(rc, 1)
        self.assertFalse((Path(self.tmp.name) / "models.lock").exists())

    def test_unknown_name_is_a_usage_error(self):
        self.assertEqual(self.run_main("--check", "--only", "bogus")[0], 2)

    def test_pin_shape_drops_banner_lines(self):
        self.assertTrue(deps_lock.PIN.match("torch==2.8.0+cu128"))
        self.assertFalse(deps_lock.PIN.match("[Info] [carb] Logging to file"))
        self.assertFalse(deps_lock.PIN.match("-e /workspace/isaaclab/source/isaaclab"))


class BrainstackLogTest(unittest.TestCase):
    def setUp(self):
        self._env = {
            k: os.environ.pop(k, None) for k in ("BRAINSTACK_LOG_FORMAT", "BRAINSTACK_LOG_LEVEL")
        }
        self.reset()

    def tearDown(self):
        for key, value in self._env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        self.reset()

    @staticmethod
    def reset() -> None:
        root = logging.getLogger("brainstack")
        for handler in list(root.handlers):
            root.removeHandler(handler)

    def emit(self, level: str = "info", **kwargs) -> tuple[str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            log = brainstack_log.get_logger("unit")
            getattr(log, level)("wrote %s", "x.lock", **kwargs)
        return out.getvalue(), err.getvalue()

    def test_text_goes_to_stderr_only(self):
        out, err = self.emit(extra={"fields": {"packages": 3}})
        self.assertEqual(out, "")
        self.assertRegex(
            err, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ INFO  unit: wrote x\.lock packages=3\n$"
        )

    def test_json_lines(self):
        os.environ["BRAINSTACK_LOG_FORMAT"] = "json"
        _, err = self.emit(extra={"fields": {"packages": 3, "msg": "must not override"}})
        doc = json.loads(err)
        self.assertEqual(
            (doc["level"], doc["logger"], doc["msg"], doc["packages"]),
            ("INFO", "unit", "wrote x.lock", 3),
        )

    def test_level_threshold_and_bad_level_fallback(self):
        os.environ["BRAINSTACK_LOG_LEVEL"] = "ERROR"
        self.assertEqual(self.emit()[1], "")
        self.reset()
        os.environ["BRAINSTACK_LOG_LEVEL"] = "chatty"
        self.assertIn("wrote x.lock", self.emit()[1])

    def test_handler_is_installed_once(self):
        brainstack_log.get_logger("a")
        brainstack_log.get_logger("b")
        self.assertEqual(len(logging.getLogger("brainstack").handlers), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
