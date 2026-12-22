"""Keep hosted PR checks independent of maintainer-requested GPU execution."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    # BaseLoader preserves GitHub's `on` key instead of interpreting YAML 1.1
    # booleans; all values here are workflow configuration strings.
    return yaml.load(
        (ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader
    )


def test_cpu_ci_runs_on_hosted_runners_without_requesting_gpu():
    ci = workflow("ci.yml")
    assert {"push", "pull_request", "workflow_dispatch"} <= ci["on"].keys()
    assert ci["on"]["workflow_dispatch"]["inputs"]["gpu"]["type"] == "boolean"
    jobs = ci["jobs"]
    assert jobs["gpu"]["if"] == (
        "github.event_name == 'workflow_dispatch' && inputs.gpu"
    )
    assert all(
        not row["runs-on"].startswith("self-hosted")
        for row in jobs["cpu"]["strategy"]["matrix"]["include"]
    )
    assert "gpu" not in jobs["cpu"].get("needs", [])
    # The aggregate must accept a deliberately skipped GPU lane, while failing
    # a requested run that did not succeed.
    check = jobs["ci"]["steps"][0]["run"]
    assert "needs.gpu.result" in check and "= skipped" in check
    assert "inputs.gpu" in check and "= success" in check


def test_only_master_and_same_repository_previews_can_publish_docs():
    deploy = workflow("docs.yml")["jobs"]["deploy"]["if"]
    assert "github.ref == 'refs/heads/master'" in deploy
    assert (
        "github.event.pull_request.head.repo.full_name == github.repository" in deploy
    )
    assert "workflow_dispatch" not in deploy


def test_cleanup_rechecks_missed_and_reopened_previews(tmp_path):
    jobs = workflow("docs.yml")["jobs"]
    cleanup = jobs["cleanup-preview"]
    assert cleanup["concurrency"] == jobs["deploy"]["concurrency"]
    step = next(s for s in cleanup["steps"] if s.get("name") == "Stage closed previews")
    for name in (
        "latest",
        "wheels",
        "previews/pr-1",
        "previews/pr-2",
        "previews/pr-3-old",
    ):
        (tmp_path / name).mkdir(parents=True)
    stubs = """
    GITHUB_REPOSITORY=org/repo
    gh() {
      case "$2" in
        repos/org/repo/pulls/1) echo closed ;;
        repos/org/repo/pulls/2) echo open ;;
        *) exit 1 ;;
      esac
    }
    git() { echo "$@"; }
    """
    commands = subprocess.check_output(
        ["bash", "-eu", "-c", stubs + step["run"]], cwd=tmp_path, text=True
    )
    assert commands.splitlines() == ["rm -rq -- previews/pr-1"]


def test_pr_wheel_checks_do_not_request_gpu_but_releases_require_it():
    smoke = workflow("wheel-smoke.yml")
    assert smoke["jobs"]["test-gpu"]["if"] == (
        "github.event_name == 'workflow_dispatch'"
    )
    release = workflow("publish.yml")
    assert "test_gpu_runtime" in release["jobs"]["upload"]["needs"]
    assert "needs.test_gpu_runtime.result == 'success'" in (
        release["jobs"]["upload"]["if"]
    )


def test_scientific_backend_selection(tmp_path):
    # Collect a new test without fixtures, frameworks or native libraries.
    suite = tmp_path / "tests/scientific"
    suite.mkdir(parents=True)
    for folder in (tmp_path, suite):
        shutil.copy(ROOT / folder.relative_to(tmp_path) / "conftest.py", folder)
    # Stage the shared fixture plugins just as the Torch-free wheel job does.
    for module in (ROOT / "tests").glob("*.py"):
        shutil.copy(module, suite.parent)
    (suite / "test_new.py").write_text("def test_new(): pass\n")
    legacy = tmp_path / "tmol/tests"
    legacy.mkdir(parents=True)
    (legacy / "test_old.py").write_text("def test_old(): pass\n")

    def collect(*args, backends=None):
        env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        env.pop("TMOL_TEST_BACKENDS", None)
        if backends is not None:
            env["TMOL_TEST_BACKENDS"] = backends
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--collect-only", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )

    both = collect()
    assert both.returncode == 0, both.stderr
    assert "test_new[torch-cpu]" in both.stdout and "test_new[jax-cpu]" in both.stdout
    jax = collect("--backend", "jax", backends="torch")
    assert jax.returncode == 0, jax.stderr
    assert "test_new[jax-cpu]" in jax.stdout and "test_new[jax-cuda]" in jax.stdout
    assert "torch-" not in jax.stdout and "test_old" not in jax.stdout
    torch = collect(backends="torch-cpu")
    assert torch.returncode == 0, torch.stderr
    assert "test_new[torch-cpu]" in torch.stdout and "test_old" in torch.stdout
    assert "jax-" not in torch.stdout and "torch-cuda" not in torch.stdout
    assert "Unknown test backend" in collect("--backend", "bad").stderr
