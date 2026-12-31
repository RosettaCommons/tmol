"""Tests for the wheel matrix and its release-manifest validator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from release_matrix import (
    cpu_wheel_rows,
    expected_wheel_keys,
    gpu_wheel_rows,
    linux_wheel_rows,
    macos_wheel_rows,
    runtime_rows as native_rows,
    test_wheel_rows as runtime_rows,
)


def test_release_matrix_is_complete_and_unique():
    release_gpu = gpu_wheel_rows()
    smoke_linux = linux_wheel_rows()

    assert len(release_gpu) == 12
    assert len(cpu_wheel_rows()) == 6
    assert len(macos_wheel_rows()) == 3
    assert len(smoke_linux) == len(release_gpu) + len(cpu_wheel_rows())
    assert len(expected_wheel_keys()) == 52
    assert len(native_rows()) == 7
    assert len(
        {(row["python-tag"], row["local-tag"], row["arch"]) for row in smoke_linux}
    ) == len(smoke_linux)

    assert {
        (row["torch-package-version"], row["python-version"], row["arch"])
        for row in cpu_wheel_rows() + macos_wheel_rows()
    } == {
        ("2.14.1", python_version, arch)
        for python_version in ("3.12", "3.13", "3.14")
        for arch in ("x86_64", "aarch64", "arm64")
    }


def test_matrix_cli_emits_workflow_json():
    script = Path(__file__).with_name("release_matrix.py")
    for name, expected_count in {
        "gpu": len(gpu_wheel_rows()),
        "runtime": 7,
        "linux-cpu": len(cpu_wheel_rows()),
        "macos": len(macos_wheel_rows()),
        "linux": len(linux_wheel_rows()),
        "test": 36,
    }.items():
        command = [sys.executable, str(script), name]
        rows = json.loads(subprocess.check_output(command))["include"]
        assert len(rows) == expected_count
        smoke = json.loads(subprocess.check_output([*command, "--smoke"]))["include"]
        assert smoke == [row for row in rows if row["python-tag"] == "312"]


@pytest.mark.parametrize(
    "missing_wheel, error",
    [
        ("tmol_jax_native_cu12-*-cp313-cp313-*aarch64.whl", "tmol-jax-native-cu12"),
        ("tmol_native_cu13-*-py3-none-*x86_64.whl", "tmol-native-cu13"),
        ("tmol_torch-*.whl", "tmol-torch"),
        ("tmol_ops_cu13-*-cp314-cp314-*x86_64.whl", "tmol-ops-cu13"),
        (
            "tmol-*-cp312-cp312-manylinux_2_28_x86_64.whl",
            "cp312-cp312-manylinux_2_28_x86_64",
        ),
        (
            "tmol-*-cp314-cp314-macosx_14_0_arm64.whl",
            "cp314-cp314-macosx_14_0_arm64",
        ),
    ],
)
def test_manifest_validator_accepts_only_the_complete_matrix(
    tmp_path: Path, missing_wheel: str, error: str
):
    for name, tag in expected_wheel_keys():
        (tmp_path / f"{name.replace('-', '_')}-9.9.9-{tag}.whl").touch()

    command = [
        sys.executable,
        str(Path(__file__).with_name("validate_release_manifest.py")),
        str(tmp_path),
    ]
    valid = subprocess.run(command, text=True, capture_output=True)
    assert valid.returncode == 0, valid.stderr
    assert f"Validated {len(expected_wheel_keys())} wheels" in valid.stdout

    next(tmp_path.glob(missing_wheel)).unlink()
    incomplete = subprocess.run(command, text=True, capture_output=True)
    assert incomplete.returncode != 0
    assert error in incomplete.stderr


def test_same_wheels_are_checked_across_torch_minors():
    for backend in ("cpu", "cu13"):
        rows = [row for row in runtime_rows() if row["local-tag"] == backend]
        for key in {(row["python-tag"], row["arch"]) for row in rows}:
            assert {
                row["torch-package-version"]
                for row in rows
                if (row["python-tag"], row["arch"]) == key
            } == {"2.11.0", "2.14.1"}
