#!/usr/bin/env python3
"""Install release candidates through a temporary package index and score."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import venv

from packaging.utils import (
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import Version
from release_artifacts import validate_wheel, write_index
from staging_index import serve

ROOT = Path(__file__).resolve().parents[1]


def check(*command, cwd, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, env=env, check=True)


def profile_candidates(args):
    """Use only the artifacts downloaded from this candidate run."""
    if args.sdist:
        return [args.sdist, args.core_wheel], ["tmol"], "cpu"
    project = parse_wheel_filename(args.wheel.name)[0]
    target = "cpu" if project == "tmol" else project.rsplit("-", 1)[1]
    if target not in ("cpu", "cu12", "cu13") or (target == "cpu") != (
        args.base_wheel is None
    ):
        raise ValueError("CUDA operators require a matching --base-wheel")
    cpu = args.base_wheel or args.wheel
    extra = "" if target == "cpu" else f"[{target}]"
    paths = [args.core_wheel]
    requests = []

    def add(directory, module):
        (wheel,) = directory.glob(f"{module}-*.whl")
        paths.append(wheel)

    add(cpu.parent, "tmol_native")
    if extra:
        add(args.wheel.parent, f"tmol_native_{target}")
    if args.profile != "jax":
        paths.append(cpu)
        if extra:
            paths.append(args.wheel)
        if args.profile == "legacy":
            requests.append("tmol" + extra)
        else:
            add(args.core_wheel.parent, "tmol_torch")
            requests.append("tmol-torch" + extra)
    if args.profile in ("jax", "both"):
        add(args.core_wheel.parent, "tmol_jax")
        add(cpu.parent, "tmol_jax_native")
        if extra:
            add(args.wheel.parent, f"tmol_jax_native_{target}")
        requests.append("tmol-jax" + extra)
    return paths, requests, target


def smoke_profiles(args, target, packages, version, distribution, python, pip, work):
    common = [
        "--version",
        version,
        "--pdb",
        ROOT / "tmol/tests/data/pdb/1ubq.pdb",
        "--device",
        args.device,
    ]
    if args.wheel:
        check(
            python,
            "-I",
            ROOT / "scripts/check_loaded_runtime.py",
            *(path for _, path in packages.values()),
            cwd=work,
        )
        common.append("--shared")
    if args.profile != "jax":
        check(
            python,
            "-I",
            "-c",
            f'import tmol; assert tmol.has_cuda() == {target != "cpu"}',
            cwd=work,
        )
        torch_smoke = [
            python,
            "-I",
            ROOT / "scripts/smoke_installed_package.py",
            "--distribution",
            distribution,
            *common,
        ]
        check(*torch_smoke, cwd=work)
        if args.profile != "both":
            check(
                python,
                "-I",
                "-c",
                'import importlib.util as u; assert u.find_spec("jax") is None',
                cwd=work,
            )
    if args.profile in ("jax", "both"):
        smoke = [python, "-I", ROOT / "scripts/smoke_installed_jax.py", *common]
        if target != "cpu":
            smoke.extend(["--cuda-target", target])
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
        if args.device == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
        if args.profile == "both":
            for flags in ([], ["--torch-first"]):
                check(*smoke, "--also-torch", *flags, env=env, cwd=work)
            jax_packages = [p for p in packages if p.startswith("tmol-jax")]
            check(*pip, "uninstall", "-y", *jax_packages, cwd=work)
            check(*pip, "check", cwd=work)
            check(*torch_smoke, cwd=work)
            check(
                *pip,
                "install",
                "--no-index",
                "--no-deps",
                *(packages[p][1] for p in jax_packages),
                cwd=work,
            )
            remove = ["tmol-torch", "tmol"]
            if target != "cpu":
                remove.append(distribution)
            check(*pip, "uninstall", "-y", *remove, cwd=work)
            check(*pip, "check", cwd=work)
            check(*smoke, env=env, cwd=work)
        else:
            check(*smoke, "--expect-no-torch", env=env, cwd=work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wheel", type=Path)
    source.add_argument("--sdist", type=Path)
    parser.add_argument(
        "--base-wheel",
        type=Path,
        help="Matching tmol wheel for a CUDA operator candidate",
    )
    parser.add_argument(
        "--core-wheel",
        type=Path,
        required=True,
        help="Matching tmol-core release candidate",
    )
    parser.add_argument("--torch-version", required=True)
    parser.add_argument("--torch-index", default="https://pypi.org/simple")
    parser.add_argument(
        "--profile", choices=("legacy", "torch", "jax", "both"), default="legacy"
    )
    parser.add_argument("--default-torch", action="store_true")
    parser.add_argument(
        "--upgrade-from", help="Exercise an upgrade from a published tmol wheel"
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tmol-install-") as temporary:
        work = Path(temporary)
        files = work / "files"
        files.mkdir()
        candidates, requests, target = profile_candidates(args)
        packages = {}
        for candidate in candidates:
            if candidate.suffix == ".whl":
                validate_wheel(candidate)
                name, version, _, _ = parse_wheel_filename(candidate.name)
            else:
                name, version = parse_sdist_filename(candidate.name)
            artifact = files / candidate.name
            shutil.copy2(candidate, artifact)
            packages[name] = (version, artifact)
        version = packages["tmol-core"][0]
        if any(v != version for v, _ in packages.values()):
            parser.error("all candidates must have the same version")
        distribution = "tmol" if target == "cpu" else "tmol-ops-" + target
        # A relocatable Python finds libpython relative to its original executable.
        venv.EnvBuilder(with_pip=True, symlinks=True).create(work / "env")
        python = work / "env/bin/python"
        pip = [python, "-m", "pip", "--isolated"]
        check(*pip, "install", "--upgrade", "pip", cwd=work)
        if not args.default_torch and args.profile != "jax":
            check(
                *pip,
                "install",
                f"torch=={args.torch_version}",
                "--index-url",
                args.torch_index,
                cwd=work,
            )
        if args.sdist:
            check(
                *pip,
                "install",
                "scikit-build-core>=0.10",
                "cmake>=3.24,<4",
                "ninja",
                "packaging",
                "pybind11>=2.12",
                cwd=work,
            )
        if args.upgrade_from:
            if args.profile != "both" or target != "cpu":
                parser.error("--upgrade-from requires --profile both on CPU")
            if version > Version(args.upgrade_from):
                check(
                    *pip,
                    "install",
                    "--only-binary=tmol",
                    f"tmol=={args.upgrade_from}",
                    cwd=work,
                )
        with serve(work) as url:
            for name, (_, artifact) in packages.items():
                write_index(
                    [artifact], work / f"simple/{name}/index.html", f"{url}/files"
                )
            # A development checkout can still have the last public version.
            # Constrain the origin without requesting transitive packages.
            constraints = work / "candidates.txt"
            constraints.write_text(
                "".join(
                    f"{name} @ {url}/files/{artifact.name}\n"
                    for name, (_, artifact) in packages.items()
                )
            )
            build = (
                [
                    "--no-binary=tmol",
                    "--no-build-isolation",
                    "--only-binary=tmol-core",
                ]
                if args.sdist
                else ["--only-binary=" + ",".join(packages)]
            )
            check(
                *pip,
                "install",
                "--index-url",
                "https://pypi.org/simple",
                "--extra-index-url",
                f"{url}/simple/",
                *(["--constraint", constraints] if version == Version("1.2.0") else []),
                *build,
                "--report",
                work / "install.json",
                *(f"{name}=={version}" for name in requests),
                cwd=work,
                env=dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL="2"),
            )
            installed = {
                canonicalize_name(item["metadata"]["name"]): item
                for item in json.loads((work / "install.json").read_text())["install"]
            }
            for name, (expected, _) in packages.items():
                assert installed[name]["download_info"]["url"].startswith(
                    f"{url}/files/"
                )
                assert installed[name]["metadata"]["version"] == str(expected)
        check(python, "-I", ROOT / "scripts/repair_cuda13_arm64_metadata.py", cwd=work)
        check(*pip, "check", cwd=work)
        if not args.default_torch and args.profile != "jax":
            check(
                python,
                "-I",
                "-c",
                f'import torch; assert torch.__version__.split("+")[0] == {args.torch_version!r}',
                cwd=work,
            )
        smoke_profiles(args, target, packages, version, distribution, python, pip, work)


if __name__ == "__main__":
    main()
