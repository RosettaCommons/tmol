"""Stage release artifacts and bind them to the source checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def pure_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--outdir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--no-isolation", action="store_true", help="Use the current build environment"
    )
    parser.add_argument(
        "--source-revision", help="Verified full Git SHA for a source archive"
    )
    return parser


def source_identity(root, revision=None):
    root = Path(root).resolve()
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("source revision must be the verified full Git commit SHA")

    def git(*args, stderr=None):
        return subprocess.check_output(
            ["git", "-C", root, *args], text=True, stderr=stderr
        ).strip()

    try:
        top = Path(
            git("rev-parse", "--show-toplevel", stderr=subprocess.DEVNULL)
        ).resolve()
    except (FileNotFoundError, subprocess.CalledProcessError):
        top = None
    if top != root:
        if revision is None:
            raise ValueError(
                "Source archives require --source-revision with verified SHA"
            )
        return dict(revision=revision, dirty=None)

    actual = git("rev-parse", "HEAD")
    if revision is not None and revision != actual:
        raise ValueError("source revision disagrees with the checkout")
    # Check all tracked changes, but only new files under build inputs.
    inputs = ("tmol", "tmol_core", "tmol_jax", "scripts", "packages")
    dirty = git("status", "--porcelain", "--untracked-files=no") or git(
        "ls-files", "--others", "--exclude-standard", "--", *inputs
    )
    return dict(revision=actual, dirty=bool(dirty))


def copy_sources(source, destination, *exclude, dirs_exist_ok=False):
    """Keep hidden filesystem metadata and bytecode out of release inputs."""
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=dirs_exist_ok,
        ignore=shutil.ignore_patterns(".*", "__pycache__", "*.pyc", *exclude),
    )


def stamp_package(root, stage, package, revision, *, sources):
    """Hash package contents for pure builds and staged inputs for native builds."""
    record = source_identity(root, revision)
    record["sha256"] = {
        str(path.relative_to(sources)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(sources.rglob("*"))
        if path.is_file() and path.name != "source.json"
    }
    (stage / package / "source.json").write_text(json.dumps(record, indent=2) + "\n")
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    (stage / "VERSION").write_text(project["version"] + "\n")


def build_pure(
    name, readme, prepare_data, outdir, *, no_isolation=False, source_revision=None
):
    package = f"tmol_{name}"
    with tempfile.TemporaryDirectory(prefix=f"tmol-{name}-build-") as temporary:
        stage = Path(temporary)
        directory = stage / package
        copy_sources(ROOT / package, directory, "default")
        prepare_data(directory)
        shutil.copyfile(
            ROOT / "packages" / name / "pyproject.toml", stage / "pyproject.toml"
        )
        shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
        shutil.copyfile(ROOT / "docs" / readme, stage / "README.md")
        stamp_package(ROOT, stage, package, source_revision, sources=directory)
        (stage / "MANIFEST.in").write_text(
            f"include VERSION\ninclude {package}/source.json\n"
        )
        build_stage(stage, outdir, no_isolation=no_isolation)


def build_stage(stage, outdir, *, no_isolation=False, env=None):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            *(["--no-isolation"] if no_isolation else []),
            "--outdir",
            str(Path(outdir).resolve()),
            str(stage),
        ],
        check=True,
        env=env,
    )
