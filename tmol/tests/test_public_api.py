"""Torch-only packages and historical import paths."""

from importlib import import_module

import pytest

from tests.scientific import assert_public_exports


@pytest.mark.parametrize(
    "module_name",
    [
        "tmol.dock",
        "tmol.numeric",
        "tmol.ops",
        "tmol.pack.rotamer",
        "tmol.pack.rotamer.dunbrack",
        "tmol.score.constraint",
        "tmol.score.gridscore",
        "tmol.score.na_torsion",
        "tmol.score.terms",
        "tmol.utility",
    ],
)
def test_public_package_all_is_explicit_and_resolvable(module_name):
    assert_public_exports(import_module(module_name))


def test_legacy_imports_preserve_module_identity():
    # Two old paths share one implementation. Introspection must keep
    # identifying that module even after importing both aliases.
    module = import_module("tmol_core.pose.builder")
    for name in ("tmol.pose._connections", "tmol.pose._pose_stack_builder"):
        assert import_module(name) is module
        assert module.__spec__.name == module.__name__ == "tmol_core.pose.builder"
