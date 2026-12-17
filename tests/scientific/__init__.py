"""Shared inputs and assertions; framework differences live in execution.py."""


def assert_public_exports(module):
    """Public packages must declare unique, resolvable public names."""
    exported = module.__all__
    assert isinstance(exported, list)
    assert len(exported) == len(set(exported))
    assert all(not name.startswith("_") for name in exported)
    assert all(hasattr(module, name) for name in exported)
