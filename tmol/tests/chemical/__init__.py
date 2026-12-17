import pytest

import tmol.chemical._restypes


@pytest.fixture
def default_restype_set():
    return tmol.chemical._restypes.ResidueTypeSet.get_default()


@pytest.fixture
def fresh_default_restype_set(default_database):
    """Fresh ResidueTypeSet constructed for each test"""
    return tmol.chemical._restypes.ResidueTypeSet.from_database(
        default_database.chemical
    )
