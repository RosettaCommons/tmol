from functools import cache

import pytest

from tmol_core.ligand import _connection_params
from .preparation import conjugate_array, single_prep, prepare_uncorrected_conjugate
from tests.scientific.pack.groups import FIXTURES


@pytest.fixture
def prep():
    return single_prep()


@pytest.fixture(scope="module")
def prepared_conjugates():
    @cache
    def build(api, name, *, uncorrected=False):
        array = conjugate_array(name)
        prepare = api.ligand.prepare_ligands
        if uncorrected:
            db, _ = prepare_uncorrected_conjugate(prepare, array, seed=20250828)
        else:
            db, _ = prepare(array, seed=20250828)
        return name, array, db

    return build


@pytest.fixture(params=sorted(FIXTURES))
def conjugate_input(request, prepared_conjugates, api):
    return prepared_conjugates(api, request.param)


@pytest.fixture
def parameterization_calls(monkeypatch, conjugate_input):
    """Record pH for each parameterization after the input has been prepared."""
    parameterize = _connection_params._parameterized_model
    calls = []

    def counted(model, ph):
        calls.append(ph)
        return parameterize(model, ph)

    monkeypatch.setattr(_connection_params, "_parameterized_model", counted)
    return calls
