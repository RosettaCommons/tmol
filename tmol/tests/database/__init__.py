import pytest

import tmol.database
import tmol_core.chemical


@pytest.fixture
def default_unpatched_chemical_database():
    return tmol_core.chemical.ChemicalDatabase.get_default()


@pytest.fixture
def default_database():
    return tmol.database.ParameterDatabase.get_default()
