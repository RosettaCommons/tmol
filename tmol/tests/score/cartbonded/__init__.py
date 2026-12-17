"""CartBonded term setup for Torch-specific rendering and packing tests."""

from tests.scientific.execution import setup_torch_term


def scoring_term(pose, database):
    return setup_torch_term("CartBondedEnergyTerm", database, pose)
