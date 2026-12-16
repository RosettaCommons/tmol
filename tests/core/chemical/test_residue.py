import pytest


@pytest.mark.parametrize("order", [0, 5, "SINGEL"])
def test_fragment_bonds_do_not_invent_single_orders(order):
    from tmol_core.ligand._fragmentation import _bond_type_name

    with pytest.raises(ValueError, match="Unsupported declared bond order"):
        _bond_type_name(("A", "B", order))
