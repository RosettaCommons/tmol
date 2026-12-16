import numpy as np
import pytest


@pytest.mark.parametrize("missing", range(5))
@pytest.mark.parametrize("reverse", [False, True])
def test_missing_phosphorane_h_uses_observed_shell(missing, reverse):
    import biotite.structure as struc
    from tmol_core.io.protonation_input import _phosphorane_hydrogen_positions

    shell = np.array(
        [
            [0, 0, 1],
            [1, 0, 0],
            [-0.5, np.sqrt(3) / 2, 0],
            [-0.5, -np.sqrt(3) / 2, 0],
            [0, 0, -1],
        ]
    )
    rotation = np.linalg.qr(np.random.default_rng(31).normal(size=(3, 3)))[0]
    observed = np.delete(shell, missing, axis=0) @ rotation
    if reverse:
        observed = observed[::-1]
    state = struc.AtomArray(5)
    state.element = np.array(["P", "C", "C", "C", "C"])
    origin = np.array([2.5, -1.0, 7.3])
    state.coord = np.vstack([origin, origin + observed * np.arange(1, 5)[:, None]])
    state.bonds = struc.BondList(5, np.array([[0, i, 1] for i in range(1, 5)]))
    state.set_annotation("nhyd", np.array([1, 0, 0, 0, 0]))
    state.set_annotation("skip_hydrogen_placement", np.zeros(5, dtype=bool))
    before = state.copy()
    parents, coords = _phosphorane_hydrogen_positions(state)
    np.testing.assert_array_equal(parents, [0])
    np.testing.assert_allclose(
        coords[0], origin + 1.42 * shell[missing] @ rotation, atol=1e-6
    )
    assert state == before
    state.nhyd[0] = 0
    assert len(_phosphorane_hydrogen_positions(state)[0]) == 0
    state.nhyd[0] = 1
    state.coord[1:] = origin + np.array(
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    )
    with pytest.raises(ValueError, match="trigonal-bipyramidal"):
        _phosphorane_hydrogen_positions(state)
