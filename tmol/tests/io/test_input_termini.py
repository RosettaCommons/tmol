import pytest


@pytest.mark.parametrize("trade_heavy", [False, True])
def test_terminal_selection_never_trades_a_supplied_atom(trade_heavy):
    """More hydrogen-name matches cannot compensate for losing a supplied oxygen."""
    from types import SimpleNamespace
    import torch
    from tmol.io.details._select_from_canonical import _termini_the_atoms_state

    # Supplied atoms: backbone O, generic H, H2, H3, terminal OXT.
    # Original amino terminus cannot hold H, H2, H3 or OXT. A compatible
    # carboxyl terminus may recover OXT; an unusual patch that drops O must lose.
    absent = torch.tensor(
        [[False, True, True, True, True], [trade_heavy, True, False, False, False]]
    )
    candidates = torch.zeros((1, 4, 1, 1), dtype=torch.int64)
    candidates[0, 3, 0, 0] = 1
    pbt = SimpleNamespace(
        canonical_ordering_annotation=SimpleNamespace(
            var_combo_candidate_bt_index=candidates,
            var_combo_is_real_candidate=torch.ones_like(candidates, dtype=torch.bool),
            bt_canonical_atom_is_absent=absent,
        )
    )
    result = _termini_the_atoms_state(
        pbt,
        torch.ones((1, 1, 5), dtype=torch.bool),
        torch.zeros((1, 1), dtype=torch.int64),
        torch.zeros((1, 1), dtype=torch.int64),
        torch.zeros((1, 1), dtype=torch.int64),
        torch.tensor([[[False, True]]]),
        torch.ones((1, 1), dtype=torch.bool),
    )
    assert result.item() == (0 if trade_heavy else 3)
