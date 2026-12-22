"""Compare weighted interface energies with fixed TMol and Rosetta baselines."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy
from .interface import (
    GOLDEN_DDG,
    GOLDEN_PER_TERM,
    LIGAND_RES_NAME,
    PLI_DATA_DIR,
    TERM_ORDER,
    load_complex,
)

_ROSETTA_INTERFACE_COLUMNS = {
    "fa_ljatr": ("dG_fa_atr",),
    "fa_ljrep": ("dG_fa_rep",),
    "fa_lk": ("dG_fa_sol",),
    "fa_elec": ("dG_fa_elec",),
    "hbond": (
        "dG_hbond_sc",
        "dG_hbond_bb_sc",
        "dG_hbond_sr_bb",
        "dG_hbond_lr_bb",
    ),
    "cart_hxltorsions": ("dG_hxl_tors",),
    "lk_ball_iso": ("dG_lk_ball_iso",),
    "lk_ball": ("dG_lk_ball",),
    "lk_bridge": ("dG_lk_ball_bridge",),
    "lk_bridge_uncpl": ("dG_lk_ball_bridge_uncpl",),
    "gen_torsions": ("dG_gen_bonded",),
}

_GRID_INTERACTION_TERMS = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "lk_ball_iso",
    "lk_ball",
    "lk_bridge",
    "lk_bridge_uncpl",
)


def _rosetta_scores(target):
    suffix = (
        "_complex_nometals.sc" if target in {"ace", "ada", "pde5"} else "_complex.sc"
    )
    path = PLI_DATA_DIR / f"{target}{suffix}"
    lines = [
        line.split()[1:]
        for line in path.read_text().splitlines()
        if line.startswith("SCORE:")
    ]
    assert len(lines) == 2, path
    return dict(zip(*lines, strict=True))


@pytest.mark.parametrize("target", sorted(GOLDEN_DDG))
def test_protein_ligand_cif_to_ddg_golden(target, backend, api, device):
    pose, database = load_complex(api, target, device)
    score = api.beta2016_score_function(device=device, param_db=database)
    ddg, _ = backend.ligand_interface(pose, database, score, LIGAND_RES_NAME)
    assert np.isfinite(ddg).all(), target
    np.testing.assert_allclose(ddg[0], GOLDEN_DDG[target], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        ddg[0], float(_rosetta_scores(target)["dG_total"]), rtol=0, atol=0.11
    )


@pytest.mark.parametrize("target", GOLDEN_PER_TERM)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ligand_receptor_perterm_baseline(target, dtype, backend, api, device):
    """Check all interface and ligand-internal channels at both precisions."""
    pose, database = load_complex(api, target, device)
    # Construct at normal precision before testing the requested scoring arithmetic.
    with backend.double_precision():
        pose = pose.replace(coords=backend.array(to_numpy(pose.coords), dtype))
        score = api.beta2016_score_function(device=device, param_db=database)
        interface, mask = backend.ligand_interface(
            pose, database, score, LIGAND_RES_NAME, sum_terms=False
        )
        interface = interface[:, 0]
        scorer = score.render_block_pair_scoring_module(pose)
        pairs = scorer(pose.coords, sum_terms=False)
        diagonal = backend.xp.linalg.diagonal(pairs)
        ligand_intra = to_numpy(diagonal[:, 0, mask].sum(-1))

    order = tuple(st.name for st in score.all_score_types())
    assert order == TERM_ORDER
    assert interface.shape == ligand_intra.shape == (len(TERM_ORDER),)
    # Measured maximum float32-vs-float64 row deviation was 1.43e-5 REU on CPU.
    atol = 1e-6 if dtype == np.float64 else 5e-5
    for name, actual in (("interface", interface), ("ligand_intra", ligand_intra)):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(
            actual, GOLDEN_PER_TERM[target][name], rtol=1e-6, atol=atol
        )
    np.testing.assert_allclose(
        interface.sum(), GOLDEN_DDG[target], rtol=1e-3, atol=1e-3
    )
    by_name = dict(zip(order, interface, strict=True))
    assert set(_GRID_INTERACTION_TERMS) <= by_name.keys()
    assert all(np.isfinite(by_name[term]) for term in _GRID_INTERACTION_TERMS)

    pbt = pose.packed_block_types
    ligand = [
        i
        for i, block in enumerate(pbt.active_block_types)
        if block.name3 == LIGAND_RES_NAME
    ]
    assert sum(pbt.active_block_types[i].n_torsions for i in ligand) > 0
    assert ligand_intra[order.index("gen_torsions")] != 0
    if target == "ache":
        assert sum(float(pbt.elec_partial_charge[i].sum()) for i in ligand) > 0.5
        assert by_name["fa_elec"] != 0

    # Rosetta prints three decimals. The largest observed difference was 0.1391 REU.
    columns = _rosetta_scores(target)
    for name, sources in _ROSETTA_INTERFACE_COLUMNS.items():
        expected = sum(float(columns[key]) for key in sources)
        np.testing.assert_allclose(
            by_name[name], expected, rtol=0, atol=0.2, err_msg=name
        )
