"""Regression tests for DUD benchmark ligands.

``test_score_tmol`` injects the golden ``.tmol`` params (Rosetta reference) and
scores the input pose with tmol, comparing per-term energies against the
pre-generated Rosetta ``.sc`` files. This isolates scoring correctness from
parameter generation.

Param-generation parity (SMILES -> Rosetta ``.params``) is covered separately
by the guanfeng SMILES suite (``test_smiles_semantic.py``,
``test_serialization_consistency.py``, ``test_params_reference.py``).
"""

from pathlib import Path

import pytest

from tests.data import data_path

DUD_DIR = data_path("dud_ligands")
DUD_CASES = [
    ("ada", name)
    for name in [
        "ZINC02169852",
        "ZINC03814293",
        "ZINC03814294",
        "ZINC03814298",
        "ZINC03814300",
        "ZINC03814305",
        "ZINC03814301",
        "ZINC03814297",
        "ZINC03814303",
        "ZINC01614355",
    ]
] + [
    ("comt", name)
    for name in [
        "ZINC00330141",
        "ZINC00392003",
        "ZINC00021789",
        "ZINC03801154",
        "ZINC03814480",
    ]
]


# Terms in score.sc we compare against tmol (values are already weighted).
# For a single isolated ligand, Rosetta's intra-residue terms correspond to
# tmol's full pair terms (no inter-residue contributions exist).
_ROS_TERMS = {
    "fa_intra_atr_xover4": "fa_ljatr",
    "fa_intra_rep_xover4": "fa_ljrep",
    "fa_intra_sol_xover4": "fa_lk",
    "fa_intra_elec": "fa_elec",
    "gen_bonded": "gen_torsions",
}


def _rosetta_score(sc_path: Path) -> dict[str, float]:
    """Parse a pre-generated score.sc file; values are already weighted."""
    with open(sc_path) as f:
        lines = [l for l in f if l.startswith("SCORE:")]
    header = lines[0].split()[1:]
    values = lines[1].split()[1:]
    scores = {}
    for h, v in zip(header, values):
        try:
            scores[h] = float(v)
        except ValueError:
            scores[h] = v
    return scores


@pytest.mark.parametrize("target,name", DUD_CASES)
def test_score_tmol(api, default_database, device, target, name):
    """Compare each weighted score against the Rosetta reference."""
    import biotite.structure.io
    from tmol_core.ligand import load_params_file
    from tmol_core.ligand._registry import _inject_ligand_preparations

    stem = DUD_DIR / target / name
    (prep,) = load_params_file(stem.with_suffix(".tmol"))
    database = _inject_ligand_preparations(default_database, [prep])
    atoms = biotite.structure.io.load_structure(f"{stem}_in.pdb")
    if isinstance(atoms, biotite.structure.AtomArrayStack):
        atoms = atoms[0]
    pose = api.pose_stack_from_atom_array(
        atoms, device=device, param_db=database, optimize_hydrogens=False
    )
    sfxn = api.beta2016_score_function(device=device, param_db=database)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    scores = scorer(pose.coords, sum_terms=False)
    actual = {
        st.name: float(scores[i, 0]) for i, st in enumerate(sfxn.all_score_types())
    }
    reference = _rosetta_score(stem.with_suffix(".sc"))
    for ros, tmol in _ROS_TERMS.items():
        assert abs(actual.get(tmol, 0.0) - reference.get(ros, 0.0)) < 1e-3, ros
