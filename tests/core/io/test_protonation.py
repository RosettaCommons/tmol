"""The protonation state tmol takes from AtomWorks for the residues it builds."""

import biotite.structure as struc
import numpy as np
import pytest
from atomworks.io.utils.ccd import atom_array_from_ccd_code

from tests.data import data_path
from tmol_core.chemical import DEPROTONATED_VAR_IND
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.io import atom_array_from_file, protonation_input as pi


@pytest.fixture(autouse=True)
def _isolated_states():
    saved = list(pi._STATES.items())
    pi._STATES.clear()
    try:
        yield
    finally:
        pi._STATES.clear()
        pi._STATES.update(saved)


def _fresh_forms():
    return pi._database_forms(default_patched_chemical_database())


def _heavy(*parts, drop_water=False):
    s = atom_array_from_file(data_path(*parts))
    mask = (s.element != "H") & (s.res_name != "HOH" if drop_water else True)
    return s[mask]


def _cysteine_on_zinc(distance):
    cys = atom_array_from_ccd_code("CYS")
    cys = cys[(cys.element != "H") & (cys.atom_name != "OXT")]
    zinc = atom_array_from_ccd_code("ZN")
    zinc.res_id[:] = 2
    sg, cb = (cys.coord[cys.atom_name == n][0] for n in ("SG", "CB"))
    zinc.coord[0] = sg + distance * (sg - cb) / np.linalg.norm(sg - cb)
    site = struc.concatenate([cys, zinc])
    site.set_annotation("charge", np.r_[np.zeros(len(cys), int), 2])
    site.bonds = struc.connect_via_residue_names(site)
    return site, np.array([[len(cys), np.flatnonzero(cys.atom_name == "SG")[0]]])


@pytest.mark.parametrize(
    "path",
    [
        ("cif", "3N0I.cif"),
        ("metal_fixtures", "zn_tetrahedral_3ks3.cif.zst"),
        ("metal_fixtures", "cua_ba3_2cua.cif.zst"),
    ],
    ids=["3n0i", "3ks3_zinc", "2cua_copper"],
)
def test_states_by_context_match_the_whole_structure(path, monkeypatch):
    """A residue's state read from its bonded context is the whole structure's."""
    monkeypatch.setattr(pi, "_STATE_CAPACITY", 1)
    forms = _fresh_forms()
    marked = pi._with_atomworks_hydrogens(
        _heavy(*path), forms=forms, residue_names=list(forms)
    )
    variant = marked.get_annotation(pi.PROTONATION_VARIANT)
    starts = struc.get_residue_starts(marked, add_exclusive_stop=True)
    ss = pi._disulfides(marked)
    extra = np.r_[
        pi._polymer_gap_links(marked, starts, {}), np.c_[ss, np.ones(len(ss), int)]
    ]
    parent, _, (charged, charge), _, free = pi._placed_hydrogens(
        marked, marked.res_name != "HOH", 7.4, extra
    )
    count = np.bincount(parent, minlength=len(marked))
    count[free] = -1
    count[~np.isfinite(marked.coord).all(axis=-1)] = -1
    charges = np.zeros(len(marked), dtype=int)
    charges[charged] = charge

    checked = 0
    for a, b in zip(starts[:-1], starts[1:]):
        name = marked.res_name[a]
        if name in forms and forms[name][0]:
            state = {
                str(marked.atom_name[i]): (int(count[i]), int(charges[i]))
                for i in range(a, b)
            }
            assert variant[a] == pi._variant(forms[name], state)
            checked += 1
    assert checked > 10


@pytest.mark.parametrize("lengths", [(2.3, 3.6), (3.6, 2.3)], ids=["near", "far"])
def test_a_cached_state_follows_the_metal_bond_length(lengths):
    """A thiolate on a bonded zinc, a thiol past AtomWorks' reach, in either order."""
    forms = _fresh_forms()
    for d in lengths:
        site, coord = _cysteine_on_zinc(d)
        marked = pi._with_atomworks_hydrogens(site, coordination=coord, forms=forms)
        assert marked.get_annotation(pi.PROTONATION_VARIANT)[0] == (
            DEPROTONATED_VAR_IND if d < 3 else 0
        )


def test_a_ligand_numbered_after_its_chain_is_not_bonded_to_it():
    """3T14 FAD 500 follows MET 418 in chain A; its pyrophosphate stays a dianion."""
    p = pi._with_atomworks_hydrogens(
        _heavy(
            "atomworks_regressions", "sulfur_attachments_3t14.cif.zst", drop_water=True
        )
    )
    mask = (p.res_name == "FAD") & np.isin(p.atom_name, ("O1A", "O2A", "O1P", "O2P"))
    assert p.charge[mask].sum() == -2


def test_free_nucleotides_of_one_chain_are_not_linked():
    """Two AMP ligands of one chain and entity (8gpb) are no dinucleotide: each O3' is a hydroxyl."""
    p = pi._with_atomworks_hydrogens(
        _heavy("sweep_regressions", "free_nucleotides_8gpb.cif.zst")
    )
    for o3 in np.flatnonzero(p.atom_name == "O3'"):
        assert sorted(p.element[p.bonds.get_bonds(o3)[0]]) == ["C", "H"]


def test_a_heme_split_from_its_iron_keeps_the_porphyrin_dianion():
    """155C HEM's Fe becomes an ion residue; NA and NC stay anionic, not radicals."""
    from tmol_core.io.structure_context import _with_input_hydrogens

    heavy = _heavy("cif", "155c__1__1.A__1.B.cif", drop_water=True)
    p = _with_input_hydrogens(
        heavy, 7.4, None, default_patched_chemical_database(), True
    )
    heme = p[p.res_name == "HEM"]
    assert heme.charge[np.isin(heme.atom_name, ("NA", "NB", "NC", "ND"))].sum() == -2


@pytest.mark.parametrize("lengths", [(2.3, 3.6), (3.6, 2.3)])
@pytest.mark.parametrize("warm_cache", [False, True])
def test_ensembles_reject_model_dependent_protonation(lengths, warm_cache):
    """One stack cannot describe both a zinc thiolate and a free thiol."""
    forms = _fresh_forms()
    models = [_cysteine_on_zinc(d)[0] for d in lengths]
    _, coord = _cysteine_on_zinc(lengths[0])
    if warm_cache:
        for m in models:
            pi._with_atomworks_hydrogens(m, coordination=coord, forms=forms)
    with pytest.raises(ValueError, match="protonates the models.*differently"):
        pi._with_atomworks_hydrogens(
            struc.stack(models), coordination=coord, forms=forms
        )


def test_ensembles_preserve_metadata_coordinates_and_cached_states(monkeypatch):
    model, coord = _cysteine_on_zinc(2.3)
    stack = struc.stack([model, model.copy()])
    stack.box = np.array([np.eye(3) * 20, np.eye(3) * 21])
    stack._custom_ccd_registry = {}
    forms = _fresh_forms()
    placed, calls = pi._placed_hydrogens, []

    def counted(*args, **kwargs):
        calls.append(None)
        return placed(*args, **kwargs)

    monkeypatch.setattr(pi, "_placed_hydrogens", counted)
    for _ in range(2):
        m = pi._with_atomworks_hydrogens(stack, coordination=coord, forms=forms)
        assert m.get_annotation(pi.PROTONATION_VARIANT)[0] == 4
        np.testing.assert_array_equal(m.coord, stack.coord)
        np.testing.assert_array_equal(m.box, stack.box)
        assert (
            m.bonds == stack.bonds
            and m._custom_ccd_registry is stack._custom_ccd_registry
        )
    assert len(calls) == 1


def test_an_unchanged_protonated_ensemble_retains_identity():
    model = atom_array_from_ccd_code("ALA")
    stack = struc.stack([model, model.copy()])
    assert pi._with_atomworks_hydrogens(stack) is stack
