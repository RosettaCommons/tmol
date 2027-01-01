"""Capped group chemistry preserves explicit links and instance identity."""

import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.io import atom_array_from_file
from tmol_core.ligand import ligand_smiles_from_atom_array
from tmol_core.ligand._conjugate_model import _capped_conjugate_models
from tmol_core.ligand._detect import _dimorphite_protonate_smiles
from tests.data import data_path
from tests.core.ligand._components import serine_bonded_to_boronate

_eq = np.testing.assert_array_equal


def _smiles(array):
    return ligand_smiles_from_atom_array(array, with_atom_map=True)


def _protonated_mmff_mol(model, *, single_frag=False):
    smi = _dimorphite_protonate_smiles(_smiles(model.atom_array), ph=7.4)
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    if single_frag:
        assert len(Chem.GetMolFrags(mol)) == 1
    props = AllChem.MMFFGetMoleculeProperties(mol)
    assert props is not None
    src_to_loc = {int(s): i for i, s in enumerate(model.source_atom_indices) if s >= 0}
    return mol, props, src_to_loc


@pytest.mark.parametrize("duplicate", [False, True])
def test_capped_group_identity_and_mmff_coverage(conjugate_input, duplicate):
    fixture, original, db = conjugate_input
    array = original.copy()
    if duplicate:
        second = original.copy()
        second.chain_id[:] = "ZZ"
        array = array + second
    models = _capped_conjugate_models(array, db.chemical)
    # The source N-glycan fixture also contains an unanchored disaccharide.
    exp_links = {"biotin": 1, "nglycan": 8, "oglycan": 6}[fixture]
    assert sum(len(m.connections) for m in models) == exp_links * (
        2 if duplicate else 1
    )
    src_bonds = {(int(a), int(b)): int(o) for a, b, o in array.bonds.as_array()}
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    residues = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    seen = set()
    for m in models:
        arr, atoms = m.atom_array, m.source_atom_indices
        ret = atoms >= 0
        kept_idx = atoms[ret]
        kept = set(kept_idx)
        assert np.isnan(arr.coord).all() and len(kept) == int(ret.sum())
        assert not (kept & seen)
        seen.update(kept)
        _eq(m.source_residue_indices[ret], residues[kept_idx])
        for name in array.get_annotation_categories():
            _eq(arr.get_annotation(name)[ret], array.get_annotation(name)[kept_idx])
        if duplicate:
            n = len(original)
            assert np.all(kept_idx < n) or np.all(kept_idx >= n)
        for a, b, o in arr.bonds.as_array():
            if atoms[a] >= 0 and atoms[b] >= 0:
                key = tuple(sorted((int(atoms[a]), int(atoms[b]))))
                assert src_bonds[key] == int(o)
        mol, props, src_to_loc = _protonated_mmff_mol(m, single_frag=True)
        mapping = {
            a.GetAtomMapNum() - 1: a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() > 1
        }
        assert set(mapping) == set(range(len(arr)))
        bond_p, angle_p = props.GetMMFFBondStretchParams, props.GetMMFFAngleBendParams
        for a, b, _ in m.connections:
            ia, ib = mapping[src_to_loc[a]], mapping[src_to_loc[b]]
            assert bond_p(mol, ia, ib) is not None
            for ctr, oth in ((ia, ib), (ib, ia)):
                nbrs = [
                    n.GetIdx()
                    for n in mol.GetAtomWithIdx(ctr).GetNeighbors()
                    if n.GetIdx() != oth
                ]
                assert all(angle_p(mol, n, ctr, oth) is not None for n in nbrs)
        # Neutral cap model of biotin amide avoids the artificial ammonium charge.
        if fixture == "biotin":
            assert Chem.GetFormalCharge(mol) == 0
    _eq(array.coord[: len(original)], original.coord)


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_two_lysine_anchors_keep_distinct_chemical_contexts(conjugate_input):
    _, original, db = conjugate_input
    array = original.copy()
    (m0,) = _capped_conjugate_models(array, db.chemical)
    first_nz = next(
        i for link in m0.connections for i in link[:2] if array.atom_name[i] == "NZ"
    )
    second_nz = next(
        int(i) for i in np.flatnonzero(array.atom_name == "NZ") if i != first_nz
    )
    carbon = int(
        np.flatnonzero((array.res_name == "BTN") & (array.atom_name == "C10"))[0]
    )
    array.bonds.add_bond(second_nz, carbon, struc.BondType.SINGLE)
    (model,) = _capped_conjugate_models(array, db.chemical)
    assert len(model.connections) == 2 and len(set(model.source_residue_indices)) == 3
    mol, props, src_to_loc = _protonated_mmff_mol(model)
    sites = [
        next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == src_to_loc[idx] + 1)
        for idx in (first_nz, second_nz)
    ]
    assert [sum(n.GetAtomicNum() == 1 for n in a.GetNeighbors()) for a in sites] == [
        1,
        2,
    ]
    assert props.GetMMFFAtomType(sites[0].GetIdx()) != props.GetMMFFAtomType(
        sites[1].GetIdx()
    )
    assert [a.GetFormalCharge() for a in sites] == [0, 1]


def test_group_topology_is_independent_of_coordinates(conjugate_input):
    _, original, db = conjugate_input
    ref = _capped_conjugate_models(original, db.chemical)
    changed = original.copy()
    changed.coord[:] = np.random.default_rng(37).normal(size=changed.coord.shape) * 100
    for missing in (False, True):
        if missing:
            changed.coord[:] = np.nan
        models = _capped_conjugate_models(changed, db.chemical)
        assert len(models) == len(ref)
        for act, exp in zip(models, ref):
            _eq(act.source_atom_indices, exp.source_atom_indices)
            _eq(act.source_residue_indices, exp.source_residue_indices)
            _eq(act.atom_array.bonds.as_array(), exp.atom_array.bonds.as_array())
            assert act.connections == exp.connections
            assert _smiles(act.atom_array) == _smiles(exp.atom_array)


def test_capped_generation_preserves_observed_stereochemistry(api, conjugate_input):
    from tmol_core.ligand._connection_params import (
        _generate_conjugate_connection_params as gen_conn,
        _model_identity,
        _parameterized_model,
    )
    from tmol_core.ligand._rdkit_mol import _ligand_atom_array_to_rdkit_mol

    _, array, db = conjugate_input
    chi_none, det = Chem.ChiralType.CHI_UNSPECIFIED, np.linalg.det
    identities = []
    for reflected in (False, True):
        source = array.copy()
        if reflected:
            source.coord *= -1
        models = _capped_conjugate_models(source, db.chemical)
        identities.append([_model_identity(m) for m in models])
        checked = 0
        for m in models:
            assert np.isnan(m.atom_array.coord).all()
            mol, _, mapping = _parameterized_model(m, ph=7.4)
            assert any(a.GetChiralTag() != chi_none for a in mol.GetAtoms())
            assert m.molecule.GetNumConformers() == 0
            smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), ignoreAtomMapNumbers=True)
            info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
                smiles, res_name="CONJ", protonate=False, seed=20250828
            )
            gen = _ligand_atom_array_to_rdkit_mol(info, keep_hydrogens=True)
            heavy = [a.GetIdx() for a in gen.GetAtoms() if a.GetAtomicNum() > 1]
            gen_idx = dict(zip(info.source_atom_order, heavy, strict=True))
            loc_idx = {i: loc for loc, i in mapping.items()}
            xyz = gen.GetConformer().GetPositions()
            for atom in mol.GetAtoms():
                if atom.GetChiralTag() == chi_none:
                    continue
                nbrs = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
                indices = [loc_idx[i] for i in [atom.GetIdx(), *nbrs[:3]]]
                orig = m.source_atom_indices[indices]
                if len(indices) != 4 or (orig < 0).any():
                    continue
                before = source.coord[orig].astype(float)
                if not np.isfinite(before).all():
                    continue
                after = xyz[[gen_idx[i] for i in indices]]
                # Signed local volumes compare observed vs regenerated handedness.
                assert det(before[1:] - before[0]) * det(after[1:] - after[0]) > 0
                checked += 1
        assert checked > 0
    assert identities[0] != identities[1]
    with pytest.raises(ValueError, match="Incompatible conjugate chemistry"):
        gen_conn(array + source, db)


@pytest.mark.parametrize(
    "fixture", ["6dmz_mod_d", "gamma_peptide_1gac", "na_rna_psu_1bzt"]
)
def test_declared_input_classes_resolve_prepared_polymer_types(api, fixture):
    from tmol_core.ligand._connection_params import (
        _generate_conjugate_connection_params as gen_conn,
    )

    array = atom_array_from_file(data_path("ncaa_fixtures", fixture + ".cif"))
    db, ordering = api.ligand.prepare_ligands(array, seed=20250828)
    assert any(
        r.io_equiv_class in array.res_name and r.io_equiv_class != r.name
        for r in db.chemical.residues
        if r.name == r.base_name
    )
    assert set(array.res_name) <= set(ordering.restype_io_equiv_classes)
    # Ordinary polymer and curated disulfide links need no generated attachments.
    assert gen_conn(array, db) == ()


def test_unprepared_covalent_partner_is_refused_or_cut_but_never_a_crash(
    default_database,
):
    """Unprepared covalent partners raise LigandPreparationError or drop cleanly."""
    from tmol_core.ligand import LigandPreparationError
    from tmol_core.ligand._preparation import _prepare_conjugate_params

    array = serine_bonded_to_boronate()
    with pytest.raises(LigandPreparationError, match="covalently bonded but not"):
        _prepare_conjugate_params(array, default_database, 7.4, strict_ligands=True)
    prepared, records, replacements = _prepare_conjugate_params(
        array, default_database, 7.4, strict_ligands=False
    )
    assert prepared is default_database and not records and not replacements


@pytest.mark.parametrize(
    "stem, expected",
    [
        # TYZ caps Arg1's N in one copy and acylates Lys21's NZ in another
        (
            "tyz_cap_and_conjugate_3w93",
            ["ARG:cterm", "LYS:cterm:nterm:conj_NZ", "TYZ:nterm", "TYZ:nterm:conj_C7"],
        ),
        # PYR, with no polymer port, acylates Ser69's backbone N
        (
            "pyr_serine_amide_1i72",
            ["PYR:conj_C:conj_CA", "SER:cterm:conj_N", "MAO:conj_N"],
        ),
    ],
)
def test_a_polymer_port_links_only_to_the_complementary_port(
    api, device, stem, expected
):
    """Only complementary up-to-down ports form polymer links; all others conjugate."""
    array = atom_array_from_file(data_path("sweep_regressions", stem + ".cif.zst"))
    pose = api.pose_stack_from_atom_array(
        array,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    bts = pose.packed_block_types.active_block_types
    assert [
        bts[i].name for i in pose.block_type_ind64[0].tolist() if i >= 0
    ] == expected


def test_incompatible_attachment_chemistry_names_both_sites(api):
    """5LNU KIK alkylates one lysine NZ (2 H kept) and forms an enamine on another."""
    array = atom_array_from_file(
        data_path("sweep_regressions", "kik_lysine_crosslink_5lnu.cif.zst")
    )
    with pytest.raises(ValueError, match="Incompatible conjugate chemistry") as exc:
        api.ligand.prepare_ligands(array, seed=0)
    msg = str(exc.value)
    assert "A:98 NZ bonded to KIK C1 keeps 2 H" in msg
    assert "A:166 NZ bonded to KIK C5 keeps 1 H" in msg


def test_a_ligand_holding_mercury_is_refused_as_a_metal_ligand(api, device):
    """CCD EMC holds Hg and is refused as a ligand containing metal atoms."""
    from atomworks.io.utils.ccd import atom_array_from_ccd_code
    from tmol_core.ligand import LigandPreparationError

    ligand = atom_array_from_ccd_code("EMC")
    with pytest.raises(LigandPreparationError, match="metal atoms"):
        api.pose_stack_from_atom_array(
            ligand[ligand.element != "H"],
            device=device,
            prepare_ligands=True,
            optimize_hydrogens=False,
        )
