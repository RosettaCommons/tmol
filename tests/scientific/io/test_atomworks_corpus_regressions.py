"""Run AtomWorks construction and minimization regressions on both frontends."""

import collections
import json

import attr
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.core.io.atomworks import assert_metal_bonds_are_coordination
from tests.data import data_path
from tests.scientific.execution import score_and_minimize
from tests.scientific.io import (
    assert_same_connections,
    assert_same_energy,
    assert_same_pose,
)
from tests.scientific.ligand.preparation import residue_charges
from tests.scientific.pose import assert_all_source_connections
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import to_numpy

DATA = data_path("atomworks_regressions")


@pytest.mark.parametrize("pdb,sugar,count", [("1en2", "NAG", 4), ("4ndz", "GLC", 10)])
def test_terminal_and_linked_glycans_construct_score_and_minimize(
    pdb, sugar, count, build_context, build_pose, backend
):
    array = atom_array_from_file(DATA / f"terminal_and_linked_glycans_{pdb}.cif.zst")
    metal = np.isin(np.char.upper(array.element), ("ZN", "NA", "MG", "CA"))
    assert_metal_bonds_are_coordination(array, metal)
    array = array[~metal & (array.res_name != "HOH")]
    supplied = array.coord.copy()
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    db = context.parameter_database
    residues = {r.name: r for r in db.chemical.residues}
    base_charge = sum(residue_charges(db, residues[sugar]).values())
    assert "O1" in {a.name for a in residues[sugar].atoms}
    records = db.scoring.cartbonded.connection_params
    assert records
    assert all(p.K == 300 for r in records for p in r.length_parameters)
    assert all(p.K == 80 for r in records for p in r.angle_parameters)
    pose = build_pose(array, context=context, find_additional_disulfides=False)
    np.testing.assert_array_equal(array.coord, supplied)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    # 4NDZ also has five partly resolved protein termini lacking C. The
    # current backbone contract excludes them as well as unresolved residues;
    # this glycan regression makes those remaining exclusions explicit.
    retained, partial = [], 0
    for a, b in zip(starts[:-1], starts[1:]):
        observed_names = set(
            array.atom_name[a:b][np.isfinite(array.coord[a:b]).all(-1)]
        )
        missing_c = not array.hetero[a] and "C" not in observed_names
        partial += bool(observed_names) and missing_c
        retained.extend([not missing_c] * (b - a))
    retained = np.asarray(retained)
    assert partial == (0 if pdb == "1en2" else 5)
    assert not array.hetero[~retained].any()
    assert_all_source_connections(pose, array[retained])
    glycans, terminal = 0, 0
    stereocenters = []
    coords = to_numpy(pose.coords)[0]
    for bi, residue in enumerate(struc.residue_iter(array[retained])):
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, bi])]
        offset = int(pose.block_coord_offset[0, bi])
        if residue.res_name[0] != sugar:
            continue
        # Packing can rebuild incomplete protein sidechains; these glycans
        # must keep every supplied heavy-atom coordinate exactly.
        observed = residue[
            np.isfinite(residue.coord).all(axis=-1)
            & ~np.isin(residue.element, ("H", "D"))
        ]
        indices = [offset + bt.atom_to_idx[str(n)] for n in observed.atom_name]
        np.testing.assert_array_equal(coords[indices], observed.coord)
        glycans += 1
        has_o1 = "O1" in residue.atom_name
        terminal += has_o1
        assert ("O1" in bt.atom_to_idx) == has_o1
        assert ("conj_C1" in bt.connection_to_cidx) != has_o1
        rt = residues[bt.name]
        assert sum(residue_charges(db, rt).values()) == pytest.approx(
            base_charge, abs=1e-8
        )
        names = {a.name for a in rt.atoms} | {c.name for c in rt.connections}
        assert all(
            {ic.parent, ic.grand_parent, ic.great_grand_parent} <= names
            for ic in rt.icoors
            if ic.name in names
        )
        # A generated terminal oxygen must keep the anomeric handedness. All
        # observed ring centers also retain the prepared conformer's chirality.
        ideal = bt.ideal_coords[bt.at_to_icoor_ind]
        xyz = coords[offset : offset + bt.n_atoms]
        for center in ("C1", "C2", "C3", "C4", "C5"):
            ai = bt.atom_to_idx[center]
            heavy = sorted(
                {
                    b
                    for a, b in bt.bond_indices
                    if a == ai
                    and not bool(
                        pose.packed_block_types.atom_is_hydrogen[
                            int(pose.block_type_ind[0, bi]), b
                        ]
                    )
                }
            )
            if len(heavy) == 3:
                stereocenters.append(
                    (
                        offset + ai,
                        np.asarray(heavy) + offset,
                        np.linalg.det(ideal[heavy] - ideal[ai]),
                    )
                )
                assert (
                    np.linalg.det(ideal[heavy] - ideal[ai])
                    * np.linalg.det(xyz[heavy] - xyz[ai])
                    > 0
                )
    assert glycans == count
    assert terminal == (1 if pdb == "1en2" else 5)
    _, minimized = score_and_minimize(
        pose, context, max_iter=100 if backend.requested_device == "cuda" else 10
    )

    xyz = to_numpy(minimized.coords)[0]
    for center, neighbors, handedness in stereocenters:
        assert handedness * np.linalg.det(xyz[neighbors] - xyz[center]) > 0


def test_decreasing_water_author_ids_preserve_full_input(build_context, build_pose):
    array = atom_array_from_file(DATA / "decreasing_water_author_ids_5xnl.cif.zst")
    assert int(np.isfinite(array.coord).all(axis=-1).sum()) == 98986
    waters = array[array.res_name == "HOH"]
    assert len(waters) == struc.get_residue_count(waters) == 1076
    # Parse the whole photosystem; score protein A with metal cofactors deferred.
    chain = "A"  # Preserve the author chain ID.
    protein = array[(array.chain_id == chain) & struc.filter_amino_acids(array)]
    assert struc.get_residue_count(protein) > 300
    context = build_context(protein)
    pose = build_pose(protein, context=context)
    score_and_minimize(pose, context)


def test_a_ligand_whose_only_hydrogens_a_metal_displaces_is_prepared_without_them(
    build_context, build_pose
):
    """5XNL's BCT D 401 binds the non-heme Fe through O2 and O3: a carbonate."""

    array = atom_array_from_file(DATA / "decreasing_water_author_ids_5xnl.cif.zst")
    iron = np.flatnonzero((array.res_name == "FE2") & (array.chain_id == "A"))
    near = np.linalg.norm(array.coord - array.coord[iron], axis=1) < 3.0
    residue = struc.get_all_residue_positions(array)
    site = array[np.isin(residue, residue[near])]
    site = site[np.char.upper(site.element) != "H"]
    context = build_context(site, prepare_ligands=True, ligand_seed=20260928)
    pose = build_pose(site, context=context)

    types = pose.packed_block_types.active_block_types
    names = {types[i].name: types[i] for i in pose.block_type_ind[0].tolist() if i >= 0}
    (carbonate,) = [t for n, t in names.items() if n.startswith("BCT")]
    assert [a.name for a in carbonate.atoms if a.name.startswith("H")] == []


def test_af3_cyclic_peptide_resolves_leaving_atoms_and_minimizes(
    build_context, build_pose
):
    path = DATA / "af3_cyclic_peptide_7ubd.cif"
    array = atom_array_from_file(path)
    site = pdbx.CIFFile.read(path).block["atom_site"]
    retained = {
        (str(c), int(r), str(n)): xyz
        for c, r, n, xyz in zip(
            array.chain_id, array.res_id, array.atom_name, array.coord
        )
    }
    observed = np.stack(
        [site[axis].as_array(float) for axis in ("Cartn_x", "Cartn_y", "Cartn_z")],
        axis=1,
    )
    for chain, residue, name, expected in zip(
        site["auth_asym_id"].as_array(str),
        site["auth_seq_id"].as_array(int),
        site["label_atom_id"].as_array(str),
        observed,
    ):
        if name != "OXT":
            np.testing.assert_allclose(
                retained[chain, residue, name], expected, atol=1e-6
            )
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    assert int((pose.block_type_ind >= 0).sum()) == 8
    assert all(
        "OXT" not in pose.packed_block_types.active_block_types[int(i)].atom_to_idx
        for i in pose.block_type_ind[0].tolist()
    )
    assert int((pose.inter_residue_connections[..., 0] >= 0).sum()) == 16
    assert_all_source_connections(pose, array)
    score_and_minimize(pose, context)


@pytest.mark.parametrize("assembly_id", [None, "1", "2", "copies"])
def test_terminal_nucleoside_keeps_its_backbone_and_minimizes(
    assembly_id, tmp_path, build_pose, backend, api, device
):
    path = DATA / "terminal_nucleotide_145d.cif"
    if assembly_id == "copies":
        # Two separated copies exercise instance identity and coordinate transforms.
        cif = pdbx.CIFFile.read(path)
        operations = cif.block["pdbx_struct_oper_list"]
        columns = {
            name: np.repeat(operations[name].as_array(str), 2) for name in operations
        }
        columns["id"] = ["1", "2"]
        columns["vector[1]"] = ["0", "40"]
        cif.block["pdbx_struct_oper_list"] = pdbx.CIFCategory(columns)
        cif.block["pdbx_struct_assembly_gen"] = pdbx.CIFCategory(
            {
                "assembly_id": ["copies"],
                "oper_expression": ["(1,2)"],
                "asym_id_list": ["A"],
            }
        )
        path = tmp_path / "copies.cif"
        cif.write(path)
    pose, context = api.pose_stack_from_file(
        path,
        device=device,
        assembly_id=assembly_id,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        return_context=True,
    )
    blocks = 24 if assembly_id is None else 12
    assert int((pose.block_type_ind >= 0).sum()) == blocks
    types = [
        pose.packed_block_types.active_block_types[int(i)]
        for i in pose.block_type_ind[0].tolist()
    ]
    assert all(bt.properties.polymer.backbone_type == "dna" for bt in types)
    assert types[0].name == "MCY:na5prime"
    # Each strand has six residues; proximity adds no conjugations.
    assert int((pose.inter_residue_connections[..., 0] >= 0).sum()) == blocks // 6 * 10
    assert not any("conj_" in bt.name for bt in types)
    array = atom_array_from_file(path, assembly_id=assembly_id)
    array = array[array.res_name != "HOH"]
    assert_all_source_connections(pose, array)
    if assembly_id == "copies":
        declared = atom_array_from_file(path, assembly_id=assembly_id)
        known = build_pose(declared, context=context)
        assert_same_pose(known, pose)
        first = array[array.chain_iid == "A_1"]
        second = array[array.chain_iid == "A_2"]
        np.testing.assert_array_equal(first.atom_name, second.atom_name)
        np.testing.assert_allclose(second.coord, first.coord + [40, 0, 0], atol=1e-5)
        # Direct AtomWorks arrays keep the original chain labels alongside IIDs.
        array.chain_id = np.array([name.split("_")[0] for name in array.chain_iid])
        original_chains = array.chain_id.copy()
        canonical = backend.canonical_form(
            array, canonical_ordering=context.canonical_ordering
        )
        assert np.unique(to_numpy(canonical["chain_id"])).size == 2
        direct = build_pose(array, context=context)
        np.testing.assert_array_equal(array.chain_id, original_chains)
        assert_same_pose(direct, pose)
    # The asymmetric unit contains overlapping alternative duplexes. Its large
    # clashes need a fixed budget: relative-energy convergence can stop too early.
    # The budget is the smallest that still resolves every clash below; it is the
    # most expensive minimization in this file, so do not raise it casually.
    _, minimized = score_and_minimize(
        pose,
        context,
        max_iter=600 if assembly_id is None else 100,
        fixed_iterations=assembly_id is None,
    )
    offsets = pose.block_coord_offset[0].tolist()
    coords = to_numpy(minimized.coords)[0]
    for block, row in enumerate(pose.inter_residue_connections[0].tolist()):
        for conn, (partner, port) in enumerate(row):
            if partner <= block:
                continue
            a = offsets[block] + int(types[block].ordered_connection_atoms[conn])
            b = offsets[partner] + int(types[partner].ordered_connection_atoms[port])
            length = np.linalg.norm(coords[a] - coords[b])
            assert 1.3 < float(length) < 2.0


def test_macrocycle_preserves_every_bond_across_residue_order(
    build_context, build_pose
):
    array = atom_array_from_file(DATA / "macrocycle_1xvk.cif")
    # Free magnesium is deferred; waters follow the constructor's usual policy.
    array = array[(np.char.upper(array.element) != "MG") & (array.res_name != "HOH")]
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    records = context.parameter_database.scoring.cartbonded.connection_params
    assert any({r.connection1, r.connection2} == {"conj_C", "conj_OG"} for r in records)
    assert all(p.K == 300 for r in records for p in r.length_parameters)
    assert all(p.K == 80 for r in records for p in r.angle_parameters)
    residue = next(r for r in context.restype_set.residue_types if r.name == "QUI")
    assert {"N1", "C2", "O1"} <= set(residue.atom_to_idx)
    assert np.isfinite(residue.compute_ideal_coords()).all()
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    assert len(starts) - 1 == 18
    energies = []
    for order in (np.arange(18), np.arange(18)[::-1]):
        indices = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in order])
        pose = build_pose(array[indices], context=context)
        assert_all_source_connections(pose, array[indices])
        energies.append(score_and_minimize(pose, context)[0])
    assert_same_energy(*energies)


@pytest.mark.parametrize(
    "fixture, shared_type",
    [
        ("repeated_glycans_6mub", None),
        ("repeated_partner_glycans_1ivo", "NAG:conj_C1"),
        ("repeated_partner_glycans_1hge", "NAG:conj_C1:conj_O4"),
        ("terminal_asj_glycans_1iau", "NAG:conj_C1"),
    ],
)
def test_repeated_glycans_share_transferable_attachment_targets(
    fixture, shared_type, build_context, build_pose, conformer_execution
):
    from tmol_core.ligand._connection_params import (
        _generate_conjugate_connection_params,
    )

    array = atom_array_from_file(DATA / f"{fixture}.cif.zst")
    array = array[array.res_name != "HOH"]
    metals = np.isin(np.char.upper(array.element), ("ZN", "NA", "MG", "CA"))
    assert_metal_bonds_are_coordination(array, metals)
    array = array[~metals]
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    database = context.parameter_database
    if fixture == "terminal_asj_glycans_1iau":
        terminal_atoms = context.canonical_ordering.termini_patch_added_atoms
        assert {"OD1", "OD2"} <= set(terminal_atoms["ASJ", "cterm"])
        assert {"OD1", "OD2"}.isdisjoint(terminal_atoms["ASP", "cterm"])
    records = database.scoring.cartbonded.connection_params
    if shared_type is None:
        assert any(
            r.block_type1 == "MAN:conj_C1" and r.block_type2 == "MAN:conj_C1:conj_O2"
            for r in records
        )
    else:
        targets = {
            p.x0
            for r in records
            if (r.block_type1, r.connection1) == (shared_type, "conj_C1")
            or (r.block_type2, r.connection2) == (shared_type, "conj_C1")
            for p in r.length_parameters
        }
        assert len(targets) > 1  # Pair-specific targets must not collapse together.
    assert all(p.K == 300 for r in records for p in r.length_parameters)
    assert all(p.K == 80 for r in records for p in r.angle_parameters)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    reversed_array = array[
        np.concatenate([np.arange(a, b) for a, b in zip(starts[-2::-1], starts[:0:-1])])
    ]
    # Both repeated sites and separately prepared poses must agree, independent
    # of encounter order or random seed. Supplied records cannot mask regeneration.
    regenerated = _generate_conjugate_connection_params(
        reversed_array, database, seed=1
    )
    assert len(regenerated) == len(records)
    for generated, installed in zip(regenerated, records):
        metadata = json.loads(installed.provenance)
        correction = metadata.pop("local_conjugate")
        assert correction["charge_model"] == "conserved-patched-residue-v1"
        assert metadata == json.loads(generated.provenance)
        assert attr.evolve(installed, provenance="") == attr.evolve(
            generated, provenance=""
        )
    energies, identities, coordinates = [], [], []
    for source in (array, reversed_array):
        # Require the declared graph exactly in this regression. The corpus
        # runner separately exercises the default disulfide-inference policy.
        pose = build_pose(source, context=context, find_additional_disulfides=False)
        # The full input includes entirely unresolved protein residues. The
        # constructor excludes them; it must retain every observed residue and
        # every glycan, including all their declared attachment bonds.
        starts = struc.get_residue_starts(source, add_exclusive_stop=True)
        retained = np.concatenate(
            [
                np.full(b - a, np.isfinite(source.coord[a:b]).any() or source.hetero[a])
                for a, b in zip(starts[:-1], starts[1:])
            ]
        )
        assert not np.isfinite(source.coord[~retained]).any()
        assert not source.hetero[~retained].any()
        assert_all_source_connections(pose, source[retained])
        blocks = [
            (pose.packed_block_types.active_block_types[t], offset)
            for t, offset in zip(
                pose.block_type_ind[0].tolist(), pose.block_coord_offset[0].tolist()
            )
        ]
        coords = to_numpy(pose.coords)[0]
        if fixture == "terminal_asj_glycans_1iau":
            retained_source = source[retained]
            asj = []
            for block, residue in zip(blocks, struc.residue_iter(retained_source)):
                bt, offset = block
                observed = residue[np.isfinite(residue.coord).all(axis=-1)]
                assert len(set(observed.atom_name)) == len(observed)
                indices = [offset + bt.atom_to_idx[str(n)] for n in observed.atom_name]
                np.testing.assert_allclose(coords[indices], observed.coord, atol=1e-6)
                if residue.res_name[0] == "ASJ":
                    assert "cterm" in bt.name and "conj_C" in bt.name
                    assert {"OD1", "OD2"} <= set(bt.atom_to_idx)
                    asj.append(bt)
            assert len(asj) == 1
        if source is reversed_array:
            blocks.reverse()
        identities.append([bt.name for bt, _ in blocks])
        coordinates.append(
            np.concatenate(
                [coords[offset : offset + bt.n_atoms] for bt, offset in blocks]
            )
        )
        energies.append(score_and_minimize(pose, context)[0])
    assert identities[0] == identities[1]
    np.testing.assert_allclose(
        coordinates[0], coordinates[1], strict=True, equal_nan=False, atol=1e-4, rtol=0
    )
    assert_same_energy(*energies)


def test_unknown_heavy_atom_is_not_silently_deleted(backend):
    # The fixture deliberately conflicts: label XYZ versus author CG. The
    # native reader legitimately uses CG; the label-based view must reject XYZ.
    cif = pdbx.CIFFile.read(DATA / "unknown_heavy_atom_1a8o.cif")
    array = pdbx.get_structure(cif, model=1, use_author_fields=False)
    assert np.count_nonzero(array.atom_name == "XYZ") == 1
    with pytest.raises(ValueError, match="Heavy atoms.*ASP.*XYZ"):
        backend.canonical_form(array)


def test_duplicate_canonical_atoms_are_rejected(backend):
    array = struc.AtomArray(6)
    array.res_name[:] = "ALA"
    array.res_id[:] = 1
    array.atom_name = ["N", "CA", "C", "O", "CB", "HB1"]
    array.element = ["N", "C", "C", "O", "C", "H"]
    array.coord[:] = np.arange(18).reshape(6, 3)
    for name, alias in (("CA", "CA"), ("HB1", "1HB")):
        duplicate = array[array.atom_name == name]
        duplicate.atom_name[:] = alias
        with pytest.raises(ValueError, match="Multiple input atoms map to canonical"):
            backend.canonical_form(array + duplicate)
    second = array.copy()
    second.ins_code[:] = "A"
    canonical = backend.canonical_form(array + second)
    assert canonical["res_types"].shape == (1, 2)
    assert np.isfinite(to_numpy(canonical["coords"])).all(-1).sum() == 2 * len(array)


@pytest.mark.parametrize(
    "kind,n_hydrogens,bond_type", [("amine", 1, "SINGLE"), ("imine", 0, "DOUBLE")]
)
def test_generated_amine_attachment_uses_bonded_hydrogen_count(
    kind, n_hydrogens, bond_type, build_context, build_pose
):
    from tmol_core.ligand._conjugation_patches import _hydrogens_on

    array = atom_array_from_file(DATA / f"generated_{kind}_attachment.cif")
    context = build_context(array, prepare_ligands=True, ligand_seed=20260913)
    db = context.parameter_database
    residues = {r.name: r for r in db.chemical.residues}
    name = str(array.res_name[array.atom_name == "N1"][0])
    base, patched = residues[name], residues[name + ":conj_N1"]
    assert len(_hydrogens_on(base, "N1", db.chemical)) == 3
    assert len(_hydrogens_on(patched, "N1", db.chemical)) == n_hydrogens
    assert next(c.type for c in patched.connections if c.name == "conj_N1") == bond_type
    assert next(a.atom_type for a in patched.atoms if a.name == "N1") == (
        "Nad" if kind == "amine" else "Nim"
    )
    if bond_type == "DOUBLE":
        for rt in residues.values():
            for connection in rt.connections:
                if connection.type == "DOUBLE":
                    assert all(
                        connection.name not in (t.b.connection, t.c.connection)
                        for t in rt.torsions
                    )
    assert sum(residue_charges(db, patched).values()) == pytest.approx(
        sum(residue_charges(db, base).values()), abs=1e-8
    )
    pose = build_pose(array, context=context)
    assert_all_source_connections(pose, array)
    score_and_minimize(pose, context)


def test_schiff_base_reports_missing_covalent_partner_backbone(api, device):
    # The double bond can be prepared, but this source has no LYS N/CA/C
    # coordinates. Construction must not discard its covalent partner.
    with pytest.raises(
        ValueError, match="Cannot discard an incomplete or unsupported residue"
    ):
        api.pose_stack_from_file(
            DATA / "schiff_base_double_bond.cif",
            device=device,
            prepare_ligands=True,
            ligand_seed=20260909,
            optimize_hydrogens=False,
        )


def test_conflicting_myristate_connections_are_reported(build_pose):
    array = atom_array_from_file(DATA / "conflicting_myristate_1aym.cif.zst")
    # The complete source has a free zinc ion; metal parameters are out of scope.
    array = array[array.res_name != "ZN"]
    before = array.bonds.as_array().copy()
    with pytest.raises(ValueError, match=r"MYR\.C1.*multiple declared partners") as exc:
        build_pose(array, prepare_ligands=True, ligand_seed=20250828)
    assert ".N (" in str(exc.value) and ".CA (" in str(exc.value)
    np.testing.assert_array_equal(array.bonds.as_array(), before)


def test_a_histidine_bridging_two_zinc_is_the_imidazolate(build_pose):
    array = atom_array_from_file(DATA / "bridging_histidine_6iu8.cif.zst")
    pose_stack = build_pose(array)
    block_types = pose_stack.packed_block_types.active_block_types
    names = [
        block_types[i].name.split(":")
        for i in pose_stack.block_type_ind[0].tolist()
        if i >= 0
    ]
    bridging = [
        (n[0], sorted(n[1:])) for n in names if len(n) > 2 and n[0] == "HIS_DEP"
    ]
    assert bridging == [("HIS_DEP", ["metal_ND1", "metal_NE2"])]


@pytest.fixture
def thioglycine(build_pose):
    array = atom_array_from_file(DATA / "thioglycine_1mro.cif.zst")
    return build_pose(array, prepare_ligands=True, ligand_seed=20260928)


def test_a_thioglycine_link_read_as_an_iminothiol_builds_as_the_thioamide(thioglycine):
    """1MRO GL3 445 reads C=N to TYR 446 with an SH; it is the C=S thioamide."""
    types = thioglycine.packed_block_types.active_block_types
    (gl3,) = [
        types[i]
        for i in thioglycine.block_type_ind[0].tolist()
        if types[i].name == "GL3"
    ]
    orders = {frozenset((str(a), str(b))): str(o) for a, b, o, *_ in gl3.bonds}
    assert orders[frozenset(("C", "S"))] == "DOUBLE"


def test_a_thioglycine_link_is_a_backbone_bond_not_a_conjugation(thioglycine):
    """1MRO GL3 445 C(=S) bonds TYR 446 N as the backbone: TYR gets no conj_N type."""
    names = {bt.name for bt in thioglycine.packed_block_types.active_block_types}
    assert not [n for n in names if n.startswith("TYR") and "conj_N" in n]


def test_an_ester_oxygen_and_a_metal_bound_oxygen_keep_their_own_forms(
    build_context, build_pose
):
    """In each of three chains PLM esterifies SER 360 OG and SER 342 OG binds Na."""

    array = atom_array_from_file(DATA / "attachment_contexts_8trb.cif.zst")
    array = array[np.char.upper(array.element) != "H"]
    context = build_context(array, prepare_ligands=True, ligand_seed=20260928)
    pose = build_pose(array, context=context)
    types = pose.packed_block_types.active_block_types
    blocks = pose.block_type_ind[0].tolist()
    partners = collections.Counter()
    for res, bt in enumerate(blocks):
        tag = types[bt].name.split(":")[-1] if bt >= 0 else ""
        if types[bt].base_name == "SER" and tag in ("conj_OG", "metal_OG"):
            conn = types[bt].connection_to_cidx[tag]
            other = int(pose.inter_residue_connections[0, res, conn, 0])
            partners[tag, types[blocks[other]].io_equiv_class] += 1
    assert partners == {("conj_OG", "PLM"): 3, ("metal_OG", "NA"): 3}


def test_entirely_unresolved_ligand_keeps_its_chemical_identity(api, device):
    array = atom_array_from_file(DATA / "unresolved_unl.cif")
    ligand = array[array.res_name == "UNL"]
    assert len(ligand) == 28
    assert np.isnan(ligand.coord).all()
    assert ligand.bonds.get_bond_count() > 0
    # There is no placement anchor. Do not manufacture a positioned ligand.
    with pytest.raises(RuntimeError, match="UNL|missing"):
        api.pose_stack_from_file(
            DATA / "unresolved_unl.cif",
            device=device,
            prepare_ligands=True,
            ligand_seed=20260909,
            optimize_hydrogens=False,
        )


@pytest.mark.parametrize(
    "filename", ["conditional_generation.cif", "acetylated_peptide_1j8z.cif"]
)
def test_backbone_only_and_crosslinked_modified_peptides_build_and_score(
    filename, api, device
):
    path = DATA / filename
    pose, context = api.pose_stack_from_file(
        path,
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        return_context=True,
    )
    score_and_minimize(pose, context)
    if filename == "acetylated_peptide_1j8z.cif":
        types = [
            pose.packed_block_types.active_block_types[int(i)]
            for i in pose.block_type_ind[0].tolist()
        ]
        assert types[4].name.split(":")[0] == "BCX"
        assert types[4].properties.polymer.is_polymer
        assert (
            int(pose.inter_residue_connections[0, 3, types[3].up_connection_ind, 0])
            == 4
        )
        assert (
            int(pose.inter_residue_connections[0, 4, types[4].up_connection_ind, 0])
            == 5
        )


def test_chromophore_imine_junction_retains_generated_restoring_forces(build_pose):
    """3SVU's acyl-imine junction must not collapse during relaxation."""
    path = DATA.parent / "ncaa_fixtures" / "chromophore_nrq_3svu.cif"
    array = atom_array_from_file(path)
    chromophore = array[array.res_name == "NRQ"]
    names = chromophore.atom_name
    assert any(
        {names[a], names[b]} == {"N1", "CA1"} and order == int(struc.BondType.DOUBLE)
        for a, b, order in chromophore.bonds.as_array()
    )
    pose, context = build_pose(
        array, prepare_ligands=True, ligand_seed=20260914, return_context=True
    )
    assert int((pose.block_type_ind >= 0).sum()) == 5
    params = context.parameter_database.scoring.cartbonded.residue_params["NRQ"]
    bond = next(p for p in params.length_parameters if {p.atm1, p.atm2} == {"N1", "+C"})
    assert bond.K == 300 and 1.3 < bond.x0 < 1.5
    angles = [p for p in params.angle_parameters if "+C" in (p.atm1, p.atm2, p.atm3)]
    assert len(angles) == 3 and all(p.K == 80 for p in angles)
    _, relaxed = score_and_minimize(pose, context, max_iter=200, fixed_iterations=True)
    assert_same_connections(relaxed, pose)
    pbt = relaxed.packed_block_types
    for block, index in enumerate(relaxed.block_type_ind[0].tolist()):
        bt = pbt.active_block_types[index]
        if bt.base_name != "NRQ":
            continue
        partner, port = relaxed.inter_residue_connections[
            0, block, bt.connection_to_cidx["down"]
        ].tolist()
        neighbor = pbt.active_block_types[int(relaxed.block_type_ind[0, partner])]
        a = int(relaxed.block_coord_offset[0, block]) + bt.atom_to_idx["N1"]
        b = int(relaxed.block_coord_offset[0, partner]) + int(
            neighbor.ordered_connection_atoms[port]
        )
        length = np.linalg.norm(to_numpy(relaxed.coords[0, a] - relaxed.coords[0, b]))
        assert abs(length - bond.x0) < 0.08


def test_a_retinal_conformer_keeps_its_trans_double_bonds(monkeypatch, build_context):
    """4XXJ LYR: the generated conformer keeps the four declared trans double bonds."""
    from rdkit import Chem

    import tmol_core.ligand._rdkit_backend as conformers

    generated = []
    generate = conformers._generate_coordinates

    def recording(smiles, seed):
        coordinates = generate(smiles, seed)
        generated.append((smiles, np.array(coordinates)))
        return coordinates

    monkeypatch.setattr(conformers, "_generate_coordinates", recording)
    conformers._seeded_coordinates.cache_clear()
    array = atom_array_from_file(DATA / "retinyl_lysine_4xxj.cif")
    build_context(array, prepare_ligands=True, ligand_seed=20260909)
    torsions = []
    for smiles, xyz in generated:
        declared = Chem.MolFromSmiles(smiles, sanitize=False)
        Chem.SetBondStereoFromDirections(declared)
        for bond in declared.GetBonds():
            if bond.GetStereo() != Chem.BondStereo.STEREOTRANS:
                continue
            a, d = bond.GetStereoAtoms()
            p0, p1, p2, p3 = xyz[[a, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), d]]
            axis = (p2 - p1) / np.linalg.norm(p2 - p1)
            u, v = p0 - p1, p3 - p2
            u, v = u - u.dot(axis) * axis, v - v.dot(axis) * axis
            torsions.append(np.degrees(np.arctan2(np.cross(axis, u).dot(v), u.dot(v))))
    assert len(torsions) == 4
    assert all(abs(t) > 160 for t in torsions)


@pytest.mark.parametrize(
    "fixture,blocks,missing",
    [
        ("missing_ribose_oxygen_6dp5", 5, "O2'"),
        ("missing_sugar_carbon_7n5v", 2, "C2'"),
        ("retinyl_lysine_4xxj", 3, None),
        ("missing_proline_ring_7no8", 3, "CD"),
        ("orphan_hydrogen_9ewf", 1, None),
    ],
)
def test_random_cif_completion_and_relax(
    fixture, blocks, missing, build_context, build_pose, backend, api
):
    array = atom_array_from_file(DATA / f"{fixture}.cif")
    if fixture == "orphan_hydrogen_9ewf":
        neighbors, _ = array.bonds.get_all_bonds()
        assert ((array.element == "H") & (neighbors[:, 0] < 0)).any()
    if missing:
        assert np.isnan(array.coord[array.atom_name == missing]).any()
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    assert int((pose.block_type_ind >= 0).sum()) == blocks
    coords = to_numpy(pose.coords)[0]
    if fixture == "missing_proline_ring_7no8":
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        assert bt.name == "PRO:nterm"
        for hydrogen in ("H2", "H3"):
            distance = np.linalg.norm(
                coords[bt.atom_to_idx[hydrogen]] - coords[bt.atom_to_idx["N"]]
            )
            assert 0.9 < float(distance) < 1.1
    assert_all_source_connections(pose, array)
    if missing:
        for bi, residue in enumerate(struc.residue_iter(array)):
            bt = pose.packed_block_types.active_block_types[
                int(pose.block_type_ind[0, bi])
            ]
            offset = int(pose.block_coord_offset[0, bi])
            observed = residue[np.isfinite(residue.coord).all(axis=-1)]
            indices = [offset + bt.atom_to_idx[name] for name in observed.atom_name]
            np.testing.assert_allclose(coords[indices], observed.coord, atol=1e-5)
    elif fixture == "retinyl_lysine_4xxj":
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        assert bt.base_name == "LYR" and bt.properties.polymer.is_polymer
        assert any(
            {a, b} == {"NZ", "C1"} and order == "SINGLE" for a, b, order, _ in bt.bonds
        )
    else:
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        heavy = array[array.element != "H"]
        assert set(heavy.atom_name) <= set(bt.atom_to_idx)
        heavy = heavy[np.isfinite(heavy.coord).all(axis=1)]
        indices = [bt.atom_to_idx[name] for name in heavy.atom_name]
        np.testing.assert_allclose(
            coords[indices],
            heavy.coord,
            rtol=1.3e-6,
            atol=1e-5,
            equal_nan=False,
            strict=True,
        )
        assert {atom.name for atom in bt.atoms} == {
            name for a, b, *_ in bt.bonds for name in (a, b)
        }
    score_and_minimize(pose, context)
    score = api.beta2016_score_function(
        device=pose.device, param_db=context.parameter_database
    )
    relaxed = api.fast_relax(
        pose,
        score,
        minimizer=lambda current, sfxn, **kw: api.run_cart_min(
            current, sfxn, optimizer_kwargs={"max_iter": 100}
        ),
        num_repeats=1,
        schedule=[1.0],
    )
    assert_same_connections(relaxed, pose)
    energies, gradient = backend.score_and_grad(relaxed, score)
    assert np.isfinite(energies.sum()) and np.isfinite(gradient).all()
    coords = to_numpy(relaxed.coords)[0]
    if missing:
        for bi, ti in enumerate(relaxed.block_type_ind[0].tolist()):
            bt = relaxed.packed_block_types.active_block_types[ti]
            offset = int(relaxed.block_coord_offset[0, bi])
            for a, b, *_ in bt.bonds:
                if (
                    missing in (a, b)
                    and not a.startswith("H")
                    and not b.startswith("H")
                ):
                    length = np.linalg.norm(
                        coords[offset + bt.atom_to_idx[a]]
                        - coords[offset + bt.atom_to_idx[b]]
                    )
                    assert 1.2 < float(length) < 1.8


def test_partial_sugar_rings_construct_score_and_minimize(build_context, build_pose):
    """Partial MAN sugar rings rebuild with ideal distances, chirality, and finite min."""
    from rdkit import Chem
    from tmol_core.ligand._conjugate_model import _capped_conjugate_models

    array = atom_array_from_file(DATA / "partial_sugar_rings_2msb.cif.zst")
    sugars = [
        r for r in struc.residue_iter(array) if r.res_name[0] in ("NAG", "BMA", "MAN")
    ]
    partial = sugars[-1]
    assert partial.res_name[0] == "MAN"
    assert set(partial.atom_name) == set("C1 C2 C3 C4 C5 C6 O2 O3 O4 O5 O6".split())
    assert set(partial.atom_name[np.isfinite(partial.coord).all(axis=-1)]) == {"C1"}
    bonds = {
        frozenset((str(partial.atom_name[a]), str(partial.atom_name[b])))
        for a, b, _ in partial.bonds.as_array()
    }
    ring_names = ("C1", "C2", "C3", "C4", "C5", "O5", "C1")
    assert all(
        frozenset(pair) in bonds for pair in zip(ring_names[:-1], ring_names[1:])
    )
    template = array._custom_ccd_registry["MAN"]
    stereo = dict(zip(template.atom_name, template.stereo))
    assert [stereo[name] for name in ("C1", "C2", "C3", "C4", "C5")] == list("SSSSR")
    template_before = template.copy()
    metal = array.element == "CA"
    assert_metal_bonds_are_coordination(array, metal)
    array = array[~metal & (array.res_name != "HOH")]
    supplied = array.coord.copy()
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    last_man = max(
        i for i in range(len(starts) - 1) if array.res_name[starts[i]] == "MAN"
    )
    start, stop = starts[last_man : last_man + 2]
    centers = {
        i
        for i in range(start, stop)
        if array.atom_name[i] in ("C1", "C2", "C3", "C4", "C5")
    }
    assigned = set()
    for model in _capped_conjugate_models(array, context.parameter_database.chemical):
        for local, source_index in enumerate(model.source_atom_indices):
            if source_index in centers:
                assert (
                    model.molecule.GetAtomWithIdx(local).GetChiralTag()
                    != Chem.ChiralType.CHI_UNSPECIFIED
                )
                assigned.add(source_index)
    assert assigned == centers
    assert template.equal_annotations(template_before)
    np.testing.assert_array_equal(template.coord, template_before.coord)

    pose = build_pose(array, context=context)
    np.testing.assert_array_equal(array.coord, supplied)

    # Every sugar block rebuilt from missing heavy atoms keeps ideal ring
    # internal distances (including closure) and heavy-atom tetrahedral handedness.
    partial_keys = {
        (str(r.chain_id[0]), int(r.res_id[0]))
        for r in sugars
        if not np.isfinite(r.coord[r.element != "H"]).all()
    }
    assert len(partial_keys) == 2
    pbt = pose.packed_block_types
    coords = to_numpy(pose.coords)
    types = to_numpy(pose.block_type_ind)
    offsets = to_numpy(pose.block_coord_offset)
    is_h = to_numpy(pbt.atom_is_hydrogen)
    chains = pose.pdb_info.chain_labels[0]
    res_ids = pose.pdb_info.residue_labels[0]
    partial_blocks = [
        bi
        for bi, ti in enumerate(types[0].tolist())
        if ti >= 0 and (str(chains[bi]), int(res_ids[bi])) in partial_keys
    ]
    assert len(partial_blocks) == 2
    for bi in partial_blocks:
        ti = int(types[0, bi])
        bt = pbt.active_block_types[ti]
        offset = int(offsets[0, bi])
        ring = [bt.atom_to_idx[n] for n in ("C1", "C2", "C3", "C4", "C5", "O5")]
        ideal = np.asarray(bt.ideal_coords[bt.at_to_icoor_ind], dtype=np.float32)
        xyz = coords[0, offset : offset + bt.n_atoms]
        dist_actual = np.linalg.norm(xyz[ring, None, :] - xyz[None, ring, :], axis=-1)
        dist_ideal = np.linalg.norm(
            ideal[ring, None, :] - ideal[None, ring, :], axis=-1
        )
        np.testing.assert_allclose(dist_actual, dist_ideal, atol=1e-4, rtol=1e-5)
        for atom in range(bt.n_atoms):
            neighbors = sorted({b for a, b in bt.bond_indices if a == atom})
            heavy = [n for n in neighbors if not bool(is_h[ti, n])]
            if len(heavy) == 3:
                before = float(np.linalg.det(ideal[heavy] - ideal[atom]))
                if abs(before) > 0.1:
                    after = float(np.linalg.det(xyz[heavy] - xyz[atom]))
                    assert before * after > 0

    _, minimized = score_and_minimize(pose, context, max_iter=100)
    assert np.isfinite(to_numpy(minimized.coords)[to_numpy(minimized.real_atoms)]).all()
