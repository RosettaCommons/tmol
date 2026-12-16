"""Coupled attachment types, charges, bonded terms and H construction."""

import numpy as np
import pytest
import torch

from tmol import pose_stack_from_atom_array
from tmol_core.ligand._local_conjugate_params import (
    _generate_conjugate_parameters,
    _install_conjugate_parameters as install,
)
from tests.scientific.ligand.preparation import (
    conjugate_array,
    residue_charges,
    prepare_uncorrected_conjugate,
)
from tests.scientific.pack.groups import FIXTURES


@pytest.fixture(scope="module", params=sorted(FIXTURES))
def conjugate_input(request):
    from tmol.ligand import prepare_ligands

    array = conjugate_array(request.param)
    database, _ = prepare_uncorrected_conjugate(prepare_ligands, array, seed=20250828)
    return request.param, array, database


@pytest.mark.parametrize("optimize_hydrogens", [False, True])
@pytest.mark.parametrize("parameter_source", ["generator-ideals", "mmff94-harmonic"])
def test_corrected_attachment_pose_charge_geometry_and_gradient(
    conjugate_input, torch_device, optimize_hydrogens, parameter_source
):
    fixture, array, database = conjugate_input
    if parameter_source == "generator-ideals":
        result = _generate_conjugate_parameters(array, database)
    else:
        result = _generate_conjugate_parameters(
            array, database, parameter_source=parameter_source
        )
    if parameter_source == "generator-ideals":
        assert result.charge_model == "conserved-patched-residue-v1"
        old_types = {r.name: r for r in database.chemical.residues}
        for row in result.residues:
            rt = old_types[row.residue_type.name]
            old_atoms = {a.name: a.atom_type for a in rt.atoms}
            new_atoms = {a.name: a.atom_type for a in row.residue_type.atoms}
            for conn in rt.connections:
                if (
                    conn.name.startswith("conj_")
                    and old_atoms[conn.atom] in database.scoring.genbonded.rosetta_typed
                ):
                    assert new_atoms[conn.atom] == old_atoms[conn.atom]
            assert row.partial_charges == residue_charges(database, rt)
            records = database.scoring.cartbonded.residue_params
            baseline = records.get(rt.name, records.get(rt.base_name))
            for field, stiffness in (
                ("length_parameters", 300),
                ("angle_parameters", 80),
            ):
                previous = set(getattr(baseline, field))
                assert all(
                    p.K == stiffness
                    for p in getattr(row.cartbonded_params, field)
                    if p not in previous
                )
        assert all(p.K == 300 for r in result.connections for p in r.length_parameters)
        assert all(p.K == 80 for r in result.connections for p in r.angle_parameters)
    corrected = install(database, result)
    pose = pose_stack_from_atom_array(
        array,
        device=torch_device,
        param_db=corrected,
        optimize_hydrogens=optimize_hydrogens,
    )
    assert torch.isfinite(pose.coords).all()
    old_by_name = {r.name: r for r in database.chemical.residues}
    new_by_name = {r.residue_type.name: r for r in result.residues}
    delta = 0.0
    for ti in pose.block_type_ind[0].tolist():
        bt = pose.packed_block_types.active_block_types[ti]
        if bt.name in new_by_name:
            delta += sum(new_by_name[bt.name].partial_charges.values()) - sum(
                residue_charges(database, old_by_name[bt.name]).values()
            )
    expected_delta = (
        -1.0 if fixture == "biotin" and parameter_source == "mmff94-harmonic" else 0.0
    )
    assert delta == pytest.approx(expected_delta, abs=1e-8)
    if fixture == "biotin":
        bi = next(
            bi
            for bi, ti in enumerate(pose.block_type_ind[0].tolist())
            if pose.packed_block_types.active_block_types[ti].base_name == "LYS"
            and "conj_NZ" in pose.packed_block_types.active_block_types[ti].name
        )
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, bi])]
        ci = next(i for i, c in enumerate(bt.connections) if c.atom == "NZ")
        other = int(pose.inter_residue_connections[0, bi, ci, 0])
        ob = pose.packed_block_types.active_block_types[
            int(pose.block_type_ind[0, other])
        ]
        offset = int(pose.block_coord_offset[0, bi])
        n, ce, h = [
            pose.coords[0, offset + bt.atom_to_idx[name]]
            for name in ("NZ", "CE", "HZ1")
        ]
        c = pose.coords[
            0, int(pose.block_coord_offset[0, other]) + ob.atom_to_idx["C11"]
        ]
        normal = torch.linalg.cross(ce - n, c - n)
        distance = ((h - n) * normal).sum().abs() / normal.norm()
        assert distance.item() < 1e-4
    from tmol import beta2016_score_function

    scorer = beta2016_score_function(
        device=torch_device, param_db=corrected
    ).render_whole_pose_scoring_module(pose)
    coords = pose.coords.clone().requires_grad_(True)
    values = scorer(coords)
    gradient = torch.autograd.grad(values.sum(), coords)[0]
    assert torch.isfinite(values).all() and torch.isfinite(gradient).all()
    if parameter_source == "generator-ideals":
        from tmol.io import build_context_from_atom_array
        from tmol.tests.io.test_atomworks_corpus_regressions import _score_and_minimize

        context = build_context_from_atom_array(
            array, device=torch_device, param_db=corrected
        )
        _score_and_minimize(pose, context)


def test_terminal_and_internal_n_alkylation_workflow(torch_device, tmp_path):
    """Preserve terminal-amine and internal-amide chemistry through a workflow."""
    import biotite.structure as struc

    from tmol import ParameterDatabase
    from tmol import atom_array_from_file
    from tmol.io import build_context_from_atom_array
    from tmol.ligand import load_params_file, prepare_ligands
    from tmol_core.ligand._conjugate_model import (
        _attachment_connection_name,
        _capped_conjugate_models,
    )
    from tmol_core.ligand._connection_params import _protonated_model
    from tmol_core.ligand._registry import _inject_ligand_preparations
    from tmol import beta2016_score_function
    from tmol.score.elec._params import ElecParamResolver
    from tmol.tests.data import data_path

    def atom_index(array, residue, atom, residue_id=None):
        selected = (array.res_name == residue) & (array.atom_name == atom)
        if residue_id is not None:
            selected &= array.res_id == residue_id
        (index,) = np.flatnonzero(selected)
        return int(index)

    # A free alpha amine and an unrelated sidechain attachment share one
    # terminal residue. Move only N to keep the synthetic N-C measurement local;
    # preparation derives chemistry from bonds rather than these coordinates.
    terminal = atom_array_from_file(
        data_path("covalent_fixtures", "oglycan_sia_1g1s.cif")
    )
    standard = struc.filter_amino_acids(terminal)
    target = np.flatnonzero(standard & (terminal.atom_name == "OG1"))
    (target_residue,) = {
        (str(terminal.chain_id[index]), int(terminal.res_id[index])) for index in target
    }
    target_name = str(terminal.res_name[target[0]])
    terminal = terminal[
        (~standard)
        | (
            (terminal.chain_id == target_residue[0])
            & (terminal.res_id == target_residue[1])
        )
    ]
    terminal_n = atom_index(terminal, target_name, "N", target_residue[1])
    terminal_carbon = atom_index(terminal, "NGA", "C2")
    terminal.coord[terminal_n] = terminal.coord[terminal_carbon] + [1.45, 0, 0]
    terminal.bonds.add_bond(terminal_n, terminal_carbon, struc.BondType.SINGLE)
    canonical_target = next(
        residue
        for residue in ParameterDatabase.get_default().chemical.residues
        if residue.name == target_name
    )
    assert (
        _attachment_connection_name(
            terminal, terminal_n, terminal_carbon, canonical_target
        )
        == "conj_N"
    )
    phosphorylated = terminal.copy()
    phosphorylated.element[terminal_carbon] = "P"
    assert (
        _attachment_connection_name(
            phosphorylated, terminal_n, terminal_carbon, canonical_target
        )
        == "conj_N"
    )

    # Keep both peptide neighbours around an internal backbone N. Rename the
    # target to the chemically equivalent hydroxyl residue after removing its
    # beta methyl, so terminal and internal states have distinct reusable names.
    internal = atom_array_from_file(
        data_path("covalent_fixtures", "oglycan_sia_1g1s.cif")
    )
    standard = struc.filter_amino_acids(internal)
    target = np.flatnonzero(standard & (internal.atom_name == "OG1"))
    (target_residue,) = {
        (str(internal.chain_id[index]), int(internal.res_id[index])) for index in target
    }
    internal = internal[
        (~standard)
        | (
            (internal.chain_id == target_residue[0])
            & np.isin(
                internal.res_id,
                (
                    target_residue[1] - 1,
                    target_residue[1],
                    target_residue[1] + 1,
                ),
            )
        )
    ]
    target_atoms = (internal.chain_id == target_residue[0]) & (
        internal.res_id == target_residue[1]
    )
    internal = internal[~(target_atoms & (internal.atom_name == "CG2"))]
    target_atoms = (internal.chain_id == target_residue[0]) & (
        internal.res_id == target_residue[1]
    )
    internal.res_name[target_atoms] = "SER"
    internal.atom_name[target_atoms & (internal.atom_name == "OG1")] = "OG"
    internal_n = atom_index(internal, "SER", "N", target_residue[1])
    internal_carbon = atom_index(internal, "NGA", "C2")
    internal.coord[internal_carbon] = internal.coord[internal_n] + [1.45, 0, 0]
    internal.bonds.add_bond(internal_n, internal_carbon, struc.BondType.SINGLE)

    def resolved_charges(database, block):
        resolver = ElecParamResolver.from_database(
            database.scoring.elec, torch.device("cpu")
        )
        values = resolver.get_partial_charges_for_block(block)
        return dict(zip((atom.name for atom in block.atoms), map(float, values)))

    cases = (
        (
            "terminal",
            terminal,
            target_name,
            terminal_n,
            {"nterm", "conj_N", "conj_OG1"},
            {"conj_N", "conj_OG1"},
            {"H1", "H2"},
            "Nlys",
            (1, 2),
        ),
        (
            "internal",
            internal,
            "SER",
            internal_n,
            {"conj_N", "conj_OG"},
            {"down", "up", "conj_N", "conj_OG"},
            set(),
            "Nbb",
            (0, 0),
        ),
    )
    for (
        label,
        array,
        residue_name,
        nitrogen_index,
        expected_variants,
        expected_connections,
        expected_hydrogens,
        expected_type,
        expected_formal,
    ) in reversed(cases):
        params_path = tmp_path / f"{label}.tmol"
        prepared, _ = prepare_ligands(
            array,
            param_db=ParameterDatabase.get_default(),
            params_output=str(params_path),
            seed=20260914,
        )
        context = build_context_from_atom_array(
            array, device=torch_device, param_db=prepared
        )
        pose = pose_stack_from_atom_array(
            array, device=torch_device, context=context, optimize_hydrogens=False
        )
        used = [
            pose.packed_block_types.active_block_types[index]
            for index in pose.block_type_ind[0].tolist()
        ]
        matches = [
            (index, block)
            for index, block in enumerate(used)
            if block.base_name == residue_name
            and expected_variants <= set(block.name.split(":"))
        ]
        assert len(matches) == 1, (label, [block.name for block in used])
        block_index, block = matches[0]
        assert expected_connections <= {
            connection.name for connection in block.connections
        }
        elements = {
            atom_type.name: atom_type.element
            for atom_type in prepared.chemical.atom_types
        }
        hydrogens = {
            other
            for bond in block.bonds
            for center, other in (bond[:2], bond[1::-1])
            if center == "N"
            and elements[next(a.atom_type for a in block.atoms if a.name == other)]
            == "H"
        }
        assert hydrogens == expected_hydrogens
        assert next(a.atom_type for a in block.atoms if a.name == "N") == expected_type

        connection = next(
            i
            for i, candidate in enumerate(block.connections)
            if candidate.name == "conj_N"
        )
        partner, partner_connection = pose.inter_residue_connections[
            0, block_index, connection
        ].tolist()
        assert partner >= 0
        assert pose.inter_residue_connections[
            0, partner, partner_connection
        ].tolist() == [block_index, connection]

        def formal_state(database):
            for model in _capped_conjugate_models(array, database.chemical):
                local_by_source = {
                    int(source): local
                    for local, source in enumerate(model.source_atom_indices)
                    if source >= 0
                }
                if nitrogen_index not in local_by_source:
                    continue
                molecule, mapping = _protonated_model(model, 7.4)
                atom = molecule.GetAtomWithIdx(mapping[local_by_source[nitrogen_index]])
                return (
                    atom.GetFormalCharge(),
                    sum(
                        neighbor.GetAtomicNum() == 1 for neighbor in atom.GetNeighbors()
                    ),
                )
            raise AssertionError("N attachment was absent from capped models")

        assert formal_state(prepared) == expected_formal
        charges = resolved_charges(prepared, block)
        assert sum(charges.values()) == pytest.approx(0.0, abs=1e-4)

        reloaded = _inject_ligand_preparations(
            ParameterDatabase.get_default(), load_params_file(params_path)
        )
        restored = next(
            residue
            for residue in reloaded.chemical.residues
            if residue.name == block.name
        )
        assert formal_state(reloaded) == expected_formal
        assert {atom.name: atom.atom_type for atom in restored.atoms} == {
            atom.name: atom.atom_type for atom in block.atoms
        }
        assert {
            (connection.name, connection.atom, connection.type)
            for connection in restored.connections
        } == {
            (connection.name, connection.atom, connection.type)
            for connection in block.connections
        }
        assert resolved_charges(reloaded, restored) == charges

        scorer = beta2016_score_function(
            device=torch_device, param_db=prepared
        ).render_whole_pose_scoring_module(pose)
        coords = pose.coords.clone().requires_grad_(True)
        score = scorer(coords)
        gradient = torch.autograd.grad(score.sum(), coords)[0]
        assert torch.isfinite(score).all()
        assert torch.isfinite(gradient).all()
