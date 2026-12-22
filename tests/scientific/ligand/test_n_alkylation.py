"""Terminal and internal nitrogen attachments through preparation and reload."""

import biotite.structure as struc
import numpy as np
import pytest

from tmol_core.ligand import load_params_file
from tmol_core.ligand._conjugate_model import (
    _attachment_connection_name,
    _capped_conjugate_models,
)
from tmol_core.ligand._connection_params import _protonated_model
from tmol_core.ligand._registry import _inject_ligand_preparations
from tests.scientific.io import assert_finite_score
from .preparation import conjugate_array


def _atom_index(array, residue, atom, residue_id=None):
    selected = (array.res_name == residue) & (array.atom_name == atom)
    if residue_id is not None:
        selected &= array.res_id == residue_id
    (index,) = np.flatnonzero(selected)
    return int(index)


def _formal_state(array, nitrogen_index, database):
    for model in _capped_conjugate_models(array, database.chemical):
        indices = np.flatnonzero(model.source_atom_indices == nitrogen_index)
        if indices.size:
            molecule, mapping = _protonated_model(model, 7.4)
            atom = molecule.GetAtomWithIdx(mapping[int(indices[0])])
            return atom.GetFormalCharge(), sum(
                neighbor.GetAtomicNum() == 1 for neighbor in atom.GetNeighbors()
            )
    raise AssertionError("N attachment was absent from capped models")


def _check_attachment(
    backend,
    default_database,
    params_path,
    array,
    nitrogen_index,
    residue_name,
    *,
    variants,
    connections,
    hydrogens,
    atom_type,
    formal_state,
):
    api, device = backend.api(), backend.device

    def resolved_charges(database, block):
        values = backend.charge_lookup(database.scoring.elec)(block)
        return dict(zip((atom.name for atom in block.atoms), map(float, values)))

    prepared, _ = api.ligand.prepare_ligands(
        array,
        param_db=default_database,
        params_output=str(params_path),
        seed=20260914,
    )
    context = api.io.build_context_from_atom_array(
        array, device=device, param_db=prepared
    )
    pose = api.pose_stack_from_atom_array(
        array, device=device, context=context, optimize_hydrogens=False
    )
    used = [
        pose.packed_block_types.active_block_types[index]
        for index in pose.block_type_ind[0].tolist()
    ]
    matches = [
        (index, block)
        for index, block in enumerate(used)
        if block.base_name == residue_name and variants <= set(block.name.split(":"))
    ]
    assert len(matches) == 1, [block.name for block in used]
    block_index, block = matches[0]
    assert connections <= {connection.name for connection in block.connections}
    atom_types = {a.name: a.atom_type for a in block.atoms}
    elements = {
        atom_type.name: atom_type.element for atom_type in prepared.chemical.atom_types
    }
    bonded_hydrogens = {
        other
        for bond in block.bonds
        for center, other in (bond[:2], bond[1::-1])
        if center == "N" and elements[atom_types[other]] == "H"
    }
    assert bonded_hydrogens == hydrogens
    assert atom_types["N"] == atom_type

    connection = next(
        i for i, candidate in enumerate(block.connections) if candidate.name == "conj_N"
    )
    partner, partner_connection = pose.inter_residue_connections[
        0, block_index, connection
    ].tolist()
    assert partner >= 0
    assert pose.inter_residue_connections[0, partner, partner_connection].tolist() == [
        block_index,
        connection,
    ]

    assert _formal_state(array, nitrogen_index, prepared) == formal_state
    charges = resolved_charges(prepared, block)
    assert sum(charges.values()) == pytest.approx(0.0, abs=1e-4)

    reloaded = _inject_ligand_preparations(
        default_database, load_params_file(params_path)
    )
    restored = next(
        residue for residue in reloaded.chemical.residues if residue.name == block.name
    )
    assert _formal_state(array, nitrogen_index, reloaded) == formal_state
    assert {a.name: a.atom_type for a in restored.atoms} == atom_types

    def connection_keys(residue):
        return {(c.name, c.atom, c.type) for c in residue.connections}

    assert connection_keys(restored) == connection_keys(block)
    assert resolved_charges(reloaded, restored) == charges
    assert_finite_score(backend, pose, prepared)


def test_terminal_and_internal_n_alkylation_workflow(
    backend, default_database, tmp_path
):
    original = conjugate_array("oglycan")
    standard = struc.filter_amino_acids(original)
    target = np.flatnonzero(standard & (original.atom_name == "OG1"))
    ((chain, resid),) = {
        (str(original.chain_id[i]), int(original.res_id[i])) for i in target
    }
    target_name = str(original.res_name[target[0]])
    same_chain = original.chain_id == chain

    # A free alpha amine shares its terminal residue with a sidechain attachment.
    terminal = original[~standard | (same_chain & (original.res_id == resid))]
    terminal_n = _atom_index(terminal, target_name, "N", resid)
    terminal_carbon = _atom_index(terminal, "NGA", "C2")
    terminal.coord[terminal_n] = terminal.coord[terminal_carbon] + [1.45, 0, 0]
    terminal.bonds.add_bond(terminal_n, terminal_carbon, struc.BondType.SINGLE)
    canonical_target = next(
        residue
        for residue in default_database.chemical.residues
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
    internal = original[
        ~standard
        | (same_chain & np.isin(original.res_id, (resid - 1, resid, resid + 1)))
    ]
    target_atoms = (internal.chain_id == chain) & (internal.res_id == resid)
    keep = ~(target_atoms & (internal.atom_name == "CG2"))
    internal = internal[keep]
    target_atoms = target_atoms[keep]
    internal.res_name[target_atoms] = "SER"
    internal.atom_name[target_atoms & (internal.atom_name == "OG1")] = "OG"
    internal_n = _atom_index(internal, "SER", "N", resid)
    internal_carbon = _atom_index(internal, "NGA", "C2")
    internal.coord[internal_carbon] = internal.coord[internal_n] + [1.45, 0, 0]
    internal.bonds.add_bond(internal_n, internal_carbon, struc.BondType.SINGLE)

    _check_attachment(
        backend,
        default_database,
        tmp_path / "internal.tmol",
        internal,
        internal_n,
        "SER",
        variants={"conj_N", "conj_OG"},
        connections={"down", "up", "conj_N", "conj_OG"},
        hydrogens=set(),
        atom_type="Nbb",
        formal_state=(0, 0),
    )
    _check_attachment(
        backend,
        default_database,
        tmp_path / "terminal.tmol",
        terminal,
        terminal_n,
        target_name,
        variants={"nterm", "conj_N", "conj_OG1"},
        connections={"conj_N", "conj_OG1"},
        hydrogens={"H1", "H2"},
        atom_type="Nlys",
        formal_state=(1, 2),
    )
