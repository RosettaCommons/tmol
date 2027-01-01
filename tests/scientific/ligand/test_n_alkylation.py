"""Terminal and internal nitrogen attachments through preparation and reload."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.scientific.io import assert_finite_score
from tmol_core.ligand import _conjugate_model as _cm, load_params_file
from tmol_core.ligand._connection_params import _protonated_model
from tmol_core.ligand._registry import _inject_ligand_preparations
from .preparation import conjugate_array


def _atom_index(array, residue, atom, residue_id=None):
    selected = (array.res_name == residue) & (array.atom_name == atom)
    if residue_id is not None:
        selected &= array.res_id == residue_id
    (index,) = np.flatnonzero(selected)
    return int(index)


def _formal_state(array, nitrogen_index, database):
    for model in _cm._capped_conjugate_models(array, database.chemical):
        indices = np.flatnonzero(model.source_atom_indices == nitrogen_index)
        if indices.size:
            molecule, mapping = _protonated_model(model, 7.4)
            atom = molecule.GetAtomWithIdx(mapping[int(indices[0])])
            h_count = sum(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
            return atom.GetFormalCharge(), h_count
    raise AssertionError("N attachment was absent from capped models")


def _conn_keys(residue):
    return {(c.name, c.atom, c.type) for c in residue.connections}


def _check_attachment(backend, db, path, array, n_idx, res_name, spec):
    variants, expected_conns, hydrogens, atom_type, formal_state = spec
    api, device = backend.api(), backend.device

    def resolved_charges(database, block):
        values = backend.charge_lookup(database.scoring.elec)(block)
        return dict(zip((a.name for a in block.atoms), map(float, values)))

    prepared, _ = api.ligand.prepare_ligands(
        array, param_db=db, params_output=str(path), seed=20260914
    )
    ctx = api.io.build_context_from_atom_array(array, device=device, param_db=prepared)
    pose = api.pose_stack_from_atom_array(
        array, device=device, context=ctx, optimize_hydrogens=False
    )
    active = pose.packed_block_types.active_block_types
    used = [active[i] for i in pose.block_type_ind[0].tolist()]
    matches = [
        (i, b)
        for i, b in enumerate(used)
        if b.base_name == res_name and variants <= set(b.name.split(":"))
    ]
    assert len(matches) == 1, [b.name for b in used]
    block_idx, block = matches[0]
    assert expected_conns <= {c.name for c in block.connections}
    atom_types = {a.name: a.atom_type for a in block.atoms}
    elements = {t.name: t.element for t in prepared.chemical.atom_types}
    bonded_h = {
        other
        for bond in block.bonds
        for center, other in (bond[:2], bond[1::-1])
        if center == "N" and elements[atom_types[other]] == "H"
    }
    assert bonded_h == hydrogens and atom_types["N"] == atom_type

    conn = next(i for i, c in enumerate(block.connections) if c.name == "conj_N")
    conns = pose.inter_residue_connections
    partner, p_conn = conns[0, block_idx, conn].tolist()
    assert partner >= 0 and conns[0, partner, p_conn].tolist() == [block_idx, conn]
    assert _formal_state(array, n_idx, prepared) == formal_state
    charges = resolved_charges(prepared, block)
    assert sum(charges.values()) == pytest.approx(0.0, abs=1e-4)

    reloaded = _inject_ligand_preparations(db, load_params_file(path))
    restored = next(r for r in reloaded.chemical.residues if r.name == block.name)
    assert _formal_state(array, n_idx, reloaded) == formal_state
    assert {a.name: a.atom_type for a in restored.atoms} == atom_types
    assert _conn_keys(restored) == _conn_keys(block)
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
    terminal_c = _atom_index(terminal, "NGA", "C2")
    terminal.coord[terminal_n] = terminal.coord[terminal_c] + [1.45, 0, 0]
    terminal.bonds.add_bond(terminal_n, terminal_c, struc.BondType.SINGLE)
    canonical = next(
        r for r in default_database.chemical.residues if r.name == target_name
    )
    phosphorylated = terminal.copy()
    phosphorylated.element[terminal_c] = "P"
    conn_name = _cm._attachment_connection_name
    for arr in (terminal, phosphorylated):
        assert conn_name(arr, terminal_n, terminal_c, canonical) == "conj_N"

    # Keep both peptide neighbours around an internal backbone N and drop beta methyl
    # so SER/THR terminal and internal states have distinct reusable names.
    near = np.isin(original.res_id, (resid - 1, resid, resid + 1))
    internal = original[~standard | (same_chain & near)]
    target_atoms = (internal.chain_id == chain) & (internal.res_id == resid)
    keep = ~(target_atoms & (internal.atom_name == "CG2"))
    internal, target_atoms = internal[keep], target_atoms[keep]
    internal.res_name[target_atoms] = "SER"
    internal.atom_name[target_atoms & (internal.atom_name == "OG1")] = "OG"
    internal_n = _atom_index(internal, "SER", "N", resid)
    internal_c = _atom_index(internal, "NGA", "C2")
    internal.coord[internal_c] = internal.coord[internal_n] + [1.45, 0, 0]
    internal.bonds.add_bond(internal_n, internal_c, struc.BondType.SINGLE)

    int_spec = (
        {"conj_N", "conj_OG"},
        {"down", "up", "conj_N", "conj_OG"},
        set(),
        "Nbb",
        (0, 0),
    )
    term_spec = (
        {"nterm", "conj_N", "conj_OG1"},
        {"conj_N", "conj_OG1"},
        {"H1", "H2"},
        "Nlys",
        (1, 2),
    )
    for fname, arr, n_idx, res, spec in (
        ("internal.tmol", internal, internal_n, "SER", int_spec),
        ("terminal.tmol", terminal, terminal_n, target_name, term_spec),
    ):
        _check_attachment(
            backend, default_database, tmp_path / fname, arr, n_idx, res, spec
        )
