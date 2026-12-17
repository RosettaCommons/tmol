"""Torch reconstruction, mainchain fingerprints and rotamer capture."""

import biotite.structure as struc
import numpy as np
import pytest
import torch

from tmol import atom_array_from_file, pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array
from tmol.ligand._detect import _chem_comp_types_from_cif
from tmol.ligand._registry import _applied_patch
from tmol.score.elec._params import ElecParamResolver
from tests.core.io.atomworks import hydrogens_on
from tests.data import data_path
from tests.scientific.execution import score_and_minimize

DATA = data_path("atomworks_regressions")


def test_missing_ligand_carbon_reconstructs_and_backpropagates(torch_device):
    from tmol.io import canonical_form_from_biotite
    from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

    array = atom_array_from_file(DATA / "missing_ligand_carbon_5hs6.cif.zst")
    array = array[(np.char.upper(array.element) != "NA") & (array.res_name != "HOH")]
    ligand = array[array.res_name == "J3Z"]
    assert int((ligand.atom_name == "C6").sum()) == 1
    assert np.isnan(ligand.coord[ligand.atom_name == "C6"]).all()
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    types = pose.packed_block_types.active_block_types
    block = next(
        i for i, t in enumerate(pose.block_type_ind[0]) if types[int(t)].name == "J3Z"
    )
    residue = types[int(pose.block_type_ind[0, block])]
    observed = np.isfinite(ligand.coord).all(axis=-1)
    indices = [residue.atom_to_idx[name] for name in ligand.atom_name[observed]]
    score_and_minimize(pose, context)

    # The tensor constructor must route gradients through the carbon and then
    # its dependent hydrogens, including passes that initially leave them NaN.
    canonical = canonical_form_from_biotite(
        ligand, device=torch_device, canonical_ordering=context.canonical_ordering
    )
    args = list(canonical)
    source = canonical.coords.clone().requires_grad_()
    carbon = residue.atom_to_idx["C6"]
    hydrogen_types = {
        t.name
        for t in context.parameter_database.chemical.atom_types
        if t.element == "H"
    }
    targets = [carbon] + [
        int(j)
        for i, j in residue.bond_indices
        if i == carbon and residue.atoms[j].atom_type in hydrogen_types
    ]
    assert len(targets) == 4

    def rebuild(coords):
        args[2] = coords
        return _pose_stack_from_canonical_form(
            context.canonical_ordering, context.packed_block_types, *args
        )

    rebuilt = rebuild(source)
    assert torch.isfinite(rebuilt.coords[rebuilt.real_atoms]).all()
    # Fresh preparation must agree across atom order and bond order; the
    #    tensor route builds hydrogens that AtomWorks places from structures.
    other = atom_array_from_file(DATA / "missing_ligand_carbon_5hs6.cif.zst")
    other = other[other.res_name == "J3Z"]
    fresh = []
    for order in (slice(None), slice(None, None, -1)):
        reordered = other[order]
        reordered.bonds = struc.BondList(
            len(reordered), other[order].bonds.as_array()[order]
        )
        fresh.append(
            pose_stack_from_atom_array(
                reordered,
                device=torch_device,
                prepare_ligands=True,
                ligand_seed=20260909,
                optimize_hydrogens=False,
            )
        )
    torch.testing.assert_close(fresh[1].coords, fresh[0].coords, rtol=0, atol=0)
    heavy = [
        j
        for j, atom in enumerate(residue.atoms)
        if atom.atom_type not in hydrogen_types
    ]
    torch.testing.assert_close(
        fresh[1].coords[0, heavy], rebuilt.coords[0, heavy], rtol=0, atol=0
    )

    from atomworks.io.tools.rdkit import atom_array_to_rdkit
    from rdkit import Chem

    complete = ligand.copy()
    complete.coord = (
        rebuilt.coords[0, [residue.atom_to_idx[name] for name in ligand.atom_name]]
        .detach()
        .cpu()
        .numpy()
    )
    molecule = atom_array_to_rdkit(complete)
    assert {
        complete.atom_name[i]: code for i, code in Chem.FindMolChiralCenters(molecule)
    } == {"C2": "S", "C5": "S", "C10": "S", "C12": "R"}
    torch.testing.assert_close(
        rebuilt.coords[0, indices],
        torch.as_tensor(ligand.coord[observed], device=torch_device),
        rtol=0,
        atol=0,
    )
    rebuilt.coords[0, targets].sum().backward()
    assert torch.isfinite(source.grad).all()
    assert torch.count_nonzero(source.grad) > 0
    assert torch.count_nonzero(source.grad[torch.isnan(source)]) == 0
    torch.testing.assert_close(source.grad.sum(dim=(0, 1, 2)), source.new_full((3,), 4))
    direction = torch.zeros_like(source)
    # Perturb the strongest source derivative to avoid a vacuous zero comparison.
    direction.flatten()[source.grad.abs().argmax()] = 1
    epsilon = 0.01
    with torch.no_grad():
        positive = rebuild(source + epsilon * direction).coords[0, targets].sum()
        negative = rebuild(source - epsilon * direction).coords[0, targets].sum()
    torch.testing.assert_close(
        (positive - negative) / (2 * epsilon),
        (source.grad * direction).sum(),
        rtol=0.005,
        atol=0.005,
    )
    with pytest.raises(ValueError, match="missing non-leaf atom"):
        rebuild(torch.full_like(source, float("nan")))


def test_single_atom_plp_backbone_preserves_chirality(monkeypatch):
    """A single-atom mainchain's two hydrogens have mirror-image fingerprints.

    5T4J's linked PLP copy, built explicitly as a terminating cap through C4A,
    gives the CH2 mainchain the packer fingerprints.
    """
    from tmol.chemical import ResidueTypeSet
    from tmol import ParameterDatabase
    from tmol.ligand._preparation import _prepare_polymer_residue
    from tmol.ligand._polymer_profile import _cap_polymer_profile
    from tmol.ligand._registry import (
        _inject_ligand_preparations,
        _rebuild_canonical_ordering,
    )
    from tmol.pack.rotamer._single_residue_kinforest import (
        _construct_single_residue_kinforest,
    )
    from tmol.pack.rotamer._mainchain_fingerprint import _create_mainchain_fingerprint

    array = atom_array_from_file(DATA / "plp_cap_5t4j.cif.zst")
    source = array[array.res_name == "PLP"]
    assert "O4A" not in set(source.atom_name)
    database = ParameterDatabase.get_default()
    prep = _prepare_polymer_residue(
        source,
        _rebuild_canonical_ordering(database),
        database,
        connection_atoms={"C4A"},
        profile=_cap_polymer_profile(source, "C4A", database.chemical),
        seed=20260909,
    )
    chemical = _inject_ligand_preparations(database, [prep]).chemical
    plp = next(
        rt
        for rt in ResidueTypeSet.from_database(chemical).residue_types
        if rt.name == "PLP"
    )
    assert plp.properties.polymer.mainchain_atoms == ("C4A",)
    _construct_single_residue_kinforest(plp)
    original = _create_mainchain_fingerprint(plp, (), chemical)[1]
    assert len(set(original)) == plp.n_atoms
    mainchain_hydrogens = hydrogens_on(plp, "C4A")
    assert len(mainchain_hydrogens) == 2
    assert {
        original[plp.atom_to_idx[name]].chirality for name in mainchain_hydrogens
    } == {1, 2}
    with monkeypatch.context() as patch:
        patch.setattr(plp, "ideal_coords", plp.ideal_coords * [-1, 1, 1])
        mirrored = _create_mainchain_fingerprint(plp, (), chemical)[1]
    for first, reflected in zip(original, mirrored):
        expected = 3 - first.chirality if first.chirality in (1, 2) else first.chirality
        assert reflected.chirality == expected


def test_plp_enzyme_completion_preserves_residues_and_terminal_chemistry(
    torch_device, monkeypatch
):
    path = DATA / "plp_enzyme_7mkv.cif"
    array = atom_array_from_file(path)
    starts = struc.get_residue_starts(array)
    terminal_arg = (array.chain_id == "B") & (array.res_id == 437)
    assert terminal_arg[starts].sum() == 1
    assert {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"} <= set(
        array.atom_name[terminal_arg]
    )
    context = build_context_from_atom_array(
        array,
        device=torch_device,
        prepare_ligands=True,
        ligand_seed=20260909,
        chem_comp_types=_chem_comp_types_from_cif(path),
    )
    db = context.parameter_database
    base = next(r for r in db.chemical.residues if r.name == "LLP")
    terminal = next(r for r in db.chemical.residues if r.name == "LLP:cterm")
    patch = _applied_patch(db.chemical, base, terminal)
    assert patch.display_name == "cterm"
    assert patch.applies_to.matches(base)
    charges = {
        q.atom: q.charge
        for q in db.scoring.elec.atom_charge_parameters
        if q.res == "LLP:cterm"
    }
    assert np.isfinite(charges["OXT"])
    resolver = ElecParamResolver.from_database(db.scoring.elec, torch_device)
    for residue in context.restype_set.residue_types:
        if residue.name.split(":")[0] == "LLP":
            assert np.isfinite(resolver.get_partial_charges_for_block(residue)).all()
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    score_and_minimize(pose, context)

    from tmol import run_cart_min
    import tmol.pack._pack_rotamers as packing
    from tmol import fast_relax
    from tmol import beta2016_score_function

    build = packing.build_rotamers
    counts = []

    def capture(*args, **kwargs):
        current, rotamers = build(*args, **kwargs)
        types = current.packed_block_types.active_block_types
        llp_blocks = [
            i
            for i, t in enumerate(current.block_type_ind[0].tolist())
            if t >= 0 and types[t].base_name == "LLP"
        ]
        assert llp_blocks
        counts.extend(rotamers.n_rots_for_block[0, llp_blocks].tolist())
        assert all(1 < count <= 1001 for count in counts)
        return current, rotamers

    monkeypatch.setattr(packing, "build_rotamers", capture)
    score = beta2016_score_function(device=torch_device, param_db=db)

    def minimize(current, sfxn, **kwargs):
        return run_cart_min(current, sfxn, optimizer_kwargs={"max_iter": 25})

    relaxed = fast_relax(
        pose,
        score,
        minimizer=minimize,
        num_repeats=1,
        schedule=[1.0],
    )
    assert counts
    assert torch.equal(
        relaxed.inter_residue_connections, pose.inter_residue_connections
    )
    coords = relaxed.coords.detach().requires_grad_(True)
    energy = score.render_whole_pose_scoring_module(relaxed)(coords).sum()
    assert (
        torch.isfinite(energy)
        and torch.isfinite(torch.autograd.grad(energy, coords)[0]).all()
    )
