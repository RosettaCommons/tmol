"""Build declared small-molecule hydrogens from observed atoms."""

from types import SimpleNamespace

import pytest
import torch

from tmol.io.details._build_missing_leaf_atoms import _build_missing_leaf_atoms


def inputs(smiles, device):
    # Authored geometry isolates coordinate construction from ligand preparation.
    # The two noncanonical fixtures test bent and linear three-atom frames.
    import attr

    from tmol import ParameterDatabase
    from tmol.chemical import ResidueTypeSet
    from tmol.database.chemical import Atom
    from tmol.pose._packed_block_types import PackedBlockTypes

    db = ParameterDatabase.get_default()
    water = next(r for r in db.chemical.residues if r.name == "HOH")
    if smiles == "O":
        raw = water
    else:
        names = (
            {"O": "N", "H1": "O", "H2": "HN"}
            if smiles == "[H]N=O"
            else {"O": "C", "H1": "N", "H2": "HC"}
        )
        atom_types = (
            ["NG2", "OCbb", "Hpol"] if smiles == "[H]N=O" else ["CH1", "NG2", "Hapo"]
        )
        icoors = [
            attr.evolve(
                x,
                name=names[x.name],
                parent=names[x.parent],
                grand_parent=names[x.grand_parent],
                great_grand_parent=names[x.great_grand_parent],
            )
            for x in water.icoors
        ]
        if smiles == "[H]C#N":
            icoors[2] = attr.evolve(icoors[2], theta=0.0)
        raw = attr.evolve(
            water,
            name="X_",
            base_name="X_",
            name3="X_",
            io_equiv_class="X_",
            atoms=tuple(
                Atom(names[x.name], typ)
                for x, typ in zip(water.atoms, atom_types, strict=True)
            ),
            bonds=(
                (
                    names["O"],
                    names["H1"],
                    "DOUBLE" if smiles == "[H]N=O" else "TRIPLE",
                    False,
                ),
                (names["O"], names["H2"], "SINGLE", False),
            ),
            icoors=tuple(icoors),
            properties=attr.evolve(water.properties, is_canonical=False),
            default_jump_connection_atom=names["O"],
        )
    bt = ResidueTypeSet._refine(raw)
    restypes = ResidueTypeSet.from_restype_list(db.chemical, [bt])
    pbt = PackedBlockTypes.from_restype_list(db.chemical, restypes, [bt], device=device)
    coords = torch.tensor(
        [bt.ideal_coords[bt.icoors_index[x.name]] for x in bt.atoms],
        dtype=torch.float32,
        device=device,
    )[None]
    pose = SimpleNamespace(
        coords=coords,
        real_atoms=torch.ones((1, 3), dtype=torch.bool, device=device),
        packed_block_types=pbt,
        block_type_ind64=torch.zeros((1, 1), dtype=torch.int64, device=device),
        block_type_ind=torch.zeros((1, 1), dtype=torch.int32, device=device),
        block_coord_offset=torch.zeros((1, 1), dtype=torch.int32, device=device),
        inter_residue_connections=torch.full(
            (1, 1, pbt.max_n_conn, 2), -1, dtype=torch.int32, device=device
        ),
    )
    real = torch.ones((1, 1, 3), dtype=torch.bool, device=device)
    hydrogen = pbt.atom_is_hydrogen[0].bool()[None, None]
    block = coords[:, None].clone()
    block[hydrogen] = float("nan")
    return (
        SimpleNamespace(pose=pose, block_real=real, block_hydrogen=hydrogen),
        block,
        hydrogen,
    )


def build(entry, block, missing, **kwargs):
    return _build_missing_leaf_atoms(
        entry.pose.packed_block_types,
        entry.pose.block_type_ind64,
        entry.block_real,
        block,
        missing,
        entry.pose.inter_residue_connections,
        **kwargs,
    )[0]


@pytest.mark.parametrize("smiles", ["[H]N=O", "[H]C#N", "O"])
def test_declared_small_component_hydrogens(torch_device, smiles):
    entry, block, missing = inputs(smiles, torch_device)
    original = block.clone()
    completed = build(entry, block, missing)
    assert bool(torch.isfinite(completed).all())
    observed = ~missing[:, 0]
    torch.testing.assert_close(
        completed[observed], original[:, 0][observed], rtol=0, atol=0
    )
    torch.testing.assert_close(block, original, rtol=0, atol=0, equal_nan=True)
    displacement = torch.tensor([8.5, -3.25, 2.0], device=torch_device)
    shifted = block.clone()
    shifted[entry.block_real & ~missing] += displacement
    entry.pose.coords.fill_(1234.0)
    moved = build(entry, shifted, missing)
    torch.testing.assert_close(moved, completed + displacement, rtol=1e-5, atol=2e-5)


def test_observed_water_hydrogen_is_preserved(torch_device):
    entry, block, missing = inputs("O", torch_device)
    block[0, 0, 1] = entry.pose.coords[0, 1]
    missing[0, 0, 1] = False
    completed = build(entry, block, missing)
    assert bool(torch.isfinite(completed).all())
    torch.testing.assert_close(completed[0, :2], block[0, 0, :2], rtol=0, atol=0)


@pytest.mark.parametrize("smiles", ["[H]N=O", "O"])
def test_unanchored_small_component_stays_unresolved(torch_device, smiles):
    entry, block, missing = inputs(smiles, torch_device)
    block.fill_(float("nan"))
    missing = torch.ones_like(missing)
    with pytest.raises(ValueError, match="missing non-leaf atom"):
        build(entry, block, missing)
    unresolved = build(entry, block, missing, fail_on_missing_nonleaf_atoms=False)
    assert bool(torch.isnan(unresolved).all())


def test_small_component_heavy_atoms_are_not_newly_rebuilt(torch_device):
    entry, block, missing = inputs("[H]N=O", torch_device)
    block[0, 0, 2] = entry.pose.coords[0, 2]
    missing[0, 0, 2] = False
    block[0, 0, 1] = float("nan")
    missing[0, 0, 1] = True
    with pytest.raises(ValueError, match="missing non-leaf atom O"):
        build(entry, block, missing)
