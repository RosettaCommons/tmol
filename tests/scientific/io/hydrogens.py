from types import SimpleNamespace

import biotite.structure as struc
import numpy

from tmol_core.runtime import backend_for_array, backend_for_device, to_numpy


def hydrogen_mask(pose):
    """Hydrogens in the same order as the pose's real atoms."""
    pbt = pose.packed_block_types
    types = to_numpy(pose.block_type_ind)
    counts, mask = to_numpy(pbt.n_atoms), to_numpy(pbt.atom_is_hydrogen)
    return numpy.concatenate([mask[t, : counts[t]] for t in types[types >= 0]]).astype(
        bool
    )


def hydrogens_on(pose, chain, number):
    """Block type, class and {heavy atom: hydrogens} of residue ``chain`` ``number``."""
    info, pbt = pose.pdb_info, pose.packed_block_types
    block = next(
        b
        for b in range(pose.max_n_blocks)
        if (str(info.chain_labels[0, b]), int(info.residue_labels[0, b]))
        == (chain, number)
    )
    index = int(pose.block_type_ind[0, block])
    bt, is_h = pbt.active_block_types[index], pbt.atom_is_hydrogen[index].tolist()
    got = {a.name: 0 for a, h in zip(bt.atoms, is_h) if not h}
    for a, b in numpy.asarray(bt.bond_indices).reshape(-1, 2):
        if is_h[b] and not is_h[a]:
            got[bt.atoms[a].name] += 1
    return bt.name, bt.io_equiv_class, got


def his68_as_his_d(biotite_1ubq):
    """1UBQ with His68 given as the other tautomer, which optH turns back."""
    structure = biotite_1ubq.copy()
    his = structure.res_name == "HIS"

    def at(name):
        return structure.coord[his & (structure.atom_name == name)][0]

    # HE2 becomes HD1, on ND1 and pointing out of the ring
    nd1 = at("ND1")
    out = (nd1 - at("CG")) + (nd1 - at("CE1"))
    he2 = his & (structure.atom_name == "HE2")
    structure.atom_name[he2] = "HD1"
    structure.coord[he2] = nd1 + 1.01 * out / numpy.linalg.norm(out)
    return structure


def methyl_input(array, residue="VAL"):
    """Build the two equivalent methyl groups and their shared tetrahedral center."""
    names = (
        ("CB", "CA", "CG1", "CG2", "HB")
        if residue == "VAL"
        else ("CG", "CB", "CD1", "CD2", "HG")
    )
    atoms = struc.AtomArray(11)
    atoms.atom_name = numpy.array([*names, "H11", "H12", "H13", "H21", "H22", "H23"])
    atoms.element = numpy.array(["C"] * 4 + ["H"] * 7)
    atoms.res_name[:] = residue
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    for name in ("formal_charge", "isotope"):
        atoms.set_annotation(name, numpy.zeros(len(atoms), int))
    edges = (
        [(0, i, 1) for i in range(1, 5)]
        + [(2, i, 1) for i in range(5, 8)]
        + [(3, i, 1) for i in range(8, 11)]
    )
    atoms.bonds = struc.BondList(len(atoms), numpy.array(edges))
    xyz = numpy.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1]], float)
    bt = SimpleNamespace(
        base_name=residue,
        atom_to_idx={n: i for i, n in enumerate(atoms.atom_name)},
        icoors_index={n: i for i, n in enumerate(atoms.atom_name)},
        ideal_coords=numpy.pad(xyz, ((0, 7), (0, 0))),
    )
    pose = SimpleNamespace(
        block_type_ind64=array([[0]]),
        block_coord_offset=array([[0]]),
        packed_block_types=SimpleNamespace(active_block_types=[bt]),
    )
    return atoms, pose, xyz


def small_component(smiles, device):
    # Authored geometry isolates coordinate construction from ligand preparation.
    # The two noncanonical fixtures test bent and linear three-atom frames.
    import attr

    from tmol_core.backend import get_backend
    from tmol_core.chemical import Atom

    runtime = backend_for_device(device)
    api = get_backend(runtime.name)
    db = api.ParameterDatabase.get_default()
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
    bt = api.chemical.ResidueTypeSet._refine(raw)
    restypes = api.chemical.ResidueTypeSet.from_restype_list(db.chemical, [bt])
    pbt = api.PackedBlockTypes.from_restype_list(
        db.chemical, restypes, [bt], device=device
    )

    pose = api.PoseStackBuilder.from_block_type_names(pbt, [[bt.name]], [[1]])
    ideal = numpy.array(
        [bt.ideal_coords[bt.icoors_index[x.name]] for x in bt.atoms],
        dtype=numpy.float32,
    )
    coords = runtime.from_numpy(ideal[None], device=device)
    return pose.replace(coords=coords)


def build_small_component(pose, block, missing, **options):
    pbt = pose.packed_block_types
    if backend_for_array(block).name == "torch":
        from tmol.io.details._missing_atoms import _build_missing_leaf_atoms

        return _build_missing_leaf_atoms(
            pbt,
            pose.block_type_ind64,
            pose.real_atoms[:, None],
            block,
            missing,
            pose.inter_residue_connections,
            **options,
        )[0]

    from tmol_core.io.missing_atoms import prepare_leaf_atom_flags
    from tmol_jax.io._completion import complete_missing_atoms

    flags = prepare_leaf_atom_flags(
        pbt.active_block_types, numpy.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
    )
    available = [[~numpy.asarray(missing[0, 0])]]
    return complete_missing_atoms(
        pose.replace(coords=block[:, 0]), available, flags, build_context=True
    ).coords


def torch_leaf_inputs(context, fields, *, gaps=None):
    """Select the observed atoms before Torch fills in missing coordinates."""
    from tmol.io.details._canonical_details import (
        _assign_block_types,
        _take_block_type_atoms_from_canonical,
        _find_disulfides,
        _resolve_his_tautomerization,
    )
    from tmol.io.details._missing_atoms import (
        _annotate_packed_block_types_atom_is_leaf_atom,
    )

    co, pbt = context.canonical_ordering, context.packed_block_types
    types, coords = fields["res_types"], fields["coords"]
    present = ~coords.isnan().any(dim=-1)
    disulfides, variants = _find_disulfides(co, types, coords)
    _, variants, _, resolved = _resolve_his_tautomerization(
        co, types, variants, coords, present
    )
    blocks, connections, _ = _assign_block_types(
        co, pbt, resolved, fields["chain_id"], types, variants, disulfides, gaps
    )
    block, missing, real, *_ = _take_block_type_atoms_from_canonical(
        pbt, blocks, coords, present, fields["atom_occupancy"], fields["atom_b_factor"]
    )
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    return pbt, blocks, real, block, missing, connections.int()


def leaf_rebuild_mask(pbt, types, flags):
    """Keep terminal oxygens and the observed sibling atoms in 1UBQ."""
    keep = {"GLU": "OE2", "ASP": "OD2", "TRP": "CD2"}
    mask = to_numpy(flags.is_leaf_atom).copy()
    for i, bt in enumerate(pbt.active_block_types):
        for name in ("O", "OXT", keep.get(bt.base_name)):
            if name in bt.atom_to_idx:
                mask[i, bt.atom_to_idx[name]] = False
    return mask[types] & (types >= 0)[..., None]
