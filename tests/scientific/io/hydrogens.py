from types import SimpleNamespace

import biotite.structure as struc
import numpy

from tmol_core.runtime import backend_for_array, backend_for_device, to_numpy


def hydrogen_mask(pose):
    """Hydrogens in the same order as the pose's real atoms."""
    pbt = pose.packed_block_types
    types, counts, mask = map(
        to_numpy, (pose.block_type_ind, pbt.n_atoms, pbt.atom_is_hydrogen)
    )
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
    idx = int(pose.block_type_ind[0, block])
    bt, is_h = pbt.active_block_types[idx], pbt.atom_is_hydrogen[idx].tolist()
    got = {a.name: 0 for a, h in zip(bt.atoms, is_h) if not h}
    for a, b in numpy.asarray(bt.bond_indices).reshape(-1, 2):
        if is_h[b] and not is_h[a]:
            got[bt.atoms[a].name] += 1
    return bt.name, bt.io_equiv_class, got


def his68_as_his_d(biotite_1ubq):
    """1UBQ with His68 given as the other tautomer, which optH turns back."""
    s = biotite_1ubq.copy()
    his = s.res_name == "HIS"
    nd1, cg, ce1 = (s.coord[his & (s.atom_name == n)][0] for n in ("ND1", "CG", "CE1"))
    out = (nd1 - cg) + (nd1 - ce1)
    he2 = his & (s.atom_name == "HE2")
    s.atom_name[he2] = "HD1"
    s.coord[he2] = nd1 + 1.01 * out / numpy.linalg.norm(out)
    return s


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
    atoms.res_name[:], atoms.chain_id[:], atoms.res_id[:] = residue, "A", 1
    for name in ("formal_charge", "isotope"):
        atoms.set_annotation(name, numpy.zeros(len(atoms), int))
    edges = [
        (p, i, 1)
        for p, r in ((0, range(1, 5)), (2, range(5, 8)), (3, range(8, 11)))
        for i in r
    ]
    atoms.bonds = struc.BondList(len(atoms), numpy.array(edges))
    xyz = numpy.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1]], float)
    idx = {n: i for i, n in enumerate(atoms.atom_name)}
    bt = SimpleNamespace(
        base_name=residue,
        atom_to_idx=dict(idx),
        icoors_index=dict(idx),
        ideal_coords=numpy.pad(xyz, ((0, 7), (0, 0))),
    )
    pose = SimpleNamespace(
        block_type_ind64=array([[0]]),
        block_coord_offset=array([[0]]),
        packed_block_types=SimpleNamespace(active_block_types=[bt]),
    )
    return atoms, pose, xyz


def small_component(smiles, device):
    import attr
    from tmol_core.backend import get_backend
    from tmol_core.chemical import Atom

    rt = backend_for_device(device)
    api = get_backend(rt.name)
    db = api.ParameterDatabase.get_default()
    water = next(r for r in db.chemical.residues if r.name == "HOH")
    if smiles == "O":
        raw = water
    else:
        hno = smiles == "[H]N=O"
        names = (
            {"O": "N", "H1": "O", "H2": "HN"}
            if hno
            else {"O": "C", "H1": "N", "H2": "HC"}
        )
        types = ("NG2", "OCbb", "Hpol") if hno else ("CH1", "NG2", "Hapo")
        ic_keys = ("name", "parent", "grand_parent", "great_grand_parent")
        icoors = [
            attr.evolve(x, **{k: names[getattr(x, k)] for k in ic_keys})
            for x in water.icoors
        ]
        if smiles == "[H]C#N":
            icoors[2] = attr.evolve(icoors[2], theta=0.0)
        raw = attr.evolve(
            water,
            **dict.fromkeys(("name", "base_name", "name3", "io_equiv_class"), "X_"),
            atoms=tuple(
                Atom(names[x.name], t) for x, t in zip(water.atoms, types, strict=True)
            ),
            bonds=(
                (names["O"], names["H1"], "DOUBLE" if hno else "TRIPLE", False),
                (names["O"], names["H2"], "SINGLE", False),
            ),
            icoors=tuple(icoors),
            properties=attr.evolve(water.properties, is_canonical=False),
            default_jump_connection_atom=names["O"],
        )
    rts = api.chemical.ResidueTypeSet
    bt = rts._refine(raw)
    restypes = rts.from_restype_list(db.chemical, [bt])
    pbt = api.PackedBlockTypes.from_restype_list(
        db.chemical, restypes, [bt], device=device
    )
    pose = api.PoseStackBuilder.from_block_type_names(pbt, [[bt.name]], [[1]])
    ideal = numpy.array(
        [bt.ideal_coords[bt.icoors_index[x.name]] for x in bt.atoms], numpy.float32
    )
    return pose.replace(coords=rt.from_numpy(ideal[None], device=device))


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
    avail = [[~numpy.asarray(missing[0, 0])]]
    return complete_missing_atoms(
        pose.replace(coords=block[:, 0]), avail, flags, build_context=True
    ).coords


def torch_leaf_inputs(context, fields, *, gaps=None):
    """Select the observed atoms before Torch fills in missing coordinates."""
    from tmol.io.details import _canonical_details as cd
    from tmol.io.details._missing_atoms import (
        _annotate_packed_block_types_atom_is_leaf_atom,
    )

    co, pbt = context.canonical_ordering, context.packed_block_types
    types, coords = fields["res_types"], fields["coords"]
    present = ~coords.isnan().any(dim=-1)
    ss, variants = cd._find_disulfides(co, types, coords)
    _, variants, _, resolved = cd._resolve_his_tautomerization(
        co, types, variants, coords, present
    )
    blocks, conns, _ = cd._assign_block_types(
        co, pbt, resolved, fields["chain_id"], types, variants, ss, gaps
    )
    block, missing, real, *_ = cd._take_block_type_atoms_from_canonical(
        pbt, blocks, coords, present, fields["atom_occupancy"], fields["atom_b_factor"]
    )
    _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    return pbt, blocks, real, block, missing, conns.int()


def leaf_rebuild_mask(pbt, types, flags):
    """Keep terminal oxygens and the observed sibling atoms in 1UBQ."""
    keep = {"GLU": "OE2", "ASP": "OD2", "TRP": "CD2"}
    mask = to_numpy(flags.is_leaf_atom).copy()
    for i, bt in enumerate(pbt.active_block_types):
        for name in ("O", "OXT", keep.get(bt.base_name)):
            if name in bt.atom_to_idx:
                mask[i, bt.atom_to_idx[name]] = False
    return mask[types] & (types >= 0)[..., None]
