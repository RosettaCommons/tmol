"""Common inputs and independent geometry checks for covalently linked rotamers."""

import itertools

import numpy as np
from biotite.structure import AtomArray, BondList
from rdkit import Chem
from rdkit.Chem import AllChem

from tests.data import data_path
from tmol_core.backend import get_backend
from tmol_core.io import atom_array_from_file
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.pack.task import PackerPalette, PackerTask
from tmol_core.pose.builder import _find_conjugated_groups as find_groups
from tmol_core.runtime import backend_for_pose, to_numpy

FIXTURES = {
    "biotin": "lys_biotin_1bdo",
    "oglycan": "oglycan_sia_1g1s",
    "nglycan": "nglycan_tree_1ax2",
}
_AA_NAMES = dict(
    enumerate(("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "OXT"), 1)
)


def _ligand_pose(atom_array, device, seed):
    return get_backend().pose_stack_from_atom_array(
        atom_array,
        device=device,
        prepare_ligands=True,
        ligand_seed=seed,
        optimize_hydrogens=False,
        return_context=True,
    )


def group_pose(stem, device):
    return _ligand_pose(
        atom_array_from_file(data_path("covalent_fixtures", stem + ".cif")), device, 17
    )


def group_task(pose, param_db, *, sampler=None):
    runtime = backend_for_pose(pose)
    task = PackerTask(pose, PackerPalette())
    lib = (
        runtime.dunbrack_sampler(param_db, device=pose.device)
        if sampler is None
        else sampler.library_sampler
    )
    task.add_conformer_sampler(lib)
    task.add_conformer_sampler(FixedAAChiSampler())
    sampler = runtime.add_conjugated_group_sampler(task, pose, sampler=sampler)
    task.restrict_to_repacking()
    return task, sampler


def group_counts(rotamers, group):
    return to_numpy(rotamers.n_rots_for_block)[group.pose][list(group.blocks)].tolist()


def linkage_lengths(pose, groups):
    """Length of every bond joining two blocks of a group."""
    coords = to_numpy(pose.coords[0])

    def atom(block, conn):
        bt = pose.block_type(0, block)
        return coords[
            int(pose.block_coord_offset[0, block])
            + int(bt.ordered_connection_atoms[conn])
        ]

    return {
        (g.blocks[i], g.blocks[j]): np.linalg.norm(
            atom(g.blocks[i], a) - atom(g.blocks[j], b)
        )
        for g in groups
        for i, a, j, b in g.links
    }


def crosslinked_lysines(topology):
    lys = "[NH2:1][C@@H:2]([CH2:5][CH2:6][CH2:7][CH2:8][NH2:9])[C:3](=[O:4])[OH:10]"
    ala = "[NH2:1][C@@H:2]([CH3:5])[C:3](=[O:4])[OH:10]"
    linker = (
        "[OH:5][C:1](=[O:2])[CH:3]([CH2:9][CH2:10][CH3:11])[CH2:4][C:6](=[O:7])[OH:8]"
    )
    parts = [("LYS", lys), ("SUC", linker), ("LYS", lys)]
    if topology == "external":
        parts += [("ALA", ala), ("ALA", ala)]
    mol = None
    for res, (name, smi) in enumerate(parts):
        part = Chem.MolFromSmiles(smi)
        for a in part.GetAtoms():
            a.SetIntProp("residue", res)
            a.SetProp(
                "name",
                (
                    f"X{a.GetAtomMapNum()}"
                    if name == "SUC"
                    else _AA_NAMES[a.GetAtomMapNum()]
                ),
            )
        mol = part if mol is None else Chem.CombineMols(mol, part)
    rw = Chem.RWMol(mol)

    def idx(res, amap):
        return next(
            a.GetIdx()
            for a in rw.GetAtoms()
            if a.GetIntProp("residue") == res and a.GetAtomMapNum() == amap
        )

    amides = [(1, 1, 5, 0, 9), (1, 6, 8, 2, 9)]
    if topology == "cycle":
        amides.append((0, 3, 10, 2, 1))
    elif topology == "external":
        amides.extend(((3, 3, 10, 0, 1), (4, 3, 10, 2, 1)))
    for c_res, carbon, leaving, n_res, nitrogen in amides:
        c, n = idx(c_res, carbon), idx(n_res, nitrogen)
        rw.AddBond(c, n, Chem.BondType.SINGLE)
        rw.GetAtomWithIdx(n).SetNumExplicitHs(1)
        rw.RemoveAtom(idx(c_res, leaving))

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    full = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 503
    assert AllChem.EmbedMolecule(full, params) == 0
    AllChem.MMFFOptimizeMolecule(full, maxIters=500)

    atoms = list(mol.GetAtoms())
    n = len(atoms)
    arr = AtomArray(n)
    arr.coord = full.GetConformer().GetPositions()[:n]
    arr.element = np.array([a.GetSymbol() for a in atoms])
    arr.atom_name = np.array([a.GetProp("name") for a in atoms])
    res_ids = np.array([a.GetIntProp("residue") for a in atoms])
    arr.res_name = np.array([parts[r][0] for r in res_ids])
    num = (
        {0: 2, 1: 1, 2: 2, 3: 1, 4: 1}
        if topology == "external"
        else {0: 1, 1: 1, 2: 2 if topology == "cycle" else 1}
    )
    chains = {0: "A", 1: "L", 2: "A" if topology == "cycle" else "B", 3: "A", 4: "B"}
    arr.res_id = np.array([num[r] for r in res_ids])
    arr.chain_id = np.array([chains[r] for r in res_ids])
    arr.hetero = arr.res_name == "SUC"
    arr.set_annotation("is_polymer", ~arr.hetero)
    arr.set_annotation(
        "chem_comp_type", np.where(arr.hetero, "NON-POLYMER", "L-PEPTIDE LINKING")
    )
    arr.set_annotation("charge", np.array([a.GetFormalCharge() for a in atoms]))
    bond_rows = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble()))
        for b in mol.GetBonds()
    ]
    arr.bonds = BondList(n, np.array(bond_rows))
    order = [3, 0, 4, 2, 1] if topology == "external" else [0, 2, 1]
    return arr[np.concatenate([np.flatnonzero(res_ids == r) for r in order])]


def pose_bonds(pose):
    bonds = set()
    starts = pose.block_coord_offset[0].tolist()
    types = [
        pose.packed_block_types.active_block_types[t]
        for t in pose.block_type_ind[0].tolist()
    ]
    for owner, bt in enumerate(types):
        bonds.update(
            tuple(sorted((starts[owner] + int(a), starts[owner] + int(b))))
            for a, b in bt.bond_indices
        )
        for conn, (partner, pconn) in enumerate(
            pose.inter_residue_connections[0, owner].tolist()
        ):
            if partner >= 0:
                a = starts[owner] + int(bt.ordered_connection_atoms[conn])
                b = starts[partner] + int(
                    types[partner].ordered_connection_atoms[pconn]
                )
                bonds.add(tuple(sorted((a, b))))
    return bonds


def linked_pose(topology, device):
    return _ligand_pose(crosslinked_lysines(topology), device, 503)


def masked_task(pose, context, mode, fixed_owners):
    task, sampler = group_task(pose, context.parameter_database)
    group = find_groups(pose)[0]
    mask = np.zeros(pose.block_type_ind.shape, dtype=bool)
    mask[group.pose, [group.blocks[o] for o in fixed_owners]] = True
    mask = backend_for_pose(pose).from_numpy(mask, device=pose.device)
    if mode == "packing":
        task.disable_packing_by_block_mask(mask)
    else:
        task.disable_sampler_by_block_mask(sampler, mask)
    return task, sampler, group


def block_atoms(pose, block):
    start = int(pose.block_coord_offset[0, block])
    return slice(start, start + pose.block_type(0, block).n_atoms)


def conformer_coords(pose, rotamers, group, counts):
    """Expand single-state members alongside the sampled group members."""
    coords = np.repeat(to_numpy(pose.coords), max(counts), axis=0)
    samples, offsets = to_numpy(rotamers.coords), to_numpy(
        rotamers.coord_offset_for_rot
    )
    for block, count in zip(group.blocks, counts, strict=True):
        atoms = block_atoms(pose, block)
        first = int(rotamers.rot_offset_for_block[0, block])
        starts = offsets[first : first + count]
        coords[:, atoms] = samples[
            starts[:, None] + np.arange(atoms.stop - atoms.start)
        ]
    return coords


def assert_preserved(actual, expected):
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(expected, actual.shape),
        atol=1e-4,
        rtol=0,
        equal_nan=False,
    )


def assert_geometry(pose, coordinates, owners=None):
    """Check bond lengths, angle cosines and stereochemistry, including boundaries."""
    source = to_numpy(pose.coords[0], float)
    coordinates = to_numpy(coordinates, float)
    bonds = pose_bonds(pose)
    focus = (
        set(range(len(source)))
        if owners is None
        else {i for b in owners for i in range(len(source))[block_atoms(pose, b)]}
    )
    pairs = np.array(sorted((a, b) for a, b in bonds if a in focus or b in focus))

    def lengths(xyz):
        return np.linalg.norm(
            xyz[..., pairs[:, 0], :] - xyz[..., pairs[:, 1], :], axis=-1
        )

    assert_preserved(lengths(coordinates), lengths(source))

    neighbors = [set() for _ in range(len(source))]
    for a, b in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    triples = np.array(
        [
            (a, c, b)
            for c, near in enumerate(neighbors)
            for a, b in itertools.combinations(sorted(near), 2)
            if c in focus or a in focus or b in focus
        ]
    )

    def cosines(xyz):
        a, c, b = (xyz[..., i, :] for i in triples.T)
        ac, bc = a - c, b - c
        return (ac * bc).sum(axis=-1) / (
            np.linalg.norm(ac, axis=-1) * np.linalg.norm(bc, axis=-1)
        )

    assert_preserved(cosines(coordinates), cosines(source))
    tetra = np.array(
        [
            sorted(near)
            for c, near in enumerate(neighbors)
            if len(near) == 4 and (c in focus or near & focus)
        ]
    )
    if len(tetra):

        def volumes(xyz):
            a, b, c, d = (xyz[..., i, :] for i in tetra.T)
            return ((a - d) * np.cross(b - d, c - d)).sum(axis=-1)

        expected = volumes(source)
        valid = np.abs(expected) > 1e-3
        assert_preserved(
            np.sign(volumes(coordinates)[:, valid]), np.sign(expected[valid])
        )
