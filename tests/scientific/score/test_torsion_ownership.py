"""Check which energy terms claim each rotatable bond."""

import attr
import numpy as np
import pytest

from tests.core.database import lysine
from tests.data import data_path
from tmol_core.runtime import to_numpy
from tmol_core.scoring.cartbonded import CartBondedPreparation
from tmol_core.scoring.dunbrack_topology import prepare_dunbrack_block
from tmol_core.scoring.genbonded import GenBondedPackedData
from tmol_core.scoring.na_torsion import _scored_torsion_bonds

from . import pdb_pose
from .dunbrack import with_library


def _adjacency(block_type):
    adj = {}
    for i, j in block_type.bond_indices:
        adj.setdefault(int(i), set()).add(int(j))
        adj.setdefault(int(j), set()).add(int(i))
    return adj


def _torsions(adj):
    return [
        (a, b, c, d)
        for a in adj
        for b in adj[a]
        for c in adj[b]
        if c != a
        for d in adj[c]
        if d != b and a < d
    ]


def _named_bonds(block_type):
    named = {}
    for name, quad in (block_type.torsion_to_uaids or {}).items():
        middle = [u[0] if isinstance(u, (tuple, list)) else u for u in quad[1:3]]
        if len(middle) == 2 and all(isinstance(x, int) and x >= 0 for x in middle):
            named[name] = frozenset(middle)
    return named


def claiming_terms(block_type, param_db, cartbonded, dunbrack, genbonded):
    element_for_atom_type = {a.name: a.element for a in param_db.chemical.atom_types}
    claims = {}
    names = [a.name for a in block_type.atoms]
    torsions = _torsions(_adjacency(block_type))

    graphs, _, _ = genbonded.prepare_block(block_type)
    for tag, _, j, k, _ in graphs:
        if tag == 0:
            claims.setdefault(frozenset((j, k)), set()).add("genbonded")

    res_params = set(cartbonded.get_params_for_res(block_type.base_name))
    wildcard = set(cartbonded.get_params_for_res("wildcard"))
    for i, j, k, l in torsions:
        quad = (names[i], names[j], names[k], names[l])
        unique = tuple(
            cartbonded.get_atom_unique_id_name(block_type.base_name, a) for a in quad
        )
        wild = tuple(cartbonded.get_atom_wildcard_id_name(a) for a in quad)
        if (
            unique in res_params
            or unique[::-1] in res_params
            or wild in wildcard
            or wild[::-1] in wildcard
        ):
            claims.setdefault(frozenset((j, k)), set()).add("cartbonded")

    named = _named_bonds(block_type)
    attrs = dunbrack(block_type)
    if attrs is not None and int(attrs.rotamer_table_set) >= 0:
        for index in range(1, int(attrs.n_chi) + 1):
            if (bond := named.get(f"chi{index}")) is not None:
                claims.setdefault(bond, set()).add("dunbrack")

    if block_type.rama_reference is not None:
        for name in ("phi", "psi"):
            if name in named:
                claims.setdefault(named[name], set()).add("backbone_torsion")

    for bond in _scored_torsion_bonds(block_type, element_for_atom_type):
        claims.setdefault(bond, set()).add("na_torsion")
    return claims


def _genbonded(backend, database):
    cls = backend.term_classes().GenBondedEnergyTerm
    return (
        cls(database, device=backend.device)
        if backend.framework == "torch"
        else cls(database)
    )


@pytest.fixture
def genbonded(default_database, backend):
    return _genbonded(backend, default_database)


def test_no_bond_is_constrained_twice(
    default_database, default_restype_set, backend, genbonded
):
    scoring = default_database.scoring
    cartbonded = CartBondedPreparation(
        scoring.cartbonded, scoring.genbonded.rosetta_typed
    )
    if backend.framework == "torch":
        from tmol.score import DunbrackEnergyTerm

        term = DunbrackEnergyTerm(default_database, device=backend.device)

        def dunbrack(bt):
            term.setup_block_type(bt)
            return bt.dunbrack_attrs

    else:
        tables = backend.dunbrack_tables(default_database)

        def dunbrack(bt):
            return prepare_dunbrack_block(bt, *tables.block_parameters)

    conflicts = []
    for block_type in default_restype_set.residue_types:
        names = [a.name for a in block_type.atoms]
        for bond, terms in claiming_terms(
            block_type, default_database, cartbonded, dunbrack, genbonded
        ).items():
            if len(terms) > 1:
                conflicts.append(
                    (
                        block_type.name,
                        tuple(names[i] for i in sorted(bond)),
                        sorted(terms),
                    )
                )
    assert conflicts == []


def test_sampling_only_chis_are_not_claimed(default_database, genbonded):
    block = lysine(default_database.chemical, {})
    claimed = genbonded._claimed_local_bonds(block)

    def axis(a, b):
        return frozenset((block.atom_to_idx[a], block.atom_to_idx[b]))

    assert axis("N", "CA") in claimed and axis("CA", "C") in claimed
    assert axis("CD", "CE") in claimed and axis("CE", "NZ") not in claimed


def test_amide_impropers_do_not_follow_omega(ubq_pdb, default_database, backend, api):
    pose_stack = pdb_pose(backend, ubq_pdb)
    sfxn = api.ScoreFunction(default_database, device=backend.device)
    for score_type in (api.ScoreType.cart_impropers, api.ScoreType.omega):
        sfxn.set_weight(score_type, 1.0)
    module = sfxn.render_whole_pose_scoring_module(pose_stack)
    order = [st.name for st in sfxn.all_score_types()]

    def terms(coords):
        values = to_numpy(module(coords, sum_terms=False, apply_weights=False))
        return {name: float(values[i].sum()) for i, name in enumerate(order)}

    block_types = to_numpy(pose_stack.block_type_ind)[0]
    offsets = to_numpy(pose_stack.block_coord_offset)[0]

    def atom_index(block, name):
        bt = pose_stack.packed_block_types.active_block_types[block_types[block]]
        return offsets[block] + bt.atom_to_idx[name]

    coords = to_numpy(pose_stack.coords)[0]
    axis = coords[atom_index(2, "N")] - coords[atom_index(1, "C")]
    axis = axis / np.linalg.norm(axis)
    origin = coords[atom_index(2, "N")].copy()
    base = terms(pose_stack.coords)
    turned = coords.copy()
    angle = np.radians(45.0)
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    turned[offsets[2] :] = origin + (coords[offsets[2] :] - origin) @ rotation.T
    moved = terms(backend.array(turned[None]))
    assert moved["omega"] != pytest.approx(base["omega"], abs=1e-2)
    assert moved["cart_impropers"] == pytest.approx(base["cart_impropers"], abs=1e-2)


def test_modified_nucleotide_backbone_bonds_are_not_claimed_by_genbonded(
    default_database, api, genbonded
):
    element_for_atom_type = {
        a.name: a.element for a in default_database.chemical.atom_types
    }
    rosetta_typed = default_database.scoring.genbonded.rosetta_typed
    exercised = []
    for path in sorted(data_path("ncaa_fixtures").glob("na_*.cif")):
        prepared, _ = api.ligand.prepare_ligands(
            api.atom_array_from_file(path), param_db=default_database
        )
        for block_type in api.chemical.ResidueTypeSet.from_database(
            prepared.chemical
        ).residue_types:
            types = [a.atom_type for a in block_type.atoms]
            mixed = {
                bond
                for bond in _scored_torsion_bonds(block_type, element_for_atom_type)
                if not all(types[i] in rosetta_typed for i in bond)
            }
            if not mixed:
                continue
            kept, _ = genbonded.resolve_torsion_params(
                block_type, _torsions(_adjacency(block_type))
            )
            for _, j, k, _ in kept:
                assert frozenset((j, k)) not in mixed, block_type.name
            exercised.append(block_type.base_name)
    assert exercised


def test_isopeptide_chi_owned_by_dunbrack_is_not_scored_by_genbonded(
    api, backend, device
):
    pose, ctx = api.pose_stack_from_file(
        data_path("atomworks_regressions", "isopeptide_2rm9.cif.zst"),
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        ligand_seed=2701,
        return_context=True,
    )
    pbt = pose.packed_block_types
    index, glu = next(
        (i, bt)
        for i, bt in enumerate(pbt.active_block_types)
        if bt.base_name == "GLU" and "conj_CD" in bt.connection_to_cidx
    )
    conn = glu.connection_to_cidx["conj_CD"]
    axis = {glu.atom_to_idx["CG"], glu.atom_to_idx["CD"]}
    paths = [
        i + 1
        for i, (a, b, c) in enumerate(glu.atom_paths_from_conn[conn])
        if c >= 0 and {a, b} == axis
    ]
    assert len(paths) == 3
    db = ctx.parameter_database
    dun = db.scoring.dun
    no_glu = attr.evolve(
        dun, dun_lookup=tuple(r for r in dun.dun_lookup if r.residue_name != "GLU")
    )
    for lookup, expected in ((dun, 0), (no_glu, 3), (dun, 0)):
        term = _genbonded(backend, with_library(db, lookup))
        local, _, _ = term.prepare_block(glu)
        tables = (
            term.setup_packed_block_types(pbt)
            if backend.framework == "torch"
            else term.prepare_native(pbt)
        )
        bins = to_numpy(
            tables[GenBondedPackedData._fields.index("connection_bond_bins")]
        )[index, conn]
        assert sum(tag == 0 and {j, k} == axis for tag, _, j, k, _ in local) == expected
        assert bins[0] != 0 and np.count_nonzero(bins[paths]) == expected
