"""Check which energy terms claim each rotatable bond.

Genbonded uses atom types, cartbonded uses atom names and the Dunbrack,
backbone and nucleic acid terms use named torsions. Several genbonded
dihedrals can describe the same bond, so compare owners by central bond.
"""

import numpy as np
import pytest

from tests.data import data_path
from tmol_core.runtime import to_numpy
from tmol_core.scoring.cartbonded import CartBondedPreparation
from tmol_core.scoring.dunbrack_topology import prepare_dunbrack_block
from tmol_core.scoring.genbonded import GenBondedPreparation
from tmol_core.scoring.na_torsion import _scored_torsion_bonds
from . import pdb_pose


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
    """Central bond of each torsion the chemical layer names, by name."""
    named = {}
    for name, quad in (block_type.torsion_to_uaids or {}).items():
        middle = [u[0] if isinstance(u, (tuple, list)) else u for u in quad[1:3]]
        if len(middle) == 2 and all(isinstance(x, int) and x >= 0 for x in middle):
            named[name] = frozenset(middle)
    return named


def claiming_terms(block_type, param_db, cartbonded, dunbrack, genbonded):
    """Which terms score each intra-block rotatable bond, keyed by bond."""
    element_for_atom_type = {a.name: a.element for a in param_db.chemical.atom_types}

    claims = {}
    names = [a.name for a in block_type.atoms]
    torsions = _torsions(_adjacency(block_type))
    na_bonds = _scored_torsion_bonds(block_type, element_for_atom_type)

    # Inspect the rows sent to the scorer, including any generic type references.
    graphs, _, _ = genbonded.prepare_block(block_type)
    for tag, _, j, k, _ in graphs:
        if tag == 0:
            claims.setdefault(frozenset((j, k)), set()).add("genbonded")

    # cartbonded: a residue-specific or wildcard parameter under the atom names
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

    # Dunbrack only samples the proton chis after n_chi. Cartbonded scores them.
    attrs = dunbrack(block_type)
    if attrs is not None and int(attrs.rotamer_table_set) >= 0:
        for index in range(1, int(attrs.n_chi) + 1):
            bond = named.get("chi%d" % index)
            if bond is not None:
                claims.setdefault(bond, set()).add("dunbrack")

    if block_type.rama_reference is not None:
        for name in ("phi", "psi"):
            if name in named:
                claims.setdefault(named[name], set()).add("backbone_torsion")

    for bond in na_bonds:
        claims.setdefault(bond, set()).add("na_torsion")

    return claims


@pytest.fixture
def genbonded(default_database, backend):
    if backend.framework == "torch":
        from tmol.score import GenBondedEnergyTerm

        return GenBondedEnergyTerm(default_database, device=backend.device)
    else:
        return GenBondedPreparation(
            default_database.chemical,
            default_database.scoring.genbonded,
            default_database.scoring.dun,
        )


def test_no_bond_is_constrained_twice(
    default_database, default_restype_set, backend, genbonded
):
    """No rotatable bond is scored by two terms at once."""
    if backend.framework == "torch":
        from tmol.score import CartBondedEnergyTerm, DunbrackEnergyTerm

        cartbonded = CartBondedEnergyTerm(default_database, device=backend.device)
        term = DunbrackEnergyTerm(default_database, device=backend.device)

        def dunbrack(bt):
            term.setup_block_type(bt)
            return bt.dunbrack_attrs

    else:
        scoring = default_database.scoring
        cartbonded = CartBondedPreparation(
            scoring.cartbonded, scoring.genbonded.rosetta_typed
        )
        tables = backend.dunbrack_tables(default_database)

        def dunbrack(bt):
            return prepare_dunbrack_block(bt, *tables.block_parameters)

    conflicts = []
    for block_type in default_restype_set.residue_types:
        names = [a.name for a in block_type.atoms]
        claims = claiming_terms(
            block_type, default_database, cartbonded, dunbrack, genbonded
        )
        for bond, terms in claims.items():
            if len(terms) > 1:
                atoms = tuple(names[i] for i in sorted(bond))
                conflicts.append((block_type.name, atoms, sorted(terms)))
    assert conflicts == []


def test_amide_impropers_do_not_follow_omega(ubq_pdb, default_database, backend, api):
    """The backbone impropers restrain planarity, so omega must not move them.

    They were once imported as proper torsions about the peptide bond, which
    left the amide centres unrestrained and counted omega three times over.
    """
    pose_stack = pdb_pose(backend, ubq_pdb)
    sfxn = api.ScoreFunction(default_database, device=backend.device)
    for score_type in (api.ScoreType.cart_impropers, api.ScoreType.omega):
        sfxn.set_weight(score_type, 1.0)
    module = sfxn.render_whole_pose_scoring_module(pose_stack)
    order = [st.name for st in sfxn.all_score_types()]

    def terms(coords):
        values = module(coords, sum_terms=False, apply_weights=False)
        values = to_numpy(values)
        return {name: float(values[i].sum()) for i, name in enumerate(order)}

    block_types = to_numpy(pose_stack.block_type_ind)[0]
    offsets = to_numpy(pose_stack.block_coord_offset)[0]

    def atom_index(block, name):
        bt = pose_stack.packed_block_types.active_block_types[block_types[block]]
        return offsets[block] + bt.atom_to_idx[name]

    lower, upper = 1, 2
    start = offsets[upper]
    coords = to_numpy(pose_stack.coords)[0]
    axis = coords[atom_index(upper, "N")] - coords[atom_index(lower, "C")]
    axis = axis / np.linalg.norm(axis)
    origin = coords[atom_index(upper, "N")].copy()

    base = terms(pose_stack.coords)
    turned = coords.copy()
    angle = np.radians(45.0)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    # Turn all downstream atoms together to keep the next junction intact.
    for i in range(start, coords.shape[0]):
        turned[i] = origin + rotation @ (coords[i] - origin)
    moved = terms(backend.array(turned[None]))

    assert moved["omega"] != pytest.approx(base["omega"], abs=1e-2)
    assert moved["cart_impropers"] == pytest.approx(base["cart_impropers"], abs=1e-2)


def test_modified_nucleotide_chi_is_left_to_na_torsion(
    default_database, api, genbonded
):
    """na_torsion scores the glycosidic torsion of a modified base by name.

    Only the base nitrogen has a ligand atom type. That would make
    genbonded score its bond to C1' as well without the exclusion.
    """
    element_for_atom_type = {
        a.name: a.element for a in default_database.chemical.atom_types
    }
    rosetta_typed = default_database.scoring.genbonded.rosetta_typed
    exercised = []
    for path in sorted(data_path("ncaa_fixtures").glob("na_*.cif")):
        prepared, _ = api.ligand.prepare_ligands(
            api.atom_array_from_file(path), param_db=default_database
        )
        restypes = api.chemical.ResidueTypeSet.from_database(prepared.chemical)
        for block_type in restypes.residue_types:
            na_bonds = _scored_torsion_bonds(block_type, element_for_atom_type)
            types = [a.atom_type for a in block_type.atoms]
            mixed = {
                bond
                for bond in na_bonds
                if not all(types[i] in rosetta_typed for i in bond)
            }
            if not mixed:
                continue
            torsions = _torsions(_adjacency(block_type))
            kept, _params = genbonded.resolve_torsion_params(block_type, torsions)
            for i, j, k, l in kept:
                assert frozenset((j, k)) not in mixed, (
                    "%s: genbonded kept a torsion about a bond na_torsion scores"
                    % block_type.name
                )
            exercised.append(block_type.base_name)

    assert exercised, "no modified nucleotide exercised the na_torsion exclusion"


def test_scored_axes_exclude_sampling_only_chis(default_database, genbonded):
    from tests.core.database import lysine

    block = lysine(default_database.chemical, {})
    claimed = genbonded._claimed_local_bonds(block)

    def axis(a, b):
        return frozenset((block.atom_to_idx[a], block.atom_to_idx[b]))

    assert axis("N", "CA") in claimed
    assert axis("CA", "C") in claimed
    assert axis("CD", "CE") in claimed  # Dunbrack chi4
    assert axis("CE", "NZ") not in claimed
