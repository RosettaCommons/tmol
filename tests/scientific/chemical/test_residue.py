import attr
import cattr
import numpy
import pytest
from cattrs.errors import ClassValidationError

from tmol_core.chemical import RawResidueType
from tmol_core.chemical.ideal_coords import _build_ideal_coords, _normalize
from tmol_core.chemical.restypes import RefinedResidueType


def _refined(database, name):
    residue = next(r for r in database.chemical.residues if r.name == name)
    return cattr.structure(cattr.unstructure(residue), RefinedResidueType)


def _assert_downstream(residue, connection, atoms):
    index = residue.connection_to_cidx[connection]
    numpy.testing.assert_array_equal(
        residue.atom_downstream_of_conn[index, : len(atoms)],
        [residue.atom_to_idx[name] for name in atoms],
    )


def test_refined_residue_construction_smoke(default_database):
    ala = _refined(default_database, "ALA")
    _assert_downstream(ala, "down", ("N", "CA", "C"))
    _assert_downstream(ala, "up", ("C", "CA", "N"))
    assert ala.atom_downstream_of_conn.shape == (2, len(ala.atoms))


def test_patched_residue_construction_smoke(default_database):
    ala = _refined(default_database, "ALA:nterm")
    assert "down" not in ala.connection_to_cidx
    _assert_downstream(ala, "up", ("C", "CA", "N"))
    assert ala.atom_downstream_of_conn.shape == (1, len(ala.atoms))

    capped = _refined(default_database, "ALA:cterm:nterm")
    assert "up" not in capped.connection_to_cidx
    assert "down" not in capped.connection_to_cidx


@pytest.mark.parametrize("name", ["LEU", "LEU:nterm"])
def test_refined_residue_icoor_mapping(default_database, name):
    residue = _refined(default_database, name)
    assert residue.at_to_icoor_ind.shape[0] == residue.n_atoms
    for i, atom in enumerate(residue.atoms):
        assert residue.at_to_icoor_ind[i] == residue.icoors_index[atom.name]


@pytest.mark.parametrize(
    "name, atoms",
    [
        pytest.param("LEU", ("N", "CA", "CB"), id="LEU"),
        pytest.param("LEU:cterm", ("O", "C", "OXT"), id="LEU:cterm"),
    ],
)
def test_refined_residue_ideal_coords(default_database, name, atoms):
    residue = _refined(default_database, name)
    a, center, b = (residue.icoors_index[atom] for atom in atoms)
    xyz = residue.ideal_coords
    first, second = xyz[a] - xyz[center], xyz[b] - xyz[center]
    angle = numpy.arccos(numpy.dot(_normalize(first), _normalize(second)))
    distance = numpy.linalg.norm(second)
    assert abs(angle - (numpy.pi - residue.icoors_geom[b, 1])) < 1e-5
    assert abs(distance - residue.icoors_geom[b, 2]) < 1e-5


def test_refined_residue_ordered_torsions(default_database):
    chem_db = default_database.chemical
    r = next(r for r in chem_db.residues if r.name == "LEU")
    leu_rt = cattr.structure(cattr.unstructure(r), RefinedResidueType)

    assert leu_rt.ordered_torsions.shape == (len(r.torsions), 4, 3)
    assert leu_rt.ordered_torsions.dtype == numpy.int32

    for i in range(leu_rt.ordered_torsions.shape[0]):
        for j in range(4):
            numpy.testing.assert_equal(
                leu_rt.ordered_torsions[i, j],
                numpy.array(
                    leu_rt.torsion_to_uaids[r.torsions[i].name][j], dtype=numpy.int32
                ),
            )


def test_residue_type_set_construction(api, default_database):
    restype_set = api.chemical.ResidueTypeSet.from_database(default_database.chemical)
    for rt in restype_set.residue_types:
        assert rt in restype_set.restype_map[rt.name3]

    allnames = set([rt.name for rt in restype_set.residue_types])
    for rt in default_database.chemical.residues:
        assert rt.name in allnames


def test_residue_type_set_get_default(api):
    restype_set1 = api.chemical.ResidueTypeSet.get_default()
    restype_set2 = api.chemical.ResidueTypeSet.get_default()
    assert restype_set1 is restype_set2


def test_from_database_caching(api, backend, default_database):
    """Standard residues are served from a cache, but as independent instances.

    Residue types are annotated in place (samplers setattr mc_fingerprints /
    rotamer_kinforest onto them), so each ResidueTypeSet must own distinct
    objects or those annotations would leak between sets. Torch reuses derived
    arrays. JAX copies them so that mutations stay local to the set.
    """
    chem = default_database.chemical
    s1 = api.chemical.ResidueTypeSet.from_database(chem)
    s2 = api.chemical.ResidueTypeSet.from_database(chem)

    for a, b in zip(s1.residue_types, s2.residue_types):
        # distinct instances, so in-place annotations cannot leak ...
        assert a is not b
        for x, y in (
            (a.ideal_coords, b.ideal_coords),
            (a.path_distance, b.path_distance),
        ):
            if backend.framework == "torch":
                assert x is y
            else:
                numpy.testing.assert_array_equal(x, y)
                assert not numpy.shares_memory(x, y)

    s1.residue_types[0].some_test_annotation = object()
    assert not hasattr(s2.residue_types[0], "some_test_annotation")
    assert not hasattr(
        api.chemical.ResidueTypeSet.from_database(chem).residue_types[0],
        "some_test_annotation",
    )

    # a residue that is not one of the default DB's objects (as an injected
    # ligand would be) is built fresh rather than served from the cache
    copied = cattr.structure(cattr.unstructure(chem.residues[0]), RawResidueType)
    extended = attr.evolve(chem, residues=(*chem.residues, copied))
    s3 = api.chemical.ResidueTypeSet.from_database(extended)
    assert len(s3.residue_types) == len(chem.residues) + 1
    assert s3.residue_types[-1].ideal_coords is not s1.residue_types[0].ideal_coords
    for residues in ((), chem.residues[:-1], chem.residues[::-1]):
        with pytest.raises(ValueError, match="does not extend"):
            s1.extended(attr.evolve(chem, residues=residues))
    assert s1.extended(extended).residue_types[: len(chem.residues)] == s1.residue_types


def test_build_ideal_coords_smoke(api, default_database):
    restype_set = api.chemical.ResidueTypeSet.from_database(default_database.chemical)
    for res in restype_set.residue_types:
        _build_ideal_coords(res)


def test_all_bonds_construction(fresh_default_restype_set):
    for bt in fresh_default_restype_set.residue_types:
        assert bt.all_bonds.shape[1] == 3
        for i in range(len(bt.all_bonds)):
            at1 = bt.all_bonds[i, 0]
            assert at1 >= 0
            assert at1 <= bt.n_atoms
            assert i >= bt.atom_all_bond_ranges[at1, 0]
            assert i < bt.atom_all_bond_ranges[at1, 1]
            at2 = bt.all_bonds[i, 1]
            if at2 >= 0:
                assert at2 < bt.n_atoms
                assert bt.all_bonds[i, 2] == -1
            else:
                conn = bt.all_bonds[i, 2]
                assert bt.ordered_connection_atoms[conn] == at1


def test_mc_sc_torsion_properties(fresh_default_restype_set):
    leu_restype = next(
        x for x in fresh_default_restype_set.residue_types if x.name == "LEU"
    )
    assert leu_restype.n_mc_torsions == 3
    assert leu_restype.n_sc_torsions == 2
    assert leu_restype.is_torsion_mc[0]
    assert leu_restype.is_torsion_mc[1]
    assert leu_restype.is_torsion_mc[2]
    assert leu_restype.is_torsion_mc[3].item() is False
    assert leu_restype.is_torsion_mc[4].item() is False
    assert leu_restype.mc_torsions[0] == 0
    assert leu_restype.mc_torsions[1] == 1
    assert leu_restype.mc_torsions[2] == 2
    assert leu_restype.sc_torsions[0] == 3
    assert leu_restype.sc_torsions[1] == 4
    assert leu_restype.which_mcsc_torsion[0] == 0
    assert leu_restype.which_mcsc_torsion[1] == 1
    assert leu_restype.which_mcsc_torsion[2] == 2
    assert leu_restype.which_mcsc_torsion[3] == 0
    assert leu_restype.which_mcsc_torsion[4] == 1


@pytest.mark.parametrize("field", ["bonds", "connections"])
def test_unknown_declared_bond_order_is_rejected(default_database, field):
    residue = next(r for r in default_database.chemical.residues if r.name == "ALA")
    record = cattr.unstructure(residue)
    if field == "bonds":
        record["bonds"][0] = (*record["bonds"][0][:2], "SINGEL")
    else:
        record["connections"][0]["type"] = "SINGEL"
    with pytest.raises(ClassValidationError) as error:
        cattr.structure(record, RefinedResidueType)
    assert isinstance(error.value.exceptions[0], ValueError)
    assert "Unsupported declared bond order: 'SINGEL'" in str(error.value.exceptions[0])


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_numeric_bond_orders_preserve_declared_chemistry(default_database, order):
    residue = next(r for r in default_database.chemical.residues if r.name == "ALA")
    record = cattr.unstructure(residue)
    a, b = record["bonds"][0][:2]
    record["bonds"][0] = (a, b, order)
    refined = cattr.structure(record, RefinedResidueType)
    ai, bi = refined.atom_to_idx[a], refined.atom_to_idx[b]
    assert refined.bond_to_type[ai, bi] == order
    assert refined.bond_to_type[bi, ai] == order
