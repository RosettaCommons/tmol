import cattr
import numpy
import pytest
import torch
import yaml
from attrs import evolve
from toolz.curried import groupby

from tmol import CanonicalOrdering, PackedBlockTypes, PatchedChemicalDatabase
from tmol.chemical import RefinedResidueType, ResidueTypeSet
from tmol.io._canonical import (
    _canonical_form_from_pdb,
    _default_canonical_ordering,
    _default_packed_block_types,
)
from tmol.io.details._canonical_details import (
    CanonicalOrderingAnnotation,
    _annotate_packed_block_types_w_canonical_res_order,
    _assign_block_types,
    _find_disulfides,
    _left_justify_canonical_form,
    _resolve_his_tautomerization,
    _take_block_type_atoms_from_canonical,
)
from tmol_core.chemical import ChemicalDatabase, VariantType, _normalize_bond_tuples
from tmol_core.chemical.restypes import _one2three


def not_any_nancoord(coords):
    return torch.logical_not(torch.any(torch.isnan(coords), dim=3))


def _assign(co, pbt, cf, *, present=None, gaps=None):
    if present is None:
        present = not_any_nancoord(cf.coords)
    chains, types, coords, present, *_ = _left_justify_canonical_form(
        cf.chain_id, cf.res_types, cf.coords, present, chain_labels=cf.chain_labels
    )
    disulfides, variants = _find_disulfides(co, types, coords)
    _, variants, _, _ = _resolve_his_tautomerization(
        co, types, variants, coords, present
    )
    block_types, connections, _ = _assign_block_types(
        co, pbt, present, chains, types, variants, disulfides, gaps
    )
    assert block_types.device == pbt.device
    assert connections.device == pbt.device and connections.dtype == torch.int64
    return block_types, connections


def _ubiquitin_indices(pbt, end=76):
    sequence = (
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    )
    names = [_one2three(code) for code in sequence[:end]]
    names[0] += ":nterm"
    names[-1] += ":cterm"
    by_name = {bt.name: i for i, bt in enumerate(pbt.active_block_types)}
    return numpy.array([by_name[name] for name in names], dtype=numpy.int64)


def variants_from_yaml(yml_string):
    raw = _normalize_bond_tuples(yaml.safe_load(yml_string))
    return tuple(cattr.structure(x, VariantType) for x in raw)


def co_and_pbt_from_new_variants(ducd, patches, device):
    new_ucd = evolve(ducd, variants=(ducd.variants + variants_from_yaml(patches)))
    new_pucd = PatchedChemicalDatabase.from_chem_db(new_ucd)
    co = CanonicalOrdering.from_chemdb(new_pucd)
    restype_list = [
        cattr.structure(cattr.unstructure(rt), RefinedResidueType)
        for rt in new_pucd.residues
    ]
    restype_set = ResidueTypeSet(
        residue_types=restype_list,
        restype_map=groupby(lambda restype: restype.name3, restype_list),
        chem_db=new_pucd,
    )
    pbt = PackedBlockTypes.from_restype_list(
        new_pucd, restype_set, restype_list, device=device
    )
    return co, pbt, new_pucd


def _hydroxyl_patch(name, display_name, atom, ox):
    return f"""
  - name: {name}
    display_name: {display_name}
    pattern: '[*][*]C[OH]'
    applies_to: {{ base_names: [SER, THR] }}
    remove_atoms:
    - <H1>
    add_atoms:
    - {{ name: {atom}, atom_type: OOC }}
    - {{ name: {ox}1, atom_type: OOC }}
    - {{ name: {ox}2, atom_type: OOC }}
    - {{ name: {ox}3, atom_type: OOC }}
    add_atom_aliases: []
    modify_atoms: []
    add_connections: []
    add_bonds:
    - [ <O1>, {atom} ]
    - [ {atom}, {ox}1 ]
    - [ {atom}, {ox}2 ]
    - [ {atom}, {ox}3 ]
    icoors:
    - {{ name: {atom}, source: <H1>, phi:   80.0 deg, theta: 60.0 deg, d: 1.2, parent: <O1>, grand_parent: <C1>, great_grand_parent: <*1> }}
    - {{ name: {ox}1, source: <O1>, phi: -180.0 deg, theta: 60.0 deg, d: 1.2, parent: {atom}, grand_parent: <O1>, great_grand_parent: <*1> }}
    - {{ name: {ox}2, source: <O1>, phi: -180.0 deg, theta: 60.0 deg, d: 1.2, parent: {atom}, grand_parent: <O1>, great_grand_parent: <C1> }}
    - {{ name: {ox}3, source: <O1>, phi: -180.0 deg, theta: 60.0 deg, d: 1.2, parent: {atom}, grand_parent: <O1>, great_grand_parent: <C1> }}
"""


def pser_and_mser_patches():
    """Two throwaway hydroxyl patches for the block-type candidate tests."""
    return _hydroxyl_patch("PhosphatePatch", "phospho", "P", "OP") + _hydroxyl_patch(
        "MosphatePatch", "mospho", "M", "OM"
    )


def test_annotate_pbt_w_canonical_res_order_and_caching(
    fresh_default_restype_set, torch_device
):
    pbt = PackedBlockTypes.from_restype_list(
        chem_db=fresh_default_restype_set.chem_db,
        restype_set=fresh_default_restype_set,
        active_block_types=fresh_default_restype_set.residue_types,
        device=torch_device,
    )
    co = CanonicalOrdering.from_chemdb(fresh_default_restype_set.chem_db)
    _annotate_packed_block_types_w_canonical_res_order(co, pbt)
    ann1 = pbt.canonical_ordering_annotation
    assert isinstance(ann1, CanonicalOrderingAnnotation)
    _annotate_packed_block_types_w_canonical_res_order(co, pbt)
    assert pbt.canonical_ordering_annotation is ann1


def test_assign_block_types(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    block_types, _ = _assign(co, pbt, cf)
    numpy.testing.assert_equal(block_types.cpu().numpy(), _ubiquitin_indices(pbt)[None])


def test_assign_block_types_w_exotic_termini_options(
    default_database, ubq_pdb, torch_device
):
    floro_nterm_patch = """
  - name:  AminoFloroTerminus
    display_name: floro_nterm
    pattern: '[*][*][NH][{down}]'
    remove_atoms:
    - <{down}>
    - <H1>
    add_atoms:
    - { name: F1  ,  atom_type: S }
    - { name: F2  ,  atom_type: S }
    - { name: F3  ,  atom_type: S }
    add_atom_aliases:
    - { name: F1  ,  alt_name: 1F }
    - { name: F2  ,  alt_name: 2F }
    - { name: F3  ,  alt_name: 3F }
    modify_atoms:
    - { name: <N1> ,  atom_type: Nlys }
    add_connections: []
    add_bonds:
    - [  <N1>,    F1   ]
    - [  <N1>,    F2   ]
    - [  <N1>,    F3   ]
    icoors:
    - { name:   F1, source: <H1>, phi: 180.0 deg, theta: 70.5 deg, d: 1.35, parent:  <N1>, grand_parent: <*2>, great_grand_parent: <*1> }
    - { name:   F2, source: <H1>, phi: 120.0 deg, theta: 70.5 deg, d: 1.35, parent:  <N1>, grand_parent: <*2>, great_grand_parent: F1 }
    - { name:   F3, source: <H1>, phi: 120.0 deg, theta: 70.5 deg, d: 1.35, parent:  <N1>, grand_parent: <*2>, great_grand_parent: F2 }
"""
    chem_db = default_database.chemical
    unpatched_res = [res for res in chem_db.residues if res.name == res.base_name]
    ext_chemical_db = ChemicalDatabase(
        element_types=chem_db.element_types,
        atom_types=chem_db.atom_types,
        residues=unpatched_res,
        variants=chem_db.variants,
    )
    co, pbt, _ = co_and_pbt_from_new_variants(
        ext_chemical_db, floro_nterm_patch, torch_device
    )
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    block_types, _ = _assign(co, pbt, cf)
    numpy.testing.assert_equal(block_types.cpu().numpy(), _ubiquitin_indices(pbt)[None])


def test_assign_block_types_jagged_poses(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device, residue_end=6)

    def ragged(values, fill):
        array = values.repeat(2, *([1] * (values.ndim - 1)))
        array[0, 4:] = fill
        return array

    labels = numpy.repeat(cf.chain_labels, 2, axis=0)
    labels[0, 4:] = ""
    batch = evolve(
        cf,
        chain_id=ragged(cf.chain_id, -1),
        res_types=ragged(cf.res_types, -1),
        coords=ragged(cf.coords, numpy.nan),
        chain_labels=labels,
    )
    block_types, _ = _assign(co, pbt, batch)
    expected = numpy.full((2, 6), -1, dtype=numpy.int64)
    expected[0, :4] = _ubiquitin_indices(pbt, 4)
    expected[1] = _ubiquitin_indices(pbt, 6)
    numpy.testing.assert_equal(block_types.cpu().numpy(), expected)


def test_assign_block_types_with_gaps(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device, residue_end=10)

    def add_gap(x, fill):
        if isinstance(x, numpy.ndarray):
            return numpy.insert(x, [5, 5], fill, axis=1)
        gap = x.new_full((1, 2, *x.shape[2:]), fill)
        return torch.cat((x[:, :5], gap, x[:, 5:]), dim=1)

    cf = evolve(
        cf,
        chain_id=add_gap(cf.chain_id, 0),
        res_types=add_gap(cf.res_types, -1),
        coords=add_gap(cf.coords, float("nan")),
        chain_labels=add_gap(cf.chain_labels, ""),
    )
    _, inter_residue_connections64 = _assign(co, pbt, cf)
    inter_res_conn_gold = numpy.full((1, 12, pbt.max_n_conn, 2), -1, dtype=numpy.int64)
    for i in range(9):
        up = 0 if i == 0 else 1
        inter_res_conn_gold[0, i, up] = [i + 1, 0]
        inter_res_conn_gold[0, i + 1, 0] = [i, up]
    numpy.testing.assert_equal(
        inter_res_conn_gold, inter_residue_connections64.cpu().numpy()
    )


def test_assign_block_types_with_same_chain_cterm_vrt(ubq_pdb, torch_device):
    """Non-virtual C-term residue remains cterm when followed by a same-chain VRT."""
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device, residue_end=10)

    vrt_co_ind = co.restype_io_equiv_classes.index("VRT")
    vrt_coords = cf.coords.new_full((1, 1, cf.coords.shape[2], 3), numpy.nan)
    origin = torch.tensor(
        (26.849, 29.656, 6.217), dtype=torch.float32, device=torch_device
    )
    vrt_coords[0, 0, :3] = origin + torch.tensor(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=torch.float32,
        device=torch_device,
    )
    cf = evolve(
        cf,
        coords=torch.cat((cf.coords, vrt_coords), dim=1),
        chain_id=torch.cat((cf.chain_id, cf.chain_id[:, -1:]), dim=1),
        res_types=torch.cat(
            (cf.res_types, cf.res_types.new_full((1, 1), vrt_co_ind)), dim=1
        ),
        chain_labels=numpy.concatenate(
            (cf.chain_labels, cf.chain_labels[:, -1:]), axis=1
        ),
    )
    block_types, _ = _assign(co, pbt, cf)
    assert pbt.active_block_types[block_types[0, -2]].name.partition(":")[2] == "cterm"


def test_assign_block_types_for_pert_and_antigen(
    pertuzumab_and_nearby_erbb2_pdb_and_segments, torch_device
):
    co = _default_canonical_ordering()
    pert_and_erbb2_lines, res_not_connected = (
        pertuzumab_and_nearby_erbb2_pdb_and_segments
    )
    pbt = _default_packed_block_types(torch_device)

    cf = _canonical_form_from_pdb(co, pert_and_erbb2_lines, torch_device)
    gaps = torch.tensor(res_not_connected, device=torch_device)
    block_types, conn = _assign(co, pbt, cf, gaps=gaps)
    block_types = block_types.cpu().numpy()
    conn = conn.cpu().numpy()

    chain1_last = 213
    chain2_last = chain1_last + 222
    nterms = {0, chain1_last + 1}
    cterms = {chain1_last, chain2_last}

    for i, bt_ind in enumerate(block_types[0, :]):
        variant = pbt.active_block_types[bt_ind].name.partition(":")[2]
        if i in nterms:
            assert variant == "nterm" and conn[0, i, 0].tolist() == [i + 1, 0]
        elif i in cterms:
            assert variant == "cterm" and conn[0, i, 0].tolist() == [i - 1, 1]
        else:
            assert variant == ""
            prev_port = 0 if (i - 1) in nterms else 1
            down = [-1, -1] if gaps[0, i, 0] else [i - 1, prev_port]
            up = [-1, -1] if gaps[0, i, 1] else [i + 1, 0]
            assert conn[0, i, 0].tolist() == down and conn[0, i, 1].tolist() == up


def test_take_block_type_atoms_from_canonical(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    coords, can_rts = cf.coords, cf.res_types
    at_is_pres = not_any_nancoord(coords)
    block_types64, _ = _assign(co, pbt, cf, present=at_is_pres)

    block_coords, missing_atoms, real_atoms, real_canonical_atom_inds, _occ, _bf = (
        _take_block_type_atoms_from_canonical(
            pbt, block_types64, coords, at_is_pres, cf.atom_occupancy, cf.atom_b_factor
        )
    )
    assert all(
        t.device == torch_device
        for t in (block_coords, missing_atoms, block_types64, real_canonical_atom_inds)
    )
    assert block_coords.shape == (1, can_rts.shape[1], pbt.max_n_atoms, 3)
    assert missing_atoms.shape == real_atoms.shape == block_coords.shape[:3]
    assert real_canonical_atom_inds.dtype == torch.int64
    assert torch.sum(torch.logical_and(missing_atoms, real_atoms)).item() == 0

    met_bt = next(x for x in pbt.active_block_types if x.name == "MET:nterm")
    atom_idx = {at.name: i for i, at in enumerate(met_bt.atoms)}
    gold = numpy.zeros((pbt.max_n_atoms, 3), dtype=numpy.float32)
    for name, xyz in (
        ("N", (27.340, 24.430, 2.614)),
        ("CA", (26.266, 25.413, 2.842)),
        ("C", (26.913, 26.639, 3.531)),
        ("O", (27.886, 26.463, 4.263)),
        ("CB", (25.112, 24.880, 3.649)),
        ("CG", (25.353, 24.860, 5.134)),
        ("SD", (23.930, 23.959, 5.904)),
        ("CE", (24.447, 23.984, 7.620)),
        ("H1", (26.961, 23.619, 2.168)),
        ("H2", (28.043, 24.834, 2.029)),
        ("H3", (27.746, 24.169, 3.490)),
        ("HA", (25.864, 25.717, 1.875)),
        ("HB2", (24.227, 25.486, 3.461)),
        ("HB3", (24.886, 23.861, 3.332)),
        ("HG2", (26.298, 24.359, 5.342)),
        ("HG3", (25.421, 25.882, 5.505)),
        ("HE1", (23.700, 23.479, 8.233)),
        ("HE2", (25.405, 23.472, 7.719)),
        ("HE3", (24.552, 25.017, 7.954)),
    ):
        gold[atom_idx[name]] = xyz
    numpy.testing.assert_equal(block_coords.cpu().numpy()[0, 0], gold)

    # Absent metadata stays absent; explicit values, including 0, are selected.
    *_, occupancy, b_factor = _take_block_type_atoms_from_canonical(
        pbt, block_types64, coords, at_is_pres
    )
    assert occupancy is None and b_factor is None

    canonical_occupancy = numpy.full(coords.shape[:3], 0.5, dtype=numpy.float32)
    canonical_occupancy[0, 0] = 0.0
    *_, occupancy, b_factor = _take_block_type_atoms_from_canonical(
        pbt, block_types64, coords, at_is_pres, canonical_occupancy
    )
    real_np = real_atoms.cpu().numpy()
    assert b_factor is None
    numpy.testing.assert_array_equal(occupancy[0, 0][real_np[0, 0]], 0.0)
    numpy.testing.assert_array_equal(occupancy[0, 1:][real_np[0, 1:]], 0.5)


def test_canonical_atom_gather_preserves_strides_and_gradients(torch_device, ubq_pdb):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device, residue_end=4)
    present = not_any_nancoord(cf.coords)
    types, _ = _assign(co, pbt, cf, present=present)
    coords = cf.coords.transpose(2, 3).contiguous().transpose(2, 3).requires_grad_()
    metadata = numpy.arange(present.numel(), dtype=numpy.float32).reshape(
        present.shape
    )[..., ::-1]
    result, _, real, atom, occ, _ = _take_block_type_atoms_from_canonical(
        pbt, types, coords, present, metadata
    )
    p, b, a = real.nonzero(as_tuple=True)
    src = (p, b, atom)
    torch.testing.assert_close(
        result[p, b, a], coords[src], rtol=0, atol=0, equal_nan=True
    )
    expected = torch.zeros_like(coords)
    expected[src] = 1
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), coords)[0], expected, rtol=0, atol=0
    )
    numpy.testing.assert_array_equal(
        occ[real.cpu().numpy()], metadata[tuple(i.cpu().numpy() for i in src)]
    )
    assert not numpy.shares_memory(occ, metadata)


def test_select_best_block_type_candidate_choosing_default_term(
    torch_device, ubq_pdb, default_unpatched_chemical_database
):
    patch = """
  - name:  FakeCarboxyTerminus
    display_name: fake_cterm
    pattern: '[*][*]C(=O)[{up}]'
    remove_atoms:
    - <{up}>
    - <O1>
    add_atoms:
    - { name: O    ,  atom_type: OOC }
    - { name: OXT  ,  atom_type: OOC }
    add_atom_aliases: []
    modify_atoms: []
    add_connections: []
    add_bonds:
    - [   <C1>,    OXT ]
    - [   <C1>,    O ]
    icoors:
    - { name:     O, source: <O1>, phi:   80.0 deg, theta: 60.0 deg, d: 1.2, parent:  <C1>, grand_parent: <*2>, great_grand_parent: <*1>}
    - { name:   OXT, source: <O1>, phi: -180.0 deg, theta: 60.0 deg, d: 1.2, parent:  <C1>, grand_parent: <*2>, great_grand_parent: O }
    """
    co, pbt, new_pucd = co_and_pbt_from_new_variants(
        default_unpatched_chemical_database, patch, torch_device
    )
    assert "fake_cterm" in [var.display_name for var in new_pucd.variants]
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    block_types, _ = _assign(co, pbt, cf)
    assert pbt.active_block_types[block_types[0, -1].item()].name == "GLY:cterm"


@pytest.fixture
def pser_mser_context(default_unpatched_chemical_database, torch_device):
    co, pbt, new_pucd = co_and_pbt_from_new_variants(
        default_unpatched_chemical_database, pser_and_mser_patches(), torch_device
    )
    varnames = {var.display_name for var in new_pucd.variants}
    bt_names = {bt.name for bt in new_pucd.residues}
    assert {"phospho", "mospho"} <= varnames
    assert {"SER:phospho", "SER:mospho", "THR:phospho", "THR:mospho"} <= bt_names
    return co, pbt


def test_select_best_block_type_candidate_w_mult_opts(
    torch_device, ubq_pdb, pser_mser_context
):
    co, pbt = pser_mser_context
    ser_map = co.restypes_atom_index_mapping["SER"]
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    at_is_pres = not_any_nancoord(cf.coords)
    at_is_pres[0, 19, ser_map["M"]] = True
    at_is_pres[0, 19, ser_map["HG"]] = False
    cf.coords[0, 19, ser_map["M"]] = 0

    block_types, _ = _assign(co, pbt, cf, present=at_is_pres)
    ubq_bt_inds = _ubiquitin_indices(pbt)[None]
    ubq_bt_inds[0, 19] = next(
        i for i, bt in enumerate(pbt.active_block_types) if bt.name == "SER:mospho"
    )
    numpy.testing.assert_equal(block_types.cpu().numpy(), ubq_bt_inds)


def test_select_best_block_type_candidate_error_impossible_combo(
    torch_device, ubq_pdb, pser_mser_context
):
    co, pbt = pser_mser_context
    ser_map = co.restypes_atom_index_mapping["SER"]
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    at_is_pres = not_any_nancoord(cf.coords)
    for atom in ("P", "M"):
        at_is_pres[0, 19, ser_map[atom]] = True
        cf.coords[0, 19, ser_map[atom]] = 0

    bt_ind = {bt.name: i for i, bt in enumerate(pbt.active_block_types)}
    expected_err_msg = f"""failed to resolve a block type from the candidates available
 Failed to resolve block type for 0 19 SER
 0 19 0 {bt_ind["SER"]} SER restype 15 equiv class SER
  atom P provided but absent from candidate SER
  atom M provided but absent from candidate SER
 Failed to resolve block type for 0 19 SER
 0 19 1 {bt_ind["SER:phospho"]} SER:phospho restype 15 equiv class SER
  atom HG provided but absent from candidate SER:phospho
  atom M provided but absent from candidate SER:phospho
  atom OP1 missing but present in candidate SER:phospho
  atom OP2 missing but present in candidate SER:phospho
  atom OP3 missing but present in candidate SER:phospho
 Failed to resolve block type for 0 19 SER
 0 19 2 {bt_ind["SER:mospho"]} SER:mospho restype 15 equiv class SER
  atom HG provided but absent from candidate SER:mospho
  atom P provided but absent from candidate SER:mospho
  atom OM1 missing but present in candidate SER:mospho
  atom OM2 missing but present in candidate SER:mospho
  atom OM3 missing but present in candidate SER:mospho
Best candidate exceeds failure threshold"""
    with pytest.raises(RuntimeError) as error:
        _assign(co, pbt, cf, present=at_is_pres)
    assert str(error.value) == expected_err_msg


def test_select_best_block_type_candidate_accept_one_extraneous(torch_device, pdb_1r21):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    cf = _canonical_form_from_pdb(co, pdb_1r21, torch_device)
    block_types, _ = _assign(co, pbt, cf)
    assert block_types.shape == cf.res_types.shape


@pytest.fixture
def methionine_input(default_database, ubq_pdb, torch_device):
    chemistry = default_database.chemical
    only_met = [res for res in chemistry.residues if res.name == "MET"]
    patched = PatchedChemicalDatabase.from_chem_db(evolve(chemistry, residues=only_met))
    co = CanonicalOrdering.from_chemdb(patched)
    cf = _canonical_form_from_pdb(co, ubq_pdb, torch_device, residue_end=1)
    return co, cf.res_types, cf.coords


def test_resolve_his_taut_no_his_in_canonical_ordering(methionine_input):
    co, types, coords = methionine_input
    present = not_any_nancoord(coords)
    variants = torch.zeros_like(types)
    states, new_variants, xyz, mask = _resolve_his_tautomerization(
        co, types, variants, coords, present
    )
    assert new_variants is variants and xyz is coords and mask is present
    numpy.testing.assert_equal(variants.cpu().numpy(), states.cpu().numpy())


def test_find_disulf_w_no_cys_in_canonical_ordering(methionine_input):
    co, types, coords = methionine_input
    found, variants = _find_disulfides(co, types, coords)
    assert found.shape == (0, 3) and found.dtype == torch.int64
    torch.testing.assert_close(torch.zeros_like(types), variants)
