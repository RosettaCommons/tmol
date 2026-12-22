"""Preserve connections, charges and geometry across residue boundaries."""

from functools import cache

import biotite.structure as struc
import numpy as np
import pytest

from tests.core.ligand.covalent import AMINO_ACIDS, FIXTURES, attachments, structure
from tests.data import data_path
from tmol_core.chemical.default import default_canonical_ordering
from tmol_core.io import atom_array_from_file
from tmol_core.ligand._conjugation_patches import _hydrogens_on
from tmol_core.runtime import to_numpy

_CONFORMER_SEED = 20260909
# Protein anchor, attachment atom and number of retained hydrogens.
ANCHORS = {
    "nglycan_tree_1ax2": ("ASN", "ND2", 1),
    "oglycan_sia_1g1s": ("THR", "OG1", 0),
    "lys_biotin_1bdo": ("LYS", "NZ", 1),
}


@pytest.fixture(scope="module")
def prepared():
    @cache
    def load(api, stem):
        return api.ligand.prepare_ligands(
            structure(stem),
            param_db=api.ParameterDatabase.get_default(),
            seed=_CONFORMER_SEED,
        )

    return load


@pytest.fixture(params=sorted(FIXTURES))
def stem(request):
    return FIXTURES[request.param]


@pytest.fixture
def database(api, prepared, stem):
    return prepared(api, stem)[0]


def test_covalent_components_prepare(stem, database):
    """Every attached component gets a residue type of its own."""
    built = {r.name.partition(":")[0] for r in database.chemical.residues}
    assert attachments(stem).keys() <= built


def test_free_oligosaccharide_still_prepares(api, prepared):
    """1AX2's unattached NDG-GAL must still work as a plain ligand."""
    database, _ = prepared(api, "nglycan_tree_1ax2")
    built = {r.name.partition(":")[0] for r in database.chemical.residues}
    assert {"NDG", "GAL"} <= built


def assert_canonical_bonds_match_source(backend, atom_array, ordering):
    form = backend.canonical_form(atom_array, canonical_ordering=ordering)
    labels = form.get("res_labels", form.get("res_num"))
    residue = struc.get_residue_positions(atom_array, range(len(atom_array)))

    def source_atom(index):
        return (
            str(atom_array.chain_id[index]),
            str(atom_array.res_id[index]),
            str(atom_array.ins_code[index]),
            str(atom_array.res_name[index]),
            str(atom_array.atom_name[index]),
        )

    expected = {
        frozenset((source_atom(a), source_atom(b)))
        for a, b, _ in atom_array.bonds.as_array()
        if residue[a] != residue[b]
    }

    def canonical_atom(res, atom):
        name = ordering.restype_io_equiv_classes[int(form["res_types"][0, res])]
        atom_name = ordering.restypes_ordered_atom_names[name][atom]
        return (
            str(form["chain_labels"][0, res]),
            str(labels[0, res]),
            str(form["res_ins_codes"][0, res]),
            name,
            atom_name,
        )

    actual = {
        frozenset((canonical_atom(a, ai), canonical_atom(b, bi)))
        for _, a, ai, b, bi in form["covalent_bonds"].tolist()
    }
    for _, a, b in form["disulfides"].tolist():
        sg = ordering.cys_inds.sg_atom_for_co_cys
        actual.add(frozenset((canonical_atom(a, sg), canonical_atom(b, sg))))
    assert expected
    assert actual == expected


@pytest.mark.parametrize("stem", ["cyclic_peptide_1jbl", "1UBQ"])
def test_backbone_and_disulfide_bonds_preserve_the_complete_source_graph(stem, backend):
    """Preserve every declared edge, including 1JBL's nonsequential backbone."""
    atom_array = atom_array_from_file(data_path("cif", stem + ".cif"))
    assert_canonical_bonds_match_source(
        backend, atom_array, default_canonical_ordering()
    )


def test_attachment_bonds_reach_canonical_form(backend, api, prepared, stem):
    _, ordering = prepared(api, stem)
    assert_canonical_bonds_match_source(backend, structure(stem), ordering)


def conjugated_names(chemdb):
    return {residue.name for residue in chemdb.residues if ":conj_" in residue.name}


def test_every_attachment_site_becomes_a_connection(stem, database):
    """Each component gains a connection at each atom it is attached through."""
    names = conjugated_names(database.chemical)
    for component, atoms in attachments(stem).items():
        for atom in atoms:
            assert any(
                name.split(":")[0] == component
                and f"conj_{atom}" in name.split(":")[1:]
                for name in names
            ), (component, atom)


def test_canonical_partner_gains_its_own_connection(stem, database):
    """Check the exact attachment patch on the protein anchor."""
    names = conjugated_names(database.chemical)
    canonical = {n.split(":")[0] for n in names} & AMINO_ACIDS
    residue, atom, _ = ANCHORS[stem]
    assert canonical == {residue}
    assert f"{residue}:conj_{atom}" in names


def test_attachment_matrix_h_geometry_score_and_gradient(stem, api, backend, device):
    pose, context = api.pose_stack_from_atom_array(
        structure(stem),
        device=device,
        prepare_ligands=True,
        ligand_seed=_CONFORMER_SEED,
        optimize_hydrogens=False,
        return_context=True,
    )
    residue, site, expected_h = ANCHORS[stem]
    types = pose.packed_block_types.active_block_types
    block_type = next(
        types[i]
        for i in sorted(set(pose.block_type_ind.flatten().tolist()))
        if i >= 0
        and types[i].base_name == residue
        and any(c.name == f"conj_{site}" for c in types[i].connections)
    )
    hydrogens = _hydrogens_on(block_type, site, context.parameter_database.chemical)
    assert len(hydrogens) == expected_h

    ideal = block_type.ideal_coords[block_type.at_to_icoor_ind]
    for hydrogen in hydrogens:
        h_index = block_type.atom_to_idx[hydrogen]
        parent_index = block_type.atom_to_idx[site]
        assert any(
            {first, second} == {hydrogen, site}
            for first, second, *_ in block_type.bonds
        )
        assert (
            0.85
            < float(((ideal[h_index] - ideal[parent_index]) ** 2).sum() ** 0.5)
            < 1.15
        )

    score = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    scorer = score.render_whole_pose_scoring_module(pose)
    values, grad = backend.scorer_value_and_grad(scorer.unweighted_scores, pose.coords)
    real = grad[to_numpy(pose.real_atoms)]
    assert np.isfinite(values).all()
    assert np.isfinite(real).all() and np.count_nonzero(real) > 0


def test_a_component_gets_one_variant_per_combination_of_sites(stem, database):
    names = {r.name for r in database.chemical.residues}
    for component, atoms in attachments(stem).items():
        forms = [name for name in names if name.partition(":")[0] == component]
        assert len(forms) == 2 ** len(atoms), (component, atoms, sorted(forms))


def test_conjugation_conserves_charge(stem, database, api, backend):
    """An attachment takes the charge of the hydrogen it displaces."""
    types = api.chemical.ResidueTypeSet.from_database(database.chemical)
    lookup = backend.charge_lookup(database.scoring.elec)
    by_name = {block.name: block for block in types.residue_types}
    residue, atom, _ = ANCHORS[stem]
    assert residue in by_name and f"{residue}:conj_{atom}" in by_name
    for variants in ([], ["nterm"], ["cterm"], ["cterm", "nterm"]):
        base = ":".join([residue, *variants])
        conjugated = f"{base}:conj_{atom}"
        if base in by_name and conjugated in by_name:
            net = [float(lookup(by_name[n]).sum()) for n in (base, conjugated)]
            assert net[0] == pytest.approx(net[1], abs=1e-4), (base, net)


def test_retyping_leaves_the_unconjugated_residue_alone(prepared, api):
    """The attachment atom is retyped only in the conjugated form."""
    database, _ = prepared(api, "nglycan_tree_1ax2")
    by_name = {residue.name: residue for residue in database.chemical.residues}

    def atom_type(name, atom):
        return next(a.atom_type for a in by_name[name].atoms if a.name == atom)

    assert atom_type("ASN", "ND2") == "NH2O"
    assert atom_type("ASN:conj_ND2", "ND2") == "Nglyc"
    attachment = next(a for a in by_name["ASN:conj_ND2"].atoms if a.name == "ND2")
    assert attachment.genbonded_type == "Nad"
