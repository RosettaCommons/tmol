"""Fixed CIF inputs and expected beta2016 energies for ligand and grid tests."""

import io

import numpy as np

from tests.data import data_path, read_text

PLI_DATA_DIR = data_path("protein_ligand_test")
LIGAND_RES_NAME = "LG1"

# Weighted block-pair ddG (beta2016, minimize=False, pack=False, optimize_hydrogens=False)
# captured on CPU from fixture CIF + fixture .tmol params.
GOLDEN_DDG: dict[str, float] = {
    "ace": -20.483595,
    "ache": -33.298431,
    "ada": 12.211016,
    "ampc": -16.475182,
    "ar": -30.130075,
    "cdk2": -21.332310,
    "cox1": -28.610884,
    "egfr": -13.663261,
    "er_agonist": -21.690508,
    "er_antagonist": -39.624435,
    "fgfr1": -25.388765,
    "fxa": -29.370358,
    "gr": -30.73596,
    "hivrt": -33.640625,
    "hmga": -6.864939,
    "hsp90": -31.734354,
    "mr": -24.439659,
    "na": -17.817350,
    "p38": -32.038181,
    "parp": -14.593683,
    "pde5": -40.546951,
    "pdgfrb": 37.943211,
    "pr": -36.805813,
    "rxr": -51.300358,
    "src": -33.015259,
    "tk": -29.913303,
    "vegfr2": 48.350834,
}


# Rows from the rendered beta2016 block-pair scoring module, in order.
TERM_ORDER = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "cart_lengths",
    "cart_angles",
    "cart_torsions",
    "cart_impropers",
    "cart_hxltorsions",
    "disulfide",
    "rama",
    "omega",
    "dunbrack_rot",
    "dunbrack_rotdev",
    "dunbrack_semirot",
    "lk_ball_iso",
    "lk_ball",
    "lk_bridge",
    "lk_bridge_uncpl",
    "ref",
    "gen_torsions",
    "na_torsion",
    "na_torsion_well",
    "metal_coordination",
)


# Weighted per-term energies captured on CPU with float64 scoring arithmetic.
def _row(**scores):
    """Expand named nonzero scores in the pinned channel order."""
    assert scores.keys() <= set(TERM_ORDER)
    return tuple(scores.get(term, 0.0) for term in TERM_ORDER)


GOLDEN_PER_TERM = {
    "cdk2": {
        "interface": _row(
            fa_ljatr=-25.57994719793408,
            fa_ljrep=7.733001951002542,
            fa_lk=3.204408370084265,
            fa_elec=-3.6748593118669985,
            hbond=-2.646444475872238,
            lk_ball_iso=-5.360572185831259,
            lk_ball=4.992669350254961,
        ),
        "ligand_intra": _row(
            fa_ljatr=-6.4435003413029825,
            fa_ljrep=13.234962611206427,
            fa_lk=2.1708860276980757,
            fa_elec=-1.7914790534516132,
            cart_lengths=6.275798793639213e-05,
            cart_angles=2.0794549302364826e-05,
            lk_ball_iso=-0.15434299374764607,
            lk_ball=0.13450682189184834,
            gen_torsions=0.7656795017136948,
        ),
    },
    "ache": {
        "interface": _row(
            fa_ljatr=-34.71272320594154,
            fa_ljrep=6.127934525283625,
            fa_lk=-0.7255291909495671,
            fa_elec=-3.1800032082265517,
            lk_ball_iso=-4.0577942028133895,
            lk_ball=3.472953157090236,
            lk_bridge=-0.02213571075719007,
            lk_bridge_uncpl=-0.20064770774122723,
        ),
        "ligand_intra": _row(
            fa_ljatr=-14.74182473058658,
            fa_ljrep=33.756858919475775,
            fa_lk=0.2100107591446559,
            fa_elec=0.6081140335169357,
            cart_lengths=0.00020562074249141376,
            cart_angles=0.00010317600530060272,
            lk_ball_iso=-0.1813238439813437,
            gen_torsions=4.358392383498964,
        ),
    },
    "hsp90": {
        "interface": _row(
            fa_ljatr=-33.92566997149779,
            fa_ljrep=8.415776455177602,
            fa_lk=-1.070959167383983,
            fa_elec=-2.090682803371836,
            hbond=-1.179686365963039,
            lk_ball_iso=-4.234987867412792,
            lk_ball=2.7718565021746198,
            lk_bridge=-0.042205038438266285,
            lk_bridge_uncpl=-0.393361626636389,
        ),
        "ligand_intra": _row(
            fa_ljatr=-14.527495577736872,
            fa_ljrep=24.47271604443152,
            fa_lk=-0.4812491259090431,
            fa_elec=-0.05348168964646799,
            cart_lengths=0.00011762119922817827,
            cart_angles=8.899044999426378e-05,
            lk_ball_iso=-0.11235190936931966,
            lk_ball=0.002981632255762639,
            gen_torsions=13.325183425556181,
        ),
    },
    "egfr": {
        "interface": _row(
            fa_ljatr=-32.904613763466344,
            fa_ljrep=16.749796718400624,
            fa_lk=6.637264207033996,
            fa_elec=-2.0683949386254534,
            hbond=-2.132347675868545,
            lk_ball_iso=-6.561520471882825,
            lk_ball=6.618740447771341,
        ),
        "ligand_intra": _row(
            fa_ljatr=-13.091177588657885,
            fa_ljrep=53.23623571644305,
            fa_lk=0.9396294391204676,
            fa_elec=-3.367657474793671,
            cart_lengths=0.0001584601780466463,
            cart_angles=9.18208842524211e-05,
            lk_ball_iso=-0.1689152117109205,
            lk_ball=0.08164037741952326,
            gen_torsions=10.114642474383821,
        ),
    },
    "fxa": {
        "interface": _row(
            fa_ljatr=-38.84036186155282,
            fa_ljrep=4.070367802274902,
            fa_lk=15.671959640568954,
            fa_elec=-5.674336697721668,
            hbond=-1.3564967225867783,
            lk_ball_iso=-10.44107654252881,
            lk_ball=7.4289054334822335,
            lk_bridge=-0.02035189328532385,
            lk_bridge_uncpl=-0.2089615310035006,
        ),
        "ligand_intra": _row(
            fa_ljatr=-14.335343165857466,
            fa_ljrep=18.83626961686039,
            fa_lk=4.363591765578374,
            fa_elec=-3.4267800632614978,
            cart_lengths=3.627618589199711e-08,
            cart_angles=3.465875313738949e-08,
            lk_ball_iso=-0.3241640663003018,
            lk_bridge=-0.0017854937111996842,
            lk_bridge_uncpl=-0.009985818515823428,
            gen_torsions=9.634915000414983,
        ),
    },
}


def _load_complex_cif(target: str):
    import biotite.structure as struc
    from biotite.structure.io.pdbx import CIFFile, get_structure
    from tmol_core.io.atomworks_reader import _mark_inferred_polymer_bonds

    cif_path = PLI_DATA_DIR / f"{target}.tmol.nomin.cif.zst"
    file = CIFFile.read(io.StringIO(read_text(cif_path)))
    # These exports contain coordinates only: every bond is loader-inferred.
    assert set(file.block) == {"atom_site"}
    structure = get_structure(file, model=1, include_bonds=True)
    if isinstance(structure, struc.AtomArrayStack):
        structure = structure[0]
    # These exported fixtures reuse blank chain labels when residue numbering
    # restarts. Biotite's inferred peptide bonds must respect those chain breaks.
    starts = struc.get_chain_starts(structure, add_exclusive_stop=True)
    chain = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    # Make this legacy export's inferred segments explicit for the AtomArray
    # input contract; residue-number decreases alone no longer define a chain.
    structure.chain_id = chain.astype(str)
    for first, second, _ in structure.bonds.as_array():
        if chain[first] != chain[second] and {
            structure.atom_name[first],
            structure.atom_name[second],
        } == {"C", "N"}:
            structure.bonds.remove_bond(int(first), int(second))
    _mark_inferred_polymer_bonds(structure, set())
    return structure


def load_complex(api, target, device):
    """Use the saved ligand parameters with the matching aligned coordinates."""
    pose, context = api.pose_stack_from_atom_array(
        _load_complex_cif(target),
        device=device,
        prepare_ligands=True,
        ligand_params_files=[str(PLI_DATA_DIR / f"{target}.xtal-lig.mmff94.tmol")],
        optimize_hydrogens=False,
        param_db=api.ParameterDatabase.get_default(),
        return_context=True,
    )
    return pose, context.parameter_database
