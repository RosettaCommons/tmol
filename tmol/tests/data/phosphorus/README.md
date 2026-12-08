# OMol phosphorane regression fixture

`phosphorane-0594f821.json` is the unchanged 38-atom fixture from
[AtomWorks issue #105](https://github.com/RosettaCommons/atomworks/issues/105),
vendored from public AtomWorks commit `2bbd51b42c6ca27be1f2d83dd8ed7fb15f4f0e5c`,
`reproductions/omol-hydrogen-geometry/`.

It retains component A:1 of locally prepared OMol CIF `0594f821.cif`; four
disconnected solvent components were omitted. Original source LMDB ID:
`27347822`. Source path:
`omol/electrolytes/solvated_090624/phosphorane_mol1884_solv5_0_1/step4/orca.tar.zst`.
Coordinates, atom names, and bonds are unchanged; formal charges come from the
interaction-annotated prepared CIF. These derived annotations are not an
authoritative quantum-chemical bond-order assignment. The explicit P-H,
phosphorane source identity, and near trigonal-bipyramidal geometry support
this fixture's declared state.

Data: [Open Molecules 2025](https://huggingface.co/facebook/OMol25),
[documentation and CC BY 4.0 license](https://facebookresearch.github.io/fairchem/omol25/),
Levine et al., [The Open Molecules 2025 (OMol25) Dataset, Evaluations, and Models](https://arxiv.org/abs/2505.08762).
