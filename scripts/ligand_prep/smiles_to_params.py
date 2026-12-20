#!/usr/bin/env python
"""Prepare a ligand from a SMILES string and write its parameters to <out_prefix>.tmol."""

import argparse

from tmol.ligand import (
    nonstandard_residue_info_from_smiles_via_mol2,
    prepare_single_ligand,
    write_params_file,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("smiles", help="input SMILES string")
    ap.add_argument("out_prefix", help="output path prefix (.tmol appended)")
    ap.add_argument("--res-name", default="L_1", help="residue name (default L_1)")
    ap.add_argument(
        "--ph", type=float, default=7.4, help="protonation pH (default 7.4)"
    )
    ap.add_argument(
        "--no-protonate",
        action="store_true",
        help="treat the SMILES as already protonated (skip Dimorphite)",
    )
    ap.add_argument(
        "--heavy-chi-samples",
        action="store_true",
        help="emit heavy-atom chi samples for a conjugated attachment",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for conformer generation, for a reproducible .tmol",
    )
    args = ap.parse_args()

    info = nonstandard_residue_info_from_smiles_via_mol2(
        args.smiles,
        res_name=args.res_name,
        ph=args.ph,
        protonate=not args.no_protonate,
        seed=args.seed,
    )
    prep = prepare_single_ligand(
        info, generate_heavy_chi_samples=args.heavy_chi_samples
    )
    tmol_path = f"{args.out_prefix}.tmol"
    write_params_file(prep, tmol_path)
    print(f"wrote {tmol_path}  ({len(prep.residue_type.atoms)} atoms)")


if __name__ == "__main__":
    main()
