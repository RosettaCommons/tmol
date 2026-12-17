"""Synthetic CartBonded inputs shared by scoring and parameter file checks."""

from tmol_core.database.cartbonded import AngleGroup, ConnectionCartRes, LengthGroup


def peptide_record(pose):
    bts = [
        pose.packed_block_types.active_block_types[t]
        for t in pose.block_type_ind[0].tolist()
    ]
    assert len(bts) == 2 and bts[1].base_name != "PRO"
    return ConnectionCartRes(
        block_type1=bts[0].name,
        connection1="up",
        block_type2=bts[1].name,
        connection2="down",
        length_parameters=(LengthGroup("C", "+N", x0=1.43, K=317.0),),
        angle_parameters=(
            AngleGroup("CA", "C", "+N", x0=1.8, K=83.0),
            AngleGroup("O", "C", "+N", x0=1.9, K=91.0),
            AngleGroup("C", "+N", "+CA", x0=2.0, K=107.0),
            AngleGroup("C", "+N", "+H", x0=2.1, K=113.0),
        ),
        provenance="Synthetic harmonic constants for numerical validation; not a fitted force field",
    )
