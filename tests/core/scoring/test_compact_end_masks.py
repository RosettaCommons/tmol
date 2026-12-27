"""Verify both signed words of the compact torsion end mask."""

import numpy as np

from tmol_core.database.genbonded import GenBondedDatabase, GenBondedTorsionEntry
from tmol_core.scoring._genbonded_inter import COMPACT_TABLE_MAGIC, build_inter_tables


def test_compact_end_masks_preserve_bits_31_and_63():
    ends = [f"E{i}" for i in range(64)]
    hierarchy = {name: [name] for name in [*ends, "mid"]}
    hierarchy["both"] = ["both", ends[31], ends[63]]
    index = {name: i for i, name in enumerate(hierarchy)}
    database = GenBondedDatabase(
        hierarchy,
        frozenset(),
        tuple(GenBondedTorsionEntry((e, "mid", "mid", e), "~") for e in ends),
        (),
        {},
        1,
    )
    keys, *_ = build_inter_tables(database, index, lambda entry: (0.0,) * 5)
    assert keys[0, 0] == COMPACT_TABLE_MAGIC
    assert keys.dtype == np.int32
    high_bit = np.iinfo(np.int32).min
    for name, words in (
        (ends[31], [high_bit, 0]),
        (ends[63], [0, high_bit]),
        ("both", [high_bit, high_bit]),
    ):
        np.testing.assert_array_equal(keys[1 + index[name], 1:3], words)
