"""Export the checked-in 1UBQ energy tables without either ML framework."""

import argparse
from pathlib import Path
import struct

import numpy as np

from tests.data import ubiquitin_interaction_graph, ubiquitin_pair_entries


def prepare(path):
    one, two = ubiquitin_interaction_graph()
    singles = [one[str(i + 1)] for i in range(len(one))]
    counts = np.asarray(list(map(len, singles)), dtype="<i4")
    offsets = np.cumsum(counts, dtype=np.int32) - counts
    indices, values = ubiquitin_pair_entries(two, [offsets])
    # Diagonal entries encode one-body energies. Include each pair only once.
    order = np.arange(counts.sum(), dtype=np.int32)
    pairs = np.concatenate(((order, order), indices[1:]), axis=1)
    energies = np.concatenate((*singles, values))
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sii", b"TMOLIG01", counts.size, energies.size))
        counts.tofile(stream)
        pairs.astype("<i4", copy=False).tofile(stream)
        energies.astype("<f4").tofile(stream)
    print(f"{counts.size} residues, {order.size} rotamers, {values.size} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
