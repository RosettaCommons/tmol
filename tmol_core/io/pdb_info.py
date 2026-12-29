from typing import Optional

import copy
import attr
import numpy
from numpy.typing import ArrayLike

DEFAULT_ATOM_OCCUPANCY = 1.0
# fpd: B factors of 0 are badly behaved in crystal refinement/MR/etc., 30 is a very reasonable "average"
DEFAULT_ATOM_B_FACTOR = 30.0


@attr.s(auto_attribs=True)
class PDBInfo:
    """Per-pose residue and atom metadata preserved from input structures for output."""

    residue_labels: numpy.ndarray
    residue_insertion_codes: numpy.ndarray
    chain_labels: numpy.ndarray
    atom_occupancy: numpy.ndarray
    atom_b_factor: numpy.ndarray
    # per residue: where a metal split out of a component sat, else None
    metal_origins: Optional[numpy.ndarray] = attr.ib(default=None, kw_only=True)
    # per residue: the input's RESIDUE_ANNOTATIONS as one structured array
    residue_annotations: Optional[numpy.ndarray] = attr.ib(default=None, kw_only=True)

    def split(self, index: int) -> "PDBInfo":
        """Split out a single pose's worth of PDBInfo from a batch."""
        return self.sliced(index, index + 1)

    def sliced(self, start: int | None, stop: int | None) -> "PDBInfo":
        """A copy of poses ``start:stop``; absent optional fields stay None."""
        return type(self)(
            **{
                k: None if v is None else v[start:stop].copy()
                for k, v in attr.asdict(self, recurse=False).items()
            }
        )

    def take(self, indices: ArrayLike) -> "PDBInfo":
        """Copy selected poses, including optional structured annotations."""
        idx = numpy.asarray(indices, dtype=numpy.int64)
        if idx.ndim != 1:
            raise IndexError("pose selection must be one dimensional")
        out = {}
        for k, v in attr.asdict(self, recurse=False).items():
            if v is None:
                out[k] = None
            elif isinstance(v, numpy.ndarray):
                out[k] = copy.deepcopy(v[idx])
            else:
                out[k] = [copy.deepcopy(v[i]) for i in idx]
        return type(self)(**out)

    def select_poses_from(
        self,
        candidate: "PDBInfo | None",
        better_mask: ArrayLike,
        *,
        atom_width: int | None = None,
    ) -> "PDBInfo":
        """Merge poses where ``better_mask`` is true, zero-padding ragged 2D fields."""
        if candidate is None:
            raise ValueError("FastRelax candidate has lost pose metadata")
        rows = numpy.flatnonzero(numpy.asarray(better_mask, dtype=bool))
        merged = copy.deepcopy(self)
        for name in attr.fields_dict(type(self)):
            left, right = getattr(merged, name), getattr(candidate, name)
            if (left is None) != (right is None):
                raise ValueError("FastRelax candidates have incompatible pose metadata")
            if left is None:
                continue
            if isinstance(left, numpy.ndarray) and left.ndim == 2:
                width = max(left.shape[1], right.shape[1])
                if atom_width and name in ("atom_occupancy", "atom_b_factor"):
                    width = max(width, atom_width)
                if left.shape[1] != width:
                    left = numpy.pad(left, ((0, 0), (0, width - left.shape[1])))
                    setattr(merged, name, left)
                if right.shape[1] != width:
                    right = numpy.pad(right, ((0, 0), (0, width - right.shape[1])))
            if (
                len(rows)
                and isinstance(left, numpy.ndarray)
                and isinstance(right, numpy.ndarray)
                and left.dtype != right.dtype
            ):
                lk, rk = left.dtype.kind, right.dtype.kind
                if lk in {"U", "S", "O"} and rk in {"U", "S", "O"}:
                    left = left.astype(numpy.result_type(left.dtype, right.dtype))
                    setattr(merged, name, left)
                elif (
                    lk in {"i", "u"} and rk in {"i", "u"} and (sel := right[rows]).size
                ):
                    info = numpy.iinfo(left.dtype)
                    lo, hi = int(sel.min()), int(sel.max())
                    if lo < info.min or hi > info.max:
                        raise OverflowError(
                            f"PDBInfo.{name} values in [{lo}, {hi}] cannot fit in {left.dtype}"
                        )
            for row in rows:
                left[row] = copy.deepcopy(right[row])
        return merged
