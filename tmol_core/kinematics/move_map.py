"""Hierarchical movement policy; native kinematics resolves chemical DOF priority.

The host map uses NumPy arrays. Framework adapters may supply array allocation
and index-type predicates while sharing all flag, shape, mask and setter rules.
"""

from typing import Any, Generic, TypeVar
from operator import attrgetter
import attrs
import numpy as np
from tmol_core.kinematics import n_movable_bond_dof_types, n_movable_jump_dof_types

ArrayT = TypeVar("ArrayT")
TensorSelection = Any


@attrs.define
class CartesianMoveMap:
    """Move map for Cartesian-space minimization.

    A lightweight wrapper around a per-atom boolean coordinate mask passed to
    ``CartesianRelaxMinimizer`` / ``fast_relax``. ``None`` means all atoms are
    free to move.
    """

    coord_mask: Any = attrs.field(default=None, kw_only=True)


MOVE_MAP_FLAGS = (
    "move_all_jumps",
    "move_all_root_jumps",
    "move_all_mc",
    "move_all_sc",
    "move_all_named_torsions",
    "non_ideal",
)
# The native API expects each flag array immediately followed by its mask.
MOVE_MAP_ARRAYS = tuple(
    name
    for field in (
        "move_jumps",
        "move_root_jumps",
        "move_mcs",
        "move_scs",
        "move_named_torsions",
        "move_jump_dof",
        "move_root_jump_dof",
        "move_mc",
        "move_sc",
        "move_named_torsion",
        "move_atom_dof",
    )
    for name in (field, field + "_mask")
)
_native_arguments = attrgetter(*(MOVE_MAP_FLAGS + MOVE_MAP_ARRAYS))


@attrs.define(slots=True, auto_attribs=True)
class MoveMap(Generic[ArrayT]):
    """Hierarchical internal-coordinate degrees of freedom for a pose stack.

    Pass a pose index to update an entire pose or a boolean mask to select
    individual entries. With separate pose and block index arrays, entries
    at the same position select one pose and block together. For example,
    ``set_move_all_mc_tors_for_blocks(0, 2)`` selects block 2 of pose 0.

    Each setter updates both a movement flag and its mask. An explicit
    ``False`` can therefore override a broader setting.
    """

    move_all_jumps: bool
    move_all_root_jumps: bool
    move_all_mc: bool
    move_all_sc: bool
    move_all_named_torsions: bool
    non_ideal: bool

    # data members on a per-residue basis; plural, representing
    # all of the torsions of a particular class for a residue
    move_jumps: ArrayT
    move_jumps_mask: ArrayT
    move_root_jumps: ArrayT
    move_root_jumps_mask: ArrayT
    move_mcs: ArrayT
    move_mcs_mask: ArrayT
    move_scs: ArrayT
    move_scs_mask: ArrayT
    move_named_torsions: ArrayT
    move_named_torsions_mask: ArrayT

    # data members on a per-torsion, per-residue basis; singular,
    # representing a single torsion of a particular class for a residue
    move_mc: ArrayT
    move_mc_mask: ArrayT
    move_sc: ArrayT
    move_sc_mask: ArrayT
    move_named_torsion: ArrayT
    move_named_torsion_mask: ArrayT

    # data members on a per-DOF basis:
    # RBx,y,z and RBdel_alpha,_beta,_gamma for jumps, and
    # phi_p, theta, d, phi_c for atoms
    move_jump_dof: ArrayT
    move_jump_dof_mask: ArrayT
    move_root_jump_dof: ArrayT
    move_root_jump_dof_mask: ArrayT
    move_atom_dof: ArrayT
    move_atom_dof_mask: ArrayT

    def set_move_all_jump_dofs_for_jump(
        self,
        pose_selection: TensorSelection,
        jump_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set all degrees of freedom for selected jumps."""
        self._set("move_jumps", value, pose_selection, jump_selection, paired=False)

    def set_move_all_jump_dofs_for_root_jump(
        self,
        pose_selection: TensorSelection,
        root_jump_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set all degrees of freedom for selected root jumps."""
        self._set(
            "move_root_jumps", value, pose_selection, root_jump_selection, paired=False
        )

    def set_move_all_mc_tors_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set all main-chain torsions for selected blocks."""
        self._set("move_mcs", value, pose_selection, block_selection)

    def set_move_all_sc_tors_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set all side-chain torsions for selected blocks."""
        self._set("move_scs", value, pose_selection, block_selection)

    def set_move_all_named_torsions_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set all named torsions for selected blocks."""
        self._set("move_named_torsions", value, pose_selection, block_selection)

    def set_move_mc_tor_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        tor_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual main-chain torsions for selected blocks."""
        self._set("move_mc", value, pose_selection, block_selection, tor_selection)

    def set_move_sc_tor_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        dof_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual side-chain torsions for selected blocks."""
        self._set("move_sc", value, pose_selection, block_selection, dof_selection)

    def set_move_named_torsion_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        tor_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual named torsions for selected blocks."""
        self._set(
            "move_named_torsion", value, pose_selection, block_selection, tor_selection
        )

    def set_move_jump_dof_for_jumps(
        self,
        pose_selection: TensorSelection,
        jump_selection: TensorSelection | None = None,
        dof_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual degrees of freedom for selected jumps."""
        self._set("move_jump_dof", value, pose_selection, jump_selection, dof_selection)

    def set_move_jump_dof_for_root_jumps(
        self,
        pose_selection: TensorSelection,
        root_jump_selection: TensorSelection | None = None,
        dof_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual degrees of freedom for selected root jumps."""
        self._set(
            "move_root_jump_dof",
            value,
            pose_selection,
            root_jump_selection,
            dof_selection,
        )

    def set_move_atom_dof_for_blocks(
        self,
        pose_selection: TensorSelection,
        block_selection: TensorSelection | None = None,
        atom_selection: TensorSelection | None = None,
        dof_selection: TensorSelection | None = None,
        value: bool = True,
    ) -> None:
        """Set individual atomic degrees of freedom, overriding broader settings.

        Pass only a pose selection or specify all four selections.
        """
        self._set(
            "move_atom_dof",
            value,
            pose_selection,
            block_selection,
            atom_selection,
            dof_selection,
            paired=False,
        )

    @property
    def n_poses(self) -> int:
        return self.move_jumps.shape[0]

    @property
    def max_n_jumps(self) -> int:
        return self.move_jumps.shape[1]

    @property
    def max_n_blocks(self) -> int:
        return self.move_mcs.shape[1]

    @property
    def max_n_named_torsions(self) -> int:
        return self.move_named_torsion.shape[2]

    @property
    def max_n_atoms_per_block(self) -> int:
        return self.move_atom_dof.shape[2]

    def __init__(
        self, n_poses, max_n_blocks, max_n_named_torsions, max_n_atoms_per_block
    ):
        self._initialize(
            n_poses,
            max_n_blocks,
            max_n_named_torsions,
            max_n_atoms_per_block,
            lambda shape: np.zeros(shape, dtype=bool),
        )

    def _initialize(
        self,
        n_poses,
        max_n_blocks,
        max_n_named_torsions,
        max_n_atoms_per_block,
        allocate,
        *,
        contiguous=False,
    ):
        self.move_all_jumps = self.move_all_root_jumps = False
        self.move_all_mc = self.move_all_sc = self.move_all_named_torsions = False
        self.non_ideal = False

        blocks = (n_poses, max_n_blocks)
        torsions = (n_poses, max_n_blocks, max_n_named_torsions)
        jumps = (n_poses, max_n_blocks, n_movable_jump_dof_types)
        atoms = (
            n_poses,
            max_n_blocks,
            max_n_atoms_per_block,
            n_movable_bond_dof_types,
        )

        if contiguous:
            pb = n_poses * max_n_blocks
            n_blocks = pb
            n_torsions = pb * max_n_named_torsions
            n_jumps = pb * n_movable_jump_dof_types
            n_atoms = pb * max_n_atoms_per_block * n_movable_bond_dof_types
            sizes = (
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_blocks,
                n_torsions,
                n_torsions,
                n_torsions,
                n_torsions,
                n_torsions,
                n_torsions,
                n_jumps,
                n_jumps,
                n_jumps,
                n_jumps,
                n_atoms,
                n_atoms,
            )
            buf = allocate((sum(sizes),))
            parts = buf.split(sizes)
            self.move_jumps = parts[0].view(blocks)
            self.move_jumps_mask = parts[1].view(blocks)
            self.move_root_jumps = parts[2].view(blocks)
            self.move_root_jumps_mask = parts[3].view(blocks)
            self.move_mcs = parts[4].view(blocks)
            self.move_mcs_mask = parts[5].view(blocks)
            self.move_scs = parts[6].view(blocks)
            self.move_scs_mask = parts[7].view(blocks)
            self.move_named_torsions = parts[8].view(blocks)
            self.move_named_torsions_mask = parts[9].view(blocks)
            self.move_mc = parts[10].view(torsions)
            self.move_mc_mask = parts[11].view(torsions)
            self.move_sc = parts[12].view(torsions)
            self.move_sc_mask = parts[13].view(torsions)
            self.move_named_torsion = parts[14].view(torsions)
            self.move_named_torsion_mask = parts[15].view(torsions)
            self.move_jump_dof = parts[16].view(jumps)
            self.move_jump_dof_mask = parts[17].view(jumps)
            self.move_root_jump_dof = parts[18].view(jumps)
            self.move_root_jump_dof_mask = parts[19].view(jumps)
            self.move_atom_dof = parts[20].view(atoms)
            self.move_atom_dof_mask = parts[21].view(atoms)
            return

        def pair(shape):
            return allocate(shape), allocate(shape)

        self.move_jumps, self.move_jumps_mask = pair(blocks)
        self.move_root_jumps, self.move_root_jumps_mask = pair(blocks)
        self.move_mcs, self.move_mcs_mask = pair(blocks)
        self.move_scs, self.move_scs_mask = pair(blocks)
        self.move_named_torsions, self.move_named_torsions_mask = pair(blocks)
        self.move_mc, self.move_mc_mask = pair(torsions)
        self.move_sc, self.move_sc_mask = pair(torsions)
        self.move_named_torsion, self.move_named_torsion_mask = pair(torsions)
        self.move_jump_dof, self.move_jump_dof_mask = pair(jumps)
        self.move_root_jump_dof, self.move_root_jump_dof_mask = pair(jumps)
        self.move_atom_dof, self.move_atom_dof_mask = pair(atoms)

    @property
    def native_arguments(self):
        """Flags and masks in the canonical native minimizer-map ABI order."""
        return _native_arguments(self)

    @staticmethod
    def _is_boolean_selection(value):
        return isinstance(value, np.ndarray) and value.dtype == np.bool_

    @staticmethod
    def _is_integer_selection(value):
        return isinstance(value, np.ndarray) and value.dtype == np.int64

    def _set(self, field, value, pose, block, *dofs, paired=True):
        """Apply one index to both arrays, preserving paired index validation."""
        values = getattr(self, field)
        if block is None:
            assert not dofs or all(d is None for d in dofs)
            if paired and self._is_boolean_selection(pose) and pose.ndim == values.ndim:
                assert pose.shape == values.shape
            index = pose
        else:
            index = (pose, block, *dofs)
            if paired:
                assert not dofs or dofs[0] is not None
                shapes = {s.shape for s in index if self._is_integer_selection(s)}
                assert len(shapes) <= 1
        values[index] = value
        getattr(self, field + "_mask")[index] = True
