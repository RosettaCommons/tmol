"""Reference energies resolved from one shared chemistry record and weight map."""

import numpy as np

from tmol_core.chemical import _l_base_name
from tmol_core.scoring.channels import ResidueValue


def reference_weight(block_type, weights):
    """Prefer an explicit residue weight, then its mirrored L residue, then zero."""
    value = weights.get(block_type.base_name)
    return weights.get(_l_base_name(block_type), 0.0) if value is None else value


def reference_energies(block_type_indices, values):
    """Prepare constant block and pose energies from host topology and weights.

    ``values`` contains one floating weight per packed type; negative indices
    denote padding. Accumulate stored weights in float64 before rounding once
    to their original dtype, so frontend/device float32 reduction trees do not
    change a pose's reference energy. Coordinate derivatives remain zero.
    """
    indices = np.asarray(block_type_indices)
    values = np.asarray(values)
    per_block = np.zeros(indices.shape, dtype=values.dtype)
    real = indices >= 0
    per_block[real] = values[indices[real]]
    per_pose = per_block.sum(axis=1, dtype=np.float64).astype(values.dtype)
    return per_block, per_pose


class _Override:
    """Identity token for a mutable weight mapping."""


class ReferenceEnergy(ResidueValue):
    """One coordinate-independent value per residue, with mutable overrides."""

    weights_override = None
    _override_annotation_source = None

    def setup_residue(self, database):
        self._default_annotation_source = database.scoring.ref
        self.ref_weights = database.scoring.ref.weights

    def set_options(self, options: dict) -> None:
        override = options.get("ref_weights")
        if override is not self.weights_override:
            self._override_annotation_source = (
                _Override() if override is not None else None
            )
        self.weights_override = override

    def _resolved_weights(self):
        return self.weights_override or self.ref_weights

    def value_source(self):
        source = self._override_annotation_source or self._default_annotation_source
        return source, (tuple(sorted(self._resolved_weights().items())),)

    def block_type_value(self, block):
        return reference_weight(block, self._resolved_weights())

    @property
    def cache_values(self):
        return self.weights_override is None
