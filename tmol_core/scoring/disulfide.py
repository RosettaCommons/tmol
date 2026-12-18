"""Disulfide connection identities and chirality-specific native parameters."""

from collections.abc import Mapping

import attr
import numpy

from tmol_core.database.disulfide import DisulfideGlobalParameters
from tmol_core.scoring.channels import PalettePreparation

# Database order matches the native struct, followed by derived chirality.
DISULFIDE_FIELDS = tuple(attr.fields_dict(DisulfideGlobalParameters))
_NEGATED_FOR_D = {"dss_mu1", "dss_mu2", "dcs_mu1", "dcs_mu2", "dcs_mu3", "chirality"}
MIRRORED_PARAMETER_SIGNS = numpy.asarray(
    [-1 if name in _NEGATED_FOR_D else 1 for name in (*DISULFIDE_FIELDS, "chirality")],
    dtype=numpy.float32,
)


def disulfide_connections(block_type):
    index = block_type.connection_to_cidx.get("dslf")
    return (
        numpy.empty(0, dtype=numpy.int32) if index is None else numpy.asarray([index])
    )


def pack_disulfide_connections(block_types, max_n_conn=None, block_connections=None):
    blocks = tuple(block_types)
    if max_n_conn is None:
        max_n_conn = max((len(b.connections) for b in blocks), default=0)
    connections = numpy.zeros((len(blocks), max_n_conn), dtype=bool)
    if block_connections is None:
        block_connections = map(disulfide_connections, blocks)
    for i, indices in enumerate(block_connections):
        for connection in indices:
            connections[i, connection] = True
    mirrored = numpy.asarray(
        [b.properties.polymer.sidechain_chirality == "d" for b in blocks], dtype=bool
    )
    return connections, mirrored


def disulfide_parameter_signs(is_mirrored):
    """Common stereochemical transformation; frontends may multiply on device."""
    mirrored = numpy.asarray(is_mirrored, dtype=bool)
    signs = numpy.ones(
        (mirrored.size, MIRRORED_PARAMETER_SIGNS.size), dtype=numpy.float32
    )
    signs[mirrored] = MIRRORED_PARAMETER_SIGNS
    return signs


def has_disulfide(block_types, connections, disulfide_conns):
    """Check connected disulfide ports, excluding padded blocks on either device."""
    if not len(disulfide_conns):
        return False
    return bool(
        (
            disulfide_conns[block_types.clip(0, None)]
            & (connections[..., 0] >= 0)
            & (block_types >= 0)[..., None]
        ).any()
    )


def disulfide_parameter_columns(parameters, chirality):
    get = (
        parameters.__getitem__
        if isinstance(parameters, Mapping)
        else lambda name: getattr(parameters, name)
    )
    return (*map(get, DISULFIDE_FIELDS), chirality)


def _parameter_row(parameters):
    if isinstance(parameters, numpy.ndarray):
        values = numpy.asarray(parameters, dtype=numpy.float32).reshape(-1)
        if values.size != len(DISULFIDE_FIELDS):
            raise ValueError("Disulfide requires 32 global parameter values")
        return numpy.concatenate((values, numpy.ones(1, dtype=numpy.float32)))
    return numpy.concatenate(
        [numpy.atleast_1d(v) for v in disulfide_parameter_columns(parameters, 1.0)],
        dtype=numpy.float32,
    )


def native_disulfide_parameters(parameters, is_mirrored):
    """One native 33-field row per residue type, including mixed L/D pairs."""
    return _parameter_row(parameters) * disulfide_parameter_signs(is_mirrored)


class DisulfidePreparation(PalettePreparation):
    def setup_native(self, database):
        self.parameters = database.scoring.disulfide.global_parameters

    def prepare_native(self, pbt):
        return {
            **self._connection_tables(pbt),
            "_disulfide_parameter_row": _parameter_row(self.parameters),
        }

    def _connection_tables(self, pbt, block_connections=None):
        conns, mirrored = pack_disulfide_connections(
            pbt.active_block_types, pbt.max_n_conn, block_connections
        )
        return {
            "disulfide_conns": conns,
            "disulfide_bt_is_mirrored": mirrored,
            "_disulfide_parameter_signs": disulfide_parameter_signs(mirrored),
        }

    def _parameter_values(self, tables):
        return tables["_disulfide_parameter_row"]

    def native_inputs(self, tables, *, connection_atoms, downstream):
        values = self._parameter_values(tables) * tables["_disulfide_parameter_signs"]
        return tables["disulfide_conns"], downstream(), values

    def active(self, types, connections, tables):
        return has_disulfide(types, connections, tables["disulfide_conns"])
