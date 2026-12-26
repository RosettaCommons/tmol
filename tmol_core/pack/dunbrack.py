"""Common chemical preparation for library and explicit-chi sampling."""

from types import MappingProxyType
from typing import Generic, Mapping, TypeVar

import attr
import numpy
from tmol_core.geometry import numpy_coord_dihedrals
from tmol_core.pack.chi import (
    apply_chi_sample_budget,
    chi_depths,
    expanded_chi_samples,
    sidechain_roots_for_chis,
)
from tmol_core.scoring.dunbrack import DUNBRACK_SAMPLING_TABLE_ARGUMENTS  # noqa: F401

Array = TypeVar("Array")


@attr.s(auto_attribs=True, slots=True, frozen=True)
class DunSamplerRTCache:
    """Per-residue Dunbrack sampling metadata reused across PBTs."""

    bbdihe_uaids: numpy.ndarray
    chi_defining_atom: numpy.ndarray
    non_dunbrack_sample_counts: numpy.ndarray
    non_dunbrack_samples: numpy.ndarray
    rottable_set_for_bt: int
    frozen_chi: tuple = ()


@attr.s(auto_attribs=True, slots=True, frozen=True)
class DunSamplerPBTCache(Generic[Array]):
    """Packed per-block-type Dunbrack chi sampling and assignment metadata."""

    bbdihe_uaids: Array
    chi_defining_atom: Array
    non_dunbrack_sample_counts: Array
    non_dunbrack_samples: Array
    defines_rotamers_for_block_types: Array
    rottable_set_for_bt: Array
    frozen_chi: tuple = ()

    @property
    def max_n_chi(self):
        return self.chi_defining_atom.shape[1]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class DunbrackSamplingMetadata:
    """Immutable host library identities and enumeration sizes."""

    library_indices: Mapping[str, int] = attr.ib(
        converter=lambda values: MappingProxyType(dict(values))
    )
    nchi_for_table: tuple = attr.ib(converter=tuple)
    library_sizes: tuple = attr.ib(converter=tuple)

    @classmethod
    def from_database(cls, database):
        """Snapshot library identities and sizes without fitting coefficients."""
        from tmol_core.scoring.dunbrack import (
            _libraries,
            _library_nchi,
            _library_rotamer_counts,
            prepare_dunbrack_lookup,
        )

        lookup = prepare_dunbrack_lookup(database)
        libraries = _libraries(database)
        return cls(
            lookup[0], _library_nchi(libraries), _library_rotamer_counts(libraries)
        )

    def library_index(self, name):
        return int(self.library_indices.get(name, -1))

    def library_for_type(self, rt) -> int:
        """Index of the rotamer library this residue type reads, or -1."""
        index = self.library_index(rt.base_name)
        if index < 0 and rt.dunbrack_reference:
            index = self.library_index(rt.dunbrack_reference)
        return int(index)

    def defines_rotamers(self, rt):
        """Whether a rotamer library or heavy explicit chi reaches this residue type."""
        poly = rt.properties.polymer
        if not poly.is_polymer or poly.polymer_type != "amino_acid":
            return False
        if self.library_for_type(rt) >= 0:
            return True
        return any(not cs.is_proton for cs in rt.chi_samples)

    def sidechain_roots(self, rt):
        """Return the atoms where Dunbrack/explicit-chi sampling starts."""
        assert self.defines_rotamers(rt)
        if self.library_for_type(rt) < 0:
            return sidechain_roots_for_chis(
                rt, (cs.chi_dihedral for cs in rt.chi_samples)
            )
        return tuple(t.c.atom for t in rt.torsions if t.name == "chi1")


def prepare_dunbrack_sampler_residue(  # noqa: C901
    restype, metadata, *, expanded_limit, limit, prepare_kinematics
):
    """Prepare angular samples and ownership using explicit host library metadata."""
    dun_lib_ind = metadata.library_index(restype.base_name)
    borrowed = False
    if dun_lib_ind < 0 and restype.dunbrack_reference:
        dun_lib_ind = metadata.library_index(restype.dunbrack_reference)
        borrowed = dun_lib_ind >= 0

    uaids = numpy.full((2, 4, 3), -1, dtype=numpy.int32)
    # Borrowed alpha-backbone libraries use neutral phi/psi on non-alpha backbones.
    if not (borrowed and restype.properties.polymer.backbone_type != "alpha_aa"):
        for slot, name in enumerate(("phi", "psi")):
            if name in restype.torsion_to_uaids:
                uaids[slot] = numpy.array(
                    restype.torsion_to_uaids[name], dtype=numpy.int32
                )

    n_chi = metadata.nchi_for_table[dun_lib_ind] if dun_lib_ind >= 0 else 0
    sampled = restype.chi_samples
    if sampled and metadata.defines_rotamers(restype):
        prepare_kinematics(restype)
        depths = chi_depths(
            restype.residue_kinforest_data,
            [restype.torsion_to_uaids[cs.chi_dihedral][2][0] for cs in sampled],
        )
        lib_size = (
            max(1, metadata.library_sizes[dun_lib_ind]) if dun_lib_ind >= 0 else 1
        )
        sampled = apply_chi_sample_budget(
            sampled,
            depths,
            max(1, expanded_limit // lib_size),
            max(1, limit // lib_size),
            n_library_chi=n_chi,
        )
    selected_names = {cs.chi_dihedral for cs in sampled}
    frozen_chi = tuple(
        cs.chi_dihedral
        for cs in restype.chi_samples
        if int(cs.chi_dihedral[3:]) > n_chi and cs.chi_dihedral not in selected_names
    )
    if frozen_chi:
        ideal = restype.ideal_coords[restype.at_to_icoor_ind]
        for cs in restype.chi_samples:
            if cs.chi_dihedral not in frozen_chi:
                continue
            atoms = [u[0] for u in restype.torsion_to_uaids[cs.chi_dihedral]]
            angle = (
                float(numpy_coord_dihedrals(*ideal[atoms]))
                if min(atoms) >= 0
                else numpy.nan
            )
            sampled += (
                attr.evolve(cs, samples=(numpy.degrees(angle),), expansions=()),
            )

    if dun_lib_ind >= 0 or restype.chi_samples:
        n_chi_total = max(
            (int(cs.chi_dihedral[3:]) for cs in restype.chi_samples),
            default=n_chi,
        )
        n_chi_total = max(n_chi_total, n_chi)
        for cs in restype.chi_samples:
            assert cs.chi_dihedral.startswith("chi")
        chi_names = [f"chi{i + 1}" for i in range(n_chi)]
        for chi_name in chi_names:
            assert chi_name in restype.torsion_to_uaids

        chi_defining_atom = numpy.full(n_chi_total, -1, dtype=numpy.int32)
        chi_defining_atom[:n_chi] = [
            restype.torsion_to_uaids[name][2][0] for name in chi_names
        ]
        non_dun_counts = numpy.zeros((n_chi_total, 2), dtype=numpy.int32)
        expanded = [expanded_chi_samples(cs) for cs in sampled]
        non_dun_samples = numpy.zeros(
            (n_chi_total, 2, max(map(len, expanded), default=0)), dtype=numpy.float32
        )
        for cs, values in zip(sampled, expanded, strict=True):
            assert cs.chi_dihedral.startswith("chi")
            idx = int(cs.chi_dihedral[3:]) - 1
            chi_defining_atom[idx] = restype.torsion_to_uaids[cs.chi_dihedral][2][0]
            n = len(cs.samples)
            non_dun_counts[idx] = n, len(values)
            non_dun_samples[idx, 0, :n] = numpy.radians(cs.samples)
            non_dun_samples[idx, 1, : len(values)] = values
    else:
        chi_defining_atom = numpy.zeros((0,), dtype=numpy.int32)
        non_dun_counts = numpy.zeros((0, 2), dtype=numpy.int32)
        non_dun_samples = numpy.zeros((0, 2, 0), dtype=numpy.int32)

    return DunSamplerRTCache(
        bbdihe_uaids=uaids,
        chi_defining_atom=chi_defining_atom,
        non_dunbrack_sample_counts=non_dun_counts,
        non_dunbrack_samples=non_dun_samples,
        rottable_set_for_bt=dun_lib_ind,
        frozen_chi=frozen_chi,
    )


def pack_dunbrack_sampler_metadata(block_types, annotations, builds):
    """Pad residue sampling arrays once, before frontend device conversion."""
    n_types = len(block_types)
    if len(annotations) != n_types or len(builds) != n_types:
        raise ValueError("Sampling annotations must match the residue type axis")
    max_chi = max((a.chi_defining_atom.shape[0] for a in annotations), default=0)
    max_samples = max((a.non_dunbrack_samples.shape[2] for a in annotations), default=0)
    uaids = (
        numpy.stack([a.bbdihe_uaids for a in annotations])
        if n_types
        else numpy.empty((0, 2, 4, 3), dtype=numpy.int32)
    )
    chi_atoms = numpy.full((n_types, max_chi), -1, dtype=numpy.int32)
    counts = numpy.full((n_types, max_chi, 2), -1, dtype=numpy.int32)
    samples = numpy.full((n_types, max_chi, 2, max_samples), -1, dtype=numpy.float32)
    for i, data in enumerate(annotations):
        chi_atoms[i, : data.chi_defining_atom.shape[0]] = data.chi_defining_atom
        n_rows = data.non_dunbrack_sample_counts.shape[0]
        counts[i, :n_rows] = data.non_dunbrack_sample_counts
        if n_rows and data.non_dunbrack_samples.shape[2]:
            samples[i, :n_rows, :, : data.non_dunbrack_samples.shape[2]] = (
                data.non_dunbrack_samples
            )
    return DunSamplerPBTCache(
        uaids,
        chi_atoms,
        counts,
        samples,
        numpy.asarray(builds, dtype=numpy.bool_),
        numpy.array([a.rottable_set_for_bt for a in annotations], dtype=numpy.int32),
        tuple(a.frozen_chi for a in annotations),
    )
