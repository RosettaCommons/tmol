"""Conversion between structure files, AtomArrays and PoseStacks.

Every file path goes through an AtomArray: a file is read into one and a pose
is built from it, and a pose is written by way of one.
"""

import io
import re
import tempfile
from pathlib import Path
from typing import IO, Literal, Optional, Union

import biotite.structure as struc
import numpy
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFCategory

from tmol_core.io.atom_array import (
    FORMAL_CHARGE_SPECIFIED,
    template_array as _template_array,
)

StructureFormat = Literal["pdb", "cif", "mol2", "sdf"]
READ_FORMATS = ("pdb", "cif", "mol2", "sdf")
WRITE_FORMATS = ("pdb", "cif")
StructureSource = Union[str, Path, IO]

_FORMAT_FOR_EXTENSION = {
    **dict.fromkeys((".pdb", ".ent"), "pdb"),
    **dict.fromkeys((".cif", ".mmcif", ".bcif"), "cif"),
    ".mol2": "mol2",
    **dict.fromkeys((".sdf", ".mol"), "sdf"),
}
_COMPRESSION_EXTENSIONS = (".gz", ".gzip", ".zst")
_EXTENSION_FOR_FORMAT = {"pdb": ".pdb", "cif": ".cif", "mol2": ".mol2", "sdf": ".sdf"}
_MISSING_CIF_VALUE = ("", ".", "?")
_LINE_BREAK = r"\n\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029"
_NON_EMPTY_LINE = re.compile(f"[^{_LINE_BREAK}]+")
_PDB_RECORDS = ("ATOM  ", "HETATM", "HEADER", "MODEL ", "CRYST1", "REMARK", "COMPND")
_PDB_LINE = re.compile(rf"(?:^|[{_LINE_BREAK}])(?:{'|'.join(_PDB_RECORDS)})")
_ORDER_FOR_BOND_TYPE = {
    struc.BondType.SINGLE: "sing",
    struc.BondType.DOUBLE: "doub",
    struc.BondType.TRIPLE: "trip",
}
_CONN_FIELDS = (
    ("label_asym_id", "ptnr{}_label_asym_id"),
    ("label_comp_id", "ptnr{}_label_comp_id"),
    ("label_seq_id", "ptnr{}_label_seq_id"),
    ("label_atom_id", "ptnr{}_label_atom_id"),
    ("pdbx_PDB_ins_code", "pdbx_ptnr{}_PDB_ins_code"),
)
_CONN_EP_KEYS = tuple(
    tuple(k.format(p) for f, k in _CONN_FIELDS if f != "label_comp_id")
    for p in ("1", "2")
)


def _is_path_source(source) -> bool:
    return isinstance(source, Path) or (
        isinstance(source, str) and bool(source.strip()) and "\n" not in source
    )


def _uncompressed_path(path) -> Path:
    path = Path(path)
    return (
        path.with_suffix("") if path.suffix.lower() in _COMPRESSION_EXTENSIONS else path
    )


def _format_from_extension(path) -> Optional[str]:
    return _FORMAT_FOR_EXTENSION.get(_uncompressed_path(path).suffix.lower())


def _format_from_contents(text: str) -> Optional[str]:
    if "@<TRIPOS>" in text:
        return "mol2"
    stream = (m.group(0) for m in _NON_EMPTY_LINE.finditer(text) if m.group(0).strip())
    head = [line for _, line in zip(range(5), stream)]
    if not head:
        return None
    if head[0].startswith("data_") or "\n_atom_site." in text:
        return "cif"
    if (
        "M  END" in text
        or "$$$$" in text
        or any(line.rstrip().endswith(("V2000", "V3000")) for line in head)
    ):
        return "sdf"
    return "pdb" if _PDB_LINE.search(text) else None


def _read_decoded(source) -> tuple[Union[str, bytes], bool]:
    if isinstance(source, str) and ("\n" in source or not source.strip()):
        return source, False
    if isinstance(source, (str, Path)):
        contents = Path(source).read_bytes()
    else:
        contents = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
    if not isinstance(contents, bytes):
        return contents, False
    try:
        return contents.decode(), False
    except UnicodeDecodeError:
        return contents, True


def _require_inferred_format(contents, binary: bool) -> str:
    if binary:
        return "cif"
    if (fmt := _format_from_contents(contents)) is None:
        raise ValueError(
            "Cannot infer the structure format; pass file_format= as one of "
            f"{READ_FORMATS}"
        )
    return fmt


def _infer_format(source) -> str:
    if _is_path_source(source) and (fmt := _format_from_extension(source)) is not None:
        return fmt
    return _require_inferred_format(*_read_decoded(source))


def _read_path(path, fmt, model, assembly_id, res_name):
    if fmt in ("mol2", "sdf"):
        from tmol_core.io.assemble import _atom_array_from_small_molecule

        return _atom_array_from_small_molecule(path, res_name=res_name)
    from tmol_core.io.cif import _atom_array_from_pdbx

    return _atom_array_from_pdbx(path, model=model, assembly_id=assembly_id)


def _validate_format(fmt, allowed):
    if fmt not in allowed:
        raise ValueError(f"file_format must be one of {allowed}, not {fmt!r}")


def atom_array_from_file(
    source: StructureSource,
    file_format: Optional[StructureFormat] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    res_name: Optional[str] = None,
) -> struc.AtomArray:
    """Read a PDB, CIF, MOL2 or SDF structure into an AtomArray.

    Preserve supplied names, coordinates, hydrogens and covalent connections.
    Declared unresolved heavy atoms have NaN coordinates. Chemistry the file
    leaves out is supplemented from the component dictionary; a MOL2/SDF
    molecule is registered as its own component.
    """
    if file_format:
        _validate_format(file_format, READ_FORMATS)
    if _is_path_source(source):
        ext_fmt = _format_from_extension(source)
        if (fmt := file_format or ext_fmt) is not None and ext_fmt == fmt:
            return _read_path(Path(source), fmt, model, assembly_id, res_name)
    contents, binary = _read_decoded(source)
    fmt = file_format or _require_inferred_format(contents, binary)
    if (
        not file_format
        and not isinstance(source, (str, Path))
        and hasattr(source, "seek")
    ):
        contents, binary = _read_decoded(source)
    suffix = ".bcif" if binary and fmt == "cif" else _EXTENSION_FOR_FORMAT[fmt]
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / f"input{suffix}"
        path.write_bytes(contents) if binary else path.write_text(contents)
        try:
            return _read_path(path, fmt, model, assembly_id, res_name)
        except ValueError as err:
            msg = str(err)
            if str(path) in msg:
                msg = msg.replace(f"{path}: ", "").replace(str(path), f"<{fmt} input>")
                raise ValueError(msg) from None
            raise


def _cif_text(atom_array) -> str:
    from atomworks.io.files import CIFWriteConfig
    from atomworks.io.utils.io_utils import _to_cif_or_bcif

    config = CIFWriteConfig(
        id="tmol",
        include_entity_categories=True,
        chem_comp_source="array",
        warn_on_ccd_without_registry=False,
        coord_decimals=None,
    )
    if "entity_id" in atom_array.get_annotation_categories():
        atom_array = atom_array.copy()
        atom_array.del_annotation("entity_id")
    models = (
        list(atom_array) if isinstance(atom_array, struc.AtomArrayStack) else atom_array
    )
    cif = _to_cif_or_bcif(models, config, as_bcif=False)
    _number_label_seq_ids(cif.block)
    _write_explicit_formal_charges(cif.block, atom_array)
    _declare_links_without_valence(cif.block, atom_array)
    out = io.StringIO()
    cif.write(out)
    return out.getvalue()


def _write_explicit_formal_charges(block, atom_array):
    model = _template_array(atom_array)
    cats = model.get_annotation_categories()
    if "charge" not in cats or "atom_site" not in block or not len(model):
        return
    n_atoms, site = len(model), block["atom_site"]
    n_rows = len(site["label_atom_id"])
    if n_rows % n_atoms:
        return
    charges = numpy.asarray(model.charge, dtype=int)
    nonzero = charges != 0
    known = (
        numpy.asarray(model.get_annotation(FORMAL_CHARGE_SPECIFIED), dtype=bool)
        | nonzero
        if FORMAL_CHARGE_SPECIFIED in cats
        else numpy.ones(n_atoms, dtype=bool)
    )
    fmt = numpy.where(known, "0", "?")
    if (nz := numpy.flatnonzero(nonzero)).size:
        vals = [f"{q:+d}" for q in charges[nz].tolist()]
        fmt = fmt.astype(f"<U{max(len(s) for s in vals)}")
        fmt[nz] = vals
    n_models = n_rows // n_atoms
    site["pdbx_formal_charge"] = numpy.tile(fmt, n_models) if n_models > 1 else fmt


def _declare_links_without_valence(block, atom_array):
    model = _template_array(atom_array)
    if model.bonds is None:
        return
    from atomworks.io.utils.link_chemistry import DEFAULT_VALENCE

    no_val = ~numpy.isin(model.element, list(DEFAULT_VALENCE))
    if not no_val.any():
        return
    bonds = model.bonds.as_array()
    starts = struc.get_residue_starts(model, add_exclusive_stop=True)
    residue = numpy.repeat(
        numpy.arange(len(starts) - 1, dtype=numpy.int32), numpy.diff(starts)
    )
    i, j = bonds[:, 0], bonds[:, 1]
    links = bonds[
        (residue[i] != residue[j])
        & (no_val[i] | no_val[j])
        & numpy.isin(bonds[:, 2], list(_ORDER_FOR_BOND_TYPE))
    ]
    del bonds, starts, residue, no_val, i, j
    if not len(links):
        return
    site, n = block["atom_site"], len(model)
    vals = {f: site[f].as_array(str)[:n] for f, _ in _CONN_FIELDS}
    ptnr_cols = tuple(
        (p == "2", k.format(p), vals[f]) for p in ("1", "2") for f, k in _CONN_FIELDS
    )

    def ep_key(row):
        return frozenset(tuple(row[k] for k in ks) for ks in _CONN_EP_KEYS)

    rows = []
    if "struct_conn" in block:
        sc = block["struct_conn"]
        cols = {c: sc[c].as_array(str).tolist() for c in sc}
        rows = [dict(zip(cols, r)) for r in zip(*cols.values())]
    declared = {ep_key(r) for r in rows}
    for a, b, btype in links.tolist():
        row = {
            "id": str(len(rows) + 1),
            "conn_type_id": "covale",
            "pdbx_value_order": _ORDER_FOR_BOND_TYPE[btype],
            **{k: str(v[b if is_b else a]) for is_b, k, v in ptnr_cols},
        }
        if (key := ep_key(row)) not in declared:
            declared.add(key)
            rows.append(row)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    block["struct_conn"] = CIFCategory(
        {c: numpy.array([r.get(c, "?") for r in rows]) for c in cols}
    )


def _unique_where(values, selector, targets=None, chunk=4096):
    found = set()
    for start in range(0, len(values), chunk):
        stop = start + chunk
        mask = (
            selector[start:stop]
            if targets is None
            else numpy.isin(selector[start:stop], targets)
        )
        if mask.any():
            found.update(values[start:stop][mask].tolist())
    return found


def _number_label_seq_ids(block):
    site = block["atom_site"]
    ins = site["pdbx_PDB_ins_code"].as_array(str)
    has_ins = ~numpy.isin(ins, _MISSING_CIF_VALUE)
    if not has_ins.any():
        return
    asym, seq = site["label_asym_id"].as_array(str), site["label_seq_id"].as_array(str)
    chains, entities = _unique_where(asym, has_ins), set()
    del has_ins
    if "label_entity_id" in site:
        ent = site["label_entity_id"].as_array(str)
        entities = _unique_where(ent, asym, list(chains))
        chains.update(_unique_where(asym, ent, list(entities)))
        del ent
    n_rows = len(asym)
    label, count, new_seq = {}, dict.fromkeys(chains, 0), [None] * n_rows
    for start in range(0, n_rows, 4096):
        stop, out = min(start + 4096, n_rows), []
        for k in zip(
            asym[start:stop].tolist(),
            seq[start:stop].tolist(),
            ins[start:stop].tolist(),
        ):
            if k[0] in chains and k[1] not in _MISSING_CIF_VALUE:
                if k not in label:
                    count[k[0]] += 1
                    label[k] = str(count[k[0]])
                out.append(label[k])
            else:
                out.append(k[1])
        new_seq[start:stop] = out
    del asym, seq, ins, count, out
    arr = numpy.array(new_seq)
    del new_seq
    site["label_seq_id"] = arr
    del arr
    if entities and "entity_poly_seq" in block:
        ps, ec, nums = block["entity_poly_seq"], dict.fromkeys(entities, 0), []
        for e, n in zip(ps["entity_id"].as_array(str), ps["num"].as_array(str)):
            if e in ec:
                ec[e] += 1
                n = str(ec[e])
            nums.append(n)
        ps["num"] = numpy.array(nums)
    if "struct_conn" in block:
        conn = block["struct_conn"]
        for p in ("1", "2"):
            ps = conn[f"ptnr{p}_label_seq_id"].as_array(str)
            ic = f"pdbx_ptnr{p}_PDB_ins_code"
            pi = conn[ic].as_array(str) if ic in conn else [""] * len(ps)
            ks = zip(conn[f"ptnr{p}_label_asym_id"].as_array(str), ps, pi)
            conn[f"ptnr{p}_label_seq_id"] = numpy.array(
                [label.get(k, k[1]) for k in ks]
            )


def _validate_pdb_columns(
    atom_array: Union[struc.AtomArray, struc.AtomArrayStack],
) -> None:
    """Reject identifiers that the fixed-width PDB writer would corrupt or drop."""
    model = _template_array(atom_array)
    if not len(model):
        return
    categories = model.get_annotation_categories()
    if len(model) > 99999 or (
        "atom_id" in categories
        and numpy.any((model.atom_id > 99999) | (model.atom_id < 1))
    ):
        raise ValueError(
            "PDB atom_id must be in [1, 99999]. Write as CIF (file_format='cif')."
        )
    if "altloc_id" in categories and not numpy.isin(model.altloc_id, ("", " ")).all():
        raise ValueError(
            "PDB export cannot preserve altloc_id. Write as CIF (file_format='cif')."
        )
    for field in ("chain_id", "res_name", "atom_name", "element", "ins_code"):
        for value in set(model.get_annotation(field)):
            if not value.isascii() or not value.isprintable() or " " in value:
                raise ValueError(
                    f"Invalid PDB {field} {value!r}. Write as CIF (file_format='cif')."
                )
    bad_chains = sorted({str(c) for c in model.chain_id if len(str(c)) > 1})
    if bad_chains:
        raise ValueError(
            "PDB format requires single-character chain IDs; found "
            f"{', '.join(repr(c) for c in bad_chains)}. "
            "Write as CIF instead (file_format='cif')."
        )
    res_ids = numpy.asarray(model.res_id, dtype=numpy.int64)
    lo, hi = int(res_ids.min()), int(res_ids.max())
    if lo < -999 or hi > 9999:
        raise ValueError(
            f"PDB format requires residue IDs in [-999, 9999]; found range "
            f"[{lo}, {hi}]. Write as CIF instead (file_format='cif')."
        )


def file_from_atom_array(
    atom_array: Union[struc.AtomArray, struc.AtomArrayStack],
    path: Optional[Union[str, Path]] = None,
    file_format: Optional[Literal["pdb", "cif"]] = None,
) -> Union[str, Path]:
    """Write an AtomArray as PDB or CIF; return the text when path is None.

    A CIF carries the structure's bonds, so a component that is not a dictionary
    entry (a MOL2 ligand, a generated residue type) reads back with its chemistry.

    Args:
        atom_array: Structure to write.
        path: Where to write.
        file_format: "pdb" or "cif". Inferred from path's extension when None.
    """
    if file_format is None:
        if path is None:
            raise ValueError("Pass file_format= when writing without a path")
        file_format = _format_from_extension(path)
    _validate_format(file_format, WRITE_FORMATS)
    if file_format == "pdb":
        _validate_pdb_columns(atom_array)
        pdb_file, out = PDBFile(), io.StringIO()
        pdb_file.set_structure(atom_array)
        pdb_file.write(out)
        text = out.getvalue()
    else:
        text = _cif_text(atom_array)
    if path is None:
        return text
    path = Path(path)
    path.write_text(text)
    return path


def load_sliced_atom_array(
    source: StructureSource,
    file_format: Optional[StructureFormat] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    residue_start: Optional[int] = None,
    residue_end: Optional[int] = None,
):
    """Read an AtomArray/Stack and optionally slice a half-open residue range."""
    array = atom_array_from_file(
        source, file_format, model=model, assembly_id=assembly_id
    )
    if residue_start is not None or residue_end is not None:
        boundaries = struc.get_residue_starts(array, add_exclusive_stop=True)
        start, stop, _ = slice(residue_start, residue_end).indices(len(boundaries) - 1)
        array = array[boundaries[start] : boundaries[stop]]
    return array


def pose_stack_from_file(
    source: StructureSource,
    file_format: Optional[StructureFormat] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    residue_start: Optional[int] = None,
    residue_end: Optional[int] = None,
    device=None,
    _backend: Optional[str] = None,
    **kwargs,
):
    """Build a PoseStack from a PDB, CIF, MOL2 or SDF structure."""
    from tmol_core.runtime import backend_name_for_object, get_runtime

    be_name = _backend or backend_name_for_object(device)
    if be_name is None and kwargs.get("context") is not None:
        be_name = backend_name_for_object(kwargs["context"].packed_block_types)
    be = get_runtime(be_name)
    array = load_sliced_atom_array(
        source,
        file_format,
        model=model,
        assembly_id=assembly_id,
        residue_start=residue_start,
        residue_end=residue_end,
    )
    return be.pose_stack_from_atom_array(array, device=device, **kwargs)


def file_from_pose_stack(
    pose_stack,
    path: Optional[Union[str, Path]] = None,
    file_format: Optional[Literal["pdb", "cif"]] = None,
    **kwargs,
) -> Union[str, Path]:
    """Write a PoseStack as PDB or CIF; return the text when path is None."""
    from tmol_core.io.structure_export import atom_array_from_pose_stack

    return file_from_atom_array(
        atom_array_from_pose_stack(pose_stack, **kwargs), path, file_format
    )
