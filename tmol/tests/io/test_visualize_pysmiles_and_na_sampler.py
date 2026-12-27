"""CPU tests for visualization helpers, pySMILES roundtrips, and NaChiRotamerSampler."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch

import tmol
from tmol import beta2016_score_function
from tmol.pack import NaChiRotamerSampler, SetPackerTask, build_rotamers
from tmol.pack._pack_rotamers import pack_rotamers
from tmol_core.extern.pysmiles.read_smiles import read_smiles
from tmol_core.extern.pysmiles.write_smiles import write_smiles
from tmol_core.io import visualize
from tmol_core.pack.task import PackerPalette, PackerTask


class _StubViewer:
    def __init__(self, width=720, height=420):
        self.width = width
        self.height = height
        self.calls = []

    def addModel(self, text, fmt):
        self.calls.append(("addModel", fmt, len(text)))

    def setBackgroundColor(self, color):
        self.calls.append(("setBackgroundColor", color))

    def setStyle(self, sel, style):
        self.calls.append(("setStyle", sel, style))

    def addStyle(self, sel, style):
        self.calls.append(("addStyle", sel, style))

    def setHoverable(self, sel, enable, fn_in, fn_out):
        self.calls.append(("setHoverable", enable))

    def zoomTo(self, sel=None):
        self.calls.append(("zoomTo", sel))

    def _make_html(self):
        return f"<div class='stub-3dmol' data-w='{self.width}'>viewer</div>"


def _install_stub_display(monkeypatch):
    py3dmol = types.ModuleType("py3Dmol")
    py3dmol.view = lambda width=720, height=420: _StubViewer(width=width, height=height)
    monkeypatch.setitem(sys.modules, "py3Dmol", py3dmol)

    ipy = types.ModuleType("IPython")
    ipy_disp = types.ModuleType("IPython.display")

    class _HTML:
        def __init__(self, data):
            self.data = data

    ipy_disp.HTML = _HTML
    ipy.display = ipy_disp
    monkeypatch.setitem(sys.modules, "IPython", ipy)
    monkeypatch.setitem(sys.modules, "IPython.display", ipy_disp)


def test_visualize_view_switchable_overlay_and_error_guards(
    ubq_pdb, tmp_path, monkeypatch
):
    _install_stub_display(monkeypatch)

    small_lines = [ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:12]
    pdb_text = "\n".join(small_lines) + "\nEND\n"
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(pdb_text)

    # _pdb_text handles Path, str file path, raw text, PoseStack, Biotite AtomArray, and rejects bad input.
    assert visualize._pdb_text(pdb_file) == pdb_text
    assert visualize._pdb_text(str(pdb_file)) == pdb_text
    assert visualize._pdb_text(pdb_text) == pdb_text

    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch.device("cpu"), residue_end=2, optimize_hydrogens=False
    )
    pose_pdb = visualize._pdb_text(pose)
    assert "ATOM  " in pose_pdb

    with pytest.raises(TypeError, match="Expected a PoseStack"):
        visualize._pdb_text(12345)

    # _first_model_atom_serials stops at model boundary and falls back on non-numeric serials.
    multi = (
        "MODEL        1\n"
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM  XXXXX  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      9  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ENDMDL\n"
    )
    assert visualize._first_model_atom_serials(multi) == [1, 2]

    # _boolean_mask accepts torch bool tensors and validates rank, dtype, and length.
    assert visualize._boolean_mask(torch.tensor([True, False]), 2, name="m") == [
        True,
        False,
    ]
    with pytest.raises(ValueError, match="one-dimensional"):
        visualize._boolean_mask(np.ones((2, 2), dtype=bool), 4, name="m")
    with pytest.raises(TypeError, match="boolean values"):
        visualize._boolean_mask(np.array([0, 1], dtype=np.int32), 2, name="m")
    with pytest.raises(ValueError, match="expected 3 atoms"):
        visualize._boolean_mask(np.array([True, False]), 3, name="m")

    # _safe_json escapes script-breaking characters.
    escaped = visualize._safe_json("</script>&<>")
    assert "</script>" not in escaped and r"\u003c" in escaped

    # view() supports cartoon/stick styles, highlighted mask, zoom_to, and rejects invalid style.
    mask = np.zeros(12, dtype=bool)
    mask[[0, 3]] = True
    v_cartoon = visualize.view(
        pdb_text, style="cartoon", highlighted=mask, zoom_to={"chain": "A"}
    )
    assert any(c[0] == "setHoverable" for c in v_cartoon.calls)
    assert any(c[0] == "zoomTo" and c[1] == {"chain": "A"} for c in v_cartoon.calls)
    v_stick = visualize.view(pdb_file, style="stick", show_hover=False)
    assert not any(c[0] == "setHoverable" for c in v_stick.calls)
    with pytest.raises(ValueError, match="cartoon' or 'stick"):
        visualize.view(pdb_text, style="ribbon")  # type: ignore[arg-type]

    # switchable_view and overlay_view render HTML switchers and validate inputs.
    with pytest.raises(ValueError, match="at least one labeled structure"):
        visualize.switchable_view({})
    sw = visualize.switchable_view(
        {"a": pdb_text, "b": pdb_file}, notes={"a": "first <note>"}
    )
    assert "tmol-switchable-view" in sw.data and "first &lt;note&gt;" in sw.data

    with pytest.raises(ValueError, match="two or more structures"):
        visualize.overlay_view({"only": pdb_text})
    ov = visualize.overlay_view(
        {"ref": pdb_text, "pred": pose},
        notes={"ref": "reference"},
        colors={"ref": "#111111"},
        default="both",
    )
    assert "tmol-switchable-view" in ov.data and "#111111" in ov.data


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",
        "c1ccccc1",
        "c1ccc2ccccc2c1",
        "CC(=O)[O-].[Na+]",
        "C1CC1C2CCC2",
        "CC(N)C(=O)O",
        "C/C=C/C",
        "CC(O)CC",
        "c1cc[nH]c1",
        "O=C(O)c1ccccc1O",
    ],
)
def test_pysmiles_read_write_roundtrip_preserves_graph_invariants(smiles):
    g1 = read_smiles(smiles, explicit_hydrogen=False)
    emitted = write_smiles(g1)
    assert isinstance(emitted, str) and len(emitted) > 0
    g2 = read_smiles(emitted, explicit_hydrogen=False)

    def _node_match(a, b):
        return (
            a.get("element") == b.get("element")
            and a.get("charge", 0) == b.get("charge", 0)
            and a.get("hcount", 0) == b.get("hcount", 0)
            and bool(a.get("aromatic", False)) == bool(b.get("aromatic", False))
        )

    def _edge_match(a, b):
        return a.get("order", 1) == b.get("order", 1)

    assert nx.is_isomorphic(g1, g2, node_match=_node_match, edge_match=_edge_match)


def test_pysmiles_stereo_atom_write_raises_not_implemented():
    g = read_smiles("C[C@H](O)CC", explicit_hydrogen=False)
    with pytest.raises(NotImplementedError):
        write_smiles(g)


def test_na_chi_rotamer_sampler_on_dna_and_protein_noop(ubq_pdb):
    device = torch.device("cpu")
    param_db = tmol.database.ParameterDatabase.get_default()
    dna_cif = Path(__file__).parents[1] / "data" / "cif" / "1BNA.cif"
    dna_pose = tmol.pose_stack_from_file(
        str(dna_cif),
        device=device,
        residue_end=3,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    for sample_syn in (True, False):
        sampler = NaChiRotamerSampler.from_database(
            param_db, chi_sample_level=1, sample_syn=sample_syn, device=device
        )
        task = PackerTask(dna_pose, PackerPalette())
        task.restrict_to_repacking()
        task.add_conformer_sampler(sampler)
        concrete = SetPackerTask.from_packer_task(task)
        _, rot_set = build_rotamers(
            dna_pose, concrete, dna_pose.packed_block_types.chem_db
        )
        assert int(rot_set.n_rots_for_pose[0]) > 3
        assert torch.isfinite(rot_set.coords).all()

    # Full pack_rotamers on DNA with NaChiRotamerSampler.
    sfxn = beta2016_score_function(device=device)
    pack_task = PackerTask(dna_pose, PackerPalette())
    pack_task.restrict_to_repacking()
    pack_task.add_conformer_sampler(
        NaChiRotamerSampler.from_database(param_db, chi_sample_level=0, device=device)
    )
    packed_dna = pack_rotamers(dna_pose, sfxn, pack_task, seed=7)
    assert packed_dna.coords.shape == dna_pose.coords.shape
    assert torch.isfinite(packed_dna.coords).all()

    # Protein-only pose triggers empty NA sample path cleanly.
    prot_pose = tmol.pose_stack_from_file(
        ubq_pdb, device=device, residue_end=3, optimize_hydrogens=False
    )
    prot_task = PackerTask(prot_pose, PackerPalette())
    prot_task.restrict_to_repacking()
    prot_task.add_conformer_sampler(
        NaChiRotamerSampler.from_database(param_db, chi_sample_level=0, device=device)
    )
    _, prot_rots = build_rotamers(
        prot_pose,
        SetPackerTask.from_packer_task(prot_task),
        prot_pose.packed_block_types.chem_db,
    )
    assert int(prot_rots.n_rots_for_pose[0]) == 3
