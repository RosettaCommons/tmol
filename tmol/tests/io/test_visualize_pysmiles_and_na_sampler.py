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
        self.width, self.height, self.calls = width, height, []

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
    ipy, ipy_disp = types.ModuleType("IPython"), types.ModuleType("IPython.display")

    class _HTML:
        def __init__(self, data):
            self.data = data

    ipy_disp.HTML, ipy.display = _HTML, ipy_disp
    for name, mod in (
        ("py3Dmol", py3dmol),
        ("IPython", ipy),
        ("IPython.display", ipy_disp),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_visualize_view_switchable_overlay_and_error_guards(
    ubq_pdb, tmp_path, monkeypatch
):
    _install_stub_display(monkeypatch)
    lines = [ln for ln in ubq_pdb.splitlines() if ln.startswith("ATOM")][:12]
    pdb_text = "\n".join(lines) + "\nEND\n"
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(pdb_text)

    for src in (pdb_file, str(pdb_file), pdb_text):
        assert visualize._pdb_text(src) == pdb_text

    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch.device("cpu"), residue_end=2, optimize_hydrogens=False
    )
    assert "ATOM  " in visualize._pdb_text(pose)
    with pytest.raises(TypeError, match="Expected a PoseStack"):
        visualize._pdb_text(12345)

    multi = (
        "MODEL        1\n"
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM  XXXXX  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ENDMDL\nMODEL        2\n"
        "ATOM      9  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ENDMDL\n"
    )
    assert visualize._first_model_atom_serials(multi) == [1, 2]

    got_mask = visualize._boolean_mask(torch.tensor([True, False]), 2, name="m")
    assert got_mask == [True, False]
    for exc, match, arr, n in (
        (ValueError, "one-dimensional", np.ones((2, 2), dtype=bool), 4),
        (TypeError, "boolean values", np.array([0, 1], dtype=np.int32), 2),
        (ValueError, "expected 3 atoms", np.array([True, False]), 3),
    ):
        with pytest.raises(exc, match=match):
            visualize._boolean_mask(arr, n, name="m")

    escaped = visualize._safe_json("</script>&<>")
    assert "</script>" not in escaped and r"\u003c" in escaped

    mask = np.zeros(12, dtype=bool)
    mask[[0, 3]] = True
    vc = visualize.view(
        pdb_text, style="cartoon", highlighted=mask, zoom_to={"chain": "A"}
    )
    assert any(c[0] == "setHoverable" for c in vc.calls)
    assert any(c == ("zoomTo", {"chain": "A"}) for c in vc.calls)
    vs = visualize.view(pdb_file, style="stick", show_hover=False)
    assert not any(c[0] == "setHoverable" for c in vs.calls)

    for match, call in (
        ("cartoon' or 'stick", lambda: visualize.view(pdb_text, style="ribbon")),
        ("at least one labeled structure", lambda: visualize.switchable_view({})),
        ("two or more structures", lambda: visualize.overlay_view({"only": pdb_text})),
    ):
        with pytest.raises(ValueError, match=match):
            call()

    sw = visualize.switchable_view(
        {"a": pdb_text, "b": pdb_file}, notes={"a": "first <note>"}
    )
    assert "tmol-switchable-view" in sw.data and "first &lt;note&gt;" in sw.data
    ov = visualize.overlay_view(
        {"ref": pdb_text, "pred": pose},
        notes={"ref": "reference"},
        colors={"ref": "#111111"},
        default="both",
    )
    assert "tmol-switchable-view" in ov.data and "#111111" in ov.data


def _node_key(n):
    return (
        n.get("element"),
        n.get("charge", 0),
        n.get("hcount", 0),
        bool(n.get("aromatic", False)),
    )


@pytest.mark.parametrize(
    "smiles",
    (
        "CCO c1ccccc1 c1ccc2ccccc2c1 CC(=O)[O-].[Na+] C1CC1C2CCC2 "
        "CC(N)C(=O)O C/C=C/C CC(O)CC c1cc[nH]c1 O=C(O)c1ccccc1O"
    ).split(),
)
def test_pysmiles_read_write_roundtrip_preserves_graph_invariants(smiles):
    g1 = read_smiles(smiles, explicit_hydrogen=False)
    emitted = write_smiles(g1)
    assert isinstance(emitted, str) and len(emitted) > 0
    g2 = read_smiles(emitted, explicit_hydrogen=False)
    assert nx.is_isomorphic(
        g1,
        g2,
        node_match=lambda a, b: _node_key(a) == _node_key(b),
        edge_match=lambda a, b: a.get("order", 1) == b.get("order", 1),
    )


def test_pysmiles_stereo_atom_write_raises_not_implemented():
    g = read_smiles("C[C@H](O)CC", explicit_hydrogen=False)
    with pytest.raises(NotImplementedError):
        write_smiles(g)


def test_na_chi_rotamer_sampler_on_dna_and_protein_noop(ubq_pdb):
    dev = torch.device("cpu")
    db = tmol.database.ParameterDatabase.get_default()
    dna_cif = Path(__file__).parents[1] / "data" / "cif" / "1BNA.cif"
    dna_pose = tmol.pose_stack_from_file(
        str(dna_cif),
        device=dev,
        residue_end=3,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )

    def _na_task(pose, level, **kw):
        task = PackerTask(pose, PackerPalette())
        task.restrict_to_repacking()
        task.add_conformer_sampler(
            NaChiRotamerSampler.from_database(
                db, chi_sample_level=level, device=dev, **kw
            )
        )
        return task

    def _rots(pose, task):
        _, rot_set = build_rotamers(
            pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
        )
        return rot_set

    for sample_syn in (True, False):
        rot_set = _rots(dna_pose, _na_task(dna_pose, 1, sample_syn=sample_syn))
        assert (
            int(rot_set.n_rots_for_pose[0]) > 3 and torch.isfinite(rot_set.coords).all()
        )

    packed_dna = pack_rotamers(
        dna_pose, beta2016_score_function(device=dev), _na_task(dna_pose, 0), seed=7
    )
    assert packed_dna.coords.shape == dna_pose.coords.shape
    assert torch.isfinite(packed_dna.coords).all()

    prot_pose = tmol.pose_stack_from_file(
        ubq_pdb, device=dev, residue_end=3, optimize_hydrogens=False
    )
    assert int(_rots(prot_pose, _na_task(prot_pose, 0)).n_rots_for_pose[0]) == 3
