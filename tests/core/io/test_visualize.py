"""Pure-Python tests for notebook visualization helpers."""

from __future__ import annotations

import builtins
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import biotite.structure as struc
import numpy
import pytest

from tmol_core.io import visualize as visualize


def _atom_array() -> struc.AtomArray:
    atoms = struc.AtomArray(3)
    atoms.coord = numpy.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.1, 1.2, 0.0]])
    atoms.chain_id = numpy.array(["A", "A", "A"])
    atoms.res_id = numpy.array([1, 1, 1])
    atoms.res_name = numpy.array(["GLY", "GLY", "GLY"])
    atoms.atom_name = numpy.array(["N", "CA", "C"])
    atoms.element = numpy.array(["N", "C", "C"])
    atoms.hetero = numpy.array([False, False, False])
    return atoms


def _stub_display(monkeypatch, viewer=None):
    display = SimpleNamespace(HTML=lambda data: SimpleNamespace(data=data))
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(display=display))
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    monkeypatch.setitem(
        sys.modules,
        "py3Dmol",
        SimpleNamespace(view=lambda **kwargs: _Viewer() if viewer is None else viewer),
    )


class _Viewer:
    def __init__(self):
        self.models, self.styles, self.added_styles = [], [], []

    def addModel(self, text, file_format):
        self.models.append((text, file_format))

    def setBackgroundColor(self, color):
        self.background = color

    def setStyle(self, selection, style):
        self.styles.append((selection, style))

    def addStyle(self, selection, style):
        self.added_styles.append((selection, style))

    def setHoverable(self, *args):
        self.hover = args

    def zoomTo(self, *args):
        self.zoom = args

    def _make_html(self):
        return '<div class="mock-py3dmol-viewer"></div>'


def test_module_import_does_not_require_display_dependencies(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_tmol_visualize_lazy_test", Path(visualize.__file__)
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "py3Dmol" or name.startswith("IPython"):
            raise AssertionError(f"optional dependency imported eagerly: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    spec.loader.exec_module(module)


def test_biotite_atom_array_and_stack_are_written_as_pdb():
    atoms = _atom_array()
    pdb_text = visualize._pdb_text(atoms)
    assert " GLY A   1" in pdb_text
    assert len(visualize._first_model_atom_serials(pdb_text)) == len(atoms)
    stack_text = visualize._pdb_text(struc.stack([atoms, atoms.copy()]))
    assert "MODEL        1" in stack_text and "MODEL        2" in stack_text


def test_view_highlights_validated_biotite_mask(monkeypatch):
    viewer = _Viewer()
    _stub_display(monkeypatch, viewer=viewer)
    result = visualize.view(
        _atom_array(),
        highlighted=numpy.array([False, True, False]),
        show_hover=False,
    )
    assert result is viewer and viewer.models[0][1] == "pdb"
    selection, style = viewer.added_styles[-1]
    assert selection == {"serial": [2]} and set(style) == {"stick", "sphere"}


@pytest.mark.parametrize(
    ("mask", "error"),
    [
        ([True, False], ValueError),
        ([1, 0, 0], TypeError),
        ([[True, False, False]], ValueError),
    ],
)
def test_view_rejects_invalid_highlight_masks(monkeypatch, mask, error):
    _stub_display(monkeypatch)
    with pytest.raises(error):
        visualize.view(_atom_array(), highlighted=mask, show_hover=False)


def test_switchable_view_escapes_payload_and_uses_unique_ids(monkeypatch):
    _stub_display(monkeypatch)
    unsafe = "</script><img src=x onerror=alert(1)>"
    first = visualize.switchable_view({"before": "ATOM\n"}, notes={"before": unsafe})
    second = visualize.switchable_view({"before": "ATOM\n"})
    assert unsafe not in first.data and "&lt;/script&gt;" in first.data
    m1 = re.search(r'id="(tmol-switch-[a-f0-9]+)"', first.data)
    m2 = re.search(r'id="(tmol-switch-[a-f0-9]+)"', second.data)
    assert m1 is not None and m2 is not None and m1.group(1) != m2.group(1)
    for snippet in (
        "mock-py3dmol-viewer",
        "visibility:visible",
        "window.dispatchEvent(new Event('resize'))",
    ):
        assert snippet in first.data


def test_selection_gallery_uses_one_switchable_viewer_and_escapes_payload(monkeypatch):
    _stub_display(monkeypatch)
    atoms = _atom_array()
    unsafe_label, unsafe_note = "</script><selected>", "</script><note>"
    g1 = visualize.selection_gallery(
        atoms,
        {
            unsafe_label: numpy.array([False, True, False]),
            "all": numpy.array([True, True, True]),
        },
        notes={unsafe_label: unsafe_note},
    )
    g2 = visualize.selection_gallery(
        atoms, {"other": numpy.array([True, False, False])}
    )
    assert unsafe_label not in g1.data and unsafe_note not in g1.data
    for snippet in (
        r"\u003c/script\u003e\u003cselected\u003e",
        r"\u003c/script\u003e\u003cnote\u003e",
        '"serials": [2]',
        '"serials": [1, 2, 3]',
        "viewer.zoomTo(selection, 400)",
        "noteElement.textContent = preset.note",
        'button.addEventListener("click"',
    ):
        assert snippet in g1.data
    assert g1.data.count("$3Dmol.createViewer") == 1
    gm1 = re.search(r'id="(tmol-selection-[a-f0-9]+)"', g1.data)
    gm2 = re.search(r'id="(tmol-selection-[a-f0-9]+)"', g2.data)
    assert gm1 is not None and gm2 is not None and gm1.group(1) != gm2.group(1)


def test_query_selection_uses_mask_method_when_available():
    class QueryArray:
        def __len__(self):
            return 3

        def mask(self, query):
            assert query == "chain A"
            return numpy.array([True, False, True])

    assert visualize._selection_mask(QueryArray(), "chain A", "protein") == [
        True,
        False,
        True,
    ]


def test_query_selection_requires_mask_method():
    with pytest.raises(TypeError, match=r"callable mask\(\)"):
        visualize._selection_mask(SimpleNamespace(mask=None), "chain A", "protein")
