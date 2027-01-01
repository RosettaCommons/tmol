"""Small, notebook-friendly visualization helpers for molecular structures."""

from __future__ import annotations

import json
import warnings
from html import escape
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping
from uuid import uuid4

if TYPE_CHECKING:
    from IPython.display import HTML
    from biotite.structure import AtomArray, AtomArrayStack

    PoseStack = Any
    StructureInput = PoseStack | AtomArray | AtomArrayStack | str | PathLike[str]
else:
    AtomArray = AtomArrayStack = PoseStack = StructureInput = Any


def _is_biotite(model: object, *, single: bool = False) -> bool:
    try:
        from biotite.structure import AtomArray, AtomArrayStack
    except ImportError:
        return False
    return isinstance(model, AtomArray if single else (AtomArray, AtomArrayStack))


def _import_py3dmol(caller: str):
    try:
        import py3Dmol
    except ImportError as exc:
        raise ImportError(
            f"tmol.{caller}() requires py3Dmol. Install it with "
            "`python -m pip install py3Dmol` or `python -m pip install -e '.[docs]'`."
        ) from exc
    return py3Dmol


def _biotite_to_pdb_string(model: AtomArray | AtomArrayStack) -> str:
    from tmol_core.io.structure_io import file_from_atom_array

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return file_from_atom_array(model, file_format="pdb")


def _pdb_text(model: StructureInput, *, _pose_to_atom_array=None) -> str:
    if isinstance(model, PathLike):
        return Path(model).read_text()
    if isinstance(model, str):
        p = Path(model)
        return p.read_text() if "\n" not in model and p.exists() else model
    if _is_biotite(model):
        return _biotite_to_pdb_string(model)
    if _pose_to_atom_array is None:
        from tmol_core.pose.pose_stack import PoseStack

        if isinstance(model, PoseStack):
            from tmol_core.io.structure_export import atom_array_from_pose_stack

            return _biotite_to_pdb_string(atom_array_from_pose_stack(model))
    elif (atom_array := _pose_to_atom_array(model)) is not NotImplemented:
        return _biotite_to_pdb_string(atom_array)
    raise TypeError(
        "Expected a PoseStack, Biotite AtomArray/AtomArrayStack, PDB text, "
        f"or a path to a PDB file; received {type(model)!r}"
    )


def _first_model_atom_serials(pdb_text: str) -> list[int]:
    serials, in_model = [], False
    for line in pdb_text.splitlines():
        if line.startswith("MODEL"):
            if in_model and serials:
                break
            in_model = True
        elif line.startswith("ENDMDL") and serials:
            break
        elif line.startswith(("ATOM  ", "HETATM")):
            try:
                serials.append(int(line[6:11]))
            except ValueError:
                serials.append(len(serials) + 1)
    return serials


def _boolean_mask(mask: object, expected_length: int, *, name: str) -> list[bool]:
    import numpy

    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    values = numpy.asarray(mask)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if values.dtype.kind != "b":
        raise TypeError(f"{name} must contain boolean values")
    if len(values) != expected_length:
        raise ValueError(
            f"{name} has length {len(values)}; expected {expected_length} atoms"
        )
    return values.tolist()


_SAFE_JSON_TABLE = str.maketrans(
    {
        "&": r"\u0026",
        "<": r"\u003c",
        ">": r"\u003e",
        "\u2028": r"\u2028",
        "\u2029": r"\u2029",
    }
)


def _safe_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False).translate(_SAFE_JSON_TABLE)


def _display_html(html: str):
    try:
        from IPython.display import HTML
    except ImportError as exc:
        raise ImportError(
            "switchable_view() and selection_gallery() require IPython."
        ) from exc
    return HTML(html)


def _add_hover_labels(viewer) -> None:
    hover_in = (
        "function(atom,viewer){if(!atom.label){atom.label=viewer.addLabel("
        "atom.chain+':'+atom.resn+'('+atom.resi+'):'+atom.atom+'(idx'+atom.serial+')',"
        '{position:atom,backgroundColor:"white",fontColor:"black"});}}'
    )
    hover_out = "function(atom,viewer){if(atom.label){viewer.removeLabel(atom.label);delete atom.label;}}"
    viewer.setHoverable({}, True, hover_in, hover_out)


def view(
    model: StructureInput,
    *,
    width: int = 720,
    height: int = 420,
    style: Literal["cartoon", "stick"] = "cartoon",
    background_color: str = "white",
    cartoon_color: str = "spectrum",
    zoom_to: dict | None = None,
    highlighted: object | None = None,
    highlight_color: str = "#e83e8c",
    show_sidechains: bool = True,
    show_heteroatoms: bool = True,
    show_hover: bool = True,
    _pose_to_atom_array: Any = None,
) -> Any:
    """Create a draggable py3Dmol viewer for a molecular structure."""
    py3Dmol = _import_py3dmol("view")
    pdb_text = _pdb_text(model, _pose_to_atom_array=_pose_to_atom_array)
    highlighted_serials = []
    if highlighted is not None:
        serials = _first_model_atom_serials(pdb_text)
        mask = _boolean_mask(highlighted, len(serials), name="highlighted")
        highlighted_serials = [s for s, sel in zip(serials, mask) if sel]
    viewer = py3Dmol.view(width=width, height=height)
    viewer.addModel(pdb_text, "pdb")
    viewer.setBackgroundColor(background_color)

    if style == "stick":
        viewer.setStyle({}, {"stick": {"colorscheme": "greenCarbon", "radius": 0.18}})
    elif style == "cartoon":
        viewer.setStyle({}, {"cartoon": {"color": cartoon_color}})
        if show_sidechains:
            viewer.addStyle(
                {"not": {"hetflag": True}}, {"stick": {"radius": 0.08, "opacity": 0.55}}
            )
    else:
        raise ValueError("style must be either 'cartoon' or 'stick'")

    if show_heteroatoms:
        viewer.setStyle(
            {"hetflag": True},
            {"stick": {"colorscheme": "orangeCarbon", "radius": 0.22}},
        )
    if highlighted_serials:
        viewer.addStyle(
            {"serial": highlighted_serials},
            {
                "stick": {"color": highlight_color, "radius": 0.28},
                "sphere": {"color": highlight_color, "radius": 0.45},
            },
        )
    if show_hover:
        _add_hover_labels(viewer)
    viewer.zoomTo() if zoom_to is None else viewer.zoomTo(zoom_to)
    return viewer


def _panel_html(viewer: Any, note_html: str, *, visible: bool = False) -> str:
    make_html = getattr(viewer, "_make_html", None)
    if not callable(make_html):
        raise RuntimeError("The installed py3Dmol version cannot render HTML")
    vis = "visible" if visible else "hidden"
    return (
        f'\n<section class="tmol-switch-panel" style="position:absolute;inset:0;visibility:{vis}">\n'
        f'  <div class="tmol-viewer-note">{note_html}</div>\n'
        f"  {make_html()}\n</section>"
    )


def _render_panel_switcher(
    prefix: str,
    select_label: str,
    structures: Mapping[str, StructureInput],
    notes: Mapping[str, str] | None,
    *,
    width: int,
    height: int,
    _pose_to_atom_array: Any,
    extra_builder: Any = None,
    overlay_labels: list[str] | None = None,
    default: str = "both",
    first_visible: bool = False,
):
    notes = notes or {}
    view_kw = dict(width=width, height=height, _pose_to_atom_array=_pose_to_atom_array)
    panels, option_entries = [], []
    for i, (lbl, model) in enumerate(structures.items()):
        viewer = view(model, **view_kw)
        option_entries.append((i, lbl))
        panels.append(
            _panel_html(
                viewer,
                escape(str(notes.get(lbl, ""))),
                visible=first_visible and i == 0,
            )
        )
    if extra_builder is not None:
        extra_lbl, extra_viewer, extra_note = extra_builder()
        panels.append(_panel_html(extra_viewer, extra_note))
        option_entries.append(
            (
                (
                    len(overlay_labels)
                    if overlay_labels is not None
                    else len(option_entries)
                ),
                extra_lbl,
            )
        )

    if overlay_labels is None:
        default_index = 0
    elif default not in ("both", *overlay_labels):
        raise ValueError(f"default must be 'both' or one of {overlay_labels!r}")
    else:
        default_index = (
            len(overlay_labels) if default == "both" else overlay_labels.index(default)
        )

    root_id = f"{prefix}-{uuid4().hex}"
    select_id = f"{root_id}-select"
    options = "".join(
        f'<option value="{idx}"{" selected" if idx == default_index else ""}>{escape(str(lbl))}</option>'
        for idx, lbl in option_entries
    )
    html = (
        f'\n<div class="tmol-switchable-view" id="{root_id}" style="max-width:{width}px">\n'
        f'  <label>{select_label}: <select id="{select_id}">{options}</select></label>\n'
        f'  <div style="position:relative;width:100%;height:{height + 32}px">{"".join(panels)}</div>\n'
        f"</div>\n<script>(() => {{\n"
        f"  const root = document.getElementById({json.dumps(root_id)});\n"
        f"  const select = document.getElementById({json.dumps(select_id)});\n"
        f"  const panels = root.querySelectorAll('.tmol-switch-panel');\n"
        f"  const show = (index) => {{ panels.forEach((p, i) => {{ p.style.visibility = i === index ? 'visible' : 'hidden'; }}); window.dispatchEvent(new Event('resize')); }};\n"
        f"  select.addEventListener('change', () => show(Number(select.value)));\n"
        f"  show({default_index});\n}})();</script>\n"
    )
    return _display_html(html)


def switchable_view(
    structures: Mapping[str, StructureInput],
    *,
    notes: Mapping[str, str] | None = None,
    width: int = 720,
    height: int = 420,
    _pose_to_atom_array: Any = None,
) -> HTML:
    """Return HTML that switches one 3Dmol viewer among labeled structures."""
    if not structures:
        raise ValueError("structures must contain at least one labeled structure")
    return _render_panel_switcher(
        "tmol-switch",
        "Structure",
        structures,
        notes,
        width=width,
        height=height,
        _pose_to_atom_array=_pose_to_atom_array,
        first_visible=True,
    )


def overlay_view(
    structures: Mapping[str, StructureInput],
    *,
    notes: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
    default: str = "both",
    width: int = 720,
    height: int = 420,
    _pose_to_atom_array: Any = None,
) -> HTML:
    """Compare two or more structures, with an option to overlay them all."""
    py3Dmol = _import_py3dmol("overlay_view")
    labels = list(structures)
    if len(labels) < 2:
        raise ValueError("overlay_view compares two or more structures")

    palette = ("#2563eb", "#f97316", "#16a34a", "#9333ea", "#dc2626", "#0891b2")
    cmap = {
        lbl: (colors or {}).get(lbl, palette[i % len(palette)])
        for i, lbl in enumerate(labels)
    }

    def _build_overlay():
        ov = py3Dmol.view(width=width, height=height)
        ov.setBackgroundColor("white")
        for idx, label in enumerate(labels):
            color = cmap[label]
            ov.addModel(
                _pdb_text(structures[label], _pose_to_atom_array=_pose_to_atom_array),
                "pdb",
            )
            ov.setStyle({"model": idx}, {"cartoon": {"color": color}})
            ov.addStyle(
                {"model": idx, "not": {"hetflag": True}},
                {"stick": {"color": color, "radius": 0.08, "opacity": 0.6}},
            )
            ov.setStyle(
                {"model": idx, "hetflag": True},
                {"stick": {"color": color, "radius": 0.22}},
            )
        _add_hover_labels(ov)
        ov.zoomTo()
        note = " vs. ".join(
            f'<span style="color:{cmap[lbl]}">{escape(str(lbl))}</span>'
            for lbl in labels
        )
        return ("Both" if len(labels) == 2 else "All", ov, note)

    return _render_panel_switcher(
        "tmol-overlay",
        "Show",
        structures,
        notes,
        width=width,
        height=height,
        _pose_to_atom_array=_pose_to_atom_array,
        extra_builder=_build_overlay,
        overlay_labels=labels,
        default=default,
    )


def _selection_mask(atom_array: AtomArray, selection: object, label: str) -> list[bool]:
    if isinstance(selection, str):
        query = getattr(atom_array, "mask", None)
        if not callable(query):
            raise TypeError(
                f"Selection {label!r} is a query string, but this AtomArray "
                "does not provide a callable mask() method"
            )
        selection = query(selection)
    return _boolean_mask(selection, len(atom_array), name=f"selection {label!r}")


def selection_gallery(
    atom_array: AtomArray,
    selections: Mapping[str, object],
    *,
    notes: Mapping[str, str] | None = None,
    width: int = 720,
    height: int = 420,
    highlight_color: str = "#e83e8c",
) -> HTML:
    """Return one interactive viewer for several labeled AtomArray selections."""
    if not _is_biotite(atom_array, single=True):
        raise TypeError("selection_gallery() expects a Biotite AtomArray")
    if not selections:
        raise ValueError("selections must contain at least one labeled selection")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    notes = notes or {}
    pdb_text = _biotite_to_pdb_string(atom_array)
    serials = _first_model_atom_serials(pdb_text)
    if len(serials) != len(atom_array):
        raise ValueError(
            "The serialized AtomArray atom count does not match the input array"
        )

    gallery = [
        {
            "label": (lbl := str(label)),
            "note": str(notes.get(label, "")),
            "serials": [
                s
                for s, sel in zip(serials, _selection_mask(atom_array, spec, lbl))
                if sel
            ],
        }
        for label, spec in selections.items()
    ]

    root_id = f"tmol-selection-{uuid4().hex}"
    controls_id, note_id, viewer_id = (
        f"{root_id}-{k}" for k in ("controls", "note", "viewer")
    )
    html = f"""
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"></script>
<style>
  #{root_id} {{ border: 1px solid var(--pst-color-border, #ccc); border-radius: 8px; max-width: {width}px; overflow: hidden; }}
  #{controls_id} {{ display: flex; flex-wrap: wrap; gap: 0.4rem; padding: 0.7rem; background: var(--pst-color-surface, #f4f4f4); }}
  #{controls_id} button {{ border: 1px solid var(--pst-color-border, #bbb); border-radius: 999px; background: var(--pst-color-on-surface, #fff); color: inherit; cursor: pointer; font-size: 0.85em; padding: 0.25rem 0.8rem; }}
  #{controls_id} button.active {{ color: #fff; }}
  #{note_id} {{ min-height: 1.4em; padding: 0.55rem 0.9rem; border-top: 1px solid var(--pst-color-border, #eee); }}
  #{viewer_id} {{ position: relative; width: 100%; height: {height}px; }}
  #{root_id} .tmol-selection-hint {{ font-size: 0.78em; opacity: 0.65; padding: 0.35rem 0.9rem; }}
</style>
<div id="{root_id}">
  <div id="{controls_id}"></div><div id="{note_id}"></div><div id="{viewer_id}"></div>
  <div class="tmol-selection-hint">pick a selection · drag to rotate · scroll to zoom · click a highlighted atom to label it</div>
</div>
<script>(() => {{
  const controls = document.getElementById({json.dumps(controls_id)}), noteElement = document.getElementById({json.dumps(note_id)}), viewerElement = document.getElementById({json.dumps(viewer_id)});
  const pdb = {_safe_json(pdb_text)}, presets = {_safe_json(gallery)}, highlightColor = {_safe_json(highlight_color)};
  function initialize() {{
    if (!window.$3Dmol) {{ window.setTimeout(initialize, 50); return; }}
    const viewer = window.$3Dmol.createViewer(viewerElement, {{backgroundColor: "white"}});
    viewer.addModel(pdb, "pdb");
    const buttons = presets.map((preset, index) => {{
      const button = document.createElement("button");
      button.type = "button"; button.textContent = preset.label;
      button.addEventListener("click", () => apply(index));
      controls.appendChild(button); return button;
    }});
    function apply(index) {{
      const preset = presets[index], selection = preset.serials.length ? {{serial: preset.serials}} : {{}};
      viewer.removeAllLabels(); viewer.setStyle({{}}, {{cartoon: {{color: "lightgrey", opacity: 0.55}}}});
      if (preset.serials.length) {{
        viewer.addStyle(selection, {{stick: {{color: highlightColor, radius: 0.18}}, sphere: {{color: highlightColor, radius: 0.35}}, cartoon: {{color: highlightColor}}}});
        viewer.setClickable(selection, true, (atom) => {{
          viewer.addLabel(atom.chain + ":" + atom.resn + atom.resi + ":" + atom.atom, {{position: atom, backgroundColor: "0x1b1b1b", backgroundOpacity: 0.85, fontColor: "white", fontSize: 11}});
          viewer.render();
        }});
      }}
      buttons.forEach((b, i) => {{ const active = i === index; b.className = active ? "active" : ""; b.style.backgroundColor = active ? highlightColor : ""; b.style.borderColor = active ? highlightColor : ""; }});
      noteElement.textContent = preset.note; viewer.zoomTo(selection, 400); viewer.render();
    }}
    apply(0);
  }}
  initialize();
}})();</script>
"""
    return _display_html(html)
