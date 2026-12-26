# Contributor guide

Set up an editable installation using {doc}`Development </user_guide/development>`.

## Documentation

For documentation, use `-e ".[dev,docs]"` in the
[local setup](user_guide/development.md#local-setup) command that installs
the matching core wheel. Sphinx imports TMol for the API reference, so the
native CPU extension must be available. A GPU is optional. Execute the
notebooks in `docs/tutorial/` before building the HTML.

```bash
python .github/scripts/smoke_tutorial_notebooks.py --write
make -C docs html
```

Rendered HTML is written to `docs/_build/html`.

nbsphinx does not execute notebooks during the Sphinx phase; the smoke command
above executes them first and writes the plots, tables, and viewer HTML that
Sphinx consumes. CI performs the same two-step notebook-and-Sphinx build.
The smoke command modifies notebook files locally. Do not commit its generated
outputs, execution counts, or execution metadata; clear them before committing.
CI checks that published tutorial notebooks contain only authored content.

### Adding a tutorial notebook

Put it in `docs/tutorial/` as `NN_name.ipynb` and add it to the gallery in
`docs/examples_index.rst`. CI finds notebooks by that pattern, so nothing else
needs registering. A tutorial must:

- copy the shared setup cell from an existing notebook. On Colab, call
  `setup_colab()` before `from notebook_setup import *` so the wheel is
  installed before TMol is imported. Then call `device, param_db = setup()`.
  [`notebook_setup.py`](tutorial/notebook_setup.py) installs TMol on Colab and
  provides the common TMol names, `data_path()` for the checked-in example
  structures, and the device and seed. Add new example files to its `FIXTURES`
  so Colab downloads them;
- carry an Open In Colab badge linking to itself, and the `accelerator: GPU`
  notebook metadata. `smoke_tutorial_notebooks.py` rejects a notebook without
  them;
- set `"tmol": {"gpu_smoke": true}` in the notebook metadata. Every tutorial
  runs on CUDA in CI as well as on CPU, because CPU-only runs hide
  device-mismatch bugs; a test enforces it. Tag cells that need a GPU with
  `gpu-only`.

## Writing documentation

- Lead with the operation or result. Put prerequisites next to the example.
- Use descriptive headings, short paragraphs, and runnable code.
- Keep caveats where they affect a decision. Link to shared conventions instead
  of repeating them on every page.
- Link to a tutorial or API page when it adds detail; avoid introductory link
  checklists and descriptions of what the page is about to explain.
- Keep notebook code, fixtures, outputs, and Colab setup consistent.

For tutorials, keep the explanation next to the operation it explains:

- Start with a concrete molecular question, the structure used to answer it,
  and the result the reader will produce. Give a short roadmap in execution order.
- Complete that story with a result check before optional extensions. Connect the
  final table or structure back to the opening question; do not promise a specific
  stochastic outcome or imply that a short run establishes convergence.
- Introduce each new object when it first appears. Distinguish residue labels
  from zero-based block indices, and state what a mask selects.
- Give each code cell one job: prepare inputs, calculate, or inspect a result.
  Prefer public APIs over manual edits to internal tensors.
- After a calculation, say what to look for in its table, plot, or viewer.
  Explain the reference and sign of a score difference before interpreting it.
- Keep modeling calls and movement controls visible. Tag lengthy plotting or
  measurement helpers with `collapse-code`; their outputs should remain open.
- Put advanced extensions after the first complete example. Keep necessary
  scientific limits beside the result rather than repeating them in every cell.
- Keep result tables focused on the comparison: use readable column labels and
  separate score summaries from geometry checks. State what the reader should
  compare before showing the table or plot.

## Code style

Follow the {doc}`style guide </style_guide>`. Pre-commit enforces its
formatting and checked API rules. For native changes, use the
[kernel layout and review checklist](style_guide.md#native-kernels-and-backend-architecture).

Pre-commit also checks that existing public signatures stay compatible. A
change that could break an existing call needs a migration entry: a row of the
release's migration table, which the check writes for you to complete. See
[Signature compatibility](style_guide.md#signature-compatibility) in the style
guide.

## Pull requests

Before opening a PR, add a [release note fragment](#release-notes) if the
change affects users, and run:

```bash
pre-commit run --all-files
pytest tmol/tests/ -v -k "not cuda"
python .github/scripts/smoke_tutorial_notebooks.py --write
make -C docs html
```

If your change touches CUDA kernels, packing, scoring terms, or minimization,
include the relevant GPU tests or explain why they were not run locally.

## Release notes

Release notes are built from fragments with
[towncrier](https://towncrier.readthedocs.io/). A pull request that changes
what users see adds one fragment to `changes/`, named
`+<short-name>.<type>.md`, for example `+ligand-logging.feature.md`, or
`<pull request>.<type>.md` if you already know the number; CI checks that a
numbered fragment uses its pull request's number. At release, each `+` fragment
is renamed after the pull request that added it, so the notes link to it; you
don't need to rename it. A number written in the name is kept even when the
change reaches the main branch inside another pull request, as in a stack. Write one or two sentences for users, in
Markdown.

| Type | For |
|---|---|
| `breaking` | A change that breaks existing calls |
| `deprecation` | A name or behaviour that still works but warns, and the release that removes it |
| `feature` | New functionality |
| `bugfix` | A fix to incorrect behaviour |
| `performance` | Faster or lighter, with the same results |
| `docs` | User-facing documentation and tutorials |

A `breaking` fragment is one row of the release's migration table, an existing
call, its replacement and what changed:

```markdown
| `pose_stack_from_file(path, device)` | `pose_stack_from_file(path, device=device)` | `device` is keyword-only |
```

Pre-commit rejects a name that starts with neither a number nor `+`, an empty
fragment, a heading, a code block (use inline code), and a `breaking` fragment
that isn't one table row with every cell filled in. The "Release notes" check on each
pull request fails until the pull request adds a fragment. Internal changes, such as refactors, tests and CI, need none: label
the pull request `skip-release-notes` and the check is skipped. Preview the
notes for the pending fragments with:

```bash
towncrier build --draft --version NEXT
```

## Making a release

1. Set the new version in `pyproject.toml`, both as `version` and in the
   `tmol-ops-cu12==` and `tmol-ops-cu13==` pins of its `cu12` and `cu13`
   extras, and the version and `tmol==` pin in `packages/cu12/pyproject.toml`
   and `packages/cu13/pyproject.toml`.
2. Run `python scripts/name_release_fragments.py`. It renames each
   `+<name>.<type>.md` fragment after the pull request whose commit added it,
   read from the `(#N)` in the squash-merge subject, and lists any it can't
   name, such as fragments from rebase-merged pull requests; rename those by
   hand if you know the number, or they keep no link. Use `--dry-run` to
   preview.
3. Run `towncrier build --version X.Y.Z --yes`. It writes
   `docs/release_notes/X.Y.Z.md` from the fragments and removes them.
4. Add a short introduction under the title of the new notes, edit the
   generated text where needed, and add the file to the release notes in
   `docs/index.rst`.
5. Label the release pull request `skip-release-notes`, merge it, then push the
   tag `vX.Y.Z`. The publish workflow uses the notes file as the GitHub release
   text.
6. Once the wheels are published, point the Colab tutorials at them: set
   `TMOL_RELEASE` in `docs/tutorial/notebook_setup.py`, and the version the
   setup installs in `docs/installation.md` and
   `docs/tutorial/01_tmol_tutorial.ipynb`. Colab needs published wheels, so
   these stay on the previous release until then.

## API documentation

API pages under `docs/api/` use `sphinx.ext.autodoc`. Public modules should have
useful module, class, and function docstrings because those docstrings become
the reference documentation.

Use Google or NumPy-style docstrings.

## Agent skills

Keep `skills/` instructions consistent with public commands and APIs. Link to
the docs for explanations. When behavior changes, update the skill, its card,
and its eval case together. See
{doc}`Agent skills </agent_skills>` for the catalog.

```{toctree}
:hidden:

Development <user_guide/development>
Style guide <style_guide>
Agent skills <agent_skills>
```
