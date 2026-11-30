# Style guide

Version: 4

These rules apply to code under `tmol/`. The API and review rules are enforced on the
[public API](#what-counts-as-public) only, but should serve as guidelines for the entire codebase. The formatting rules (`black`, etc) cover all code. Rules marked **Checked** are enforced by
pre-commit, so a violation fails the commit; rules marked **Review** are
checked by reviewers; [provisional rules](#provisional-rules) are proposals
that are reported only on request.

Run the checks before committing:

```bash
pre-commit run --all-files
python scripts/check_api_style.py   # the checked API rules alone, in under a second
python scripts/check_api_style.py --extended   # also report provisional rules
```

## What counts as public

A name is public when it is listed in an `__all__` of a `tmol` package, along
with the public methods and fields of public classes. Implementation modules
are underscore-prefixed (`tmol/pose/_pose_stack.py`) and their objects are
re-exported through a package `__init__.py`. Helpers that are not exported
start with `_`.

The API rules below apply only to public names. Private helpers may use
local abbreviations, but prefer the vocabulary there too.

## Formatting

| ID | Rule | Enforcement | Why |
|---|---|---|---|
| FMT1 | Format Python with Black. | Checked (`black`) | [why](#why-fmt1) |
| FMT2 | Pass Flake8 with the repository's `.flake8` configuration. | Checked (`flake8`) | [why](#why-fmt2) |
| FMT3 | Format C++ and CUDA with clang-format. | Checked (`clang-format`) | [why](#why-fmt3) |

## API rules

### API011: public signatures are fully annotated

**Checked** ([why](#why-api011)). Every parameter of a public function or
method has a type annotation, including `*args` and parameters whose names
start with `_`. Every public function and method has a return annotation,
except `__init__`. Write `-> None` when nothing is returned.

Exempt: `self`, `cls`, and the `**` parameter (`**kwargs`), which usually
forwards options to another function whose own signature documents them.

```python
# Don't: the return type is unannotated
def pose_stack_from_file(
    source: StructureSource, device: torch.device, **kwargs
): ...

# Do
def pose_stack_from_file(
    source: StructureSource, device: torch.device, **kwargs
) -> PoseStack: ...
```

String annotations (`"PoseStack"`) count, so a type needed only for its
annotation can be imported under `typing.TYPE_CHECKING` to avoid import
cycles. Use `typing.Any` when a parameter really does take anything; it says
so on purpose, where a missing annotation says nothing.

### API001: no one- or two-character public names

**Checked** ([why](#why-api001)). Function, method, parameter and field names in the public API
are longer than two characters.

```python
# Don't
def run_kin_min(pose_stack, sfxn, ff, mm): ...
def set_weight(self, st, weight): ...

# Do
def run_kin_min(pose_stack, sfxn, fold_forest, move_map): ...
def set_weight(self, score_type, weight): ...
```

Allowed exceptions, because each is the established term rather than an
abbreviation:

| Name | Why |
|---|---|
| `ph` | pH |
| `to` | `.to(device)`, matching `torch.Tensor.to` |

### API002: no banned abbreviations

**Checked** ([why](#why-api002)). These may not appear in a public name:

| Banned | Write instead | Applies to |
|---|---|---|
| `mc` | `mainchain` | any underscore-separated part of a name |
| `sc` | `sidechain` | any part |
| `mcsc` | `mainchain_or_sidechain` | any part |
| `mcs`, `scs` | `mainchain_torsions`, `sidechain_torsions` | any part |
| `torch_device` | `device` | whole name |
| `co` | `canonical_ordering` | whole name |
| `ff` | `fold_forest` | whole name |
| `mm` | `move_map` | whole name |
| `fn` | `constraint_function` | whole name |
| `st` | `score_type` | whole name |
| `rt` | `residue_type` | whole name |
| `bt` | `block_type` | whole name |

```python
# Don't
move_map.set_move_all_mc_tors_for_blocks(mask)
# Do
move_map.set_move_all_mainchain_torsions_for_blocks(mask)
```

### API003: `param_db` before `device`

**Checked** ([why](#why-api003)). A signature that takes both lists the parameter database first.

```python
# Don't
def make_thing(device, param_db=None): ...
# Do
def make_thing(param_db, device): ...
```

### API004: names follow types

**Checked** ([why](#why-api004)). A parameter annotated with one of these types uses the matching
name. A suffixed name is allowed where a signature needs to tell two objects
of the same type apart.

| Type | Name | Also allowed |
|---|---|---|
| `ParameterDatabase` | `param_db` | — |
| `torch.device` | `device` | `*_device`, such as `anneal_device` (never `torch_device`) |
| `PoseStack` | `pose_stack` | `*_pose_stack`, such as `orig_pose_stack` |

Container annotations such as `list[PoseStack]` are exempt; name those as
plurals (`pose_stacks`).

### Vocabulary

Use these names for these objects in public signatures and fields:

| Object | Name |
|---|---|
| `PoseStack` | `pose_stack` |
| `ParameterDatabase` | `param_db` |
| `torch.device` | `device` |
| `CanonicalOrdering` | `canonical_ordering` |
| `FoldForest` | `fold_forest` |
| `MoveMap` | `move_map` |
| `ScoreType` | `score_type` |
| Constraint scoring function | `constraint_function` |
| `RefinedResidueType` in sampler methods | `residue_type` |
| Main chain / side chain | `mainchain` / `sidechain` |
| Integer chain index tensor | `chain_id` (as on `PoseStack`; don't use it for string chain labels) |

## Provisional rules

Provisional rules are proposed but not yet enforced. Pre-commit ignores them;
`python scripts/check_api_style.py --extended` reports them alongside the
checked rules, without failing and without adding them to the baseline. Follow
them in new code where you can, so existing code is the only thing left to
change when a rule is adopted.

To adopt a provisional rule, move it into [API rules](#api-rules), fix or baseline
the existing violations, and bump the version.

Rules marked **Provisional; review** can't be checked from the code, so
`--extended` doesn't report them either. To adopt one, move it into the table
in [Conventions checked in review](#conventions-checked-in-review).

### API005: boolean options are keyword-only (provisional)

**Provisional** ([why](#why-api005)). A boolean parameter with a default value in a public signature is
keyword-only: put `*` before the first one. Every parameter after the `*` is
then keyword-only as well.

```python
# Don't
def pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=None): ...
pack_rotamers(pose_stack, sfxn, task, True)  # True what?

# Do
def pack_rotamers(pose_stack, sfxn, task, *, verbose=False, seed=None): ...
pack_rotamers(pose_stack, sfxn, task, verbose=True)
```

A parameter counts as boolean when it is annotated `bool`, `Optional[bool]` or
`bool | None`, or is unannotated with a `True` or `False` default. Exempt:

- a method whose only parameter is the boolean, such as
  `PackerTask.or_bump_check(setting)`, where the value is the subject of the
  call. Constructors are not exempt: `PackerPalette(True)` doesn't say what
  `True` turns on;
- parameters whose names start with `_`.

Not yet decided: whether unions such as `cuda_graph: bool | str` count.

### API006: no negative flags (provisional)

**Provisional** ([why](#why-api006)). A boolean parameter or field in the
public API names the behaviour it turns on, not the one it turns off. Its name
does not start with `no_`, `not_`, `disable_`, `dont_`, `without_` or `skip_`.
Flip the meaning and the default instead.

```python
# Don't
def build(structure, no_optH: bool = False): ...
build(structure, no_optH=False)  # does this optimize hydrogens? (yes)

# Do
def build(structure, optimize_hydrogens: bool = True): ...
build(structure, optimize_hydrogens=False)
```

A name counts as boolean on the same terms as API005, and fields count when
annotated `bool`. Words that merely begin with "non", such as `non_ideal` or
`noncanonical_design`, are not flagged: they name a property, not the absence
of a behaviour.

Not yet decided: the positive name for `no_optH`. The atom37 builder already
uses `opt_h`; `optimize_hydrogens` would also satisfy API001 and API002.

### API007: `device` is required and comes before defaulted parameters (provisional)

**Provisional** ([why](#why-api007)). A public parameter named `device` has no
default and comes before every parameter that has one. A public field named
`device` has no default. A caller who forgets the device then gets a
`TypeError` at the call, not a CPU tensor that fails later against their GPU
tensors.

```python
# Don't
def extended_pose_stack_from_sequences(seqs, device=None, param_db=None): ...
extended_pose_stack_from_sequences(seqs)  # silently builds on the CPU

def build(structure, param_db=None, *, device): ...

# Do
def extended_pose_stack_from_sequences(seqs, device, param_db=None): ...
def beta2016_score_function(device, param_db=None): ...
def pose_stack_from_file(source, device, format=None): ...
```

`torch_device` is checked the same way until it is renamed (API002). Names
ending in `_device`, such as `anneal_device`, are exempt: they choose where
part of the work runs, not where the results live, and their natural default
is the device of the inputs.

Adopting this rule narrows API003 to signatures where `param_db` and `device`
are both required. A required `device` can't follow an optional `param_db`,
so `beta2016_score_function(device, param_db=None)` is correct as it is.

### API008: inputs on different devices fail early (provisional, review)

**Provisional; review** ([why](#why-api008)). A public function that takes
`device` together with an argument that already lives on a device (a
`PoseStack`, a `PoseBuildContext`, a `ConstraintSet`, a `MoveMap`, a rendered
scoring module), or that takes two such arguments, checks that the devices
agree before doing any work. If they don't, it raises a `ValueError` naming
both arguments and both devices. It never moves either one silently. Compare
devices after `tmol.utility._device.resolve_device`, so that `cuda` and
`cuda:0` count as the same device.

```python
# Don't: fails later inside a kernel, or quietly copies the context
def build(seqs, device, context=None): ...

# Do
context_device = context.packed_block_types.device
if resolve_device(context_device) != resolve_device(device):
    raise ValueError(f"context was built for {context_device} but device is {device}")
```

### API009: no fixed device for tensors that reach the caller (provisional, review)

**Provisional; review** ([why](#why-api009)). A tensor that a public function
returns, stores on an object it returns, or combines with the caller's tensors
is created on `device` or on the device of an input. It is never created on a
literal `"cpu"` or `torch.device("cpu")`. A fixed device is fine for work
that stays on the host, such as lookup tables built with numpy or values read
back with `.item()` or `.tolist()`; add a comment saying why it is on the CPU.

### API010: standard argument order (provisional)

**Provisional** ([why](#why-api010)). Public parameters come in this order of
groups. A signature can skip any group.

| # | Group | Typical names | Checked |
|---|---|---|---|
| 1 | Primary input: what the function operates on or converts | `pose_stack`, `biotite_structure`, `atom_array`, `source`, `path`, `seqs`, `smiles` | `pose_stack`, `biotite_structure`, `atom_array` |
| 2 | Operators, in pipeline order | `score_function` → `task` → `fold_forest` → `move_map` | yes |
| 3 | Addressing, from coarse to fine | `pose_index` → `block` → atom or torsion; `pose_selection` → `block_selection` → `dof_selection` | review |
| 4 | The value applied to what was addressed | `value`, `new_identity`, `sequence` | review |
| 5 | Environment | `param_db`, then `device` | after other required parameters |
| 6 | Options, in this order: behaviour, randomness, performance, output | `ph`, `strict_*`, `res_name` → `seed` → `cuda_graph`, `anneal_device` → `verbose`, `return_*` | review |
| 7 | Private parameters | `_filter_missing_mainchain` | yes |

```python
# Don't
def block_energies(score_function, pose_stack, score_type, pose, blocks): ...
def create_empty(device, n_poses): ...

# Do
def pack_rotamers(pose_stack, sfxn, task, *, verbose=False, seed=None): ...
def set_move_all_named_torsions_for_blocks(pose_selection, block_selection, value): ...
def from_sfxn_file(path, param_db, device): ...
```

Group 5 has two refinements:

- When `param_db` is the primary input, as in
  `inject_params_file(param_db, path)`, it goes first, in group 1.
- `param_db` comes before `device` only when both are required (API003). A
  required `device` can't follow an optional `param_db` (API007), so
  `beta2016_score_function(device, param_db=None)` is correct.

The order of keyword-only options (API005) affects readability but not
callers, so group 6 is the weakest part of the rule.

`--extended` reports three things: a known name from groups 1 and 2 placed after
a later group, a required parameter placed after `param_db` or `device`, and a
public parameter placed after a private one.

## Conventions checked in review

These conventions are checked by people in code review, not by
`scripts/check_api_style.py`. Each depends on intent that can't be read from
the code, such as whether a function is a converter, whether a docstring
explains anything, or whether an object is meant to be public, so an automated
check would either miss violations or flag correct code. Apply them to the
code you add or change.

| ID | Rule | Why |
|---|---|---|
| REV1 | Name converters `<output>_from_<input>`: `pose_stack_from_file`, `atom_array_from_pose_stack`, `file_from_pose_stack`. | [why](#why-rev1) |
| REV2 | Give public modules, classes and functions Google- or NumPy-style docstrings; they become the API reference (see the {doc}`contributor guide </contributor_guide>`). | [why](#why-rev2) |
| REV3 | When renaming a public name, update every in-repo caller, test, doc page, tutorial notebook and agent skill in the same change. | [why](#why-rev3) |
| REV4 | Export public objects through an `__all__`. Keep everything else underscore-prefixed. | [why](#why-rev4) |

## Reasoning

Why each rule exists. When a case seems to call for breaking a rule, check
it against the reasoning here; if the reasoning doesn't apply, propose
changing the rule rather than working around it.

### Why FMT1

**Black.** Formatting decided by a tool can't be argued about in review, and
diffs show only real changes rather than re-wrapped lines. It also means code
written by an agent and by a person looks the same.

### Why FMT2

**Flake8.** It catches real mistakes cheaply: undefined and unused names,
shadowed imports, unreachable code. The repository's configuration turns off
checks that conflict with Black, and E711, because `x != None` is a legitimate
element-wise comparison on tensors and arrays.

### Why FMT3

**clang-format.** TMol's C++ and CUDA kernels live next to their Python modules
and are reviewed together, so they get the same mechanical formatting for the
same reasons as FMT1.

### Why API011

**Public signatures are fully annotated.** Annotations are the part of a
signature that tells a caller what to pass without reading the body: whether
`source` takes a path or an open file, or whether a function returns a pose
stack or a tuple. Sphinx copies them into the API reference, editors use them
for completion and for flagging wrong arguments, and agents read them to
choose calls. In TMol, 281 of the 478 public callables were missing at least
one when this rule was written, so the rule is checked rather than left to
review, and the existing gaps are in the baseline.

The checker only requires that an annotation is present. It does not check
that the annotation is right; a type checker such as mypy or pyright would be
needed for that.

### Why API001

**No one- or two-character names.** A name that short can't be understood
without opening the documentation: before this rule, `run_kin_min` took `ff`
and `mm`, `ScoreFunction.set_weight` took `st`, and
`atom_array_from_pose_stack` took `co`. TMol is used from notebooks by
scientists and by agents that read signatures, and both rely on names saying
what they are. The allowed exceptions are established terms (pH, PyTorch's
`.to`), not abbreviations.

### Why API002

**No banned abbreviations.** Each banned form had a spelled-out twin elsewhere
in the same API: `MoveMap` had `set_move_all_mc_tors_for_blocks` next to
`set_move_all_named_torsions_for_blocks`, and some functions took
`torch_device` while the rest took `device`. With one spelling per concept,
names can be guessed, and searching for `sidechain` finds every use. `mc` and
`sc` in particular are opaque outside Rosetta-style code.

### Why API003

**`param_db` before `device`.** 47 of the 53 signatures that take both already
put the database first. A consistent order lets callers rely on position; with
mixed orders, a device passed positionally to one function lands in another
function's `param_db` slot.

### Why API004

**Names follow types.** The same object should have the same name everywhere,
so code reads the same across modules and keyword arguments carry over from one
function to the next. Before this rule a `PoseStack` was called `pose_stack`,
`poses`, `systems` or `ps` depending on the file. Tying the name to the type
annotation also makes the rule checkable without guessing what a parameter
holds. The suffix form exists because some signatures take two objects of one
type (`anneal_device` alongside `device`).

### Why API005

**Keyword-only booleans (provisional).** A positional flag is unreadable at the
call site: in `pose_stack_from_atom37_and_topology(coords, topology, context,
True)`, nothing says what `True` does. Adjacent flags such as `no_optH` and
`backprop_compatible_rebuild` can be swapped by mistake with no error.
Keyword-only flags also make later changes safe: renaming or reordering a flag
then fails loudly with a `TypeError` instead of silently changing what existing
calls do, which matters while negative flags like `no_optH` are under
discussion. A setter's single argument is exempt because there the value is the
subject of the call.

### Why API006

**No negative flags (provisional).** A negative flag makes callers and readers
undo a double negative: `no_optH=False` means "do optimize hydrogens", and code
that branches on it reads `if not no_optH`. Positive names make the default
behaviour explicit in the signature (`optimize_hydrogens=True`) and keep the
option's name the same as the feature's name in docs and logs. TMol already
spells the same option both ways, `no_optH=False` in the atom37 functions and
`opt_h=True` on the atom37 builder, which shows how easily the two drift
apart; one rule picks a direction.

### Why API007

**`device` is required and comes before defaulted parameters (provisional).**
The failure it prevents: a caller does everything on CUDA, forgets `device`
on one call, and that call builds its tensors on the CPU. The error appears
later, as "Expected all tensors to be on the same device", far from the call
that caused it. With `device` required, the forgotten argument is a
`TypeError` at that call.

Putting `device` before every defaulted parameter is what lets it be required
in Python, which doesn't allow a required parameter after one with a default.
It also keeps the input first, as in `pose_stack_from_file(source, device)`,
and matches the existing `beta2016_score_function(device, param_db=None)`
and biotite builders.

Two alternatives were considered:

- **`device` is always the first parameter.** Only 4 of the roughly 48 public
  signatures that take `device` do this today. It would reorder the rest and
  reverse API003, and it puts a setting ahead of the input, as in
  `pose_stack_from_file(device, "input.pdb")`.
- **`device=None` means "use the device of another argument", and raises if
  there is none.** This keeps `device` optional where a context or pose stack
  already fixes it. But nothing in the signature tells the caller, and the
  checker can't verify it, because the fallback often lives in a private
  helper.

### Why API008

**Inputs on different devices fail early (provisional, review).** A required
`device` can still disagree with an argument that is already on a device. If
nothing checks them at the start, the mismatch shows up deep inside a kernel,
or one input is copied between host and GPU without the caller knowing.
Checking at the start turns either into an error that names the two
arguments. It is a review rule because the checker can't tell which arguments
carry a device or whether the function compares them.

### Why API009

**No fixed device for tensors that reach the caller (provisional, review).**
API007 covers the caller forgetting the device. This covers the other source
of mismatches: TMol itself putting a tensor on the CPU whatever the caller
asked for. It is a review rule because many hard-coded CPU tensors in TMol
are deliberate host-side tables, and telling them apart from mistakes means
following where the tensor goes.

### Why API010

**Standard argument order (provisional).** With one order across the API,
callers can guess a signature they haven't seen, and a positional argument
can't land in the wrong slot because a neighbouring function orders the same
names differently. The order is taken from the 333 public signatures in TMol
when the rule was written, not invented:

- `pose_stack` is the first parameter in 73 of 75 signatures that take it.
- Operators follow the pipeline: `pack_rotamers(pose_stack, sfxn, task)` and
  `run_kin_min(pose_stack, sfxn, fold_forest, move_map)`.
- All 11 `MoveMap` setters take `pose_selection`, then `block_selection`, then
  `dof_selection`, then `value`.
- `param_db` comes before `device` in 17 of 19 signatures, and `device` comes
  after the other required parameters, such as `active_block_types`, in all
  15 `PackedBlockTypes` helpers.
- Among options, `ph` comes before `seed` in all 6 ligand helpers, and
  `verbose` and `return_*` come last.

The checked part covers only names whose role is unambiguous. Addressing,
values and options are left to review, because the same name (`path`,
`block`, `sequence`) can play different roles in different functions.

### Why REV1

**`<output>_from_<input>`.** Most converters already follow it, so a user who
knows the input and output types can guess the function name, and the reverse
conversion is easy to find (`atom_array_from_pose_stack`,
`pose_stack_from_atom_array`).

### Why REV2

**Docstrings.** The API reference pages are generated from docstrings, so a
missing or unstructured docstring is a missing or broken reference page. A
consistent style lets Sphinx render parameters and return values as structured
fields.

### Why REV3

**Complete renames.** A partial rename leaves something broken that no unit
test catches: tutorial notebooks only run in their own CI job, and agent skills
are instructions that silently go out of date. Doing the whole rename in one
change also keeps the old name from lingering as a second spelling, which
API002 and API004 exist to prevent.

### Why REV4

**`__all__` and underscores.** They tell users what is supported and what may
change without notice. The style checker also uses `__all__` to find the public
API, so an object missing from `__all__` escapes the API rules.

## Versioning

The version at the top of this page and `STYLE_GUIDE_VERSION` in
`scripts/check_api_style.py` must match, and the checker also stores a
fingerprint of the [API rules](#api-rules) and [Provisional rules](#provisional-rules)
sections. If the two disagree, the checker
stops with an error instead of checking against rules it doesn't implement.

To change a checked rule:

1. Edit the API rules or Provisional rules section and increase the version
   number above by one.
2. Update the checker to implement the change.
3. Set `STYLE_GUIDE_VERSION` to the new number and `STYLE_GUIDE_FINGERPRINT`
   to the output of `python scripts/check_api_style.py --guide-fingerprint`.

Edits outside those two sections don't change the fingerprint and need no
version bump.

## The baseline

`scripts/api_style_baseline.txt` lists violations that existed before the
checked rules did. The check fails only on violations not in that file, so old
code doesn't block commits while new code has to follow the rules.

- To fix a baselined violation, fix the code, then run
  `python scripts/check_api_style.py --update-baseline`. The check reminds you
  when the file has entries that are already fixed.
- Never add an entry by hand to get a new violation past the check. If a rule
  is wrong for a case, change the rule (and this page) instead.
- `python scripts/check_api_style.py --all` shows every violation, including
  baselined ones.

## Open decisions

These are inconsistent in the current API but have no agreed convention yet.
Until one is agreed, match the code around your change and don't add a third
variant.

- `sfxn` vs `score_function` for `ScoreFunction` parameters.
- `pose_ind` vs `pose_index` (and `block_ind` vs `block`) for indices.
- Names for PDB-space labels: `chain` vs `chain_label` for chain letters,
  `residue_id` for residue labels with insertion codes, `atom_name` for atom
  names.
- `res_*` vs `residue_*`, and `tor` vs `torsion`.
- Whether non-boolean options after the main arguments are keyword-only
  (boolean options are covered by provisional rule API005).
- The positive replacement name for `no_optH` (negative flags themselves are
  covered by provisional rule API006).
- Whether `get_` prefixes accessors (`get_sequence` vs `residue_label`).
- Whether renamed public parameters keep a deprecated alias for a release.
- Whether the sampler and energy-term extension classes are public API; their
  methods use internal abbreviations (`gbt`, `kto`, `bt_inds`).
