# Style guide

Version: 11

These rules apply to code under `tmol/`. The API and review rules are enforced on the
[public API](#what-counts-as-public) only, but should serve as guidelines for the entire codebase. The formatting rules (`black`, etc) cover all code. Rules marked **Checked** are enforced by
pre-commit, so a violation fails the commit; rules marked **Review** are
checked by reviewers; [provisional rules](#provisional-rules) are proposals
that are reported only on request.

Each rule has a collapsed **Reasoning** block that explains it. When a case seems
to call for breaking a rule, read it first; if the reasoning doesn't apply,
propose changing the rule rather than working around it.

A colored note under each rule title says what bringing existing code into
line with the rule does to callers. A red note means the change can break
existing calling code; a green note means it can't.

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

| ID | Rule | Enforcement |
|---|---|---|
| FMT1 | Format Python with Black. | Checked (`black`) |
| FMT2 | Pass Flake8 with the repository's `.flake8` configuration. | Checked (`flake8`) |
| FMT3 | Format C++ and CUDA with clang-format. | Checked (`clang-format`) |

<details>
<summary>Reasoning: FMT1</summary>

Formatting decided by a tool can't be argued about in review, and
diffs show only real changes rather than re-wrapped lines. It also means code
written by an agent and by a person looks the same.

</details>

<details>
<summary>Reasoning: FMT2</summary>

It catches real mistakes cheaply: undefined and unused names,
shadowed imports, unreachable code. The repository's configuration turns off
checks that conflict with Black, and E711, because `x != None` is a legitimate
element-wise comparison on tensors and arrays.

</details>

<details>
<summary>Reasoning: FMT3</summary>

TMol's C++ and CUDA kernels live next to their Python modules
and are reviewed together, so they get the same mechanical formatting for the
same reasons as FMT1.

</details>

## API rules

### API001: public signatures are annotated

> [!TIP]
> **Doesn't break existing calls.** Existing code can be brought into compliance later. Annotations don't change how a function is called.

**Checked**. In a public function or method, every
parameter has a type annotation, and so does the return value.

- Write `-> None` when nothing is returned.
- `self`, `cls`, `*args`, `**kwargs` and the return value of `__init__`
  need no annotation. `*args` and `**kwargs` usually pass arguments on to
  another function, whose own signature documents them.
- Parameters whose names start with `_` are not exempt.

```python
# Don't
def load(path, *, verbose=False, device=None, **kwargs): ...

# Do: *args and **kwargs may stay unannotated
def load(
    path: str, *, verbose: bool = False, device: torch.device | None = None, **kwargs
) -> PoseStack: ...
```

String annotations such as `"PoseStack"` count, so a type that is needed only
for an annotation can be imported under `typing.TYPE_CHECKING` to avoid an
import cycle. If a parameter accepts any value, annotate it as `typing.Any`,
so readers can tell that this is deliberate.

<details>
<summary>Reasoning</summary>

Annotations are the part of a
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

</details>

### API002: boolean options are keyword-only

> [!CAUTION]
> **May break existing calls.** Calls that pass the flag positionally raise `TypeError`.

A boolean parameter with a default value in a public signature is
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

<details>
<summary>Reasoning</summary>

A positional flag is unreadable at the
call site: in `pose_stack_from_atom37_and_topology(coords, topology, context,
True)`, nothing says what `True` does. Adjacent flags such as `no_optH` and
`backprop_compatible_rebuild` can be swapped by mistake with no error.
Keyword-only flags also make later changes safe: renaming or reordering a flag
then fails loudly with a `TypeError` instead of silently changing what existing
calls do, which matters while negative flags like `no_optH` are under
discussion. A setter's single argument is exempt because there the value is the
subject of the call.

</details>

### API003: standard argument order

> [!CAUTION]
> **May break existing calls.** Reordering parameters breaks positional calls, silently when the swapped arguments accept the same values.

Public parameters come in this order of
groups. A signature can skip any group.

| # | Group | Typical names | Checked |
|---|---|---|---|
| 1 | Primary input: what the function operates on or converts | `pose_stack`, `biotite_structure`, `atom_array`, `source`, `path`, `seqs`, `smiles` | `pose_stack`, `biotite_structure`, `atom_array` |
| 2 | Addressing of the primary input, from coarse to fine | `pose_index` → `block` → atom or torsion; `pose_selection` → `block_selection` → `dof_selection` | review |
| 3 | The value applied to what was addressed | `value`, `new_identity`, `sequence` | review |
| 4 | Configuration: how the function acts on the input, in sub-groups 4a–4c | | |
| 4a | Operators: objects that configure the work, in pipeline order | `score_function` → `task` → `fold_forest` → `move_map` | yes |
| 4b | Environment | `param_db` | yes |
| 4c | Options, in this order: behaviour, randomness, performance, output | `ph`, `strict_*`, `res_name` → `seed` → `cuda_graph`, `anneal_device` → `verbose`, `return_*` | review |
| 5 | Private parameters | `_filter_missing_mainchain` | yes |
| 6 | Tensor options (API004), in PyTorch's order | `dtype` → `device` → `requires_grad` | yes |

```python
# Don't
def block_energies(score_function, pose_stack, score_type, pose, blocks): ...
def block_energies(pose_stack, score_function, score_type, pose, blocks): ...

# Do
def block_energies(pose_stack, pose, blocks, score_function, score_type): ...
def mutate_residue(pose_stack, pose_index, block, new_identity, score_function=None, *, param_db=None, seed=None): ...
def pack_rotamers(pose_stack, sfxn, task, *, verbose=False, seed=None): ...
def set_move_all_named_torsions_for_blocks(pose_selection, block_selection, value): ...
def from_sfxn_file(path, param_db, *, device=None): ...
def build_coords(pose_stack, *, seed=None, dtype=None, device=None, requires_grad=False): ...
```

Operators, the environment and options are all configuration: they say how
the function acts on what was addressed, not what it acts on. Operators are
the structured objects among them, often required and positional; options
are mostly keyword-only settings with defaults (API002).

Addressing follows the object it addresses. Groups 2 and 3 address the
primary input; an index into an operator comes right after that operator.
`score_type` indexes the score function's terms, not the input, so it follows
`score_function`: `block_energies(pose_stack, pose, blocks, score_function, score_type)`.

Tensor options always come last, after private parameters, in the order
PyTorch uses: `dtype`, then `device`, then `requires_grad`
(`torch.zeros(*size, dtype=None, device=None, requires_grad=False)`).
They are keyword-only (API004), so Python never forces another order.
Methods named `to` are exempt and follow `torch.Tensor.to(device, dtype)`.

> [!NOTE]
> **TODO:**
>
> - Decide where a precision option such as `KinForestSfxnNetwork`'s
>   `kin_dtype` belongs. It sets the precision of a computation rather than
>   the dtype of a created tensor, so it is currently ordered as an option
>   (4c). If it counts as a tensor option, it moves last, after `cuda_graph`,
>   and becomes keyword-only.
> - Confirm `fold_forest` → `move_map`. The fold forest defines the kinematic
>   tree and the move map selects which of its degrees of freedom move, so
>   the move map follows it, as `run_kin_min` and `KinForestSfxnNetwork`
>   already order them. Against it: the move map is passed more often, since
>   the fold forest usually defaults to `reasonable_fold_forest`, so
>   `KinematicRelaxMinimizer(move_map=mm)` needs a keyword where
>   `KinematicRelaxMinimizer(mm)` would otherwise do.
> - Decide whether the environment (`param_db`, and context objects such as
>   `context`, `canonical_ordering` and `chem_db`) stays before the options
>   or moves after them, keyword-only, next to the tensor options.
>   - *Keep it before the options (current).* Every public signature that
>     takes a non-primary `param_db` and options already does this, so only
>     the outliers change: `calculate_block_pair_ddg`'s `database` and the
>     late `context` of `pose_stack_from_atom_array` and
>     `extended_pose_stack_from_sequences`. The checker can't enforce it,
>     because options can't be recognised by name.
>   - *Move it last.* The checker could flag any public parameter after the
>     environment other than private parameters and tensor options, and the
>     context arguments would sit together as NumPy's `like=` and PyTorch's
>     `device=` do. But about 14 signatures would be reordered (the 9 with
>     `param_db` before options, plus `canonical_ordering` and early
>     `context`), the environment would become keyword-only, positional
>     callers would break, a required one such as `smiles_from_block_type`'s
>     `chem_db` would become a required keyword, and private parameters
>     would need to move before it to keep it next to `device`.

A parameter belongs to the group of its role in that function, so
`param_db` is the primary input of `inject_params_file(param_db, path)`.
Python requires parameters without defaults to come before those with
defaults, and keyword-only parameters (API002, API004) to come after the
`*`; where either conflicts with the group order, Python wins.

The order of keyword-only options (API002) affects readability but not
callers, so sub-group 4c is the weakest part of the rule.

The checker checks only the names it can place with certainty: those listed
for groups 1 and 4a, `score_type` right after `score_function`, `param_db`
after required parameters and operators,
private parameters and tensor options. `torch_device` counts as `device`
until it is renamed (API008).

<details>
<summary>Reasoning</summary>

With one order across the API,
callers can guess a signature they haven't seen, and a positional argument
can't land in the wrong slot because a neighbouring function orders the same
names differently. The order is taken from the 333 public signatures in TMol
when the rule was written, not invented:

- `pose_stack` is the first parameter in 73 of 75 signatures that take it.
- Operators follow the pipeline: `pack_rotamers(pose_stack, sfxn, task)` and
  `run_kin_min(pose_stack, sfxn, fold_forest, move_map)`.
- Where a signature has both, operators come after addressing and values:
  `mutate_residue`, `mutate_to_sequence`, `set_named_torsions` and
  `calculate_block_pair_ddg` all put the operator after them.
- All 11 `MoveMap` setters take `pose_selection`, then `block_selection`, then
  `dof_selection`, then `value`.
- `param_db` comes before `device` in 17 of 19 signatures, and `device` comes
  after the other required parameters in all 15 `PackedBlockTypes` helpers.
- Among options, `ph` comes before `seed` in all 6 ligand helpers, and
  `verbose` and `return_*` come last.

The order also matches PyTorch: the input comes first, addressing before the
value (`masked_fill(input, mask, value)`, `scatter(input, dim, index, src)`),
and objects that configure the work sit among the options
(`torch.multinomial(input, num_samples, replacement=False, *, generator=None)`).

The checked part covers only names whose role is unambiguous. Addressing,
values and options are left to review, because the same name (`path`,
`block`, `sequence`) can play different roles in different functions.

</details>

### API004: `device`, `dtype` and `requires_grad` are keyword-only, with PyTorch's defaults

> [!CAUTION]
> **May break existing calls.** Calls that pass these arguments positionally raise `TypeError`.

A public parameter named `device`, `dtype` or
`requires_grad` is keyword-only: it comes after `*`, as in PyTorch's factory
functions (`torch.zeros(*size, dtype=None, device=None, requires_grad=False)`).
It has PyTorch's default: `dtype=None`, `device=None`, `requires_grad=False`.

`None` means what it means in PyTorch. A function that takes tensor inputs,
such as a pose stack, context or move map, uses their device or dtype. A
function without such inputs uses PyTorch's default
(`torch.get_default_device()`, `torch.get_default_dtype()`).
`tmol.utility._device.resolve_device(None)` returns the default device.

```python
# Don't
def pose_stack_from_file(source, device, file_format=None): ...
pose_stack_from_file("input.pdb", device)

def inverseKin(kinforest, coords, requires_grad=False): ...

# Do
def pose_stack_from_file(source, *, file_format=None, device=None): ...
pose_stack_from_file("input.pdb", device=device)

def inverseKin(kinforest, coords, *, requires_grad=False): ...
```

`torch_device` is checked the same way until it is renamed (API008). Exempt:

- methods named `to`, where the device is the subject of the call, as in
  `tensor.to(device)`;
- a function whose only parameter is one of these names.

Functions that build something for a device are not exempt:
`beta2016_score_function(*, param_db=None, device=None)` takes `device` by
keyword like any other.

<details>
<summary>Reasoning</summary>

PyTorch makes these keyword-only in every tensor-creation function, so TMol
callers already write `device=` and `dtype=` for torch and expect the same
here. Keyword-only also makes the arguments impossible to swap: today
`device` is the second, third or fourth positional parameter depending on the
function, and a call that passes `param_db` and `device` in the wrong order
fails far from the call, or not at all if both have defaults. With these
keyword-only, their position stops mattering.

The `None` default also follows PyTorch. Code that already calls
`torch.set_default_device("cuda")` gets TMol objects on that device without
passing `device` everywhere, and a function that receives a CUDA pose stack
works on CUDA without being told.

The cost is that every positional call changes: 46 public parameters are
positional today, including `pose_stack_from_file(path, device)` in the
quickstart. TMol has no public users yet, so it changes them now.

</details>

> [!NOTE]
> **TODO:**
>
> - Decide whether CI runs the test suite with CUDA as the default device
>   (`torch.set_default_device("cuda")`). One run would cover both the GPU
>   and the `None` default: code that creates a tensor without a device,
>   then mixes it with CPU data or calls `.numpy()`, only fails when the
>   default isn't the CPU, and no CI job sets one today.
>   - Setting the default in the current `gpu` job isn't enough. It runs
>     only tests whose ID contains `cuda` (`-k "cuda"`), mostly the `cuda`
>     cases of `torch_device` tests, which already pass `device="cuda"`.
>     Most bugs of this kind are in tests without that parameter, such as
>     pose loading, ligand preparation and packing a CPU pose. Catching
>     them needs the whole suite under a CUDA default: a wider selection in
>     the `gpu` job, or a separate job.
>   - The `gpu` job runs only when started by hand (`workflow_dispatch`),
>     never on pull requests or pushes, so a regression would surface only
>     when someone starts it.
>   - Against it: the tests would have to stop assuming a CPU default
>     first (CPU-only test extensions given device-less data, assertions
>     that tensors are on the CPU, a CPU random generator; about 378 tests
>     in a full CUDA-default run), and a GPU default no longer tests the
>     CPU path for tensors created without a device.

### API005: names follow types

> [!CAUTION]
> **May break existing calls.** Renaming a parameter breaks calls that pass it by keyword.

**Checked**. A parameter annotated with one of these types uses the matching
name. A suffixed name is allowed where a signature needs to tell two objects
of the same type apart.

| Type | Name | Also allowed |
|---|---|---|
| `ParameterDatabase` | `param_db` | — |
| `torch.device` | `device` | `*_device`, such as `anneal_device` (never `torch_device`) |
| `PoseStack` | `pose_stack` | `*_pose_stack`, such as `orig_pose_stack` |

Container annotations such as `list[PoseStack]` are exempt; name those as
plurals (`pose_stacks`).

<details>
<summary>Reasoning</summary>

The same object should have the same name everywhere,
so code reads the same across modules and keyword arguments carry over from one
function to the next. Before this rule a `PoseStack` was called `pose_stack`,
`poses`, `systems` or `ps` depending on the file. Tying the name to the type
annotation also makes the rule checkable without guessing what a parameter
holds. The suffix form exists because some signatures take two objects of one
type (`anneal_device` alongside `device`).

</details>

### API006: no negative flags

> [!CAUTION]
> **May break existing calls.** Renaming a flag and flipping its default breaks calls that pass it.

A boolean parameter or field in the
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

A name counts as boolean on the same terms as API002, and fields count when
annotated `bool`. Words that merely begin with "non", such as `non_ideal` or
`noncanonical_design`, are not flagged: they name a property, not the absence
of a behaviour.

Not yet decided: the positive name for `no_optH`. The atom37 builder already
uses `opt_h`; `optimize_hydrogens` would also satisfy API008.

<details>
<summary>Reasoning</summary>

A negative flag makes callers and readers
undo a double negative: `no_optH=False` means "do optimize hydrogens", and code
that branches on it reads `if not no_optH`. Positive names make the default
behaviour explicit in the signature (`optimize_hydrogens=True`) and keep the
option's name the same as the feature's name in docs and logs. TMol already
spells the same option both ways, `no_optH=False` in the atom37 functions and
`opt_h=True` on the atom37 builder, which shows how easily the two drift
apart; one rule picks a direction.

</details>

### API007: no built-in names as public parameters

> [!CAUTION]
> **May break existing calls.** Renaming a parameter breaks calls that pass it by keyword.

A public parameter isn't named after a Python built-in, such
as `format`, `type`, `id`, `input`, `filter` or `max`.

```python
# Don't
def pose_stack_from_file(source, *, format=None, device=None): ...

# Do
def pose_stack_from_file(source, *, file_format=None, device=None): ...
```

Fields and methods are exempt: `pose.type` is reached through its object, so
it doesn't hide `type()`.

Not yet decided: the replacement for `format` in the four structure I/O
functions (`file_format` or `structure_format`).

<details>
<summary>Reasoning</summary>

Inside the function, a parameter named after a built-in hides it: a call to
`format(...)` in `pose_stack_from_file` would call the caller's string and
fail with a confusing error. Built-in names are also vague as parameters:
`file_format` says which format. Ruff reports the same thing as `A002`.
Fields are exempt for the same reason Ruff made its attribute check
optional: an attribute is always reached through its object, so it hides
nothing.

</details>

### API008: no banned abbreviations

> [!CAUTION]
> **May break existing calls.** Renaming a public name breaks code that uses the old name. Deprecate it first (API010).

**Checked**. These and their plurals may not be used as a public name, or as
an underscore-separated part of one (`rt_name`, `defines_rotamers_for_bts`):

| Banned | Write instead |
|---|---|
| `torch_device` | `device` |
| `co` | `canonical_ordering` |
| `ff` | `fold_forest` |
| `mm` | `move_map` |
| `fn` | `constraint_function` |
| `st` | `score_type` |
| `rt` | `residue_type` |
| `bt` | `block_type` |
| `ps` | `pose_stack` |

```python
# Don't
def run_kin_min(pose_stack, sfxn, ff, mm): ...
def set_weight(self, st, weight): ...
def first_atom_for_rt(self, rt_name): ...

# Do
def run_kin_min(pose_stack, sfxn, fold_forest, move_map): ...
def set_weight(self, score_type, weight): ...
def first_atom_for_residue_type(self, residue_type_name): ...
```

<details>
<summary>Reasoning</summary>

Each banned name had a spelled-out twin elsewhere in the same API: some
functions took `torch_device` while the rest took `device`, and `run_kin_min`
took `ff` and `mm` where other functions took `fold_forest` and `move_map`.
With one spelling per concept, names can be guessed. Short names such as
`ff`, `st` and `co` also can't be understood without opening the
documentation, and TMol is used from notebooks by scientists and by agents
that read signatures. An abbreviation inside a longer name is just as
opaque, so the ban covers name parts too.

</details>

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

### API010: deprecate before removing or renaming (provisional, review)

> [!TIP]
> **Doesn't break existing calls.** Existing code can be brought into compliance later. The rule exists to keep existing calls working.

**Provisional; review**. When a public function, class, method, parameter or
field is renamed or removed, the old name keeps working for at least one
release. Using it raises a `FutureWarning` that names the replacement and the
release that will remove it. Mention the deprecation in the release notes,
and remove the old name in the release the warning names.

```python
def pose_stack_from_file(source, *, file_format=None, format=None, device=None):
    if format is not None:
        warnings.warn(
            "pose_stack_from_file(format=...) is deprecated; use file_format=. "
            "It will be removed in TMol 1.2.",
            FutureWarning,
            stacklevel=2,
        )
        file_format = format
```

In-repo callers still move to the new name in the same change (REV3).

Not yet decided: whether the period is one release or two (NumPy and
scikit-learn use two).

<details>
<summary>Reasoning</summary>

A rename that breaks callers at once punishes the people who use TMol from
notebooks and scripts outside this repository, and REV3 can only update
callers inside it. A deprecation period gives them a release to move. The
warning is a `FutureWarning` rather than a `DeprecationWarning` because
Python shows `FutureWarning` by default; `DeprecationWarning` is meant for
developers and is hidden in most user code. This follows NumPy's policy
(NEP 23) and the practice of scikit-learn and pandas.

</details>

### API011: the return type doesn't depend on a flag (provisional)

> [!TIP]
> **Doesn't break existing calls.** Existing code can be brought into compliance later. Overloads change only type information. Splitting a function keeps calls working as long as the original stays.

**Provisional**. A boolean parameter doesn't change the type a function
returns. Either split the function in two, or declare `typing.overload`
signatures that give the return type for each value of the flag.
`--extended` reports boolean parameters named `return_*` in functions without
overloads.

```python
# Don't: returns a PoseStack, or a (PoseStack, PoseBuildContext) tuple
def extended_pose_stack_from_sequences(seqs, *, return_context=False, device=None): ...

# Do
@overload
def extended_pose_stack_from_sequences(
    seqs, *, return_context: Literal[False] = False, device=None
) -> PoseStack: ...
@overload
def extended_pose_stack_from_sequences(
    seqs, *, return_context: Literal[True], device=None
) -> tuple[PoseStack, PoseBuildContext]: ...
```

Overloads keep existing calls working. Splitting is clearer for new code,
and for functions with several such flags, such as `prepare_ligands`, where
every combination would need its own overload.

<details>
<summary>Reasoning</summary>

When a flag changes the return type, the signature can't say what the
function returns, and its annotation has to be a union that every caller must
narrow, even callers that never set the flag. pandas deprecated most of its
`inplace=` options partly for this reason. Overloads give each call its own
return type, so editors, type checkers and readers know what they get back.

</details>

### API012: no `assert` for checking caller input (provisional, review)

> [!TIP]
> **Doesn't break existing calls.** Existing code can be brought into compliance later. Valid calls are unaffected. Only code that catches `AssertionError` from TMol would notice the new exception type.

**Provisional; review**. Check arguments that come from the caller with an
`if` and a specific exception (`ValueError`, `TypeError`, `IndexError`) whose
message names the argument and the bad value. Keep `assert` for internal
invariants: conditions that can only fail because of a bug in TMol.

```python
# Don't
assert pose_selection.shape[0] == self.n_poses

# Do
if pose_selection.shape[0] != self.n_poses:
    raise ValueError(
        f"pose_selection covers {pose_selection.shape[0]} poses, "
        f"but the move map has {self.n_poses}"
    )
```

<details>
<summary>Reasoning</summary>

Python removes `assert` statements when it runs with `-O`, so an input check
written as an assert disappears exactly when someone optimizes a run, and a
bad index then reaches a C++ or CUDA kernel unchecked. An `AssertionError`
also doesn't say which argument was wrong. This is a review rule because
TMol has about 150 asserts outside its tests, most of them internal
invariants, and telling those apart from input checks means following where
each value comes from.

</details>

### API013: classes that hold tensors have `to(device)` (provisional)

> [!TIP]
> **Doesn't break existing calls.** Existing code can be brought into compliance later. Adds a method; existing calls are unaffected.

**Provisional**. A public class that holds tensors defines or inherits a
`to(device)` method. It returns an object of the same class with every tensor
on `device`, including tensors inside nested objects, and it leaves the
original unchanged. As with `torch.Tensor.to`, it may return `self` when
everything is already on `device`.

```python
# Don't
pose_stack = pose_stack_from_file("input.pdb", device=cpu)
pose_stack = attr.evolve(
    pose_stack,
    coords=pose_stack.coords.to(cuda),
    block_coord_offset=pose_stack.block_coord_offset.to(cuda),
    ...,  # and every other tensor, including those in packed_block_types
)

# Do
pose_stack = pose_stack_from_file("input.pdb", device=cpu).to(cuda)
```

A class holds tensors when a field is annotated with `Tensor` or
`TensorGroup`, when it assigns `self.x = torch.zeros(...)` or another torch
factory, or when a field's annotation names a tmol class that holds tensors.
Classes that inherit from `TensorGroup` or `torch.nn.Module` already have
`to`.

Not yet decided: whether host-side databases, such as `ParameterDatabase`
and the tables under `tmol.database`, are exempt.

<details>
<summary>Reasoning</summary>

PyTorch gives every tensor and module a `.to(device)` that moves all of its
state, so callers expect the same from TMol objects. Without it, moving a
`PoseStack` to the GPU means rebuilding it field by field, and a missed field,
often one nested inside `packed_block_types`, causes a device mismatch later.
TMol already has `to` on `ConstraintSet`, `InterBlockBondsep` and every
`TensorGroup`, but not on `PoseStack`, `PackedBlockTypes`, `MoveMap`,
`PackerTask` or `ScoreFunction`.

</details>

### API014: inputs on different devices fail early (provisional, review)

> [!CAUTION]
> **May break existing calls.** Calls that mix devices, and worked because an input was copied silently, now raise.

**Provisional; review**. A public function that takes
`device` together with an argument that already lives on a device (a
`PoseStack`, a `PoseBuildContext`, a `ConstraintSet`, a `MoveMap`, a rendered
scoring module), or that takes two such arguments, checks that the devices
agree before doing any work. When `device` is `None`, the device comes from
those arguments (API004), so only an explicit `device` can disagree. If they don't, it raises a `ValueError` naming
both arguments and both devices. It never moves either one silently. Compare
devices after `tmol.utility._device.resolve_device`, so that `cuda` and
`cuda:0` count as the same device.

```python
# Don't: fails later inside a kernel, or quietly copies the context
def build(seqs, *, context=None, device=None): ...

# Do
context_device = context.packed_block_types.device
if device is None:
    device = context_device
elif resolve_device(context_device) != resolve_device(device):
    raise ValueError(f"context was built for {context_device} but device is {device}")
```

<details>
<summary>Reasoning</summary>

A `device`
argument can disagree with an argument that is already on a device. If
nothing checks them at the start, the mismatch shows up deep inside a kernel,
or one input is copied between host and GPU without the caller knowing.
Checking at the start turns either into an error that names the two
arguments. It is a review rule because the checker can't tell which arguments
carry a device or whether the function compares them.

</details>

## Conventions checked in review

These conventions are checked by people in code review, not by
`scripts/check_api_style.py`. Each depends on intent that can't be read from
the code, such as whether a function is a converter, whether a docstring
explains anything, or whether an object is meant to be public, so an automated
check would either miss violations or flag correct code. Apply them to the
code you add or change.

| ID | Rule |
|---|---|
| REV1 | Export public objects through an `__all__`. Keep everything else underscore-prefixed. |
| REV2 | Give public modules, classes and functions Google- or NumPy-style docstrings; they become the API reference (see the {doc}`contributor guide </contributor_guide>`). |
| REV3 | When renaming a public name, update every in-repo caller, test, doc page, tutorial notebook and agent skill in the same change. |
| REV4 | In the docstring of a public function or class, give the dtype and shape of each tensor it takes, returns or holds, with named dimensions in square brackets: `coords (Tensor[float32]): shape [n_poses, max_n_atoms, 3]`. Reuse TMol's dimension names (`n_poses`, `max_n_blocks`, `max_n_atoms`), and say what padding entries hold, such as `-1` for a missing block. |
| REV5 | Name converters `<output>_from_<input>`: `pose_stack_from_file`, `atom_array_from_pose_stack`, `file_from_pose_stack`. |

<details>
<summary>Reasoning: REV1</summary>

They tell users what is supported and what may
change without notice. The style checker also uses `__all__` to find the public
API, so an object missing from `__all__` escapes the API rules.

</details>

<details>
<summary>Reasoning: REV2</summary>

The API reference pages are generated from docstrings, so a
missing or unstructured docstring is a missing or broken reference page. A
consistent style lets Sphinx render parameters and return values as structured
fields.

</details>

<details>
<summary>Reasoning: REV3</summary>

A partial rename leaves something broken that no unit
test catches: tutorial notebooks only run in their own CI job, and agent skills
are instructions that silently go out of date. Doing the whole rename in one
change also keeps the old name from lingering as a second spelling, which
API005 and API008 exist to prevent.

</details>

<details>
<summary>Reasoning: REV4</summary>

Almost every TMol tensor is batched and padded, and a type annotation such as
`torch.Tensor` says nothing about which axis is which or how padding is
marked. Without the shape, callers read the implementation or guess, and a
wrong guess often runs without error and gives wrong results. PyTorch
documents shapes the same way ("Shape: Input: (N, C, *)"), and TMol's
atomworks functions already write `shape [n_poses, n_tokens, 37, 3]`. Shared
dimension names let a reader see which tensors line up. It is a review rule
because the checker can't tell whether a docstring's shape is correct.

</details>

<details>
<summary>Reasoning: REV5</summary>

Most converters already follow it, so a user who
knows the input and output types can guess the function name, and the reverse
conversion is easy to find (`atom_array_from_pose_stack`,
`pose_stack_from_atom_array`).

</details>

## Inconsistencies with PyTorch

TMol is used alongside PyTorch, so where TMol names the same thing differently,
callers have to remember two spellings. This section lists known differences
that no rule settles yet, with what consistency would take. It is not a rule;
adopting one of these means adding it to the [API rules](#api-rules).

### `ind` and `inds` for indices

PyTorch spells out `index` and `indices` in every public name and never uses
`ind`:

- An index tensor passed to an indexing operation is `index`:
  `torch.gather(input, dim, index)`, `torch.index_select(input, dim, index)`,
  `Tensor.scatter_(dim, index, src)`, `Tensor.index_add_(dim, index, source)`.
- Index tensors that are returned or stored are `indices`: the `indices` field
  of the results of `torch.topk`, `torch.sort` and `torch.max(dim=...)`,
  `torch.sparse_coo_tensor(indices, values)`, `Tensor.indices()`, and
  `return_indices=True` in the max-pooling modules.

TMol's public API uses both spellings. `ind` and `inds` are the more common:
32 public names use them, in 15 fields, 5 method names and 12 parameter
names, while names such as `atom_indices_for_backbone_dihedral` spell it out.

To be consistent with PyTorch:

1. Add `ind` → `index` to the [API008](#api008-no-banned-abbreviations) table.
   Plurals are already banned with their singular, so `inds` → `indices`
   follows, as a whole name or as a name part.
2. Rename the 32 names. The largest are fields read throughout the code:

   | Class | Fields |
   |---|---|
   | `PoseStack` | `block_type_ind` (about 470 references in 120 files) |
   | `RotamerSet` | `block_ind_for_rot`, `block_type_ind_for_rot`, `pose_ind_for_atom` |
   | `RefinedResidueType` | `up_connection_ind`, `down_connection_ind`, `at_to_icoor_ind` |
   | `PackedBlockTypes` | `up_conn_inds`, `down_conn_inds`, `polymeric_conn_inds`, `default_jump_connection_atom_inds` |
   | `CanonicalOrdering` | `cys_inds`, `his_inds`, `polymer_conn_inds` |
   | `ConstraintSet` | `constraint_function_inds` |

   The methods are `PackedBlockTypes.inds_for_restypes` and the four
   `PackedBlockTypes.join_*_inds` methods. The parameters include `pose_ind`
   and `block_ind` on `PoseStack.block_type` and `PoseStack.is_real_block`,
   `chi_ind` on `PackerTask.or_expand_chi`, and `block_type_inds` on the
   samplers' `defines_rotamers_for_block_types`.
3. Update every caller, test, doc page and notebook in the same change
   (REV3): several hundred edits in over 100 files, most from
   `PoseStack.block_type_ind`.

Native kernels can keep `ind` in their local names, since the rule covers only
the public Python API, but the Python and C++ names of the same tensor would
then differ.

### `n_*` and `max_n_*` for counts

PyTorch's main convention for a count is a `num_` prefix:

- In `nn`: `num_embeddings`, `num_features`, `num_heads`, `num_layers`,
  `num_groups`, `num_channels`, `num_parameters`, and the
  `num_batches_tracked` buffer.
- Elsewhere: `torch.multinomial(input, num_samples)` and
  `DataLoader(num_workers=...)`.
- A bare `n` when it is the only count: `torch.eye(n, m)`,
  `torch.randperm(n)`, `torch.fft.fft(input, n=None)`.
- `n_` appears only in a few names, mostly borrowed from other libraries:
  `torch.stft(n_fft)` (from librosa) and
  `nn.AdaptiveLogSoftmaxWithLoss(n_classes)`.

Sizes and extents are `*_size` or `*_dim` (`hidden_size`, `kernel_size`,
`batch_size`, `embedding_dim`), and feature and channel counts are often
`in_*` and `out_*` (`in_features`, `out_channels`). Upper bounds are `max_`
plus a noun (`max_norm`, and `max_iter` in `LBFGS`); PyTorch has no
`max_n_*` or `max_num_*` names. It rarely names a padded maximum at all,
because it is the size of a tensor dimension; the closest are
`pad_packed_sequence(..., total_length=None)` for the padded length and
`pack_padded_sequence(input, lengths)` for the real length of each sequence.
Shape documentation uses single capital letters, such as `(N, C, H, W)`.

TMol uses `n_` almost everywhere. 53 public names contain an `n` part, in
76 places (22 method or property names, 17 fields, 14 parameter names), and
20 of them are `max_n_*` names, in 22 places. Only 2 public names use `num`:
the `ConstraintSet.constraint_num_unique_blocks` field and the `num_repeats`
parameter of `fast_relax`. The `n_*` names include:

| Kind | Examples |
|---|---|
| Properties | `PoseStack.n_poses`, `PoseStack.max_n_blocks`, `PoseStack.max_n_atoms`, `MoveMap.n_poses`, `RefinedResidueType.n_atoms`, the `n_bodies` method on 12 energy terms |
| Fields | `PackedBlockTypes.n_atoms`, `PackedBlockTypes.max_n_atoms`, `RotamerSet.n_rots_for_pose`, `FoldForest.max_n_edges`, `CanonicalOrdering.max_n_canonical_atoms` |
| Parameters | `n_poses` on `ConstraintSet.concatenate` and `ConstraintSet.create_empty`, `MoveMap(max_n_blocks, ...)`, `n_anneal_trajectories` on `pack_rotamers` |

Some also abbreviate the counted noun: `n_rots_for_pose`, `n_ats_per_block`,
`n_res_per_pose`, `n_conn`.

To be consistent with PyTorch:

1. Add `n` → `num` to the [API008](#api008-no-banned-abbreviations) table,
   as a name part, so `n_poses` becomes `num_poses` and `max_n_blocks`
   becomes `max_num_blocks`. `max_num_*` still has no PyTorch precedent, but
   it is the closest spelling that keeps the bound in the name.
2. Rename `constraint_num_unique_blocks` to keep `num` first
   (`num_constraint_unique_blocks`), if counts should always start with
   `num_`.
3. Rename the 53 names and update every caller in the same change (REV3).
   The most-used are `n_poses` (about 970 references in 110 files),
   `n_atoms` (about 500 in 100), `max_n_blocks` (about 370 in 90) and
   `max_n_atoms` (about 160 in 40). These counts include unrelated locals of
   the same name, so the real number of edits is lower but still in the
   thousands.
4. Change the dimension names in [REV4](#conventions-checked-in-review)
   (`n_poses`, `max_n_blocks`, `max_n_atoms`) to match, and the docstrings
   that use them.

51 C++ and CUDA files also use `n_poses`, `max_n_blocks` or `max_n_atoms` as
local or struct names. As with `ind`, they could keep them, at the cost of
different Python and C++ names for the same dimension.

### Methods that change their object

PyTorch marks every in-place method with a trailing underscore, and the
method returns `self`: `Tensor.add_`, `clamp_`, `index_add_`, `masked_fill_`,
`nn.Module.requires_grad_`. The same name without the underscore leaves the
object alone and returns a new one. A reader can tell from the name alone
whether a call mutates.

TMol has no such marker, and its methods go both ways:

- About 30 public methods change their object and return `None`. Most are on
  three classes: the 11 `MoveMap.set_move_*` setters; 10 `PackerTask`
  methods, such as `restrict_to_repacking`, `or_expand_chi`,
  `add_conformer_sampler` and `disable_packing_by_block_mask`; and
  `ScoreFunction.set_weight`, `set_option`, `set_options` and
  `remove_term_for_score_type`.
- Methods with the same kind of verb return a changed copy instead:
  `ConstraintSet.add_constraints` and `add_constraints_to_all_poses` return a
  new `ConstraintSet`, and `ParameterDatabase.with_symmetric_gly` returns a
  new database.

So `task.add_conformer_sampler(s)` changes `task`, while
`constraints.add_constraints(...)` leaves `constraints` unchanged, and a call
that ignores the result of the second silently does nothing.

To be consistent with PyTorch:

1. Add a rule that a public method that changes its object ends in `_` and
   returns `self`, and that a method without the underscore never changes its
   object.
2. Rename the mutating methods: `MoveMap.set_move_*` →
   `set_move_*_`, `PackerTask.restrict_to_repacking` →
   `restrict_to_repacking_`, `ScoreFunction.set_weight` → `set_weight_`, and so
   on, and make them return `self`. Returning `self` also allows chaining, as
   in `task.restrict_to_repacking_().or_expand_chi_(1)`.
3. Keep the copying methods as they are, or add in-place twins
   (`ConstraintSet.add_constraints_`) where callers need them.

An alternative that is also consistent is to make every public method return
a copy, as `ConstraintSet` does, so no method needs the underscore. That is a
larger change, because `MoveMap` and `PackerTask` are built up by many calls
and copying their tensors on each would cost memory and time.

### Random number generation: `seed` instead of `generator`

PyTorch functions that draw random numbers take
`generator: torch.Generator | None = None`: `torch.randn`, `torch.rand`,
`torch.randint`, `torch.randperm`, `torch.multinomial`, `torch.normal`,
`Tensor.random_`, and `DataLoader(generator=...)`. `None` uses the global
generator, which `torch.manual_seed` controls. The caller owns the generator's
state, so repeated calls with one generator give different but reproducible
draws, and a library never touches global state.

TMol functions take an integer seed instead. Of the 12 public parameters, 4
seed PyTorch's random numbers:

- `seed` on `pack_rotamers`, `mutate_residue` and `mutate_to_sequence`;
- `packer_seed` on `pose_stack_from_atom_array`.

`pack_rotamers` reseeds torch's global generator (and the CUDA generator) with
`seed` for the call, then restores the previous state. Each call with the same
seed repeats the same draws, and a caller with its own `torch.Generator`
can't pass it in.

The other 8 (`seed` on the 6 ligand preparation functions, and `ligand_seed`
on `pose_stack_from_atom_array` and `build_context_from_atom_array`) seed
OpenBabel and NumPy, not PyTorch, so a `torch.Generator` wouldn't apply to
them.

To be consistent with PyTorch:

1. Replace `seed` on `pack_rotamers`, `mutate_residue` and
   `mutate_to_sequence`, and `packer_seed` on `pose_stack_from_atom_array`,
   with `generator: torch.Generator | None = None` (`packer_generator` where
   the name must say which step it seeds), keyword-only.
2. Draw from the generator in the packer instead of reseeding the global
   one. The generator's device must match the pose stack's: CPU work needs a
   CPU generator and CUDA work a CUDA one, as in PyTorch.
3. Decide whether the ligand functions keep `seed` as an integer, since their
   randomness isn't PyTorch's, or take a `numpy.random.Generator` to match
   NumPy's equivalent convention.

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

Edits outside those two sections, and edits inside the collapsed **Reasoning**
blocks, don't change the fingerprint and need no version bump.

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
  (boolean options are covered by API002).
- The positive replacement name for `no_optH` (negative flags themselves are
  covered by API006).
- Whether `get_` prefixes accessors (`get_sequence` vs `residue_label`).
- How long a deprecated name keeps working: one release or two (the
  deprecation itself is covered by provisional rule API010).
- Whether the sampler and energy-term extension classes are public API; their
  methods use internal abbreviations (`gbt`, `kto`, `bt_inds`).
- Whether to run Ruff alongside `scripts/check_api_style.py`. Its `FBT`, `ANN`
  and `A` rule sets implement API001, API002 and API007, and `B`, `D` and `UP`
  would add checks for mutable defaults, docstrings and `X | None` syntax.
  TMol's own checker would still be needed for the TMol-specific rules, the
  baseline and the version check.
