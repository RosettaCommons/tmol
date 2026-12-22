# Release note fragments

Each pull request that changes what users see adds a fragment here. At release,
`towncrier build` turns the fragments into `docs/release_notes/<version>.md` and
deletes them. See "Release notes" in `docs/contributor_guide.md`.

CI's "Release notes" check fails until a pull request adds a fragment, unless
the pull request is labelled `skip-release-notes` (for internal changes).

A fragment is named `+<name>.<type>.md`, for example
`+ligand-logging.feature.md`, or `<pull request>.<type>.md`, which CI checks
against the pull request. At release, `scripts/name_release_fragments.py`
renames each `+` fragment after the pull request that added it, so the notes
link to it. Additional fragments of the same type from one pull request get a
counter, for example `712.breaking.1.md`.

Write one or two sentences in Markdown for users, with
no headings or code blocks. `scripts/check_release_fragments.py`, run by
pre-commit, checks this.

| Type | For |
|---|---|
| `breaking` | A change that breaks existing calls. One row of the migration table: `` | `old(call)` | `new(call)` | what changed | `` |
| `deprecation` | A name or behaviour that still works but warns, and the release that removes it |
| `feature` | New functionality |
| `bugfix` | A fix to incorrect behaviour |
| `performance` | Faster or lighter, with the same results |
| `docs` | User-facing documentation and tutorials |
