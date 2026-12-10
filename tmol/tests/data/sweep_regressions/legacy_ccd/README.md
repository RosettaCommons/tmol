# Historical component definitions for the 6C8D regression

These verbatim wwPDB chemical component definitions accompany
`../lcc_leaving_atoms_6c8d.cif.zst`. The structure uses historical phosphate names;
its regression depends on LCC declaring OXT, rather than O1P, as leaving.
Newer CCD releases changed those names and flags. The test supplies these
input-scoped definitions without changing the structure or the installed CCD.

Source: frozen CoreWeave CCD mirror `2026_01_06_ccd`, paths
`L/LCC/LCC.cif` and `L/LCG/LCG.cif`. Both files were copied byte for byte.

| File | SHA-256 |
| --- | --- |
| `L/LCC/LCC.cif` | `eacca4ea9552f7227f73002c8cb1f4276d9f31e1191e1816e2a60840817c906e` |
| `L/LCG/LCG.cif` | `b64f926d9d91e54b90d7309909a308d88bf6343304200d9cc759fa1fd5e464bc` |

The component model coordinates are needed to complete atoms missing from the
input. Observed coordinates, atom identities, bonds, charges and annotations
remain unchanged, and the test retains its original expected residue types.
