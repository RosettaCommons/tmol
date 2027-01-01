# TMol core

`tmol-core` provides the chemistry, structure readers, topology and parameter
preparation shared by the PyTorch and JAX frontends. It runs without either
framework. The wheel includes the default chemistry, scoring tables and
weight sets. Load the host records with
`from tmol_core.database import ParameterDatabase` and
`parameters = ParameterDatabase.get_default()`.

For molecular scoring, install [TMol for PyTorch](https://pypi.org/project/tmol/)
or [build the JAX frontend](https://rosettacommons.github.io/tmol/latest/jax.html#install).
Both frontends require the same version of `tmol-core`.

[Shared core and scoring guide](https://rosettacommons.github.io/tmol/latest/shared_core.html)
