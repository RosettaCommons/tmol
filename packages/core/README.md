# TMol core

`tmol-core` provides the chemistry, structure readers, topology and parameter
preparation shared by the PyTorch and JAX frontends. It runs without either
framework. The wheel includes the default chemistry, scoring tables and
weight sets. Load the host records with
`from tmol_core.database import ParameterDatabase` and
`parameters = ParameterDatabase.get_default()`.

For molecular scoring, install `tmol-torch`, `tmol-jax` or both from the
same release. See the [installation guide](https://rosettacommons.github.io/tmol/latest/installation.html)
for CPU and CUDA options.

[Shared core and scoring guide](https://rosettacommons.github.io/tmol/latest/shared_core.html)
