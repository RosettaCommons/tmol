# TMol native execution backends

`tmol-jax-native` supplies CPU and optional CUDA libraries for the JAX frontend.
Install `tmol-jax` with the desired CUDA extra or no extra for CPU. It
selects matching core, adapter and runtime distributions automatically.
See the [JAX installation guide](https://rosettacommons.github.io/tmol/latest/jax.html#install)
for build instructions.

The `torch/` and `jax/` adapters bind shared operations from `tmol/kernels/`.
The `cpu/` and `cuda/` directories hold device implementations for individual
modules. The `metal/` directory holds MPS dispatch and shaders.

For a new operation, follow the [native kernel guide](https://rosettacommons.github.io/tmol/latest/style_guide.html#native-kernels-and-backend-architecture).
Keep framework includes in the adapters and check that
`scripts/build_packages.py jax-native` stages all headers needed by the standalone build.
