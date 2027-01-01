"""Build thin XLA bindings around the canonical TMol native kernels."""

from concurrent.futures import ThreadPoolExecutor
import os
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

import jax
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Older XLA runtimes can reject handlers built with newer jaxlib FFI headers.
# A minimum version specifier cannot include a local build suffix.
JAXLIB_VERSION = version("jaxlib").partition("+")[0]
PROJECT = tomllib.loads(Path("pyproject.toml").read_text())["project"]["name"]
MODULE = PROJECT.replace("-", "_")
CUDA_MAJOR = PROJECT.partition("-cu")[2]
VERSION = Path("VERSION").read_text().strip()


class NativeBuildExt(build_ext):
    def build_extension(self, extension):
        cuda = extension.name.endswith("_cuda")
        compiler = ["nvcc"] if cuda else shlex.split(os.environ.get("CXX", "c++"))
        if not compiler or shutil.which(compiler[0]) is None:
            raise RuntimeError(f"Native build compiler unavailable: {compiler}")
        output = Path(self.get_ext_fullpath(extension.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        flags = ["-std=c++17", "-O3", "-DNDEBUG"]
        target = "CUDA" if cuda else "CPU"
        library = os.environ.get(f"TMOL_PLAN_{target}_LIBRARY")
        if library:
            library = Path(library).resolve(strict=True)
            flags.append("-DTMOL_SHARED_PLAN")
        if cuda:
            if CUDA_MAJOR:
                nvcc = subprocess.check_output([*compiler, "--version"], text=True)
                if not re.search(rf"release {CUDA_MAJOR}\.", nvcc):
                    raise RuntimeError(f"{PROJECT} requires CUDA {CUDA_MAJOR} nvcc")
            flags += [
                "--expt-relaxed-constexpr",
                "--extended-lambda",
                "-Xcompiler",
                "-fPIC,-fvisibility=hidden",
            ]
            for raw_arch in os.environ.get("CMAKE_CUDA_ARCHITECTURES", "native").split(
                ";"
            ):
                arch = raw_arch.strip()
                if arch == "native":
                    flags.append("-arch=native")
                elif arch.endswith("-real"):
                    base = arch[:-5]
                    flags.append(f"-gencode=arch=compute_{base},code=sm_{base}")
                elif arch.endswith("-virtual"):
                    base = arch[:-8]
                    flags.append(f"-gencode=arch=compute_{base},code=compute_{base}")
                elif arch:
                    flags.append(
                        f"-gencode=arch=compute_{arch},code=[sm_{arch},compute_{arch}]"
                    )
        else:
            flags += ["-fPIC", "-fvisibility=hidden", "-pthread", "-fno-math-errno"]
        includes = [
            f"-I{jax.ffi.include_dir()}",
            "-Iinclude",
            "-Iinclude/tmol/extern",
        ]
        commands = []
        sources = extension.sources
        objects = []
        temporary = Path(self.build_temp).resolve()
        temporary.mkdir(parents=True, exist_ok=True)
        for source in sources:
            obj = temporary / (Path(source).stem + ".o")
            # Torch applies this policy to LJ/LK and electrostatic kernels.
            # Never apply it to torsion, bonded or kinematic execution.
            math_flags = (
                ["--use_fast_math"]
                if cuda and source == "xla_bridge_nonbonded.cuda.cu"
                else []
            )
            commands.append(
                [
                    *compiler,
                    *flags,
                    *math_flags,
                    *includes,
                    "-c",
                    source,
                    "-o",
                    str(obj),
                ]
            )
            objects.append(str(obj))
        with ThreadPoolExecutor(max_workers=len(commands)) as pool:
            list(pool.map(lambda inv: subprocess.run(inv, check=True), commands))
        link_compiler = (
            compiler[1:]
            if not cuda
            and len(compiler) > 1
            and Path(compiler[0]).name in {"ccache", "sccache"}
            else compiler
        )
        command = [*link_compiler, "-shared", *objects, "-o", str(output)]
        if sys.platform == "darwin":
            command.append(f"-Wl,-install_name,@rpath/{output.name}")
        if library:
            command.append(str(library))
            search = library.parent
            if os.environ.get("TMOL_PLAN_WHEEL") == "1":
                origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
                search = f"{origin}/../{library.parent.name}"
            if cuda:
                command.extend(["-Xlinker", f"-rpath={search}"])
            else:
                command.append(f"-Wl,-rpath,{search}")
        if not cuda:
            command.insert(1, "-pthread")
        subprocess.run(command, check=True)
        commands.append(command)
        manifest = {
            "compiler": subprocess.check_output(
                [*link_compiler, "--version"], text=True
            ).strip(),
            "command": command,
            "commands": commands,
            "jax_version": jax.__version__,
            "jaxlib_version": JAXLIB_VERSION,
            "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
        (output.parent / ("build-cuda.json" if cuda else "build-cpu.json")).write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


extensions = []
dependencies = ["jax>=0.11.2", f"jaxlib>={JAXLIB_VERSION}"]
if os.environ.get("TMOL_PLAN_WHEEL") == "1":
    target = "CUDA" if CUDA_MAJOR else "CPU"
    if (
        not os.environ.get(f"TMOL_PLAN_{target}_LIBRARY")
        or os.environ.get("TMOL_JAX_NATIVE_CUDA") == "1"
    ):
        raise ValueError("Linked wheels require a separate runtime per target")
    package = f"tmol-native-cu{CUDA_MAJOR}" if CUDA_MAJOR else "tmol-native"
    dependencies.append(f"{package}=={VERSION}")
if CUDA_MAJOR:
    dependencies.append(f"tmol-jax-native=={VERSION}")
else:
    extensions.append(Extension(f"{MODULE}._tmol_cpu", ["xla_bridge.cpp"]))
if CUDA_MAJOR or os.environ.get("TMOL_JAX_NATIVE_CUDA", "0") == "1":
    extensions.append(
        Extension(
            f"{MODULE}._tmol_cuda",
            ["xla_bridge_exact.cuda.cu", "xla_bridge_nonbonded.cuda.cu"],
        )
    )

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": NativeBuildExt},
    install_requires=dependencies,
)
