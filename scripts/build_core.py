#!/usr/bin/env python3
"""Build standalone, framework-free tmol-core artifacts from this checkout."""

from build_source import ROOT, build_pure, copy_sources, pure_parser


def build_core(outdir, *, no_isolation=False, source_revision=None):
    def prepare_data(directory):
        copy_sources(
            ROOT / "tmol/database/default/chemical",
            directory / "default/chemical",
            ".yaml",
        )

    build_pure(
        "core",
        "shared_core.md",
        prepare_data,
        outdir,
        no_isolation=no_isolation,
        source_revision=source_revision,
    )


if __name__ == "__main__":
    build_core(**vars(pure_parser(__doc__).parse_args()))
