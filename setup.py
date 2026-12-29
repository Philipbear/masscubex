"""Build optional native C++17 accelerator extension ``masscubex._native``."""

from pathlib import Path
import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build native C++17 extension when toolchain + zlib are available."""

    def run(self):
        if os.environ.get("MASSCUBEX_PURE_PYTHON", "").strip().lower() in {"1", "true", "yes"}:
            return
        try:
            super().run()
        except Exception as exc:
            if os.environ.get("MASSCUBEX_REQUIRE_NATIVE", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                raise
            print(
                f"masscubex: skipping optional C++ native extension build ({exc}); "
                "using pure Python/Numba fallback.",
                file=sys.stderr,
            )


def _extensions():
    if os.environ.get("MASSCUBEX_PURE_PYTHON", "").strip().lower() in {"1", "true", "yes"}:
        return []
    if sys.platform == "win32":
        if os.environ.get("MASSCUBEX_REQUIRE_NATIVE", "").strip().lower() not in {"1", "true", "yes"}:
            return []
    try:
        import numpy as np
    except ImportError:
        if os.environ.get("MASSCUBEX_REQUIRE_NATIVE", "").strip().lower() in {"1", "true", "yes"}:
            raise
        return []

    sources = [
        "src/masscubex/_native_src/module.cpp",
        "src/masscubex/_native_src/xml_reader.cpp",
        "src/masscubex/_native_src/core_ops.cpp",
        "src/masscubex/_native_src/ms2_grouping.cpp",
        "src/masscubex/_native_src/study_ops.cpp",
    ]
    # Include only sources that currently exist so incremental builds work cleanly.
    sources = [s for s in sources if Path(s).exists()]
    include_dirs = [
        "src/masscubex/_native_src",
        np.get_include(),
    ]
    library_dirs = []
    extra_link_args = []
    for prefix in dict.fromkeys((sys.prefix, sys.base_prefix)):
        inc = Path(prefix) / "include"
        if inc.is_dir():
            include_dirs.append(str(inc))
        lib = Path(prefix) / "lib"
        if lib.is_dir():
            library_dirs.append(str(lib))
            if sys.platform.startswith("linux"):
                extra_link_args.append(f"-Wl,-rpath,{lib}")

    if sys.platform == "win32":
        extra_compile_args = ["/O2", "/std:c++17", "/fp:precise"]
        libraries = ["zlib"]
    else:
        extra_compile_args = ["-O3", "-std=c++17", "-fno-math-errno", "-ffp-contract=off"]
        libraries = ["z"]
        if sys.platform == "darwin":
            extra_compile_args.append("-mmacosx-version-min=11.0")
        else:
            extra_compile_args.append("-pthread")
            extra_link_args.append("-pthread")
            libraries.append("dl")

    return [
        Extension(
            "masscubex._native",
            sources=sources,
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            language="c++",
            optional=True,
        )
    ]


setup(
    ext_modules=_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
