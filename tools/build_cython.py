# -*- coding: utf-8 -*-
"""Compile the algorithm layer and the exporter to native extensions (.pyd).

Usage (from the project root, inside the target interpreter's env):

    python tools/build_cython.py build_ext --build-lib build_cython --build-temp _cy_tmp --compiler=mingw32

Two packages are produced:

* ``build_cython/py_ablation/*.pyd`` — detection, classification, correction (8 modules);
* ``build_cython/py_reviewer/state.pyd`` — the project/CSV/SQLite layer (exports included).

``tools/build_release.py --cython`` swaps the sources for these extensions.
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

from setuptools import Extension, setup
from Cython.Build import cythonize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION = ["vision", "detector", "correction", "activity", "dataset",
            "annotation", "ingest", "pipeline"]
REVIEWER = ["state"]

if "--build-lib" in sys.argv:
    out = sys.argv[sys.argv.index("--build-lib") + 1]
else:
    out = os.path.join(ROOT, "build_cython")

extensions = [
    Extension(f"py_ablation.{name}", [os.path.join(ROOT, "py_ablation", f"{name}.py")],
              extra_compile_args=["-O3"])
    for name in ABLATION
] + [
    Extension(f"py_reviewer.{name}", [os.path.join(ROOT, "py_reviewer", f"{name}.py")],
              extra_compile_args=["-O3"])
    for name in REVIEWER
]

setup(
    name="nematodecheck_cython",
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3", "binding": False,
                             "annotation_typing": False},
        quiet=True,
    ),
    script_args=[a for a in sys.argv[1:] if a not in ("--build-lib", out)],
    zip_safe=False,
)

# setuptools writes to build/lib.win-<arch>-cpython-<ver>/<package>; collect the .pyd files
# and lay them out as importable packages
for package, modules in (("py_ablation", ABLATION), ("py_reviewer", REVIEWER)):
    target = os.path.join(out, package)
    os.makedirs(target, exist_ok=True)
    built = glob.glob(os.path.join(ROOT, "build", "lib.*", package, "*.pyd"))
    if not built:
        raise SystemExit(f"no .pyd produced for {package} — check the compiler output above")
    for path in built:
        shutil.copy2(path, target)
    if package == "py_ablation":
        shutil.copy2(os.path.join(ROOT, package, "__init__.py"),
                     os.path.join(target, "__init__.py"))
    # the generated .c files contain the source as string literals and must not ship
    for name in modules:
        generated = os.path.join(ROOT, package, f"{name}.c")
        if os.path.exists(generated):
            os.remove(generated)
    print(f"{package}: {len(built)} modules -> {target}")
