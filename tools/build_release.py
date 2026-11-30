# -*- coding: utf-8 -*-
"""Assemble a clean, publishable copy of the tool (no legacy project files, no caches).

The release folder contains only what a reader of the paper needs: the two Python packages,
the tests and evaluation tools, the demo dataset, the reference-data folder, the two
distributed ONNX weights, the documentation, and the licensing/citation files.

Usage::

    python tools/build_release.py                 # build release/nematode-review-1.0.0
    python tools/build_release.py --force --zip   # rebuild overwriting, also write a .zip
    python tools/build_release.py --verify        # build, then run pytest inside the copy

Rerun after updating reference data so the capsule picks the new annotations up.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DIRS = ["py_reviewer", "py_ablation", "tools", "tests", "demo_data", "docs", "reference_data"]
FILES = ["README.md", "LICENSE", "CITATION.cff", "pyproject.toml", "requirements-lock.txt",
         ".gitignore", "run_reviewer.bat"]
WEIGHTS = ["best.onnx", "best11.onnx"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "ReviewOutput", "eval_results", ".git", ".vs",
             "softcopyright", "paper"}
SKIP_SUFFIX = (".pyc", ".pyo", ".tmp")
# internal notes, third-party forms and stale shots that must not ship publicly
SKIP_FILES = {"HANDOFF.md", "DeleteFiles.bat", "softwarex_submission_checklist.md",
              "softwarex_code_metadata.md", "release_checklist.md",
              "screenshot_zh_20261124_1105.png"}


def version() -> str:
    text = open(os.path.join(ROOT, "py_reviewer", "__init__.py"), encoding="utf-8").read()
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree(src: str, dst: str) -> int:
    n = 0
    for base, dirs, files in os.walk(src):
        rel = os.path.relpath(base, src)
        src_dir_leaf = os.path.basename(src)
        if rel != "." and os.path.basename(base) in SKIP_DIRS:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        target = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target, exist_ok=True)
        for name in files:
            if name.endswith(SKIP_SUFFIX) or name in SKIP_FILES or name.startswith("test_report_"):
                continue
            if src_dir_leaf == "docs" and name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            shutil.copy2(os.path.join(base, name), os.path.join(target, name))
            n += 1
    return n


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="output folder (default release/nematode-review-<ver>)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing release folder")
    ap.add_argument("--zip", action="store_true", help="also write a .zip next to the folder")
    ap.add_argument("--verify", action="store_true", help="run pytest inside the copied tree")
    ap.add_argument("--cython", action="store_true",
                    help="ship py_ablation as compiled .pyd (run tools/build_cython.py first)")
    args = ap.parse_args(argv)

    ver = version()
    dst = args.out or os.path.join(ROOT, "release", f"nematode-review-{ver}")
    dst = os.path.abspath(dst)
    if os.path.exists(dst):
        if not args.force:
            raise SystemExit(f"{dst} already exists; pass --force to rebuild")
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)

    copied = 0
    for d in DIRS:
        src = os.path.join(ROOT, d)
        if not os.path.isdir(src):
            print(f"[warn] missing folder: {d}")
            continue
        copied += copy_tree(src, os.path.join(dst, d))
    for f in FILES:
        src = os.path.join(ROOT, f)
        if not os.path.exists(src):
            print(f"[warn] missing file: {f}")
            continue
        shutil.copy2(src, os.path.join(dst, f))
        copied += 1
    root_req = os.path.join(ROOT, "py_reviewer", "requirements.txt")
    if os.path.exists(root_req):
        shutil.copy2(root_req, os.path.join(dst, "requirements.txt"))
        copied += 1

    weights_src = os.path.join(ROOT, "Assets", "Weights")
    weights_dst = os.path.join(dst, "Assets", "Weights")
    os.makedirs(weights_dst, exist_ok=True)
    weight_lines = []
    for w in WEIGHTS:
        src = os.path.join(weights_src, w)
        if not os.path.exists(src):
            print(f"[warn] missing weight: {w}")
            continue
        shutil.copy2(src, os.path.join(weights_dst, w))
        copied += 1
        weight_lines.append(f"{w}\t{os.path.getsize(src)}\t{sha256(src)}")

    if args.cython:
        src = os.path.join(ROOT, "build_cython", "py_ablation")
        if not os.path.isdir(src):
            raise SystemExit("build_cython/py_ablation missing; run tools/build_cython.py first")
        target = os.path.join(dst, "py_ablation")
        shutil.rmtree(target)
        shutil.copytree(src, target)
        compiled = [n for n in os.listdir(target) if n.endswith(".pyd")]
        copied = copied - 9 + len(compiled) + 1   # 8 .py + __init__.py were replaced
        print(f"cython: py_ablation shipped as {len(compiled)} .pyd modules")

        # the exporter layer (state.py: project file, CSV/db/YOLO export) goes native too
        state_src = os.path.join(ROOT, "build_cython", "py_reviewer")
        pyds = glob.glob(os.path.join(state_src, "state.*.pyd"))
        if not pyds:
            raise SystemExit("build_cython/py_reviewer/state.*.pyd missing")
        review = os.path.join(dst, "py_reviewer")
        shutil.copy2(pyds[0], review)
        os.remove(os.path.join(review, "state.py"))
        print(f"cython: py_reviewer.state shipped as {os.path.basename(pyds[0])}")

    manifest = os.path.join(dst, "RELEASE_MANIFEST.txt")
    with open(manifest, "w", encoding="utf-8") as fh:
        fh.write(f"nematode-review {ver}\n")
        fh.write("files: %d (weights listed below)\n" % copied)
        fh.write("\n".join(weight_lines) + "\n")
        if args.cython:
            fh.write("py_ablation is shipped compiled (.pyd, CPython 3.12 x64); "
                     "no Python source for the algorithm layer is included.\n")
        fh.write("\nVerify an installation with:\n")
        fh.write("  pip install -r requirements-lock.txt\n")
        fh.write("  python -m pytest -q\n")
        fh.write("  run_reviewer.bat\n")

    total = sum(os.path.getsize(os.path.join(b, f))
                for b, _d, fs in os.walk(dst) for f in fs)
    print(f"built: {dst}  ({copied} files, {total / 1e6:.1f} MB)")

    if args.zip:
        zpath = dst + ".zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for b, _d, fs in os.walk(dst):
                for f in fs:
                    p = os.path.join(b, f)
                    zf.write(p, os.path.relpath(p, dst))
        print(f"zipped: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")

    if args.verify:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        print("verifying with pytest inside the release copy ...")
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                             cwd=dst, env=env)
        if rc != 0:
            raise SystemExit("release verification failed")
        print("verification passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
