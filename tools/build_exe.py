# -*- coding: utf-8 -*-
"""Build the stand-alone customer package with PyInstaller (no Python needed on the target).

The compiled algorithm layer is reused: a staging tree is assembled from
``build_cython`` (``py_ablation`` as `.pyd`, ``py_reviewer/state`` as `.pyd`) so the
frozen bundle never contains the algorithm source. Weights, manuals and the licence
are copied next to the executable afterwards, which keeps ``PROJECT_ROOT``
(``py_reviewer/__main__.py``) able to find ``Assets/Weights`` and lets the operator
replace the weights by hand.

Usage::

    python tools/build_exe.py --force --zip      # needs pyinstaller in the interpreter

Output: ``release/customer/exe/NematodeCheck/`` plus
``release/customer/NematodeCheck-<ver>-win64.zip``.
"""
from __future__ import annotations

import argparse
import datetime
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
STAGE = os.path.join(ROOT, "_frozen_src")
WORK = os.path.join(ROOT, "_pyi_tmp")
NAME = "NematodeCheck"

MANUALS = ["NematodeCheck_UserManual_ZH.pdf", "NematodeCheck_UserManual_ZH.docx",
           "NematodeCheck_UserManual_EN.pdf", "NematodeCheck_UserManual_EN.docx"]

README = """NematodeCheck Review {ver} - Windows 64 位独立版
====================================================

本机无需安装 Python，解压后直接双击 NematodeCheck.exe 即可运行。

第一次使用
  1) 双击 NematodeCheck.exe（若被 SmartScreen 拦下，选择「更多信息」→「仍要运行」）。
  2) 在「数据目录」里选培养皿图像文件夹（形如 批次/日期/筛选皿名），点「扫描」。
  3) 分析结果写到数据目录下的 ReviewOutput 子目录，CSV / 数据库 / 截图都跟着数据走。

目录说明
  NematodeCheck.exe     主程序
  Assets/Weights/       默认权重 best.onnx（换权重可直接替换这里，或在软件里浏览选择）
  docs/                 中文 / 英文用户手册（PDF 与 Word 各一份）
  LICENSE               许可证
  nematode_review.log   启动异常时写入的日志（出错请把这份发给开发者）

常用
  · 界面中英文在顶部菜单切换；参数含义见用户手册。
  · 双击底部单行日志可看完整日志；双击左侧「任务列表」标题可让任务列表占满左栏。
  · 三个参考日期有先后顺序，选错会被自动拦下并清除冲突项。
"""

ENTRY = '''# -*- coding: utf-8 -*-
"""PyInstaller entry point.

A frozen build has no console, so an optional environment-gated self-test writes a
report next to the executable: it proves that onnxruntime loads inside the bundle and
that the compiled algorithm layer imports and classifies. Used when packaging.
"""
import os
import sys

from py_reviewer.__main__ import main


def _selftest(root: str) -> int:
    import traceback
    lines = ["frozen=%s root=%s" % (getattr(sys, "frozen", False), root)]
    try:
        import numpy as np
        import onnxruntime as ort
        lines.append("onnxruntime %s" % ort.__version__)
        weights = os.path.join(root, "Assets", "Weights", "best.onnx")
        sess = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        lines.append("session ok, input=%s" % [i.name for i in sess.get_inputs()])

        import py_ablation.activity as act
        import py_ablation.vision as vis
        frames = []
        for k in range(11):
            f = np.zeros((64, 64, 3), dtype=np.uint8)
            f[20:36, 4 + 4 * k:20 + 4 * k] = 255
            frames.append(f)
        res = act.classify_full(frames, 0, 12, 0.8)
        lines.append("classify_full: %s" % res)
        lines.append("imread symbol: %s" % hasattr(vis, "imread"))

        import py_reviewer.i18n as i18n
        i18n.set_lang("zh", persist=False)
        zh = i18n.tr("Batch 0/1 done · 1 in parallel · A1 2026-11-06 · Classifying animal 1/1")
        lines.append("i18n zh: %s" % zh)
        if "已完成" not in zh or "done" in zh:
            raise AssertionError("batch status line is not fully translated: %s" % zh)
        if i18n.tr("Start now?") != "现在开始？":
            raise AssertionError("dialogue text is not translated")
        from py_reviewer.state import STATUS_LABELS
        lines.append("blank status: %s" % STATUS_LABELS["blank"])
        lines.append("SELFTEST PASS")
    except Exception:
        lines.append(traceback.format_exc())
        lines.append("SELFTEST FAIL")
    with open(os.path.join(root, "selftest_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\\n".join(lines) + "\\n")
    return 0


if __name__ == "__main__":
    if os.environ.get("NEMATODECHECK_SELFTEST") == "1":
        root = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) \\
            else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.exit(_selftest(root))
    sys.exit(main())
'''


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


def stage_tree() -> None:
    """Copy the packages with state.py swapped for its .pyd, plus the entry script."""
    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE)

    src = os.path.join(ROOT, "py_reviewer")
    dst = os.path.join(STAGE, "py_reviewer")
    os.makedirs(dst, exist_ok=True)
    for base, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".pytest_cache"}]
        rel = os.path.relpath(base, src)
        target = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target, exist_ok=True)
        for name in files:
            if name in {"state.py", "README.md"} or name.endswith((".pyc", ".pyo")):
                continue
            shutil.copy2(os.path.join(base, name), os.path.join(target, name))

    pyds = glob.glob(os.path.join(ROOT, "build_cython", "py_reviewer", "state.*.pyd"))
    if not pyds:
        raise SystemExit("build_cython/py_reviewer/state.*.pyd missing; run tools/build_cython.py")
    shutil.copy2(pyds[0], dst)

    comp = os.path.join(ROOT, "build_cython", "py_ablation")
    if not os.path.isdir(comp):
        raise SystemExit("build_cython/py_ablation missing; run tools/build_cython.py")
    target = os.path.join(STAGE, "py_ablation")
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(comp):
        if name.endswith((".pyd", ".py")):
            shutil.copy2(os.path.join(comp, name), os.path.join(target, name))

    with open(os.path.join(STAGE, "frozen_entry.py"), "w", encoding="utf-8") as fh:
        fh.write(ENTRY)


EXCLUDES = [    "tkinter", "unittest", "pydoc", "pytest", "setuptools", "pip",
    "PyQt6.QtWebEngineCore", "PyQt6.QtWebEngineWidgets", "PyQt6.QtWebEngineQuick",
    "PyQt6.QtQml", "PyQt6.QtQuick", "PyQt6.QtQuick3D", "PyQt6.QtQuickWidgets",
    "PyQt6.QtMultimedia", "PyQt6.QtMultimediaWidgets", "PyQt6.QtBluetooth",
    "PyQt6.QtPositioning", "PyQt6.QtNfc", "PyQt6.QtSerialPort", "PyQt6.QtSql",
    "PyQt6.QtTest", "PyQt6.QtDesigner", "PyQt6.QtHelp", "PyQt6.QtPdf", "PyQt6.QtPdfWidgets",
    "PyQt6.Qt3DCore", "PyQt6.Qt3DRender", "PyQt6.QtCharts", "PyQt6.QtDataVisualization",
    "matplotlib", "pandas", "scipy", "IPython", "jupyter", "notebook", "torch", "tensorflow",
]


def run_pyinstaller(dist: str, console: bool = False, name: str = NAME) -> None:
    args = [
        sys.executable, "-m", "PyInstaller",
        os.path.join(STAGE, "frozen_entry.py"),
        "--name", name,
        "--onedir",
        "--console" if console else "--windowed",
        "--noconfirm",
        "--paths", STAGE,
        "--distpath", dist,
        "--workpath", WORK,
        "--specpath", WORK,
        "--log-level", "WARN",
        # the compiled algorithm layer imports onnxruntime from inside .pyd modules, which
        # static analysis cannot see, so the runtime is collected explicitly
        "--collect-binaries", "onnxruntime",
        "--hidden-import", "onnxruntime",
        # same reason: the compiled exporter (state.pyd) imports stdlib modules that no
        # Python source in the bundle mentions
        "--hidden-import", "sqlite3",
        "--hidden-import", "csv",
        "--hidden-import", "json",
        "--hidden-import", "hashlib",
    ]
    # .pyd modules import each other; only the ones the GUI names directly are visible to
    # the analyser, so every compiled module is declared explicitly
    for mod in ("activity", "annotation", "correction", "dataset", "detector",
                "ingest", "pipeline", "vision"):
        args += ["--hidden-import", f"py_ablation.{mod}"]
    for mod in EXCLUDES:
        args += ["--exclude-module", mod]
    print("running pyinstaller ...")
    rc = subprocess.call(args, cwd=ROOT)
    if rc != 0:
        raise SystemExit(f"pyinstaller failed (exit {rc})")


def decorate(app_dir: str, ver: str) -> List[str]:
    """Weights, manuals, licence and the read-me live beside the .exe, not in the bundle."""
    lines = []
    weights_src = os.path.join(ROOT, "Assets", "Weights", "best.onnx")
    weights_dst = os.path.join(app_dir, "Assets", "Weights")
    os.makedirs(weights_dst, exist_ok=True)
    shutil.copy2(weights_src, weights_dst)
    lines.append(f"best.onnx\t{os.path.getsize(weights_src)}\t{sha256(weights_src)}")

    docs_dst = os.path.join(app_dir, "docs")
    os.makedirs(docs_dst, exist_ok=True)
    for m in MANUALS:
        src = os.path.join(ROOT, "docs", "manuals", m)
        if os.path.exists(src):
            shutil.copy2(src, docs_dst)

    for f in ("LICENSE",):
        src = os.path.join(ROOT, f)
        if os.path.exists(src):
            shutil.copy2(src, app_dir)

    with open(os.path.join(app_dir, "README_FIRST.txt"), "w", encoding="utf-8-sig", newline="\r\n") as fh:
        fh.write(README.format(ver=ver))

    with open(os.path.join(app_dir, "RELEASE_MANIFEST.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{NAME} {ver} - stand-alone Windows x64 build\n")
        fh.write(f"built: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        fh.write("py_ablation: compiled .pyd only; py_reviewer.state: compiled .pyd only\n")
        fh.write("python runtime: bundled by PyInstaller (CPython 3.12 x64)\n")
        fh.write("\n".join(lines) + "\n")
    return lines


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="build the stand-alone customer package")
    ap.add_argument("--force", action="store_true", help="rebuild from scratch")
    ap.add_argument("--zip", action="store_true", help="also write a .zip")
    ap.add_argument("--dist", default="exe", help="output folder name under release/customer")
    ap.add_argument("--console", action="store_true", help="console build, for diagnosing startup problems")
    ap.add_argument("--name", default=NAME, help="executable name")
    args = ap.parse_args(argv)

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        raise SystemExit("pyinstaller is not installed in this interpreter: pip install pyinstaller")

    ver = version()
    dist = os.path.join(ROOT, "release", "customer", args.dist)
    if os.path.exists(dist):
        if not args.force:
            raise SystemExit(f"{dist} already exists; pass --force to rebuild")
        shutil.rmtree(dist, ignore_errors=True)
    os.makedirs(dist, exist_ok=True)

    stage_tree()
    run_pyinstaller(dist, console=args.console, name=args.name)

    app_dir = os.path.join(dist, args.name)
    exe = os.path.join(app_dir, args.name + ".exe")
    if not os.path.exists(exe):
        raise SystemExit("pyinstaller produced no executable")
    decorate(app_dir, ver)

    total = sum(os.path.getsize(os.path.join(b, f)) for b, _d, fs in os.walk(app_dir) for f in fs)
    print(f"built: {app_dir}  ({total / 1e6:.1f} MB)")

    if args.zip:
        zpath = os.path.join(ROOT, "release", "customer", f"{NAME}-{ver}-win64.zip")
        if os.path.exists(zpath):
            os.remove(zpath)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for b, _d, fs in os.walk(app_dir):
                for f in fs:
                    p = os.path.join(b, f)
                    zf.write(p, os.path.relpath(p, app_dir))
        print(f"zipped: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
