# -*- coding: utf-8 -*-
"""Assemble an end-user kit (the "green" flavour: the target machine needs Python 3.12).

Unlike :mod:`build_release`, which packs the full research capsule for peer review
(tests, tools, demo data, reference annotations), this kit ships only what a customer
runs: the application packages with the algorithm layer compiled to ``.pyd``, the
default weights, the two user manuals, a dependency list and two one-click scripts.

Usage::

    python tools/build_customer.py --force --zip
    python tools/build_customer.py --out release/customer/NematodeCheck-1.0.0 --force --zip

The kit layout (must match the launcher and ``PROJECT_ROOT`` in ``py_reviewer``)::

    NematodeCheck-<ver>/
        py_reviewer/            # GUI source, state.py replaced by state.<tag>.pyd
        py_ablation/            # compiled core, no .py for the algorithm modules
        Assets/Weights/best.onnx
        docs/                   # ZH / EN user manual (pdf, docx)
        requirements.txt
        LICENSE
        README_FIRST.txt
        1-install-dependencies.bat
        2-start.bat
        RELEASE_MANIFEST.txt
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import os
import re
import shutil
import sys
import zipfile
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WEIGHTS = ["best.onnx"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "ReviewOutput", "eval_results"}
SKIP_REVIEWER_FILES = {"README.md"}

MANUAL_SRC = os.path.join(ROOT, "docs", "manuals")
MANUAL_FILES = ["NematodeCheck_UserManual_ZH.pdf", "NematodeCheck_UserManual_ZH.docx",
                "NematodeCheck_UserManual_EN.pdf", "NematodeCheck_UserManual_EN.docx"]

QUICK_START = """NematodeCheck Review {ver} - 快速上手
=============================================

环境要求
  64 位 Windows 10/11，已安装 Python 3.12（python.org 官方安装包，安装时勾选 Add to PATH）。

三步开始
  1) 双击 1-install-dependencies.bat，等它跑完。它会在本文件夹里建一个 .venv 虚拟环境，
     并安装 PyQt6 / onnxruntime / opencv 等依赖（约 150 MB，只需一次，需要联网）。
  2) 双击 2-start.bat，主界面出现即安装成功。
  3) 在「数据目录」里选培养皿图像文件夹（形如 批次/日期/筛选皿名），点「扫描」。

常用
  · 默认权重是 Assets/Weights/best.onnx；换权重走「模型与判定参数」里的浏览按钮。
  · 分析结果写到数据目录下的 ReviewOutput 子目录（CSV、数据库、截图都跟着数据走）。
  · 中文/英文界面在顶部菜单切换；完整流程与参数说明见 docs 下的用户手册。
  · 双击底部单行日志可看完整日志；双击左侧「任务列表」标题可让任务列表占满左栏。

排错
  · 提示找不到 Python：重装 Python 3.12，确认 py -3.12 -V 能返回版本号。
  · 提示缺 PyQt6：重新双击 1-install-dependencies.bat（多半是上次联网中断）。
  · 启动失败会弹窗，详细信息写在本文件夹的 nematode_review.log，把它发给我们即可。
"""

INSTALL_BAT = r"""@echo off
setlocal
cd /d "%~dp0"
title NematodeCheck - installing dependencies

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] creating local virtual environment ...
    py -3.12 -m venv .venv 2>nul
    if errorlevel 1 python -m venv .venv
    if errorlevel 1 goto no_python
) else (
    echo [1/2] virtual environment already exists, reusing it.
)

echo [2/2] installing dependencies, this may take a few minutes ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Done. Now double-click 2-start.bat to launch the app.
pause
exit /b 0

:no_python
echo.
echo [ERROR] Python 3.12 was not found on this machine.
echo Install the 64-bit build from https://www.python.org/downloads/windows/
echo and tick "Add python.exe to PATH", then run this file again.
pause
exit /b 1

:failed
echo.
echo [ERROR] Dependency installation failed. Check the network / proxy and retry.
pause
exit /b 1
"""

RUN_BAT = r"""@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" goto run_venv

py -3.12 -c "import PyQt6.QtWidgets" >nul 2>&1
if errorlevel 1 goto no_deps
py -3.12 -m py_reviewer %*
goto done

:run_venv
".venv\Scripts\pythonw.exe" -m py_reviewer %*
goto done

:no_deps
echo.
echo [ERROR] Dependencies are missing. Run 1-install-dependencies.bat first.
pause

:done
if errorlevel 1 (
    echo.
    echo [ERROR] Startup failed. Details are in nematode_review.log
    pause
)
endlocal
"""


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


def copy_reviewer(dst: str) -> int:
    """Copy the GUI package, leaving state.py out (the .pyd replaces it)."""
    n = 0
    src = os.path.join(ROOT, "py_reviewer")
    for base, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(base, src)
        target = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target, exist_ok=True)
        for name in files:
            if name in SKIP_REVIEWER_FILES or name == "state.py":
                continue
            if name.endswith((".pyc", ".pyo")):
                continue
            shutil.copy2(os.path.join(base, name), os.path.join(target, name))
            n += 1
    return n


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="assemble an end-user kit")
    ap.add_argument("--out", default="", help="output folder (default release/customer/NematodeCheck-<ver>)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing folder")
    ap.add_argument("--zip", action="store_true", help="also write a .zip next to the folder")
    args = ap.parse_args(argv)

    ver = version()
    dst = os.path.abspath(args.out or os.path.join(ROOT, "release", "customer", f"NematodeCheck-{ver}"))
    if os.path.exists(dst):
        if not args.force:
            raise SystemExit(f"{dst} already exists; pass --force to rebuild")
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)

    # 1) GUI package (state.py replaced by the native module)
    copied = copy_reviewer(os.path.join(dst, "py_reviewer"))
    pyds = glob.glob(os.path.join(ROOT, "build_cython", "py_reviewer", "state.*.pyd"))
    if not pyds:
        raise SystemExit("build_cython/py_reviewer/state.*.pyd missing; run tools/build_cython.py")
    shutil.copy2(pyds[0], os.path.join(dst, "py_reviewer"))
    copied += 1

    # 2) compiled algorithm package
    src = os.path.join(ROOT, "build_cython", "py_ablation")
    if not os.path.isdir(src):
        raise SystemExit("build_cython/py_ablation missing; run tools/build_cython.py")
    target = os.path.join(dst, "py_ablation")
    os.makedirs(target, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if name.endswith((".pyd", ".py")):
            shutil.copy2(os.path.join(src, name), os.path.join(target, name))
            copied += 1
    n_pyd = len([n for n in os.listdir(target) if n.endswith(".pyd")])

    # 3) weights
    weights_src = os.path.join(ROOT, "Assets", "Weights")
    weights_dst = os.path.join(dst, "Assets", "Weights")
    os.makedirs(weights_dst, exist_ok=True)
    weight_lines = []
    for w in WEIGHTS:
        src_w = os.path.join(weights_src, w)
        if not os.path.exists(src_w):
            raise SystemExit(f"missing weight: {src_w}")
        shutil.copy2(src_w, os.path.join(weights_dst, w))
        copied += 1
        weight_lines.append(f"{w}\t{os.path.getsize(src_w)}\t{sha256(src_w)}")

    # 4) manuals
    manuals_dst = os.path.join(dst, "docs")
    os.makedirs(manuals_dst, exist_ok=True)
    for m in MANUAL_FILES:
        src_m = os.path.join(MANUAL_SRC, m)
        if not os.path.exists(src_m):
            print(f"[warn] missing manual: {m}")
            continue
        shutil.copy2(src_m, os.path.join(manuals_dst, m))
        copied += 1

    # 5) dependency list, licence, scripts, note
    req_src = os.path.join(ROOT, "py_reviewer", "requirements.txt")
    shutil.copy2(req_src, os.path.join(dst, "requirements.txt"))
    copied += 1
    for f in ("LICENSE",):
        src_f = os.path.join(ROOT, f)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(dst, f))
            copied += 1

    with open(os.path.join(dst, "1-install-dependencies.bat"), "w", encoding="ascii", newline="\r\n") as fh:
        fh.write(INSTALL_BAT)
    with open(os.path.join(dst, "2-start.bat"), "w", encoding="ascii", newline="\r\n") as fh:
        fh.write(RUN_BAT)
    with open(os.path.join(dst, "README_FIRST.txt"), "w", encoding="utf-8-sig", newline="\r\n") as fh:
        fh.write(QUICK_START.format(ver=ver))
    copied += 3

    manifest = os.path.join(dst, "RELEASE_MANIFEST.txt")
    with open(manifest, "w", encoding="utf-8") as fh:
        fh.write(f"NematodeCheck Review {ver} - end-user kit\n")
        fh.write(f"built: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        fh.write(f"files: {copied}\n")
        fh.write("py_ablation: %d compiled .pyd modules (no Python source for the algorithm layer)\n" % n_pyd)
        fh.write("state.py: shipped as %s\n" % os.path.basename(pyds[0]))
        fh.write("interpreter: CPython 3.12 x64 on the target machine\n")
        fh.write("\n".join(weight_lines) + "\n")
        fh.write("\nSteps:\n  1-install-dependencies.bat\n  2-start.bat\n")

    total = sum(os.path.getsize(os.path.join(b, f)) for b, _d, fs in os.walk(dst) for f in fs)
    print(f"built: {dst}  ({copied} files, {total / 1e6:.1f} MB, {n_pyd} pyd)")

    if args.zip:
        zpath = dst + ".zip"
        if os.path.exists(zpath):
            os.remove(zpath)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for b, _d, fs in os.walk(dst):
                for f in fs:
                    p = os.path.join(b, f)
                    zf.write(p, os.path.relpath(p, dst))
        print(f"zipped: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
