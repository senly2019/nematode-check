# -*- coding: utf-8 -*-
"""Entry point: ``python -m py_reviewer`` (optionally with a dataset folder argument)."""
from __future__ import annotations

import datetime
import os
import sys
import traceback

def _project_root() -> str:
    """Folder that holds ``Assets/Weights`` (and receives the log).

    Source runs use the folder above the package. A frozen one-folder build (PyInstaller)
    keeps its data next to the .exe, which is also where the weights stay visible so an
    operator can swap them by hand; the bundle is only a fallback.
    """
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        for cand in (exe_dir, getattr(sys, "_MEIPASS", "")):
            if cand and os.path.isdir(os.path.join(cand, "Assets", "Weights")):
                return cand
        return exe_dir
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


PROJECT_ROOT = _project_root()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PyQt6.QtCore import QTimer                   # noqa: E402
from PyQt6.QtGui import QFont                     # noqa: E402
from PyQt6.QtWidgets import QApplication          # noqa: E402

from py_reviewer.i18n import load_lang, set_lang   # noqa: E402
from py_reviewer import __version__                # noqa: E402
from py_reviewer.main_window import MainWindow
from py_reviewer.paths import display_path, store_path    # noqa: E402

LOG_NAME = "nematode_review.log"


def _log_path() -> str:
    for folder in (PROJECT_ROOT, os.path.join(os.path.expanduser("~"), "NematodeReview")):
        try:
            if folder and os.path.isdir(folder):
                return os.path.join(folder, LOG_NAME)
        except OSError:
            continue
    return os.path.join(os.path.expanduser("~"), LOG_NAME)


def _install_excepthook() -> None:
    """Report uncaught exceptions instead of letting Qt end the process silently.

    An exception raised inside a Qt slot cannot be caught by the caller; without this
    hook PyQt terminates the window with no visible reason, which reads as
    "the program closed itself".
    """
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(_log_path(), "a", encoding="utf-8") as fh:
                fh.write(f"\n[{datetime.datetime.now().isoformat(timespec='seconds')}]\n{text}")
        except OSError:
            pass
        sys.stderr.write(text)
        try:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "NematodeCheck Review",
                                 "An unexpected problem was reported and the window stays open.\n"
                                 "Details were written to:\n" + _log_path() + "\n\n"
                                 + f"{exc_type.__name__}: {exc}")
        except Exception:      # noqa: BLE001 - the hook itself must never raise
            pass

    sys.excepthook = hook


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Nematode Viability Review")
    app.setApplicationVersion(__version__)
    set_lang(load_lang(), persist=False)
    app.setFont(QFont("Microsoft YaHei" if load_lang() == "zh" else "Segoe UI", 9))
    _install_excepthook()

    win = MainWindow(PROJECT_ROOT)
    win.show()

    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        win.edit_root.setText(display_path(sys.argv[1]))
        win.on_scan(auto=True)
    else:
        from py_reviewer.engine import looks_like_dataset
        root = store_path(win.edit_root.text())
        if root and looks_like_dataset(root):
            # a remembered dataset is scanned right away, so the task list and the
            # previous results are there at start-up; a folder that only happens to be
            # remembered (Documents, a share) is left alone
            QTimer.singleShot(0, lambda: win.on_scan(auto=True))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
