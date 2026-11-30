# -*- coding: utf-8 -*-
"""Interactive nematode viability review (PyQt6).

Modules:
    state.py        project state, persistence and export (CSV / SQLite / label files)
    engine.py       folder scan + ONNX detection + viability classification (reuses py_ablation)
    canvas.py        image canvas (zoom / pan / draw boxes / live-dead colouring)
    worker.py        background analysis thread
    main_window.py   main window and interaction flow
    i18n.py          English / Simplified Chinese message catalogue
"""
__version__ = "1.0.3"

from .main_window import MainWindow
