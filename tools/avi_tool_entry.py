# -*- coding: utf-8 -*-
"""PyInstaller entry point for the 静态图 → AVI tool (windowed, one file)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from images_to_avi import main      # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
