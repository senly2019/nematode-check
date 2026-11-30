# -*- coding: utf-8 -*-
"""Shared fixtures: put the repository root on sys.path and build a tiny synthetic dataset."""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope="session", autouse=True)
def isolated_settings(tmp_path_factory):
    """Keep every QSettings write inside a temporary INI file (never the registry)."""
    folder = tmp_path_factory.mktemp("settings")
    previous = os.environ.get("NEMATODE_SETTINGS_DIR")
    os.environ["NEMATODE_SETTINGS_DIR"] = str(folder)
    yield folder
    if previous is None:
        os.environ.pop("NEMATODE_SETTINGS_DIR", None)
    else:
        os.environ["NEMATODE_SETTINGS_DIR"] = previous


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\xff\xd8\xff\xd9")   # minimal JPEG header/footer; scanning never decodes


@pytest.fixture()
def flat_dataset(tmp_path):
    """One batch folder holding one date folder with four frames of one dish."""
    date_dir = tmp_path / "batch" / "2026-07-09"
    for idx in (1, 5, 9, 13):
        _touch(str(date_dir / f"20260709_A1_{idx:04d}_20260709_090000.jpg"))
    _touch(str(date_dir / "20260709_A1_0017_20260709_090000-repaired.jpg"))
    _touch(str(date_dir / "20260709_A1_0021_20260709_090000-temp.jpg"))
    _touch(str(date_dir / "20260709_A1_0025_20260709_saveasforpaper.jpg"))
    _touch(str(date_dir / "notes.txt"))
    return str(tmp_path / "batch")


@pytest.fixture()
def demo_root():
    return os.path.join(ROOT, "demo_data")
