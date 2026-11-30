# -*- coding: utf-8 -*-
"""Bilingual catalogue: coverage, lookup direction and unknown-string passthrough."""
from __future__ import annotations

import os
import sys

from py_reviewer.i18n import (DEFAULT_LANG, EN2ZH, LANGS, ZH2EN, lang, set_lang,
                              tr, load_lang)


def test_catalogue_is_symmetric():
    assert set(LANGS) == {"en", "zh"}
    assert DEFAULT_LANG in LANGS
    for en, zh in EN2ZH.items():
        assert ZH2EN.get(zh) == en, f"missing reverse entry for {zh!r}"
        assert en.strip() and zh.strip()


def test_forward_and_backward_lookup():
    set_lang("zh", persist=False)
    assert lang() == "zh"
    assert tr("Dish") == "培养皿"
    assert tr("Analyse dish") == "分析选中皿"
    set_lang("en", persist=False)
    assert tr("培养皿") == "Dish"
    assert tr("分析选中皿") == "Analyse dish"


def test_unknown_strings_pass_through():
    set_lang("zh", persist=False)
    assert tr("A sentence nobody translated.") == "A sentence nobody translated."
    assert tr("") == ""


def test_invalid_language_falls_back():
    set_lang("de", persist=False)
    assert lang() == DEFAULT_LANG


def test_settings_roundtrip(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    set_lang("zh", persist=True)
    assert load_lang() == "zh"
    set_lang("en", persist=True)
    assert load_lang() == "en"
    set_lang("en", persist=False)


def test_batch_progress_lines_are_translated():
    set_lang("zh", persist=False)
    assert tr("Batch 2/504 done · 2 in parallel") == "批次 2/504 已完成 · 并行 2 路"
    assert tr("Batch 12/504 done · 3 in parallel · B3 2026-01-16 · 判定 23/29 条") == \
        "批次 12/504 已完成 · 并行 3 路 · B3 2026-01-16 · 判定 23/29 条"
    assert tr("[batch 2/504] B2 2026-01-16: live 23 / dead 8 (0 unresolved)") == \
        "[批次 2/504] B2 2026-01-16：活 23 / 死 8（未判定 0）"
    assert tr("Auto-analyse all: 504 dish-day(s) queued") == "全部自动分析：已排入 504 个皿-天"
    assert tr("All tasks analysed ✓") == "全部任务分析完成 ✓"
    set_lang("en", persist=False)
    assert tr("批次 2/504 已完成 · 并行 2 路") == "Batch 2/504 done · 2 in parallel"
