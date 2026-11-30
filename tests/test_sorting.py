# -*- coding: utf-8 -*-
"""Header-click sorting: typed keys instead of the displayed text."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QTreeWidget

from py_reviewer.main_window import SummaryItem, TaskTreeItem


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_task_tree_sorts_live_counts_numerically(app):
    tree = QTreeWidget()
    tree.setColumnCount(5)
    tree.setSortingEnabled(True)
    rows = [("1", "A1", "2026-01-16", "Analysed", "3/28", (0, 3, 28)),
            ("2", "A2", "2026-01-16", "Analysed", "12/4", (0, 12, 4)),
            ("3", "A3", "2026-01-16", "Analysed", "9/9", (0, 9, 9))]
    for num, text, date, status, pair, key in rows:
        tree.addTopLevelItem(TaskTreeItem([num, text, date, status, pair],
                                          [int(num), text, date, 0, key]))
    tree.sortItems(4, Qt.SortOrder.DescendingOrder)
    # 12/4 must come first: text order would put "9/9" ahead of "12/4"
    assert tree.topLevelItem(0).text(4) == "12/4"
    assert tree.topLevelItem(1).text(4) == "9/9"
    assert tree.topLevelItem(2).text(4) == "3/28"


def test_task_tree_sorts_row_numbers_numerically(app):
    tree = QTreeWidget()
    tree.setColumnCount(5)
    tree.setSortingEnabled(True)
    for num in (9, 10, 11):
        tree.addTopLevelItem(TaskTreeItem([str(num), "A1", "2026-01-16", "-", "-"],
                                          [num, "A1", "2026-01-16", 0, (False, 0, 0)]))
    tree.sortItems(0, Qt.SortOrder.AscendingOrder)
    assert [tree.topLevelItem(i).text(0) for i in range(3)] == ["9", "10", "11"]


def test_summary_item_compares_numbers(app):
    low = SummaryItem("0.10", 0.10)
    high = SummaryItem("0.87", 0.87)
    missing = SummaryItem("-", -1.0)
    assert low < high
    assert missing < low
    assert not high < low


def test_sharpness_column_sorts_numerically(app):
    """The sixth column sorts on the value, and an unmeasured dish-day stays last."""
    from PyQt6.QtWidgets import QTreeWidget

    tree = QTreeWidget()
    tree.setColumnCount(6)
    tree.setSortingEnabled(True)
    rows = [("1", "A1", "2026-11-06", "Analysed", "1/30", "88"),
            ("2", "A2", "2026-11-06", "Analysed", "3/31", "1200"),
            ("3", "A3", "2026-11-06", "Analysed", "2/33", "-")]
    keys = [88.0, 1200.0, -1.0]
    for (num, dish, date, status, pair, sharp), key in zip(rows, keys):
        tree.addTopLevelItem(TaskTreeItem([num, dish, date, status, pair, sharp],
                                          [int(num), dish, date, 0, (True, 0, 0), key]))
    tree.sortItems(5, Qt.SortOrder.DescendingOrder)
    assert [tree.topLevelItem(i).text(1) for i in range(3)] == ["A2", "A1", "A3"]
    tree.sortItems(5, Qt.SortOrder.AscendingOrder)
    assert tree.topLevelItem(0).text(1) == "A3"


def test_box_number_keeps_sort_key(app):
    """The '#' column sorts on the animal number, not on the digits as text."""
    ninth = SummaryItem("9", 9)
    tenth = SummaryItem("10", 10)
    tenth.setData(Qt.ItemDataRole.UserRole, 9)
    assert ninth < tenth
    assert tenth.data(Qt.ItemDataRole.UserRole) == 9
