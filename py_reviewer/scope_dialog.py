# -*- coding: utf-8 -*-
"""Dish scope picker: all dishes, whole columns, or an explicit list.

A plate is named ``<letter><number>`` in the recordings (``A1`` ... ``F1``), so the
number after the letter identifies the *column* of the plate layout: selecting
column 1 means every dish ending in ``1``. Operators usually work column by
column, which is why the dialog offers that shortcut next to the explicit list.
"""
from __future__ import annotations

from typing import List

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGridLayout,
                             QGroupBox, QLabel, QListWidget, QListWidgetItem,
                             QRadioButton, QVBoxLayout)

from .i18n import tr


def dish_column(dish: str) -> str:
    """``A1`` -> ``1``; falls back to the whole name when there is no digit."""
    digits = "".join(ch for ch in dish if ch.isdigit())
    return digits or dish


class DishScopeDialog(QDialog):
    """Choose which dishes the statistics and the automatic analysis cover.

    ``selected`` is a list of dish positions; an empty list means *all dishes*.
    """

    def __init__(self, dishes: List[str], selected: List[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Dish range"))
        self.setMinimumWidth(420)
        self._dishes = sorted(dishes)
        selected = [d for d in (selected or []) if d in self._dishes]

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(tr("The range applies to the automatic analysis, the summary "
                                   "table, the statistics and every export.")))

        self.radio_all = QRadioButton(tr("All dishes"))
        self.radio_column = QRadioButton(tr("By column (the digit after the plate letter)"))
        self.radio_pick = QRadioButton(tr("Choose dishes"))
        layout.addWidget(self.radio_all)
        layout.addWidget(self.radio_column)
        layout.addWidget(self.radio_pick)

        # ---- columns ----
        self.box_columns = QGroupBox()
        grid = QGridLayout(self.box_columns)
        self.column_checks: List[QCheckBox] = []
        columns = sorted({dish_column(d) for d in self._dishes}, key=_column_sort_key)
        for i, col in enumerate(columns):
            members = [d for d in self._dishes if dish_column(d) == col]
            chk = QCheckBox(tr("Column {col}  ({members})").format(
                col=col, members=", ".join(members)))
            chk.setProperty("column", col)
            self.column_checks.append(chk)
            grid.addWidget(chk, i // 2, i % 2)
        layout.addWidget(self.box_columns)

        # ---- explicit list ----
        self.list_dishes = QListWidget()
        self.list_dishes.setMinimumHeight(150)
        for dish in self._dishes:
            item = QListWidgetItem(dish)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if dish in selected
                               else Qt.CheckState.Unchecked)
            self.list_dishes.addItem(item)
        layout.addWidget(self.list_dishes, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("OK"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # ticking a dish means "choose dishes": the list must never be a dead zone the
        # operator can poke at while another mode silently ignores it
        self.list_dishes.itemChanged.connect(self._on_item_changed)
        self.radio_all.toggled.connect(self._update_enabled)
        self.radio_column.toggled.connect(self._update_enabled)
        self.radio_pick.toggled.connect(self._update_enabled)

        # initial state: no selection = all dishes; a set of whole columns picks the
        # column shortcut, anything else falls back to the explicit list
        if not selected:
            self.radio_all.setChecked(True)
        else:
            covered = {dish_column(d) for d in selected}
            expected = [d for d in self._dishes if dish_column(d) in covered]
            if len(covered) <= 3 and len(selected) == len(expected):
                self.radio_column.setChecked(True)
                for chk in self.column_checks:
                    if chk.property("column") in covered:
                        chk.setChecked(True)
            else:
                self.radio_pick.setChecked(True)
        self._update_enabled()

    # ------------------------------------------------------------ behaviour
    def _update_enabled(self, *_args) -> None:
        self.box_columns.setEnabled(self.radio_column.isChecked())
        # the list stays live: a tick on it switches to the explicit mode by itself
        self.list_dishes.setEnabled(True)

    def _on_item_changed(self, *_args) -> None:
        if self.radio_pick.isChecked():
            return
        self.radio_pick.setChecked(True)

    def selected_dishes(self) -> List[str]:
        """Empty list = every dish."""
        if self.radio_all.isChecked():
            return []
        if self.radio_column.isChecked():
            cols = {chk.property("column") for chk in self.column_checks if chk.isChecked()}
            return [d for d in self._dishes if dish_column(d) in cols]
        picked = []
        for i in range(self.list_dishes.count()):
            item = self.list_dishes.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                picked.append(item.text())
        return picked


def _column_sort_key(col: str):
    return (0, int(col)) if col.isdigit() else (1, col)


def describe_selection(dishes: List[str], selected: List[str]) -> str:
    """Short label for the button: 'All dishes' / 'Column 1' / 'A1, B1, C1'."""
    if not selected:
        return tr("All dishes")
    columns = {dish_column(d) for d in selected}
    all_dishes = set(dishes)
    same_column = len(selected) == sum(1 for d in all_dishes if dish_column(d) in columns)
    if same_column and len(columns) <= 3:
        return tr("Column {cols}").format(cols=", ".join(sorted(columns, key=_column_sort_key)))
    text = ", ".join(sorted(selected))
    if len(text) > 42:
        text = text[:39] + "…"
    return text
