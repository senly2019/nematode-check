"""The dish picker must never look like it accepted a dish while ignoring it."""

import pytest
from PyQt6.QtCore import Qt

from py_reviewer.i18n import set_lang
from py_reviewer.scope_dialog import DishScopeDialog, describe_selection


@pytest.fixture(autouse=True)
def _chinese():
    set_lang("zh", persist=False)
    yield


@pytest.fixture(scope="module")
def app():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _dialog(dishes, selected=None):
    return DishScopeDialog(dishes, selected or [])


def test_ticking_a_dish_switches_to_the_explicit_list(app):
    dishes = ["A1", "A2", "F1", "F2"]
    dialog = _dialog(dishes)
    assert dialog.radio_all.isChecked()          # nothing selected = every dish
    assert dialog.list_dishes.isEnabled()        # but the list is never a dead zone

    for i in range(dialog.list_dishes.count()):
        item = dialog.list_dishes.item(i)
        if item.text() == "F1":
            item.setCheckState(Qt.CheckState.Checked)
    assert dialog.radio_pick.isChecked()
    assert dialog.selected_dishes() == ["F1"]
    dialog.deleteLater()


def test_unticking_everything_falls_back_to_all_dishes(app):
    dialog = _dialog(["A1", "F1"], ["F1"])
    for i in range(dialog.list_dishes.count()):
        dialog.list_dishes.item(i).setCheckState(Qt.CheckState.Unchecked)
    assert dialog.selected_dishes() == []
    dialog.deleteLater()


def test_whole_columns_are_offered_as_a_shortcut(app):
    dialog = _dialog(["A1", "A2", "F1", "F2"], ["A1", "F1"])
    assert dialog.radio_column.isChecked()
    for chk in dialog.column_checks:
        wanted = chk.property("column") == "1"
        chk.setChecked(wanted)
    assert dialog.selected_dishes() == ["A1", "F1"]
    dialog.deleteLater()


def test_the_button_label_names_the_selection(app):
    everything = ["A1", "A2", "B1", "B2"]
    assert describe_selection(everything, []) == "全部培养皿"
    assert describe_selection(everything, ["A1"]) == "A1"
    assert describe_selection(["A1", "A2"], ["A1", "A2"]) == "第 1, 2 列"


def test_saved_dish_selection_filters_the_list_on_restart(tmp_path, monkeypatch):
    """Reopening the project must rebuild the queue from the saved selection, not show all."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication

    from py_reviewer.i18n import set_lang
    from py_reviewer.main_window import MainWindow
    from py_reviewer.state import Project, TaskState

    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "settings"))
    set_lang("zh", persist=False)
    app = QApplication.instance() or QApplication([])
    tasks = [TaskState(bn="260116", pn=pn, date=f"2026-01-{d}", frames=["x.jpg"],
                       status="analyzed")
             for pn in ("A1", "B1") for d in ("16", "19")]
    window = MainWindow(str(tmp_path))
    window.project = Project(root=str(tmp_path), output_dir=str(tmp_path), tasks=tasks)
    window.project.scope = {"date_from": "", "date_to": "", "dishes": ["A1"]}
    window._apply_saved_scope()
    app.processEvents()
    shown = [window.tree.topLevelItem(i).text(1)
             for i in range(window.tree.topLevelItemCount())]
    assert shown == ["A1", "A1"], shown
    assert window.btn_scope_dishes.text() == "A1"
    window.close()

