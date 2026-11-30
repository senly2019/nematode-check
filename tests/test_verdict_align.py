"""Verdicts must follow the box they were computed for, even when the operator edits
boxes while a run is in flight."""

from types import SimpleNamespace

from py_reviewer.main_window import align_verdicts


def _box(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, alive=None, manual=False)


def _res(alive) -> dict:
    return {"alive": alive, "stage": "", "min_score": 0.9}


def test_untouched_run_pairs_every_box():
    boxes = [_box("a"), _box("b")]
    pairs, skipped = align_verdicts(boxes, [_res(True), _res(False)], list(boxes))
    assert skipped == 0
    assert [b.name for b, _ in pairs] == ["a", "b"]
    assert [r["alive"] for _, r in pairs] == [True, False]


def test_box_deleted_mid_run_does_not_shift_its_verdict_onto_a_neighbour():
    a, b, c = _box("a"), _box("b"), _box("c")
    launched = [a, b, c]                 # worker saw three worms
    live = [a, c]                        # operator deleted b while it ran
    pairs, skipped = align_verdicts(live, [_res(True), _res(False), _res(True)], launched)
    assert skipped == 1
    assert [(bx.name, r["alive"]) for bx, r in pairs] == [("a", True), ("c", True)]


def test_box_added_mid_run_stays_unresolved():
    a = _box("a")
    launched = [a]
    added = _box("new")
    live = [a, added]
    pairs, skipped = align_verdicts(live, [_res(False)], launched)
    assert skipped == 0
    assert [(bx.name, r["alive"]) for bx, r in pairs] == [("a", False)]
    assert added.alive is None           # a second run has to judge it


def test_no_launch_snapshot_keeps_the_old_positional_behaviour():
    boxes = [_box("a"), _box("b")]
    pairs, skipped = align_verdicts(boxes, [_res(True), _res(False)], None)
    assert skipped == 0
    assert [bx.name for bx, _ in pairs] == ["a", "b"]
