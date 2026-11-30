"""The batch status line and the log lines must speak one language at a time.

A placeholder matches anything, so a short template such as "Batch {i}/{n}" also
matches the whole four-part progress line and drops the words of the longer
template.  These cases pin the order down.
"""

import pytest

from py_reviewer import i18n


@pytest.fixture(autouse=True)
def _english_then_chinese():
    i18n.set_lang("zh", persist=False)
    yield
    i18n.set_lang("zh", persist=False)


def _zh(text):
    i18n.set_lang("zh", persist=False)
    return i18n.tr(text)


def _en(text):
    i18n.set_lang("en", persist=False)
    return i18n.tr(text)


def test_the_long_progress_line_keeps_all_its_words():
    text = _zh("Batch 0/1 done · 1 in parallel · A1 2026-11-06 · Classifying animal 1/1")
    assert text.startswith("批次 0/1 已完成 · 并行 1 路 · A1 2026-11-06")
    assert "done" not in text and "in parallel" not in text


def test_the_short_forms_still_work():
    assert _zh("Batch 3/40") == "批次 3/40"
    assert _zh("Batch 3/40 done · 2 in parallel") == "批次 3/40 已完成 · 并行 2 路"
    assert _zh("Detecting frame 5/54") == "检测 5/54 帧"


def test_every_log_line_has_a_counterpart():
    pairs = [
        ("扫描完成：504 个任务", "Scan finished: 504 dish-days"),
        ("已检出 23 只，请审核标注框", "Detected 23 animals; please review the boxes"),
        ("分析全部：已排队 684 个皿-天", "Analyse all: 684 dish-day(s) queued"),
        ("分析全部完成：684/684 个皿-天", "Analyse all finished: 684/684 dish-day(s)"),
        ("判定完成：A1 2026-11-06，活 12 / 死 5（未判定 6）",
         "Classified: A1 2026-11-06, live 12 / dead 5 (6 unresolved)"),
        ("检测完成：A1 2026-11-06，23 只（基准帧 #1）",
         "Detection finished: A1 2026-11-06, 23 animals (base frame #1)"),
        ("标注文件已导出：5 个 → C:\\l", "Label files exported: 5 → C:\\l"),
        ("无法打开文件夹：boom", "Cannot open the folder: boom"),
    ]
    for zh, en in pairs:
        assert _en(zh) == en, zh
        # the reverse may pick an older wording for the same line; it only has to be Chinese
        back = _zh(en)
        assert any("\u4e00" <= c <= "\u9fff" for c in back), (en, back)


def test_the_start_prompt_is_translated():
    assert _zh("Start now?") == "现在开始？"
    assert _en("现在开始？") == "Start now?"


def test_a_glued_line_translates_fragment_by_fragment():
    from py_reviewer.i18n import set_lang, tr

    set_lang("zh", persist=False)
    line = "Batch 0/1 done · 1 in parallel · A1 2026-11-06 · Classifying animal 1/1"
    out = tr(line)
    assert "Classifying animal" not in out
    assert "批次 0/1 已完成" in out and "判定 1/1 条" in out

