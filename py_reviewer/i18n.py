# -*- coding: utf-8 -*-
"""Bilingual user interface strings (English / Simplified Chinese).

The English text is the source language of the source code; the Chinese
catalog is derived from the same message table, so any string that has no
entry is simply left untranslated instead of breaking the layout.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from PyQt6.QtCore import QSettings
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractButton, QComboBox, QDockWidget, QGroupBox, QLabel, QLineEdit,
    QTabWidget, QTableWidget, QWidget,
)

LANGS = {"en": "English", "zh": "中文"}
DEFAULT_LANG = "en"
_SETTINGS_ORG = "NematodeCheck"
_SETTINGS_APP = "ReviewTool"

_LANG = DEFAULT_LANG

# --------------------------------------------------------------- catalogs
EN2ZH: Dict[str, str] = {
    "  dead": "  死",
    "  live": "  活",
    " (all done — ready to export)": "（全部完成，可导出保存）",
    " (manual)": "（人工）",
    " or ": " 或 ",
    "\"Nematode Viability Review\"": "\"线虫死活交互分析\"",
    "\"No usable images for this task\"": "\"该任务没有可用图像\"",
    "\"Results saved to:\\n\"": "\"结果已保存到：\\n\"",
    "\"analyzed\": \"Analysed\",": "\"analyzed\": \"已判定\",",
    "\"corrected\": \"Curated\",": "\"corrected\": \"已人工校正\",",
    "\"pending\": \"Pending\",": "\"pending\": \"待分析\",",
    "\"reviewing\": \"Review needed\",": "\"reviewing\": \"待审核标注\",",
    "(Yes = re-detect and overwrite; No = cancel)": "（选“是”将从头重新检测并覆盖现有框，选“否”取消）",
    "* ``YoloOnnxDetector``          -- supports both YOLOv5 and YOLOv8-11 export layouts": "* ``YoloOnnxDetector``          —— YOLOv5 / YOLOv8-11 两种导出布局都支持",
    "* ``activity.classify_full``    -- template matching -> three heat maps -> 2x2 quadrant difference": "* ``activity.classify_full``    —— 模板匹配 → 三路热力图 → 2×2 象限差分 的完整判定链",
    "* ``root`` holds batch folders, each batch holding date folders.": "* ``root`` 下是若干批次文件夹, 批次下再是日期文件夹。",
    "* ``root`` holds date folders directly -- ``root`` itself is one dish batch (BN);": "* ``root`` 下直接是日期文件夹 —— ``root`` 本身就是一个培养皿批次(BN)；",
    "* an LRU cache makes the second loop practically disk-free.": "* 用 LRU 缓存，循环播放第二遍基本不再读盘。",
    "* central '1  Annotate & classify': canvas (delete / draw boxes), box list, viability": "* 中间「① 审核与判定」：图像画布（可删框 / 补框）+ 框列表 + 死活结果",
    "* central '2  Summary and export': summary table, result files and the SQLite export": "* 中间「② 总览与保存」：全部任务汇总表、结果文件与数据库导出",
    "* decoding goes through ``py_ablation.vision.imread`` (Unicode-safe paths);": "* 解码走 ``py_ablation.vision.imread``（Unicode 路径安全）；",
    "* frames larger than ``max_side`` are downscaled, keeping switching smooth and the cache at a few tens of MB;": "* 超过 ``max_side`` 的帧先等比缩小，既保证画布切换流畅，也把缓存控制在几十 MB；",
    "* left 'Console': dataset root, model parameters, task list (one task = one dish-day)": "* 左侧「控制台」：数据目录、模型参数、任务列表（每个任务 = 一个培养皿的一天）",
    "+ (\"\" if alive is None else (\"  live\" if alive else \"  dead\")))": "+ (\"\" if alive is None else (\"  活\" if alive else \"  死\")))",
    "1  Annotate and classify": "① 审核与判定",
    "1. on-demand analysis of a single dish-day instead of one long batch run, so each dish can be reviewed;": "1. 单皿按需分析（不是整批一次跑完），便于逐皿人工审核；",
    "2  Summary and export": "② 总览与保存",
    "2. images are read once for detection and once more for per-box crops, so hundreds of large frames are never held in RAM;": "2. 检测只读一遍图，判定阶段再按框裁剪一遍，避免把上百张大图常驻内存；",
    "3. every long step reports progress, can be cancelled, and never blocks the UI.": "3. 所有耗时步骤都可回传进度、可取消，UI 不阻塞。",
    "A *task* = all images of one Petri dish on one day (BN + date + position).": "一个 *任务* = 一个培养皿在一天的全部图像（BN + Date + PN）。",
    "A background job is running; wait for it or cancel first": "后台任务正在运行，请等待完成或先取消",
    "A review project: dataset root + all tasks + parameters.": "一个审阅工程：数据根目录 + 全部任务 + 参数。",
    "A / D — previous / next dish-day   ·   X — delete the selected box": "A / D — 上一个 / 下一个皿-天   ·   X — 删除选中的标注框",
    "Compare…": "对照工程…",
    "Clear comparison": "取消对照",
    "Import project…": "导入工程…",
    "Choose a comparison project": "选择对照工程文件",
    "Choose a project file": "选择工程文件",
    "Load failed": "载入失败",
    "That project file holds no dish-day": "该工程文件里没有皿-天",
    "That is the project already on screen": "这就是当前已打开的工程",
    "That project has no analysed dish-day yet": "该工程还没有已判定的皿-天",
    "Reference": "对照",
    "Add box": "补画框",
    "补画框 — 按 W 切到这里": "Add box — press W to switch here",
    "All ONNX inference and image decoding run inside the thread; the UI only shows progress and results,": "所有 ONNX 推理与图像解码都放在线程里执行，UI 只负责进度与结果展示，",
    "All grayscale frames are read sequentially and every animal is cropped in memory;": "一次顺序读完全部帧的灰度图，在内存里为每条线虫裁好 crop；",
    "All raw frames of this dish-day (not the subsampled frames used for detection).": "该皿当天的全部原始帧（不是检测用的抽样帧）。",
    "All tasks analysed — switch to '2 Summary & export' to export": "所有任务均已分析完成，可切到“② 总览与保存”导出结果",
    "All tasks analysed ✓": "全部任务已分析完成 ✓",
    "Analyse dish": "分析选中皿",
    "Analysed": "已判定",
    "Analysis failed": "分析失败",
    "Annotations changed — run 'Confirm & classify' again": "标注已修改，请重新点“确认标注并自动判定”",
    "BN/PN/Date form the composite primary key; box strings follow the pipeline format ``x y w h|x y w h``.": "BN/PN/Date 为联合主键；框字符串沿用判定链格式 ``x y w h|x y w h``。",
    "Base frame": "回到基准帧",
    "Box list: click a row to select; double-click the Live/Dead cell to toggle": "框列表：单击选中，双击“死活”列可切换 活/死",
    "Boxes": "显示框",
    "CSV exported": "CSV 已导出",
    "Cancel job": "取消当前任务",
    "Cancelled": "已取消",
    "Cancelled by user": "用户取消",
    "Cancelling…": "正在取消…",
    "Classified: double-click the Live/Dead cell (or use Mark live / Mark dead) to override.": "已自动判定：可在框列表双击“死活”列或按“标为活/标为死”人工改判。",
    "Classifying…": "判定中…",
    "Conf.": "置信度",
    "Confidence threshold": "置信度阈值",
    "Confirm and classify": "确认标注并判定死活",
    "Confirm and classify →": "确认标注并自动判定 →",
    "Auto-analyse all (detect + classify)": "① 自动分析全部（检测＋判定）",
    "① Auto-analyse everything in the range (detect + classify)":
        "① 自动分析范围内全部（检测＋判定）",
    "① Auto-analyse everything in the range (detect only)":
        "① 自动分析范围内全部（仅检测）",
    "① Auto-analyse everything in the range (classify only)":
        "① 自动分析范围内全部（仅判定）",
    "Detect + classify": "检测＋判定",
    "Detect only": "仅检测",
    "Classify only": "仅判定",
    "Only run detection: every dish-day of the range that has no boxes yet gets boxes, no verdict is refreshed":
        "只做检测：范围内还没有标注框的皿-天会被检出并标注，不刷新判定结果",
    "Only run viability classification: the existing boxes of every analysed dish-day of the range are judged again, nothing is detected":
        "只做判定：范围内已分析皿-天用现有标注框重新判定，不做检测",
    "Detect every dish-day in the range that has no boxes yet, then classify both the new ones and the ones already detected; it moves on by itself until the range is done":
        "对范围内还没有标注框的皿-天做检测，再对新检出的和已检出的皿-天做判定；自动逐皿推进到范围结束",
    "will be detected in one run (no verdict is refreshed)": "将只做检测（不刷新判定）",
    "will be classified again in one run (nothing is detected)": "将只做判定（不做检测）",
    "Nothing to do: every dish-day in this range already has boxes": "无事可做：该范围内的皿-天都已有标注框",
    "Nothing to do: no dish-day in this range has boxes to classify": "无事可做：该范围内没有带标注框的皿-天可判定",
    ". It then moves on by itself until the range is finished; you can cancel at any time.":
        "。程序会自动逐皿推进直到范围结束，随时可以取消。",
    "[batch {i}/{n}] {pn} {date}: {b} box(es) detected, no verdict run":
        "[批次 {i}/{n}] {pn} {date}：检出 {n} 个标注框，未做判定",
    "Run detection and viability classification on every dish-day of the current analysis range "
    "that is not analysed yet; it moves on to the next dish by itself until the range is done":
        "对当前分析范围内所有尚未分析的皿-天执行检测与死活判定；每完成一个自动接着下一个，直到范围内全部完成",
    "This dish only": "仅分析当前皿",
    "Start here and finish the range": "从本皿开始，跑完整个范围",
    "Analyse the selected dish-day and then continue dish by dish to the end of the analysis range":
        "先分析选中的皿-天，然后自动一皿接一皿跑到分析范围结束",
    "Auto-analyse from this dish →": "从本皿开始自动分析 →",
    "Analyse the selected dish-day, then keep going to the end of the analysis range":
        "分析选中的皿-天，然后继续跑到分析范围结束",
    "◀ Prev dish": "◀ 上一皿",
    "Next dish ▶": "下一皿 ▶",
    "Previous dish-day in the task list (Ctrl+Left)": "任务列表里的上一个皿-天（Ctrl+←）",
    "Next dish-day in the task list (Ctrl+Right)": "任务列表里的下一个皿-天（Ctrl+→）",
    "All dish-days in the current scope are curated ✓": "当前范围内所有皿-天都已完成人工审核 ✓",
    "Analyse only the selected dish-day; the buttons at the bottom walk the whole analysis range":
        "只分析选中的这一个皿-天；要跑整个范围请用窗口底部的按钮",
    "Auto-analyse this dish": "自动分析此皿",
    "Detect and classify only this dish-day": "只对本皿-天做检测与判定",
    "Re-classify now": "立即重新判定",
    "Auto-analyse all": "自动分析全部",
    "Run detection and viability classification on every dish-day that is not analysed yet":
        "对全部尚未分析的皿-天执行检测与死活判定",
    "Detect, then classify viability, in one go; manual edits afterwards refresh the verdict automatically":
        "一次完成检测与死活判定；之后的人工修改会自动刷新判定结果",
    "Run the viability classifier again on the boxes of this dish-day":
        "对当前皿-天的检测框再做一次死活判定",
    "Stage 1 runs on its own (detect + classify); stage 2 is yours: set the initial count, edit boxes if needed — the verdict refreshes itself.":
        "第 1 阶段自动完成（检测＋判定）；第 2 阶段由您把关：给出初始数量、按需增删检测框——判定结果会自动刷新。",
    "Stage 1 runs on its own: 'Auto-analyse everything in the range' walks every dish-day of the analysis range. Stage 2 is yours: set the initial count, edit boxes if needed — the verdict refreshes itself.":
        "第 1 阶段自动完成：“自动分析范围内全部”会逐皿跑完整个分析范围。第 2 阶段由您把关：给出初始数量、按需增删检测框——判定结果会自动刷新。",
    "Stage 1 runs by itself: 'Auto-analyse everything in the range' walks every dish-day of the analysis range — no need to start it dish by dish.":
        "第 1 阶段自动执行：“自动分析范围内全部”会逐皿跑完整个分析范围——不需要一皿一皿地点。",
    "Stage 1 runs by itself: 'Auto-analyse this dish' (detect + classify), or 'Auto-analyse all' for the whole dataset.":
        "第 1 阶段自动执行：点“自动分析此皿”（检测＋判定），或点“自动分析全部”处理整个数据集。",
    "Stage 2: set the initial count, delete false positives, draw missed animals — the verdict refreshes automatically.":
        "第 2 阶段：填写初始数量、删除误检、补画漏检——判定结果会自动刷新。",
    "Classified automatically: double-click an animal in the image, or the Live/Dead cell, to override — the verdict follows your edits.":
        "已自动判定：双击图像中的线虫或框列表“死活”列即可改判，判定结果随修改自动更新。",
    "Manually curated: edits re-run the classifier only when 'Classify after each edit' is ticked; "
    "otherwise use 'Re-classify now'. Export with the buttons along the bottom.":
        "已人工校正：勾选“编辑后立即判定”时改框会自动重判，否则请点“立即判定”；用窗口底部的按钮导出。",
    "Every dish-day is already analysed": "所有皿-天都已完成分析",
    "All tasks analysed ✓": "全部任务分析完成 ✓",
    "Console": "控制台",
    "Task list": "任务列表",
    "Double-click the title to hide the dataset and parameter groups and give the task list the whole panel; double-click again to bring them back":
        "双击分组标题可收起「数据与输出」「模型与判定」两组，让任务列表占满面板；再双击一次恢复",
    "Console — full log": "控制台 — 完整日志",
    "The three reference dates must stay in order (plateau end → Gompertz date → late plateau start); cleared: ":
        "三个参考日期必须保持先后顺序（平台期结束 → Gompertz 期日 → 晚期平台开始）；已清除： ",
    "Double-click the message line to read the whole run log": "双击消息行可查看完整运行日志",
    "Copy all": "复制全部",
    "Close": "关闭",
    "(empty)": "（空）",
    "Coordinates: scene coordinates equal raw image pixels (the pixmap item sits at (0,0)),": "坐标约定：场景坐标 = 原始图像像素坐标（pixmap item 放在 (0,0)），",
    "Crop padding (px)": "裁剪外扩 pad",
    "Box expand": "框体外扩",
    "Grow every detected box outward by this share of its size, so the head and tail of a faint animal stay inside it; boxes are never shrunk.": "把每个检出框按自身尺寸的该比例向外扩，避免虫体的头尾露在框外；只扩不缩。",
    "Show/hide console": "显示/隐藏控制台",
    "Collapse or restore the left console panel (F2). The layout is not saved, so restarting the tool always shows it again.": "收起或恢复左侧控制台面板（F2）。界面布局不做保存，重新打开软件时控制台一定回来。",
    "Choose an ONNX file anywhere on disk, including folders outside the release.": "可从磁盘任意位置选择 ONNX 权重文件，包括发布包之外的路径。",
    "outside the project folder": "项目文件夹之外",
    "ONNX model": "ONNX 模型",
    "Extracting frames from video": "正在从视频提取帧",
    "Extracted frames from video": "已从视频提取帧",
    "No images matching the pattern BN_PN_index_date_time.jpg were found": "没有找到符合 BN_PN_序号_日期_时间.jpg 命名的图片",
    "No images matching the pattern BN_PN_index_date_time.jpg were found, and no .avi recordings could be converted": "没有找到符合命名的图片，也没有可转换的 .avi 录像",
    "Output folder followed the dataset": "输出目录已跟随数据目录",
    "The dataset could not be scanned": "无法扫描该数据目录",
    "Curated": "已人工校正",
    "Blank (skipped)": "空拍（跳过）",
    "Empty recording — skipped": "空拍录像，已跳过",
    "Dataset and output": "数据与输出",
    "Dataset folder (contains date subfolders)": "选择数据文件夹（含 日期 子文件夹）",
    "Dataset root": "数据目录",
    "Date": "日期",
    "Dead": "死",
    "Default: <dataset>/ReviewOutput": "默认 <数据目录>/ReviewOutput",
    "Delete selected (Del)": "删除选中框 (Del)",
    "Show this image in Explorer": "在资源管理器中显示该图片",
    "Detect on all sampled frames of the day; the frame with the most detections becomes the reference frame.": "对一天的全部采样帧做检测，选检出数最多的帧作为基准帧。",
    "Detecting…": "检测中…",
    "Detection and classification reuse the shared analysis package ``py_ablation``:": "检测/判定算法直接复用共享分析包 ``py_ablation``：",
    "Dish": "培养皿",
    "All dates": "全部日期",
    "All": "全部",
    "Select all": "全选",
    "Clear": "清空",
    "Show only the dish-days that are in one status": "只显示某一种状态的皿日",
    "{shown} / {total} dish-days": "{shown} / {total} 个皿日",
    "In range: {shown}/{total} dish-days": "范围内：{shown}/{total} 个皿-天",
    "Clear filter": "清除筛选",
    "Show every dish-day again": "重新显示全部皿日",
    "All dishes": "全部培养皿",
    "Dishes": "选择培养皿",
    "Dish range": "培养皿范围",
    "All dishes, whole columns (A1, B1, C1 ... share the column number) or an explicit list":
        "全部培养皿、整列选择（A1、B1、C1……共用同一个列号）或逐个勾选",
    "First date included in the analysis range": "分析范围的第一天（含）",
    "Last date included in the analysis range": "分析范围的最后一天（含）",
    "The range applies to the automatic analysis, the summary table, the statistics and every export.":
        "该范围作用于自动分析、“汇总与导出”表格、统计指标以及所有导出结果。",
    "By column (the digit after the plate letter)": "按列号（皿名中字母后的数字）",
    "Choose dishes": "逐个选择培养皿",
    "Column {col}  ({members})": "第 {col} 列（{members}）",
    "Column {cols}": "第 {cols} 列",
    "Scan the dataset first — there are no dishes yet": "请先扫描数据集——目前还没有培养皿",
    "Every dish-day in the current range is already analysed": "当前范围内所有皿-天都已完成分析",
    "OK": "确定",
    "Cancel": "取消",
    "Analysis scope:": "分析范围：",
    "dish-days": "皿-天",
    "Per-dish statistics": "每皿统计表",
    "Date from": "起始日期",
    "Date to": "结束日期",
    "Reset scope": "重置范围",
    "Nothing in the current analysis scope": "当前分析范围内没有数据",
    " — nothing in this range": " — 该范围内无数据",
    "Survival correction:": "存活率校正：",
    "calibrated to the initial count, then kept non-increasing":
        "按初始数量标定后，保持只降不升",
    "No correction": "无校正",
    "Live corr.": "校正后活虫",
    "Initial count": "初始数量",
    "Initial count: {value}, edited — double-click to change":
        "初始数量：{value}（已手工修改，双击可改）",
    "Initial count: {value}, taken from the largest daily total inside the robust phase of this dish (live + dead) — double-click to change":
        "初始数量：{value}（取自该皿平台期内检出总数的最大值，活+死；双击可改）",
    "Calibrated: scaled by the initial count of this dish, because the detector under-counts":
        "已标定：检测存在漏检，按该皿初始数量整体缩放",
    "Capped: a plate cannot hold more live animals than its initial count, so this day stops at that number":
        "已封顶：一皿的活虫数不会超过初始数量，这天的数值停在该上限",
    "Held: measured data is used as it stands, but a day that would read higher than the corrected day before it is held at that value, because a cohort cannot gain animals":
        "按住不升：其余日子一律采用实测值，只有比前一天更高的那天被按住到前一天的数值（存活数不会增加）",
    "Robust phase: survival is near 100 %, so the days up to the robust-phase end keep the initial count of the dish":
        "健壮期：存活率接近 100%，健壮期结束日及以前的各天采用该皿初始数量",
    "Trough filled: inside the middle phase a dip between two higher readings is replaced by a straight line joining the peak before the dip and the day the count recovers to that peak":
        "填波谷：中间期两处较高读数之间的下陷，用“下陷前的峰值”和“回升到该峰值的日子”两点连线替代",
    "Chart": "统计图",
    "Survival rate (%)": "存活率（%）",
    "Live count (animals)": "活虫数（条）",
    "Show measured values": "叠加实测值",
    "Measured values": "实测值",
    "Robust phase ends": "健壮期结束",
    "Robust ends": "健壮期末",
    "Late start": "末期起点",
    "Plateau ends": "平台期结束",
    "Gompertz date": "Gompertz 期日",
    "Late plateau starts": "晚期平台开始",
    "Middle date": "中间日期",
    "Late phase starts": "生命末期开始",
    "Not set": "未设置",
    "Clear this date": "清除该日期",
    "Lifespan-law fit": "寿命规律拟合",
    "Lifespan-law curve": "寿命规律修正值",
    "The reference survival curve: the cohort maximum up to the day it peaked, then the measured values themselves":
        "参考寿命曲线：从第一天到数值最高的那天一律取最大值，之后直接采用实测值",
    "The measured points as a survival curve: a value is only pulled back where it rises or leaves 0–100 %":
        "直接把实测点画成存活曲线：只有出现回升或超出 0～100% 时才拉回最近合法值",
    "measured": "实测",
    "All dishes pooled": "全部汇总",
    "Measured, then corrected": "平滑修正值",
    "All dishes pooled (measured, then corrected)": "全部汇总（平滑修正值）",
    "Tool: {t}": "工具：{t}",
    "Total by dish column": "按列合计",
    "Column": "列",
    "Daily total": "按日合计",
    "dish(es)": "个培养皿",
    "dish-day(s)": "个皿-天",
    "No analysed dish-days in the current scope": "当前范围内没有已判定完成的皿-天",
    "Save parameters…": "保存参数…",
    "Load parameters…": "读入参数…",
    "Save parameters": "保存参数",
    "Load parameters": "读入参数",
    "Parameters saved": "参数已保存",
    "Parameters loaded": "参数已读入",
    "Write the current settings to a JSON file": "把当前参数设置写入 JSON 文件",
    "Restore the settings from a JSON file": "从 JSON 文件恢复参数设置",
    "Model weights not found on this machine": "本机找不到模型权重文件",
    "Each task stores: sampled frames, reference-frame index, final boxes, per-box verdict, status.": "每个任务保存：采样帧列表、基准帧下标、最终框列表、框的死活判定结果、状态。",
    "Export .db (SQLite)": "导出数据库(.db)",
    "Export CSV": "导出 CSV",
    "Export annotated images": "导出标注图",
    "Export YOLO dataset": "导出 YOLO 数据集",
    "Write the reference frame of every analysed dish-day twice: yolo_dataset/elegans (one class, all curated boxes) for the detector and yolo_dataset/viability (class 0 live, class 1 dead) for the viability classifier, each with its own label files and data.yaml": "把每个已判定皿-天的基准帧写入两套 YOLO 数据集：yolo_dataset/elegans（单类，含全部审核后的框）用于检测，yolo_dataset/viability（0=活、1=死）用于死活分类，各自带标注文件与 data.yaml",
    "No analysed dish-day in the current scope, so nothing was written": "当前范围内没有已判定的皿-天，未写出文件",
    "Export failed": "导出失败",
    "Export per-dish label files (x y w h alive|...) for compatibility with existing scripts.": "导出每皿的标注文本（x y w h alive|...），便于与现有脚本对齐。",
    "Fit window (F)": "适应窗口（F）",
    "Frames": "帧数",
    "Full state of one Petri dish on one day.": "一个培养皿一天的完整状态。",
    "Give the status bar one repaint while scanning (no business logic change).": "扫描时给状态栏一次刷新机会（不改变业务逻辑）。",
    "Hide boxes during playback to see the raw frames first.": "播放时隐藏框，先看原始画面。",
    "Three design goals shaped this front end:": "这一层围绕三个设计目标：",
    "Jump to next dish after classification": "判定后自动跳下一皿",
    "Language": "语言",
    "Leave playback and restore the full-resolution reference frame (called before editing boxes).": "退出播放并恢复全分辨率基准图（编辑标注前调用）。",
    "Live": "活",
    "Live/Dead": "死活",
    "Dead/Live": "死/活",
    "Main": "主操作",
    "Main window: scan folders -> detect one dish-day -> curate boxes -> classify viability -> manual curation -> export.": "主窗口：目录扫描 → 单皿检测 → 人工审核标注 → 自动判定死活 → 人工校正 → 保存。",
    "Manual": "人工补标",
    "Manually curated: keep editing, or export from '2 Summary & export'.": "已人工校正：可继续修改，或到“② 总览与保存”导出结果。",
    "Mark dead": "标为死",
    "Mark live": "标为活",
    "Classified: double-click an animal in the image, or the Live/Dead cell in the list, to override.": "已自动判定：可直接在图像上双击线虫改判，也可双击框列表的“死活”列。",
    "Max frames / dish-day": "每皿最多帧数",
    "Min TM": "模板最低分",
    "Min frames": "最少帧数",
    "Model": "模型",
    "Model and classification": "模型与判定参数",
    "Modules:": "模块划分：",
    "Nematode Viability Review": "线虫死活交互分析",
    "Nematode Viability Review — Annotation and Curation": "线虫死活交互分析工具 · 标注审核 + 人工校正",
    "Next frame (pauses)": "下一帧（暂停播放）",
    "No boxes yet — use 'Add box' to draw the missed animals": "当前没有标注框，请先“补画框”补上漏检的线虫",
    "No data yet": "尚无数据",
    "No images matching the pattern BN_PN_index_date_time.jpg were found": "没有扫描到符合命名规范（BN_PN_编号_日期_时间.jpg）的图像",
    "No playable frames for this dish-day": "该皿没有可播放的帧",
    "No task selected": "未选择任务",
    "No tasks yet — scan the dataset first": "还没有任务，请先扫描数据",
    "No usable images for this task": "该任务没有可用图像",
    "Noise threshold T": "噪声阈值 T",
    "Auto (follow sharpness)": "自动（跟随清晰度）",
    "Difference below this many grey levels is noise. 0 lets the value follow the "
    "sharpness measured for each dish-day: 12 on a crisp plate, 9 on a soft one, "
    "8 at the bottom — a soft recording hides the same move in fewer grey levels.":
        "差值小于这个灰度数就当作噪声。设成 0 表示跟随每个皿-天实测的清晰度："
        "清晰皿-天取 12，偏虚的取 9，最虚取 8——画面越虚，同样的位移落在更少的灰度级上。",
    "Parallel dish-days": "并行皿-天",
    "How many dish-days are analysed at the same time during a batch run. "
    "Each worker loads its own detector session, so more workers need more RAM.":
        "批量分析时同时推进的皿-天数量。每个任务各带一个检测器会话，并行数越大越吃内存。",
    "Sensitivity": "灵敏度",
    "0 to 1. The higher the value, the higher the trigger threshold: fewer weak "
    "movements count as alive. The lower it is, the easier faint targets are caught, "
    "and more false alarms come with it.":
        "取值 0~1，数值越大触发门槛越高；数值越小越容易捕捉微弱目标，误报也会增多。",
    "Cut applied to the accumulated heat map, 255 * (1 - level/10). "
    "Higher levels let fainter motion count as activity.":
        "累积热图二值化的门限，255 ×（1 − 档位/10）。档位越高越容易把微弱运动判成有活动。",
    "Not detected yet: click 'Analyse dish', then curate the boxes.": "该皿尚未检测：点“分析选中皿”，得到检出框后再审核标注。",
    "Not finished yet": "尚未全部完成",
    "Not scanned yet": "尚未扫描",
    "Nothing to undo": "没有可撤销的操作",
    "Notice": "提示",
    "ONNX weights not found; check the Weights setting": "找不到 ONNX 权重文件，请检查“权重模型”设置",
    "One nematode box (image pixel coordinates: top-left corner + size).": "一个线虫框（图像像素坐标，左上角 + 宽高）。",
    "One row per animal: box, score, automatic verdict, manual flag.": "每条线虫一行：坐标、置信度、自动判定、是否人工改判。",
    "One row per task: total / live / dead / manually re-labelled.": "每个任务一行：总虫数 / 活 / 死 / 人工改判数。",
    "Open data folder": "打开数据文件夹",
    "Output folder": "输出目录",
    "Owns the single in-process ONNX session (rebuilt only when model or thresholds change).": "持有进程内唯一的 ONNX 会话（模型/阈值变化时才重建）。",
    "Pending": "待分析",
    "Play every raw frame of this dish-day in capture order (loops)": "按时间顺序播放该皿当天的全部原始帧（循环）",
    "Please choose a valid dataset folder": "请先选择有效的数据目录",
    "Please wait": "请稍候",
    "Previous frame (pauses)": "上一帧（暂停播放）",
    "Rate": "帧率",
    "Registered": "配准后",
    "registered": "已配准",
    "raw": "原始",
    "Play frames aligned to the reference frame (dish drift removed), the same geometry the alive/dead decision used. Uncheck for the raw capture.":
        "按与基准帧对齐后的画面播放（消除整皿漂移），与死活判定用的是同一几何；取消勾选则为原始拍摄画面。",
    "Re-run detection": "重新检测此皿",
    "Ready": "就绪",
    "Reference frame with green (live) / red (dead) / grey (unresolved) boxes, for exported check images.": "基准图 + 绿(活)/红(死)/灰(未判定) 框，用于导出核对图。",
    "Results saved to:\n": "结果已保存到：\n",
    "Review needed": "待审核标注",
    "Save failed": "保存失败",
    "Save project": "保存工程",
    "Save results": "保存全部结果",
    "Saved": "保存完成",
    "Scan dataset": "扫描数据",
    "Scan dataset (build task list)": "扫描数据（建立任务列表）",
    "Scan finished: 0 tasks": "扫描结束：0 个任务",
    "Scanning folders…": "正在扫描目录…",
    "Select": "选择",
    "选择 — 按 S 切到这里": "Select — press S to switch here",
    "Select ONNX weights": "选择 ONNX 权重",
    "Select a dish in the task list first": "请先在左侧任务列表中选择一个培养皿",
    "Select dataset folder": "选择数据文件夹",
    "Set the base image (new task or new reference frame).": "设置底图（新任务/新基准帧）。",
    "Show IDs": "显示编号",
    "Size (px)": "尺寸(px)",
    "Source": "来源",
    "Stage": "判定阶段",
    "State machine:": "状态机：",
    "Status": "状态",
    "Sharpness": "清晰度",
    "Evaluate sharpness": "评估清晰度",
    "Evaluating sharpness": "正在评估清晰度",
    "Median Laplacian variance of the dish-day's frames (higher = crisper). Run 'Evaluate sharpness' to fill it in.":
        "该皿当日各帧的拉普拉斯方差中位数（越大越清楚）。点“评估清晰度”填入。",
    "Measure how crisp the frames of every dish-day in the current range are (median Laplacian variance) and write the value into the task list. Dish-days that already have a value are skipped.":
        "测量当前范围内每个皿日画面的清晰度（拉普拉斯方差中位数）并写入任务表；已有数值的皿日会跳过。",
    "Every dish-day in this range already has a sharpness value": "当前范围内每个皿日都已有清晰度数值",
    "Sharpness evaluation failed": "清晰度评估失败",
    "median of {t.sharpness_frames} frames": "{t.sharpness_frames} 帧的中位数",
    "Sharpness measured for {measured} dish-day(s)": "已完成 {measured} 个皿日的清晰度评估",
    "Swap only the base image (used during playback), keeping overlays and view zoom.": "只换底图（播放序列时用），保留框叠加与视图缩放。",
    "Switch the annotation tool; editing tools first leave playback and restore the full-resolution reference frame.": "切换标注工具；编辑类工具要先退出播放、恢复全分辨率基准图。",
    "Tasks (dish × date)": "任务列表（培养皿 × 日期）",
    "The \"videos\" in this dataset are time-lapse stills of one dish, so the raw frames are played in order:": "数据集里的“视频”其实是同一皿按时间拍的连拍图，所以这里直接按序播放原始帧：",
    "Three panes:": "界面分三块：",
    "Tip: (1) Analyse dish to obtain the reference frame and boxes; (2) curate the boxes; (3) classify viability.": "提示：① 先“分析选中皿”获得第一张基准图与检测框；② 审核标注；③ 再自动判定死活",
    "Tool:": "工具：",
    "Total": "总虫数",
    "Two folder layouts are supported:": "兼容两种目录布局：",
    "Undo": "撤销",
    "Uniform sampling; the first and last frames are always kept.": "等间隔抽样，始终保留首尾帧。",
    "Weights": "权重模型",
    "Whole frame in miniature; the red box is the region on screen — click it to jump there":
        "整幅图像的缩略图；红框为当前显示区域，点击即可跳转",
    "Zoom in": "放大",
    "Zoom out": "缩小",
    "[\"BN\", \"Dish\", \"Date\", \"Frames\", \"Total\", \"Live\", \"Dead\", \"Status\"]": "[\"BN\", \"Dish\", \"Date\", \"Frames\", \"Total\", \"活\", \"死\", \"Status\"]",
    "alive: Optional[bool] = None  # None = not yet classified": "alive: Optional[bool] = None  # None = 尚未判定",
    "analyzed  -> annotations confirmed, automatic viability finished": "analyzed  -> 标注已确认、自动死活判定完成",
    "app.setApplicationName(\"Nematode Viability Review\")": "app.setApplicationName(\"线虫死活交互分析\")",
    "corrected -> viability manually curated": "corrected -> 人工校正过死活",
    "counts: List[int] = field(default_factory=list)   # detections per frame (debugging / traceability)": "counts: List[int] = field(default_factory=list)   # 每帧检出数量（用于调试/回溯）",
    "each frame is decoded once and the crops total only a few hundred KB to a few MB.": "每帧只解码一次，crop 总量很小（几百 KB ~ 几 MB），不会把整批大图驻留内存。",
    "engine.py       folder scan + ONNX detection + viability classification (reuses py_ablation)": "engine.py       目录扫描 + ONNX 检测 + 死活判定（复用 py_ablation）",
    "except Exception as ex:              # noqa: BLE001 - every exception must reach the UI": "except Exception as ex:              # noqa: BLE001 - 任何异常都要回到 UI",
    "except RuntimeError as ex:           # user cancelled": "except RuntimeError as ex:           # 用户取消",
    "if str(ex) == \"Cancelled by user\":": "if str(ex) == \"用户取消\":",
    "main_window.py   main window and interaction flow": "main_window.py  主界面与交互流程",
    "manual: bool = False          # whether the verdict was overridden manually": "manual: bool = False          # 死活是否被人工改判",
    "only completed tasks will be exported. Continue?": "现在导出只会包含已完成的任务。继续吗？",
    "pending   -> not analysed yet": "pending   -> 待分析",
    "raise RuntimeError(\"Cancelled by user\")": "raise RuntimeError(\"用户取消\")",
    "reviewing -> detected, waiting for manual annotation review": "reviewing -> 已检测、等待人工审核标注",
    "self.lbl_status.setText(\"Failed\")": "self.lbl_status.setText(\"失败\")",
    "so every box's x/y/w/h maps directly onto the Box records.": "所以所有框的 x/y/w/h 都能直接和 Box 数据对应。",
    "so long jobs never freeze the window and event processing stays responsive.": "避免长任务卡住界面，事件循环始终保持响应。",
    "source: str = \"auto\"          # auto = model detection, manual = user-drawn": "source: str = \"auto\"          # auto = 模型检出, manual = 人工补标",
    "stage: str = \"\"               # stage that produced the verdict (template / heatmap_half ...)": "stage: str = \"\"               # 判定命中的阶段（template / heatmap_half ...）",
    "state.py        project state, persistence and export (CSV / SQLite / label files)": "state.py        工程状态、结果持久化与导出（CSV / SQLite / 标注文本）",
    "state_text, color = \"Dead\", QColor(200, 60, 60)": "state_text, color = \"死\", QColor(200, 60, 60)",
    "state_text, color = \"Live\", QColor(40, 150, 70)": "state_text, color = \"活\", QColor(40, 150, 70)",
    "worker.py        background analysis thread": "worker.py       后台分析线程",
    "|manual": "|人工",
    "⏸ Pause": "⏸ 暂停",
    "▶ Play sequence": "▶ 播放序列",
}

ZH2EN: Dict[str, str] = {
    "  死": "  dead",
    "  活": "  live",
    " 或 ": " or ",
    "\"analyzed\": \"已判定\",": "\"analyzed\": \"Analysed\",",
    "\"corrected\": \"已人工校正\",": "\"corrected\": \"Curated\",",
    "\"pending\": \"待分析\",": "\"pending\": \"Pending\",",
    "\"reviewing\": \"待审核标注\",": "\"reviewing\": \"Review needed\",",
    "\"线虫死活交互分析\"": "\"Nematode Viability Review\"",
    "\"结果已保存到：\\n\"": "\"Results saved to:\\n\"",
    "\"该任务没有可用图像\"": "\"No usable images for this task\"",
    "* ``YoloOnnxDetector``          —— YOLOv5 / YOLOv8-11 两种导出布局都支持": "* ``YoloOnnxDetector``          -- supports both YOLOv5 and YOLOv8-11 export layouts",
    "* ``activity.classify_full``    —— 模板匹配 → 三路热力图 → 2×2 象限差分 的完整判定链": "* ``activity.classify_full``    -- template matching -> three heat maps -> 2x2 quadrant difference",
    "* ``root`` 下是若干批次文件夹, 批次下再是日期文件夹。": "* ``root`` holds batch folders, each batch holding date folders.",
    "* ``root`` 下直接是日期文件夹 —— ``root`` 本身就是一个培养皿批次(BN)；": "* ``root`` holds date folders directly -- ``root`` itself is one dish batch (BN);",
    "* 中间「② 总览与保存」：全部任务汇总表、结果文件与数据库导出": "* central '2  Summary and export': summary table, result files and the SQLite export",
    "* 左侧「控制台」：数据目录、模型参数、任务列表（每个任务 = 一个培养皿的一天）": "* left 'Console': dataset root, model parameters, task list (one task = one dish-day)",
    "* 用 LRU 缓存，循环播放第二遍基本不再读盘。": "* an LRU cache makes the second loop practically disk-free.",
    "* 解码走 ``py_ablation.vision.imread``（Unicode 路径安全）；": "* decoding goes through ``py_ablation.vision.imread`` (Unicode-safe paths);",
    "* 超过 ``max_side`` 的帧先等比缩小，既保证画布切换流畅，也把缓存控制在几十 MB；": "* frames larger than ``max_side`` are downscaled, keeping switching smooth and the cache at a few tens of MB;",
    "+ (\"\" if alive is None else (\"  活\" if alive else \"  死\")))": "+ (\"\" if alive is None else (\"  live\" if alive else \"  dead\")))",
    "1. 单皿按需分析（不是整批一次跑完），便于逐皿人工审核；": "1. on-demand analysis of a single dish-day instead of one long batch run, so each dish can be reviewed;",
    "2. 检测只读一遍图，判定阶段再按框裁剪一遍，避免把上百张大图常驻内存；": "2. images are read once for detection and once more for per-box crops, so hundreds of large frames are never held in RAM;",
    "3. 所有耗时步骤都可回传进度、可取消，UI 不阻塞。": "3. every long step reports progress, can be cancelled, and never blocks the UI.",
    "BN/PN/Date 为联合主键；框字符串沿用判定链格式 ``x y w h|x y w h``。": "BN/PN/Date form the composite primary key; box strings follow the pipeline format ``x y w h|x y w h``.",
    "CSV 已导出": "CSV exported",
    "[\"BN\", \"Dish\", \"Date\", \"Frames\", \"Total\", \"活\", \"死\", \"Status\"]": "[\"BN\", \"Dish\", \"Date\", \"Frames\", \"Total\", \"Live\", \"Dead\", \"Status\"]",
    "alive: Optional[bool] = None  # None = 尚未判定": "alive: Optional[bool] = None  # None = not yet classified",
    "analyzed  -> 标注已确认、自动死活判定完成": "analyzed  -> annotations confirmed, automatic viability finished",
    "app.setApplicationName(\"线虫死活交互分析\")": "app.setApplicationName(\"Nematode Viability Review\")",
    "corrected -> 人工校正过死活": "corrected -> viability manually curated",
    "counts: List[int] = field(default_factory=list)   # 每帧检出数量（用于调试/回溯）": "counts: List[int] = field(default_factory=list)   # detections per frame (debugging / traceability)",
    "engine.py       目录扫描 + ONNX 检测 + 死活判定（复用 py_ablation）": "engine.py       folder scan + ONNX detection + viability classification (reuses py_ablation)",
    "except Exception as ex:              # noqa: BLE001 - 任何异常都要回到 UI": "except Exception as ex:              # noqa: BLE001 - every exception must reach the UI",
    "except RuntimeError as ex:           # 用户取消": "except RuntimeError as ex:           # user cancelled",
    "if str(ex) == \"用户取消\":": "if str(ex) == \"Cancelled by user\":",
    "main_window.py  主界面与交互流程": "main_window.py   main window and interaction flow",
    "manual: bool = False          # 死活是否被人工改判": "manual: bool = False          # whether the verdict was overridden manually",
    "pending   -> 待分析": "pending   -> not analysed yet",
    "raise RuntimeError(\"用户取消\")": "raise RuntimeError(\"Cancelled by user\")",
    "reviewing -> 已检测、等待人工审核标注": "reviewing -> detected, waiting for manual annotation review",
    "self.lbl_status.setText(\"失败\")": "self.lbl_status.setText(\"Failed\")",
    "source: str = \"auto\"          # auto = 模型检出, manual = 人工补标": "source: str = \"auto\"          # auto = model detection, manual = user-drawn",
    "stage: str = \"\"               # 判定命中的阶段（template / heatmap_half ...）": "stage: str = \"\"               # stage that produced the verdict (template / heatmap_half ...)",
    "state.py        工程状态、结果持久化与导出（CSV / SQLite / 标注文本）": "state.py        project state, persistence and export (CSV / SQLite / label files)",
    "state_text, color = \"死\", QColor(200, 60, 60)": "state_text, color = \"Dead\", QColor(200, 60, 60)",
    "state_text, color = \"活\", QColor(40, 150, 70)": "state_text, color = \"Live\", QColor(40, 150, 70)",
    "worker.py       后台分析线程": "worker.py        background analysis thread",
    "|人工": "|manual",
    "⏸ 暂停": "⏸ Pause",
    "① 审核与判定": "1  Annotate and classify",
    "② 总览与保存": "2  Summary and export",
    "▶ 播放序列": "▶ Play sequence",
    "一个 *任务* = 一个培养皿在一天的全部图像（BN + Date + PN）。": "A *task* = all images of one Petri dish on one day (BN + date + position).",
    "一个培养皿一天的完整状态。": "Full state of one Petri dish on one day.",
    "一个审阅工程：数据根目录 + 全部任务 + 参数。": "A review project: dataset root + all tasks + parameters.",
    "一个线虫框（图像像素坐标，左上角 + 宽高）。": "One nematode box (image pixel coordinates: top-left corner + size).",
    "一次顺序读完全部帧的灰度图，在内存里为每条线虫裁好 crop；": "All grayscale frames are read sequentially and every animal is cropped in memory;",
    "上一帧（暂停播放）": "Previous frame (pauses)",
    "下一帧（暂停播放）": "Next frame (pauses)",
    "主操作": "Main",
    "主窗口：目录扫描 → 单皿检测 → 人工审核标注 → 自动判定死活 → 人工校正 → 保存。": "Main window: scan folders -> detect one dish-day -> curate boxes -> classify viability -> manual curation -> export.",
    "人工补标": "Manual",
    "任务列表（培养皿 × 日期）": "Tasks (dish × date)",
    "保存全部结果": "Save results",
    "保存失败": "Save failed",
    "保存完成": "Saved",
    "保存工程": "Save project",
    "全部任务已分析完成 ✓": "All tasks analysed ✓",
    "兼容两种目录布局：": "Two folder layouts are supported:",
    "分析失败": "Analysis failed",
    "分析选中皿": "Analyse dish",
    "切换标注工具；编辑类工具要先退出播放、恢复全分辨率基准图。": "Switch the annotation tool; editing tools first leave playback and restore the full-resolution reference frame.",
    "删除选中框 (Del)": "Delete selected (Del)",
    "在资源管理器中显示该图片": "Show this image in Explorer",
    "判定中…": "Classifying…",
    "判定后自动跳下一皿": "Jump to next dish after classification",
    "判定阶段": "Stage",
    "取消当前任务": "Cancel job",
    "只换底图（播放序列时用），保留框叠加与视图缩放。": "Swap only the base image (used during playback), keeping overlays and view zoom.",
    "后台任务正在运行，请等待完成或先取消": "A background job is running; wait for it or cancel first",
    "噪声阈值 T": "Noise threshold T",
    "自动（跟随清晰度）": "Auto (follow sharpness)",
    "差值小于这个灰度数就当作噪声。设成 0 表示跟随每个皿-天实测的清晰度："
    "清晰皿-天取 12，偏虚的取 9，最虚取 8——画面越虚，同样的位移落在更少的灰度级上。":
        "Difference below this many grey levels is noise. 0 lets the value follow the "
        "sharpness measured for each dish-day: 12 on a crisp plate, 9 on a soft one, "
        "8 at the bottom — a soft recording hides the same move in fewer grey levels.",
    "灵敏度": "Sensitivity",
    "取值 0~1，数值越大触发门槛越高；数值越小越容易捕捉微弱目标，误报也会增多。":
        "0 to 1. The higher the value, the higher the trigger threshold: fewer weak "
        "movements count as alive. The lower it is, the easier faint targets are caught, "
        "and more false alarms come with it.",
    "累积热图二值化的门限，255 ×（1 − 档位/10）。档位越高越容易把微弱运动判成有活动。":
        "Cut applied to the accumulated heat map, 255 * (1 - level/10). "
        "Higher levels let fainter motion count as activity.",
    "回到基准帧": "Base frame",
    "坐标约定：场景坐标 = 原始图像像素坐标（pixmap item 放在 (0,0)），": "Coordinates: scene coordinates equal raw image pixels (the pixmap item sits at (0,0)),",
    "培养皿": "Dish",
    "全部日期": "All dates",
    "全部": "All",
    "全选": "Select all",
    "清空": "Clear",
    "只显示某一种状态的皿日": "Show only the dish-days that are in one status",
    "{shown} / {total} 个皿日": "{shown} / {total} dish-days",
    "范围内：{shown}/{total} 个皿-天": "In range: {shown}/{total} dish-days",
    "清除筛选": "Clear filter",
    "重新显示全部皿日": "Show every dish-day again",
    "全部培养皿": "All dishes",
    "培养皿范围": "Dish range",
    "选择培养皿": "Dishes",
    "全部培养皿、整列选择（A1、B1、C1……共用同一个列号）或逐个勾选":
        "All dishes, whole columns (A1, B1, C1 ... share the column number) or an explicit list",
    "分析范围的第一天（含）": "First date included in the analysis range",
    "分析范围的最后一天（含）": "Last date included in the analysis range",
    "该范围作用于自动分析、“汇总与导出”表格、统计指标以及所有导出结果。":
        "The range applies to the automatic analysis, the summary table, the statistics and every export.",
    "按列号（皿名中字母后的数字）": "By column (the digit after the plate letter)",
    "逐个选择培养皿": "Choose dishes",
    "第 {col} 列（{members}）": "Column {col}  ({members})",
    "第 {cols} 列": "Column {cols}",
    "请先扫描数据集——目前还没有培养皿": "Scan the dataset first — there are no dishes yet",
    "当前范围内所有皿-天都已完成分析": "Every dish-day in the current range is already analysed",
    "确定": "OK",
    "取消": "Cancel",
    "分析范围：": "Analysis scope:",
    "皿-天": "dish-days",
    "每皿统计表": "Per-dish statistics",
    "起始日期": "Date from",
    "结束日期": "Date to",
    "重置范围": "Reset scope",
    "当前分析范围内没有数据": "Nothing in the current analysis scope",
    " — 该范围内无数据": " — nothing in this range",
    "存活率校正：": "Survival correction:",
    "按初始数量标定后，保持只降不升": "calibrated to the initial count, then kept non-increasing",
    "无校正": "No correction",
    "校正后活虫": "Live corr.",
    "初始数量": "Initial count",
    "初始数量：{value}（已手工修改，双击可改）": "Initial count: {value}, edited — double-click to change",
    "初始数量：{value}（取自该皿平台期内检出总数的最大值，活+死；双击可改）": "Initial count: {value}, taken from the largest daily total inside the robust phase of this dish (live + dead) — double-click to change",
    "已标定：检测存在漏检，按该皿初始数量整体缩放": "Calibrated: scaled by the initial count of this dish, because the detector under-counts",
    "已封顶：一皿的活虫数不会超过初始数量，这天的数值停在该上限": "Capped: a plate cannot hold more live animals than its initial count, so this day stops at that number",
    "按住不升：其余日子一律采用实测值，只有比前一天更高的那天被按住到前一天的数值（存活数不会增加）": "Held: measured data is used as it stands, but a day that would read higher than the corrected day before it is held at that value, because a cohort cannot gain animals",
    "健壮期：存活率接近 100%，健壮期结束日及以前的各天采用该皿初始数量": "Robust phase: survival is near 100 %, so the days up to the robust-phase end keep the initial count of the dish",
    "填波谷：中间期两处较高读数之间的下陷，用“下陷前的峰值”和“回升到该峰值的日子”两点连线替代": "Trough filled: inside the middle phase a dip between two higher readings is replaced by a straight line joining the peak before the dip and the day the count recovers to that peak",
    "统计图": "Chart",
    "存活率（%）": "Survival rate (%)",
    "活虫数（条）": "Live count (animals)",
    "叠加实测值": "Show measured values",
    "实测值": "Measured values",
    "健壮期结束": "Robust phase ends",
    "健壮期末": "Robust ends",
    "末期起点": "Late start",
    "平台期结束": "Plateau ends",
    "Gompertz 期日": "Gompertz date",
    "晚期平台开始": "Late plateau starts",
    "中间日期": "Middle date",
    "生命末期开始": "Late phase starts",
    "不设": "Not set",
    "未设置": "Not set",
    "清除该日期": "Clear this date",
    "寿命规律拟合": "Lifespan-law fit",
    "寿命规律修正值": "Lifespan-law curve",
    "直接把实测点画成存活曲线：只有出现回升或超出 0～100% 时才拉回最近合法值":
        "The measured points as a survival curve: a value is only pulled back where it rises or leaves 0–100 %",
    "实测": "measured",
    "按日合计": "Daily total",
    "全部汇总": "All dishes pooled",
    "平滑修正值": "Measured, then corrected",
    "全部汇总（平滑修正值）": "All dishes pooled (measured, then corrected)",
    "按列合计": "Total by dish column",
    "列": "Column",
    "个培养皿": "dish(es)",
    "个皿-天": "dish-day(s)",
    "当前范围内没有已判定完成的皿-天": "No analysed dish-days in the current scope",
    "基准图 + 绿(活)/红(死)/灰(未判定) 框，用于导出核对图。": "Reference frame with green (live) / red (dead) / grey (unresolved) boxes, for exported check images.",
    "对一天的全部采样帧做检测，选检出数最多的帧作为基准帧。": "Detect on all sampled frames of the day; the frame with the most detections becomes the reference frame.",
    "导出数据库(.db)": "Export .db (SQLite)",
    "导出 CSV": "Export CSV",
    "导出失败": "Export failed",
    "导出标注图": "Export annotated images",
    "导出 YOLO 数据集": "Export YOLO dataset",
    "当前范围内没有已判定的皿-天，未写出文件": "No analysed dish-day in the current scope, so nothing was written",
    "把每个已判定皿-天的基准帧写入两套 YOLO 数据集：yolo_dataset/elegans（单类，含全部审核后的框）用于检测，yolo_dataset/viability（0=活、1=死）用于死活分类，各自带标注文件与 data.yaml": "Write the reference frame of every analysed dish-day twice: yolo_dataset/elegans (one class, all curated boxes) for the detector and yolo_dataset/viability (class 0 live, class 1 dead) for the viability classifier, each with its own label files and data.yaml",
    "导出每皿的标注文本（x y w h alive|...），便于与现有脚本对齐。": "Export per-dish label files (x y w h alive|...) for compatibility with existing scripts.",
    "尚无数据": "No data yet",
    "尚未全部完成": "Not finished yet",
    "尚未扫描": "Not scanned yet",
    "就绪": "Ready",
    "尺寸(px)": "Size (px)",
    "工具：": "Tool:",
    "已人工校正": "Curated",
    "空拍（跳过）": "Blank (skipped)",
    "空拍录像，已跳过": "Empty recording — skipped",
    "已人工校正：可继续修改，或到“② 总览与保存”导出结果。": "Manually curated: keep editing, or export from '2 Summary & export'.",
    "已判定": "Analysed",
    "已取消": "Cancelled",
    "已自动判定：可在框列表双击“死活”列或按“标为活/标为死”人工改判。": "Classified: double-click the Live/Dead cell (or use Mark live / Mark dead) to override.",
    "帧数": "Frames",
    "帧率": "Rate",
    "配准后": "Registered",
    "已配准": "registered",
    "原始": "raw",
    "按与基准帧对齐后的画面播放（消除整皿漂移），与死活判定用的是同一几何；取消勾选则为原始拍摄画面。":
        "Play frames aligned to the reference frame (dish drift removed), the same geometry the alive/dead decision used. Uncheck for the raw capture.",
    "当前没有标注框，请先“补画框”补上漏检的线虫": "No boxes yet — use 'Add box' to draw the missed animals",
    "待分析": "Pending",
    "待审核标注": "Review needed",
    "总虫数": "Total",
    "所以所有框的 x/y/w/h 都能直接和 Box 数据对应。": "so every box's x/y/w/h maps directly onto the Box records.",
    "所有 ONNX 推理与图像解码都放在线程里执行，UI 只负责进度与结果展示，": "All ONNX inference and image decoding run inside the thread; the UI only shows progress and results,",
    "所有任务均已分析完成，可切到“② 总览与保存”导出结果": "All tasks analysed — switch to '2 Summary & export' to export",
    "打开数据文件夹": "Open data folder",
    "扫描数据": "Scan dataset",
    "扫描数据（建立任务列表）": "Scan dataset (build task list)",
    "扫描时给状态栏一次刷新机会（不改变业务逻辑）。": "Give the status bar one repaint while scanning (no business logic change).",
    "扫描结束：0 个任务": "Scan finished: 0 tasks",
    "找不到 ONNX 权重文件，请检查“权重模型”设置": "ONNX weights not found; check the Weights setting",
    "持有进程内唯一的 ONNX 会话（模型/阈值变化时才重建）。": "Owns the single in-process ONNX session (rebuilt only when model or thresholds change).",
    "按时间顺序播放该皿当天的全部原始帧（循环）": "Play every raw frame of this dish-day in capture order (loops)",
    "控制台": "Console",
    "任务列表": "Task list",
    "双击分组标题可收起「数据与输出」「模型与判定」两组，让任务列表占满面板；再双击一次恢复":
        "Double-click the title to hide the dataset and parameter groups and give the task list the whole panel; double-click again to bring them back",
    "控制台 — 完整日志": "Console — full log",
    "三个参考日期必须保持先后顺序（平台期结束 → Gompertz 期日 → 晚期平台开始）；已清除： ":
        "The three reference dates must stay in order (plateau end → Gompertz date → late plateau start); cleared: ",
    "双击消息行可查看完整运行日志": "Double-click the message line to read the whole run log",
    "复制全部": "Copy all",
    "关闭": "Close",
    "（空）": "(empty)",
    "提示": "Notice",
    "提示：① 先“分析选中皿”获得第一张基准图与检测框；② 审核标注；③ 再自动判定死活": "Tip: (1) Analyse dish to obtain the reference frame and boxes; (2) curate the boxes; (3) classify viability.",
    "撤销": "Undo",
    "播放时隐藏框，先看原始画面。": "Hide boxes during playback to see the raw frames first.",
    "放大": "Zoom in",
    "数据与输出": "Dataset and output",
    "数据目录": "Dataset root",
    "数据集里的“视频”其实是同一皿按时间拍的连拍图，所以这里直接按序播放原始帧：": "The \"videos\" in this dataset are time-lapse stills of one dish, so the raw frames are played in order:",
    "日期": "Date",
    "显示框": "Boxes",
    "显示编号": "Show IDs",
    "最少帧数": "Min frames",
    "未选择任务": "No task selected",
    "权重模型": "Weights",
    "来源": "Source",
    "标为死": "Mark dead",
    "标为活": "Mark live",
    "已自动判定：可直接在图像上双击线虫改判，也可双击框列表的“死活”列。": "Classified: double-click an animal in the image, or the Live/Dead cell in the list, to override.",
    "标注已修改，请重新点“确认标注并自动判定”": "Annotations changed — run 'Confirm & classify' again",
    "框列表：单击选中，双击“死活”列可切换 活/死": "Box list: click a row to select; double-click the Live/Dead cell to toggle",
    "检测/判定算法直接复用共享分析包 ``py_ablation``：": "Detection and classification reuse the shared analysis package ``py_ablation``:",
    "检测中…": "Detecting…",
    "模块划分：": "Modules:",
    "模型": "Model",
    "模型与判定参数": "Model and classification",
    "模板最低分": "Min TM",
    "正在取消…": "Cancelling…",
    "正在扫描目录…": "Scanning folders…",
    "死": "Dead",
    "死活": "Live/Dead",
    "把另一个工程的曲线叠加到这张图上（只读，不改任何数据）": "Overlay another project's curve on this chart (read-only, changes nothing)",
    "载入任意 review_project.json（可含另一台机器的路径），缺失的帧会在日志里统计出来": "Load any review_project.json (paths written on another machine are fine); missing frames are counted in the log",
    "死/活": "Dead/Live",
    "每个任务一行：总虫数 / 活 / 死 / 人工改判数。": "One row per task: total / live / dead / manually re-labelled.",
    "保存参数…": "Save parameters…",
    "读入参数…": "Load parameters…",
    "保存参数": "Save parameters",
    "读入参数": "Load parameters",
    "参数已保存": "Parameters saved",
    "参数已读入": "Parameters loaded",
    "把当前参数设置写入 JSON 文件": "Write the current settings to a JSON file",
    "从 JSON 文件恢复参数设置": "Restore the settings from a JSON file",
    "本机找不到模型权重文件": "Model weights not found on this machine",
    "每个任务保存：采样帧列表、基准帧下标、最终框列表、框的死活判定结果、状态。": "Each task stores: sampled frames, reference-frame index, final boxes, per-box verdict, status.",
    "每帧只解码一次，crop 总量很小（几百 KB ~ 几 MB），不会把整批大图驻留内存。": "each frame is decoded once and the crops total only a few hundred KB to a few MB.",
    "每条线虫一行：坐标、置信度、自动判定、是否人工改判。": "One row per animal: box, score, automatic verdict, manual flag.",
    "每皿最多帧数": "Max frames / dish-day",
    "并行皿-天": "Parallel dish-days",
    "批量分析时同时推进的皿-天数量。每个任务各带一个检测器会话，并行数越大越吃内存。":
        "How many dish-days are analysed at the same time during a batch run. "
        "Each worker loads its own detector session, so more workers need more RAM.",
    "没有可撤销的操作": "Nothing to undo",
    "没有扫描到符合命名规范（BN_PN_编号_日期_时间.jpg）的图像": "No images matching the pattern BN_PN_index_date_time.jpg were found",
    "活": "Live",
    "活/死": "Live/Dead",
    "状态": "Status",
    "清晰度": "Sharpness",
    "评估清晰度": "Evaluate sharpness",
    "正在评估清晰度": "Evaluating sharpness",
    "该皿当日各帧的拉普拉斯方差中位数（越大越清楚）。点“评估清晰度”填入。":
        "Median Laplacian variance of the dish-day's frames (higher = crisper). Run 'Evaluate sharpness' to fill it in.",
    "测量当前范围内每个皿日画面的清晰度（拉普拉斯方差中位数）并写入任务表；已有数值的皿日会跳过。":
        "Measure how crisp the frames of every dish-day in the current range are (median Laplacian variance) and write the value into the task list. Dish-days that already have a value are skipped.",
    "当前范围内每个皿日都已有清晰度数值": "Every dish-day in this range already has a sharpness value",
    "清晰度评估失败": "Sharpness evaluation failed",
    "{t.sharpness_frames} 帧的中位数": "median of {t.sharpness_frames} frames",
    "已完成 {measured} 个皿日的清晰度评估": "Sharpness measured for {measured} dish-day(s)",
    "状态机：": "State machine:",
    "现在导出只会包含已完成的任务。继续吗？": "only completed tasks will be exported. Continue?",
    "用户取消": "Cancelled by user",
    "界面分三块：": "Three panes:",
    "确认标注并判定死活": "Confirm and classify",
    "确认标注并自动判定 →": "Confirm and classify →",
    "① 自动分析全部（检测＋判定）": "Auto-analyse all (detect + classify)",
    "① 自动分析范围内全部（检测＋判定）": "① Auto-analyse everything in the range (detect + classify)",
    "① 自动分析范围内全部（仅检测）": "① Auto-analyse everything in the range (detect only)",
    "① 自动分析范围内全部（仅判定）": "① Auto-analyse everything in the range (classify only)",
    "检测＋判定": "Detect + classify",
    "仅检测": "Detect only",
    "仅判定": "Classify only",
    "对当前分析范围内所有尚未分析的皿-天执行检测与死活判定；每完成一个自动接着下一个，直到范围内全部完成":
        "Run detection and viability classification on every dish-day of the current analysis range "
        "that is not analysed yet; it moves on to the next dish by itself until the range is done",
    "仅分析当前皿": "This dish only",
    "从本皿开始，跑完整个范围": "Start here and finish the range",
    "先分析选中的皿-天，然后自动一皿接一皿跑到分析范围结束":
        "Analyse the selected dish-day and then continue dish by dish to the end of the analysis range",
    "从本皿开始自动分析 →": "Auto-analyse from this dish →",
    "分析选中的皿-天，然后继续跑到分析范围结束":
        "Analyse the selected dish-day, then keep going to the end of the analysis range",
    "◀ 上一皿": "◀ Prev dish",
    "下一皿 ▶": "Next dish ▶",
    "任务列表里的上一个皿-天（Ctrl+←）": "Previous dish-day in the task list (Ctrl+Left)",
    "任务列表里的下一个皿-天（Ctrl+→）": "Next dish-day in the task list (Ctrl+Right)",
    "当前范围内所有皿-天都已完成人工审核 ✓": "All dish-days in the current scope are curated ✓",
    "只分析选中的这一个皿-天；要跑整个范围请用窗口底部的按钮":
        "Analyse only the selected dish-day; the buttons at the bottom walk the whole analysis range",
    "自动分析此皿": "Auto-analyse this dish",
    "只对本皿-天做检测与判定": "Detect and classify only this dish-day",
    "立即重新判定": "Re-classify now",
    "自动分析全部": "Auto-analyse all",
    "对全部尚未分析的皿-天执行检测与死活判定":
        "Run detection and viability classification on every dish-day that is not analysed yet",
    "一次完成检测与死活判定；之后的人工修改会自动刷新判定结果":
        "Detect, then classify viability, in one go; manual edits afterwards refresh the verdict automatically",
    "对当前皿-天的检测框再做一次死活判定":
        "Run the viability classifier again on the boxes of this dish-day",
    "第 1 阶段自动完成（检测＋判定）；第 2 阶段由您把关：给出初始数量、按需增删检测框——判定结果会自动刷新。":
        "Stage 1 runs on its own (detect + classify); stage 2 is yours: set the initial count, edit boxes if needed — the verdict refreshes itself.",
    "标注已修改，正在自动刷新判定…": "Annotations changed — refreshing the verdict…",
    "第 1 阶段自动完成：“自动分析范围内全部”会逐皿跑完整个分析范围。第 2 阶段由您把关：给出初始数量、按需增删检测框——判定结果会自动刷新。":
        "Stage 1 runs on its own: 'Auto-analyse everything in the range' walks every dish-day of the analysis range. Stage 2 is yours: set the initial count, edit boxes if needed — the verdict refreshes itself.",
    "第 1 阶段自动执行：“自动分析范围内全部”会逐皿跑完整个分析范围——不需要一皿一皿地点。":
        "Stage 1 runs by itself: 'Auto-analyse everything in the range' walks every dish-day of the analysis range — no need to start it dish by dish.",
    "第 1 阶段自动执行：点“自动分析此皿”（检测＋判定），或点“自动分析全部”处理整个数据集。":
        "Stage 1 runs by itself: 'Auto-analyse this dish' (detect + classify), or 'Auto-analyse all' for the whole dataset.",
    "第 2 阶段：填写初始数量、删除误检、补画漏检——判定结果会自动刷新。":
        "Stage 2: set the initial count, delete false positives, draw missed animals — the verdict refreshes automatically.",
    "已自动判定：双击图像中的线虫或框列表“死活”列即可改判，判定结果随修改自动更新。":
        "Classified automatically: double-click an animal in the image, or the Live/Dead cell, to override — the verdict follows your edits.",
    "已人工校正：勾选“编辑后立即判定”时改框会自动重判，否则请点“立即判定”；用窗口底部的按钮导出。":
        "Manually curated: edits re-run the classifier only when 'Classify after each edit' is ticked; "
        "otherwise use 'Re-classify now'. Export with the buttons along the bottom.",
    "所有皿-天都已完成分析": "Every dish-day is already analysed",
    "全部任务分析完成 ✓": "All tasks analysed ✓",
    "等间隔抽样，始终保留首尾帧。": "Uniform sampling; the first and last frames are always kept.",
    "线虫死活交互分析": "Nematode Viability Review",
    "线虫死活交互分析工具 · 标注审核 + 人工校正": "Nematode Viability Review — Annotation and Curation",
    "结果已保存到：\n": "Results saved to:\n",
    "整幅图像的缩略图；红框为当前显示区域，点击即可跳转":
        "Whole frame in miniature; the red box is the region on screen — click it to jump there",
    "缩小": "Zoom out",
    "置信度": "Conf.",
    "* 中间「① 审核与判定」：图像画布（可删框 / 补框）+ 框列表 + 死活结果":
        "* central '1  Annotate & classify': canvas (delete / draw boxes), box list, viability",
    "置信度阈值": "Confidence threshold",
    "补画框": "Add box",
    "裁剪外扩 pad": "Crop padding (px)",
    "框体外扩": "Box expand",
    "把每个检出框按自身尺寸的该比例向外扩，避免虫体的头尾露在框外；只扩不缩。": "Grow every detected box outward by this share of its size, so the head and tail of a faint animal stay inside it; boxes are never shrunk.",
    "显示/隐藏控制台": "Show/hide console",
    "收起或恢复左侧控制台面板（F2）。界面布局不做保存，重新打开软件时控制台一定回来。": "Collapse or restore the left console panel (F2). The layout is not saved, so restarting the tool always shows it again.",
    "可从磁盘任意位置选择 ONNX 权重文件，包括发布包之外的路径。": "Choose an ONNX file anywhere on disk, including folders outside the release.",
    "项目文件夹之外": "outside the project folder",
    "ONNX 模型": "ONNX model",
    "正在从视频提取帧": "Extracting frames from video",
    "已从视频提取帧": "Extracted frames from video",
    "没有找到符合 BN_PN_序号_日期_时间.jpg 命名的图片": "No images matching the pattern BN_PN_index_date_time.jpg were found",
    "没有找到符合命名的图片，也没有可转换的 .avi 录像": "No images matching the pattern BN_PN_index_date_time.jpg were found, and no .avi recordings could be converted",
    "输出目录已跟随数据目录": "Output folder followed the dataset",
    "无法扫描该数据目录": "The dataset could not be scanned",
    "设置底图（新任务/新基准帧）。": "Set the base image (new task or new reference frame).",
    "该任务没有可用图像": "No usable images for this task",
    "该皿尚未检测：点“分析选中皿”，得到检出框后再审核标注。": "Not detected yet: click 'Analyse dish', then curate the boxes.",
    "该皿当天的全部原始帧（不是检测用的抽样帧）。": "All raw frames of this dish-day (not the subsampled frames used for detection).",
    "该皿没有可播放的帧": "No playable frames for this dish-day",
    "语言": "Language",
    "请先在左侧任务列表中选择一个培养皿": "Select a dish in the task list first",
    "请先选择有效的数据目录": "Please choose a valid dataset folder",
    "请稍候": "Please wait",
    "输出目录": "Output folder",
    "还没有任务，请先扫描数据": "No tasks yet — scan the dataset first",
    "这一层围绕三个设计目标：": "Three design goals shaped this front end:",
    "退出播放并恢复全分辨率基准图（编辑标注前调用）。": "Leave playback and restore the full-resolution reference frame (called before editing boxes).",
    "适应窗口": "Fit window",
    "选择": "Select",
    "选择 ONNX 权重": "Select ONNX weights",
    "选择数据文件夹": "Select dataset folder",
    "选择数据文件夹（含 日期 子文件夹）": "Dataset folder (contains date subfolders)",
    "避免长任务卡住界面，事件循环始终保持响应。": "so long jobs never freeze the window and event processing stays responsive.",
    "重新检测": "Re-run detection",
    "重新检测此皿": "Re-run detection",
    "默认 <数据目录>/ReviewOutput": "Default: <dataset>/ReviewOutput",
    "（人工）": " (manual)",
    "（全部完成，可导出保存）": " (all done — ready to export)",
    "（选“是”将从头重新检测并覆盖现有框，选“否”取消）": "(Yes = re-detect and overwrite; No = cancel)",
}

# Long tooltips drift out of sync with the catalogue faster than anything else: the widget
# text is edited and the pair is forgotten, which leaves one English sentence in a Chinese
# window. They are collected here instead of being scattered through the dict above.
_FIXED_EN2ZH = {
    "Compare…": "对照工程…",
    "Clear comparison": "取消对照",
    "Import project…": "导入工程…",
    "Choose a comparison project": "选择对照工程文件",
    "Choose a project file": "选择工程文件",
    "Load failed": "载入失败",
    "That project file holds no dish-day": "该工程文件里没有皿-天",
    "That is the project already on screen": "这就是当前已打开的工程",
    "That project has no analysed dish-day yet": "该工程还没有已判定的皿-天",
    "Reference": "对照",
    "Fit window (F)": "适应窗口（F）",
    "把整幅画面缩到窗口内（F）": "Fit the whole frame into the window (F)",
    "A / D — previous / next dish-day   ·   X — delete the selected box": "A / D — 上一个 / 下一个皿-天   ·   X — 删除选中的标注框",
    "补画框 — 按 W 切到这里": "Add box — press W to switch here",
    "选择 — 按 S 切到这里": "Select — press S to switch here",
    "Tool: {t}": "工具：{t}",
    "The reference survival curve: the cohort maximum up to the day it peaked, then the measured values themselves":
        "参考寿命曲线：从第一天到数值最高的那天一律取最大值，之后直接采用实测值",
    'Only run detection: every dish-day of the range that has no boxes yet gets boxes, no verdict is refreshed': '只做检测：范围内还没有标注框的皿-天会被检出并标注，不刷新判定结果',
    'Only run viability classification: the existing boxes of every analysed dish-day of the range are judged again, nothing is detected': '只做判定：范围内已分析皿-天用现有标注框重新判定，不做检测',
    'Detect every dish-day in the range that has no boxes yet, then classify both the new ones and the ones already detected; it moves on by itself until the range is done': '对范围内还没有标注框的皿-天做检测，再对新检出的和已检出的皿-天做判定；自动逐皿推进到范围结束',
    'will be detected in one run (no verdict is refreshed)': '将只做检测（不刷新判定）',
    'will be classified again in one run (nothing is detected)': '将只做判定（不做检测）',
    'Nothing to do: every dish-day in this range already has boxes': '无事可做：该范围内的皿-天都已有标注框',
    'Nothing to do: no dish-day in this range has boxes to classify': '无事可做：该范围内没有带标注框的皿-天可判定',
    '. It then moves on by itself until the range is finished; you can cancel at any time.': '。程序会自动逐皿推进直到范围结束，随时可以取消。',
    '[batch {i}/{n}] {pn} {date}: {b} box(es) detected, no verdict run': '[批次 {i}/{n}] {pn} {date}：检出 {b} 个标注框，未做判定',
    "Choose an ONNX file anywhere on disk": "在磁盘任意位置选择 ONNX 文件",
    "Overlay the uncorrected counts as thin dashed lines": "叠加未校正的计数（细虚线）",
    "Pooled total of the selected dishes, or one curve per column (A1, B1, C1 … share column 1)":
        "所选皿合并计数，或按列各一条曲线（A1、B1、C1…共用第 1 列）",
    "Pooled total of the selected dishes — measured counts, repaired only where they break "
    "the lifespan law (maximum up to the peak day, measurements after) — or one curve per column (A1, B1, C1 … share column 1)":
        "所选皿合并后的曲线：到最高值那天取最大值、之后取实测值；"
        "也可按列各画一条（A1、B1、C1…共用第 1 列）",
    "The corrected curve holds the plateau maximum, then follows the literature S — plateau, "
    "Gompertz drop, late-life plateau — fitted to this cohort and pinned to the Gompertz date":
        "平滑修正值：先保持平台期最大值，之后按文献的三段 S 型（平台 → Gompertz 陡降 → 晚期平台）修正，"
        "拟合本批数据，并以「Gompertz 期日」为拐点参考",
    "First day of the late-life mortality plateau": "晚年死亡平台期的起始日",
    "Last day of the low-mortality plateau (break point into the Gompertz rise)":
        "低死亡平台期的最后一天（进入 Gompertz 上升的拐点）",
    "Reference day inside the Gompertz mortality-rise phase": "Gompertz 死亡上升期内的参考日",
    "How many dish-days are analysed at the same time during a batch run, and how many "
    "recordings are decoded at the same time when frames are lifted out of videos during a "
    "scan. Each analysis worker loads its own detector session, so more workers need more RAM.":
        "批量分析时同时推进的皿-天数量，也是扫描时同时解码的录像条数。"
        "每个分析任务各带一个检测器会话，并行数越大越吃内存。",
    "Analyse only the selected dish-day; the buttons at the bottom walk the whole analysis range":
        "只分析选中的皿-天；底部按钮可沿整个分析范围继续往下走",
    "Measure how crisp the frames of every dish-day in the current range are "
    "(median Laplacian variance) and write the value into the task list. "
    "Dish-days that already have a value are skipped.":
        "测量当前范围内每个皿-天画面的清晰度（拉普拉斯方差中位数）并写入任务列表；"
        "已有数值的皿-天会跳过。",
    "Run detection and viability classification on every dish-day of the current analysis "
    "range that is not analysed yet; it moves on to the next dish by itself until the range "
    "is done":
        "对当前分析范围内所有尚未分析的皿-天依次做检测与死活判定，自动往下推进直到范围结束",
    "Analyse the selected dish-day and then continue dish by dish to the end of the analysis "
    "range":
        "分析选中的皿-天，然后逐皿继续到分析范围末尾",
    "Run the viability classifier again on the boxes of this dish-day":
        "用这个皿-天现有的框重新判定一次死活",
    "Collapse or restore the left console panel (F2). The layout is not saved, so restarting "
    "the tool always shows it again.":
        "折叠或展开左侧控制面板（F2）。布局不做保存，重启后总是展开状态。",
    "All dishes, whole columns (A1, B1, C1 ... share the column number) or an explicit list":
        "全部皿、按整列（A1、B1、C1…共用列号），或手动指定列表",
    "Play frames aligned to the reference frame (dish drift removed), the same geometry the "
    "alive/dead decision used. Uncheck for the raw capture.":
        "播放对齐到基准帧后的画面（已去掉整皿漂移），与死活判定所用几何一致；取消勾选则播放原始录像。",
    "Write the reference frame of every analysed dish-day twice: yolo_dataset/elegans (one "
    "class, all curated boxes) for the detector and yolo_dataset/viability (class 0 live, "
    "class 1 dead) for the viability classifier, each with its own label files and data.yaml":
        "把每个已分析皿-天的基准帧导出两份：yolo_dataset/elegans（单类，全部审核后的框）给检测器，"
        "yolo_dataset/viability（0 活、1 死）给死活分类器，各带标注文件与 data.yaml",
    "Grow every detected box outward by this share of its size, so the head and tail of a "
    "faint animal stay inside it; boxes are never shrunk.":
        "按框尺寸的比例向外扩展，让淡虫的头尾都落在框内；框不会缩小。",
    "Detecting frame {}/{}": "检测第 {}/{} 帧",
    "Registering and cropping frame {}/{}": "配准并裁剪第 {}/{} 帧",
    # the classifier's stage codes, shown in words in the 判定阶段 column
    "Template": "模板",
    "Heat map · first half": "热图·前半",
    "Heat map · growing": "热图·放大",
    "Heat map · shrinking": "热图·缩小",
    "Quadrant differential": "象限差分",
    "Low contrast · first half": "低对比·前半",
    "Low contrast · growing": "低对比·放大",
    "Low contrast · shrinking": "低对比·缩小",
    "Low contrast": "低对比",
    "Low contrast · differential": "低对比·差分",
    "No motion found": "未见运动",
    "Too few frames": "帧数不足",
}

_FIXED_ZH2EN = {zh: en for en, zh in _FIXED_EN2ZH.items()}
EN2ZH.update(_FIXED_EN2ZH)
ZH2EN.update(_FIXED_ZH2EN)

# (compiled english pattern, chinese template, number of placeholders)
_TPL_EN: List[Tuple[re.Pattern, str, int]] = []
_TPL_ZH: List[Tuple[re.Pattern, str, int]] = []


def _compile(template: str) -> Tuple[re.Pattern, int]:
    """Turn "Detected {n} animals" into an anchored regex with numbered groups."""
    out = []
    count = 0
    for chunk in re.split(r"(\{[^{}]*\})", template):
        if chunk.startswith('{') and chunk.endswith('}'):
            count += 1
            out.append("(.+?)")
        else:
            out.append(re.escape(chunk))
    return re.compile("".join(out)), count


def _substitute(template: str, values: List[str]) -> str:
    parts = re.split(r"(\{[^{}]*\})", template)
    idx = 0
    for i, chunk in enumerate(parts):
        if chunk.startswith('{') and chunk.endswith('}') and idx < len(values):
            parts[i] = values[idx]
            idx += 1
    return "".join(parts)


for _en, _zh in [
    ("Playing {len(self.play_paths)} frames @ {self.spin_fps.value()} fps (looping)", "播放中：{len(self.play_paths)} 帧 @ {self.spin_fps.value()} fps（循环）"),
    ("Loaded existing project: {proj_path} ({len(loaded.tasks)} tasks)", "已载入既有工程：{proj_path}（{len(loaded.tasks)} 个任务）"),
    ("Could not read the project file, ignored: {ex}", "工程文件读取失败，忽略：{ex}"),
    ("Scan finished: {len(merged)} tasks", "扫描完成：{len(merged)} 个任务"),
    ("Scan finished: {len(merged)} tasks, output folder {output}", "扫描完成：{len(merged)} 个任务，输出目录 {output}"),
    ("{t.manual_count} manually re-labelled", "其中 {t.manual_count} 条人工改判"),
    ("{t.bn} / {t.pn} · {t.date} · {len(t.frames)} frames", "{t.bn} / {t.pn} · {t.date} · {len(t.frames)} 帧"),
    (" · base frame #{t.base_index + 1}", " · 基准帧 #{t.base_index + 1}"),
    (" · {len(t.boxes)} animals: live {t.alive_count} / dead {t.dead_count}", " · 共 {len(t.boxes)} 条：活 {t.alive_count} / 死 {t.dead_count}"),
    (" · {len(t.boxes)} animals: dead {t.dead_count} / live {t.alive_count}", " · 共 {len(t.boxes)} 条：死 {t.dead_count} / 活 {t.alive_count}"),
    (" · {len(t.boxes)} boxes", " · 框 {len(t.boxes)}"),
    ("{t.pn} {t.date} has already been detected. Re-running detects from scratch and discards the current boxes.\n", "{t.pn} {t.date} 已检测过，重新检测会保留当前标注框作为参考吗？\n"),
    ("Detecting: {t.bn} {t.date} {t.pn} ({len(t.frames)} frames)", "开始检测：{t.bn} {t.date} {t.pn}（{len(t.frames)} 帧）"),
    ("Classifying viability: {t.pn} {t.date} ({len(t.boxes)} animals)", "开始判定死活：{t.pn} {t.date}（{len(t.boxes)} 条）"),
    ("Detection finished: {t.pn} {t.date}, {len(t.boxes)} animals (base frame #{t.base_index + 1})", "检测完成：{t.pn} {t.date} 检出 {len(t.boxes)} 条（基准帧 #{t.base_index + 1}）"),
    ("{len(t.boxes)} animals detected — review the boxes", "检出 {len(t.boxes)} 条，请审核标注"),
    ("Classification finished: {t.pn} {t.date}, live {t.alive_count} / dead {t.dead_count}", "判定完成：{t.pn} {t.date} 活 {t.alive_count} / 死 {t.dead_count}"),
    (" ({t.unresolved_count} unresolved)", "（未判定 {t.unresolved_count}）"),
    ("Classification done: live {t.alive_count} / dead {t.dead_count}", "判定完成：活 {t.alive_count} / 死 {t.dead_count}"),
    ("Classification done: dead {t.dead_count} / live {t.alive_count}", "判定完成：死 {t.dead_count} / 活 {t.alive_count}"),
    ("Task failed: {message}", "任务失败：{message}"),
    ("Cancelled task: {key}", "已取消任务：{key}"),
    ("{b.stage or 'auto'}|manual", "{b.stage or 'auto'}|人工"),
    ("Project saved: {path}", "已保存工程：{path}"),
    ("Auto-analysis: {t.pn} {t.date}, one dish-day", "开始自动分析：{t.pn} {t.date}（单皿）"),
    ("{self.project.total - self.project.analyzed_total} task(s) not classified yet;", "还有 {self.project.total - self.project.analyzed_total} 个任务未完成判定，"),
    ("Summary CSV exported: {summary}", "已导出汇总：{summary}"),
    ("Per-animal CSV exported: {worms}", "已导出逐条：{worms}"),
    ("Database exported: {db}", "已导出数据库：{db}"),
    ("Label files exported: {cnt} → {labels_dir}", "已导出标注文本：{cnt} 份 → {labels_dir}"),
    ("· {SUMMARY_CSV} (per dish-day)\n", "· {SUMMARY_CSV}（每皿汇总）\n"),
    ("· {PER_WORM_CSV} (per animal)\n", "· {PER_WORM_CSV}（逐条明细）\n"),
    ("· {db} (SQLite, ElegansMainTable schema)\n", "· {db}（SQLite，ElegansMainTable 结构）\n"),
    ("· {LABEL_DIR}/ (label text files)", "· {LABEL_DIR}/（标注文本）"),
    ("Database exported: {path}", "数据库已导出：{path}"),
    ("Annotated images exported: {done} → {path}", "已导出 {done} 张标注图 → {path}"),
    ("; {n} dish-day(s) not analysed yet, exported as bare frame: {keys}", "；另有 {n} 个皿-天尚未判定，已导出无框底图：{keys}"),
    ("; {n} image(s) could not be read", "；{n} 张图读取失败"),
    ("YOLO dataset exported: {n} image(s), elegans {det} box(es), viability {via} box(es) → {path}", "YOLO 数据集已导出：{n} 张图、elegans {det} 个框、死活 {via} 个框 → {path}"),
    ("Progress {done}/{total}", "完成度 {done}/{total}"),
    ("In scope: {n} of {total} dish-days", "范围内：{n}/{total} 皿-天"),
    ("Measured {n} box(es); corrected to {total} (live {delta})",
     "检出 {n} 个框；校正后总数为 {total}（活虫 {delta}）"),
    ("Corrected {n} live value(s) (+{up} / -{down})", "已校正 {n} 个活虫数（+{up} / -{down}）"),
    (" · initial count: {edited}/{dishes} dish(es) edited, the rest take the first day",
     " · 初始数量：{edited}/{dishes} 皿已手工修改，其余取自第一天"),
    (" · initial count taken from the first day ({dishes} dish(es))",
     " · 初始数量取自第一天（{dishes} 皿）"),
    (" (raw {rate_raw:.1f}%)", "（原始 {rate_raw:.1f}%）"),
    (" · live {live} / dead {dead} · viability {rate:.1f}%", " · 活 {live} / 死 {dead} · 存活率 {rate:.1f}%"),
    (" · manually re-labelled {sum(t.manual_count for t in tasks)}", " · 人工改判 {sum(t.manual_count for t in tasks)} 条"),
    ("{done}/{total} tasks completed", "已完成 {done}/{total} 个任务"),
    ("Detecting frame {i}/{total}", "检测 {i}/{total} 帧"),
    ("Cropping comparison ROI for frame {i + 1}/{total}", "裁剪对比区 第 {i + 1}/{total} 帧"),
    ("Classifying animal {k + 1}/{len(task.boxes)}", "判定 {k + 1}/{len(task.boxes)} 条"),
    # the batch queue prefixes the progress line, so the composite needs its own patterns too
    ("Batch {i}/{n}: {pn} {date}", "批次 {i}/{n}：{pn} {date}"),
    ("Batch {i}/{n} · Detecting frame {k}/{total}", "批次 {i}/{n} · 检测 {k}/{total} 帧"),
    ("Batch {i}/{n} · Cropping comparison ROI for frame {k}/{total}", "批次 {i}/{n} · 裁剪对比区 第 {k}/{total} 帧"),
    ("Batch {i}/{n} · Classifying animal {k}/{total}", "批次 {i}/{n} · 判定 {k}/{total} 条"),
    ("f\"Detecting frame {i}/{total}\"", "f\"检测 {i}/{total} 帧\""),
    ("f\"Cropping comparison ROI for frame {i + 1}/{total}\"", "f\"裁剪对比区 第 {i + 1}/{total} 帧\""),
    ("f\"Classifying animal {k + 1}/{len(task.boxes)}\"", "f\"判定 {k + 1}/{len(task.boxes)} 条\""),
    ("f\"#{i + 1} {b.w:.0f}×{b.h:.0f}px  conf {b.score:.2f}\"", "f\"#{i + 1} {b.w:.0f}×{b.h:.0f}px  置信度 {b.score:.2f}\""),
    ("f\"{t.pn} {t.date} has already been detected. Re-running detects from scratch and discards the current boxes.\\n\"", "f\"{t.pn} {t.date} 已检测过，Re-run detection会保留当前标注框作为参考吗？\\n\""),
    ("f\"· {SUMMARY_CSV} (per dish-day)\\n\"", "f\"· {SUMMARY_CSV}（每皿汇总）\\n\""),
    ("f\"· {PER_WORM_CSV} (per animal)\\n\"", "f\"· {PER_WORM_CSV}（逐条明细）\\n\""),
    ("f\"· {db} (SQLite, ElegansMainTable schema)\\n\"", "f\"· {db}（SQLite，ElegansMainTable 结构）\\n\""),
    ("{n} of {total} dish-day(s) in the current range ({dishes}, dates {d1} – {d2}) "
     "will be analysed in one run: the dish-days without boxes are detected and "
     "classified, the others are re-classified. It then moves on by itself until the "
     "range is finished; you can cancel at any time.",
     "{n} / {total} 个皿-天（{dishes}，日期 {d1} – {d2}）将在一次运行中全部分析："
     "没有标注框的皿-天做检测＋判定，已判定的只重做判定。之后自动继续直到跑完整个范围，"
     "随时可取消。"),
    ("Start now?", "现在开始？"),
    ("Nothing to do: the dish-days in this range are already manually curated",
     "无需处理：该范围内的皿-天都已人工校正"),
    ("This file does not contain a parameter block", "该文件不包含参数区段"),
    ("No known parameter found in this file", "该文件里没有可识别的参数"),
    ("#{i} set to live", "#{i} 已改为活"),
    ("#{i} set to dead", "#{i} 已改为死"),
    ("Project loaded: {n} dish-day(s)", "工程已载入：{n} 个皿-天"),
    ("[batch {done}/{total}] {pn} {date}: live {a} / dead {d} ({u} unresolved)",
     "[批次 {done}/{total}] {pn} {date}：活 {a} / 死 {d}（未判定 {u}）"),
    ("[batch {i}/{n}] {pn} {date}: dead {d} / live {a} ({u} unresolved)",
     "[批次 {i}/{n}] {pn} {date}：死 {d} / 活 {a}（未判定 {u}）"),
    ("[batch {i}/{n}] {pn} {date}: blank recording, detection and verdict skipped",
     "[批次 {i}/{n}] {pn} {date}：空拍（接近白光），已跳过检测与判定"),
    ("Blank recording: {pn} {date} is a near-white empty shot; detection and verdict skipped",
     "空拍：{pn} {date} 是接近白光的空镜头，已跳过检测与判定"),
    ("Batch {done}/{total} done · {workers} in parallel · {label} · {msg}",
     "批次 {done}/{total} 已完成 · 并行 {workers} 路 · {label} · {msg}"),
    ("Batch {done}/{total} done · {workers} in parallel",
     "批次 {done}/{total} 已完成 · 并行 {workers} 路"),
    ("Batch {i}/{n}", "批次 {i}/{n}"),
    ("Auto-analyse all: {n} dish-day(s) queued", "全部自动分析：已排入 {n} 个皿-天"),
    ("Auto-analyse all finished: {done}/{total} dish-day(s)", "全部自动分析完成：{done}/{total} 个皿-天"),
    ("Auto-analysis from {pn} {date}: {n} dish-day(s) to the end of the range",
     "自动分析：自 {pn} {date} 起至范围末尾，共 {n} 个皿-天"),
    ("Task failed in batch: {key}: {msg}", "批次任务失败：{key}：{msg}"),
    ("Cancelled dish-day: {key}", "已取消皿-天：{key}"),
    ("Analysis finished · memory released ({mb} MB)", "分析完成 · 已释放内存（{mb} MB）"),    # log / status lines: state them once, in both languages
    ('Scan failed: {msg}', '扫描失败：{msg}'),
    ('Scan finished: 0 dish-days', '扫描完成：0 个任务'),
    ('Scan finished: {n} dish-days', '扫描完成：{n} 个任务'),
    ('Scan finished: {n} dish-days, output directory {out}', '扫描完成：{n} 个任务，输出目录 {out}'),
    ('Detecting…', '检测中…'),
    ('Classifying…', '判定中…'),
    ('Detected {n} animals; please review the boxes', '已检出 {n} 只，请审核标注框'),
    ('Classified: live {a} / dead {d}', '判定完成：活 {a} / 死 {d}'),
    ('Failed', '失败'),
    ('Nothing to undo', '没有可撤销的操作'),
    ('Boxes changed, classifying again…', '标注已改动，正在重新判定…'),
    ('Cancelling…', '正在取消…'),
    ('Cancelled', '已取消'),
    ('This dish-day has no playable frames', '这个皿-天没有可播放的帧'),
    ('Parameters saved: {path}', '参数已保存：{path}'),
    ('Loaded the existing project: {path} ({n} tasks)', '载入已有工程：{path}（{n} 个任务）'),
    ('The project file could not be read and was ignored: {msg}', '工程文件读取失败，已忽略：{msg}'),
    ('Measuring sharpness in the background: {n} dish-day(s)', '后台评估清晰度：{n} 个皿-天'),
    ('Measuring sharpness: {n} dish-day(s)', '评估清晰度：{n} 个皿-天'),
    ('Sharpness measured: {n} dish-day(s)', '清晰度测量完成：{n} 个皿-天'),
    ('Sharpness measurement failed: {msg}', '清晰度测量失败：{msg}'),
    ('Auto analysis: {pn} {date}, single dish-day', '自动分析：{pn} {date}，单个皿-天'),
    ('Auto analysis: from {pn} {date} to the end of the range, {n} dish-day(s)', '自动分析：从 {pn} {date} 起到范围末尾，共 {n} 个皿-天'),
    ('Analyse all: {n} dish-day(s) queued', '分析全部：已排队 {n} 个皿-天'),
    ('Analyse all finished: {done}/{total} dish-day(s)', '分析全部完成：{done}/{total} 个皿-天'),
    ('Dish-day failed in the batch: {key}: {msg}', '批次中任务失败：{key}：{msg}'),
    ('Dish-day cancelled: {key}', '已取消皿-天：{key}'),
    ('Classifying: {pn} {date} ({n} animals)', '判定死活：{pn} {date}（{n} 只）'),
    ('Detection finished: {pn} {date}, {n} animals (base frame #{k})', '检测完成：{pn} {date}，{n} 只（基准帧 #{k}）'),
    ('Classified: {pn} {date}, live {a} / dead {d} ({u} unresolved)', '判定完成：{pn} {date}，活 {a} / 死 {d}（未判定 {u}）'),
    ('Task failed: {msg}', '任务失败：{msg}'),
    ('No dish-days left to review in this range', '当前范围内已没有待审核的皿-天'),
    ('Batch cancelled: queued and running dish-days stopped', '批量已取消：排队与进行中的皿-天都已停止'),
    ('Task cancelled: {key}', '已取消任务：{key}'),
    ('Cannot open the folder: {msg}', '无法打开文件夹：{msg}'),
    ('Project saved: {path}', '工程已保存：{path}'),
    ('In range: {n}/{total} dish-day(s)', '范围内：{n}/{total} 个皿-天'),
    ('Summary CSV exported: {path}', '汇总 CSV 已导出：{path}'),
    ('Per-animal CSV exported: {path}', '逐只 CSV 已导出：{path}'),
    ('Database exported: {path}', '数据库已导出：{path}'),
    ('Label files exported: {n} → {dir}', '标注文件已导出：{n} 个 → {dir}'),
    ('CSV exported', 'CSV 已导出'),
    ('Batch {i}/{n} done', '批次 {i}/{n} 已完成'),
    ('Databases updated: {n} file(s)', '数据库已更新：{n} 个文件'),
    ('Database update failed: {path}: {msg}', '数据库更新失败：{path}：{msg}'),
    ('In range: {n}/{total} dish-day(s) (dishes {dishes})',
     '范围内：{n}/{total} 个皿-天（培养皿 {dishes}）'),
    ('Blank check: {pn} {date}', '空拍检查：{pn} {date}'),
    ('Blank check: {pn} {date} — skipped', '空拍检查：{pn} {date} — 已跳过'),
    ("Judge immediately after an edit", "编辑后立即判定"),
    ("After you add, delete or relabel a box the verdict is re-run on its own; "
     "left off, you press 'Re-classify now' yourself. Off by default.",
     "在画布上补画、删除标注框或改死活之后自动重跑判定；不勾选则自己点「立即判定」。默认不勾选。"),
    ("Loaded project: {path} ({n} dish-day(s), {missing} base frame(s) not found on this machine)",
     "载入工程：{path}（{n} 个皿-天，{missing} 个基准帧在本机找不到）"),
    ("Compare project: {name} ({n} analysed dish-day(s), {missing} base frame(s) missing): {path}",
     "对照工程：{name}（{n} 个已判定皿-天，{missing} 个基准帧找不到）：{path}"),
    (", {n} frame(s) missing", "，{n} 帧缺失"),

]:
    _re_en, _n = _compile(_en)
    _re_zh, _m = _compile(_zh)
    _TPL_EN.append((_re_en, _zh, _n))
    _TPL_ZH.append((_re_zh, _en, _m))


def _literal_len(template: str) -> int:
    """How much of a template is fixed text (placeholders match anything at all)."""
    return sum(len(c) for c in re.split(r"\{[^{}]*\}", template) if c)


# A placeholder matches anything, so "A {x} · B {y}" also swallows "A 1 · B 2 · C 3 · D 4"
# and would drop the words of a longer, more specific template. The longest fixed text is
# therefore tried first: the most specific wording wins, the loose ones only catch the rest.
_TPL_EN.sort(key=lambda item: _literal_len(item[1]), reverse=True)
_TPL_ZH.sort(key=lambda item: _literal_len(item[1]), reverse=True)


# --------------------------------------------------------------- language
def lang() -> str:
    return _LANG


def set_lang(value: str, persist: bool = True) -> None:
    global _LANG
    _LANG = value if value in LANGS else DEFAULT_LANG
    if persist:
        _settings().setValue("ui/language", _LANG)


def load_lang() -> str:
    value = _settings().value("ui/language", "")
    if isinstance(value, str) and value in LANGS:
        return value
    try:
        from PyQt6.QtCore import QLocale
        if QLocale.system().name().lower().startswith("zh"):
            return "zh"
    except Exception:
        pass
    return DEFAULT_LANG


def settings() -> QSettings:
    """Application-wide settings (same store as the language choice).

    ``NEMATODE_SETTINGS_DIR`` points the store at an INI file instead of the
    registry; the test-suite and one-off smoke scripts use it so they never
    overwrite the real user preferences.
    """
    return _settings()


def _settings() -> QSettings:
    folder = os.environ.get("NEMATODE_SETTINGS_DIR")
    if folder:
        return QSettings(os.path.join(folder, "settings.ini"), QSettings.Format.IniFormat)
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def tr(text: str) -> str:
    """Translate a user-facing string into the current language (identity if unknown)."""
    if not text:
        return text
    table = EN2ZH if _LANG == "zh" else ZH2EN
    hit = table.get(text)
    if hit is not None:
        return hit
    rules = _TPL_EN if _LANG == "zh" else _TPL_ZH
    for pattern, template, count in rules:
        match = pattern.fullmatch(text)
        if match:
            return _by_segment(_substitute(template, list(match.groups())))
    return _by_segment(text)


def _by_segment(text: str) -> str:
    """A status line is glued with " · ": translate part by part, keep the rest as is."""
    parts = text.split(" · ")
    if len(parts) < 2:
        return text
    done = [tr(part) if part else part for part in parts]
    return " · ".join(done) if done != parts else text


class TrLabel(QLabel):
    """QLabel whose text always goes through tr()."""

    def __init__(self, text: str = "", parent: QWidget = None) -> None:
        super().__init__(tr(text), parent)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setText(tr(text))


def apply_language(root: QWidget) -> None:
    """Re-translate every static string of an already built widget tree."""
    root.setWindowTitle(tr(root.windowTitle()))
    for w in root.findChildren(QWidget):
        if isinstance(w, QLabel):
            w.setText(tr(w.text()))
        elif isinstance(w, QAbstractButton):
            w.setText(tr(w.text()))
        elif isinstance(w, QGroupBox):
            w.setTitle(tr(w.title()))
        elif isinstance(w, QDockWidget):
            w.setWindowTitle(tr(w.windowTitle()))
        elif isinstance(w, QTabWidget):
            for i in range(w.count()):
                w.setTabText(i, tr(w.tabText(i)))
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                w.setItemText(i, tr(w.itemText(i)))
        elif isinstance(w, QLineEdit):
            w.setPlaceholderText(tr(w.placeholderText()))
        elif isinstance(w, QTableWidget):
            for c in range(w.columnCount()):
                item = w.horizontalHeaderItem(c)
                if item is not None:
                    item.setText(tr(item.text()))
            for r in range(w.rowCount()):
                for c in range(w.columnCount()):
                    item = w.item(r, c)
                    if item is not None and item.text():
                        item.setText(tr(item.text()))
        tip = w.toolTip()
        if tip:
            w.setToolTip(tr(tip))
    for act in root.findChildren(QAction):
        act.setText(tr(act.text()))
        tip = act.toolTip()
        if tip:
            act.setToolTip(tr(tip))

