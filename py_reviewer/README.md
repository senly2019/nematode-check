# Nematode Viability Review (PyQt6)

An interactive desktop tool that turns the original one-shot, fully automatic
_C. elegans_ viability pipeline into a **dish-by-dish review loop with human-in-the-loop annotation**:

1. choose a dataset folder;
2. analyse one dish on one day — detection picks the frame with the most detections as the reference
   frame, and the viability classification follows automatically in the same run (*Auto-analyse all*
   does this for the whole dataset);
3. the manual stage: curate that frame (delete false positives, draw missed animals) and set
   the plate's initial count — every edit re-runs the
   classifier on its own, so each animal keeps live/dead, the stage that produced the verdict and
   its minimum template score without an extra confirmation click;
5. after all dishes and dates are done, override any verdict by hand and export CSV, label files and **one SQLite database per batch (`Elegans-<batch>.db`) with the published `ElegansMainTable` schema**.

Below the canvas there is a **Play sequence** bar: it loops through *all raw frames* of that dish-day in capture order (not the subsampled frames used for detection). With **Boxes** enabled you can watch whether a worm actually moves inside its box, pause, and correct the verdict on the spot.

![Main window](screenshot.png)

![Frame playback](screenshot_playback.png)

![Chinese interface](screenshot_zh.png)

The interface is bilingual (English / Simplified Chinese). It starts in the system
language on first launch and can be switched at any time from the `Language` selector in
the toolbar; the choice is remembered in the user settings (`QSettings`), so the next
session opens in the same language. Interface text, tooltips, table headers, status and
log messages are all translated, while data columns and exported files keep the
English/ASCII schema used by the downstream database.

## Requirements and launch

Python 3.10+ on Windows (developed and measured with CPython 3.12.2). Install the dependencies once:

```bat
pip install -r py_reviewer\requirements.txt
:: or the exact versions used for the reported results
pip install -r requirements-lock.txt
```

Then start the tool with either of these:

```bat
run_reviewer.bat
:: or directly
python -m py_reviewer E:\path\to\dataset
```

`run_reviewer.bat` probes `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`, then
`py -3.12`, `py -3` and finally `python`, and accepts the first interpreter that can
`import PyQt6.QtWidgets`. Pass a dataset path as the first argument to preselect the folder.

The tool must run from the project root, next to `Assets/Weights/*.onnx` and `py_ablation/`.

## Layout

- Left dock **Console**: dataset root, output folder, model and parameters, task list (dish × date).
- Tab **1 Annotate and classify**: image canvas plus the box table.
- Tab **2 Summary and export**: per dish-day overview, the analysis-scope selector and all export actions.

## Workflow

| Step | Action | Notes |
| --- | --- | --- |
| 1 | *Open data folder* → scan | the folder holds `YYYY-MM-DD/` subfolders; images are named `BN_PN_index_YYYYMMDD_HHMMSS.jpg` |
| 2 (*stage 1, automatic*) | **Auto-analyse everything in the range** / **Start here and finish the range** | the first button walks every dish-day of the analysis scope from the beginning; the second starts at the selected dish-day and then continues to the end of the scope. Both run unattended, several dish-days at a time (see *Parallel dish-days* below): dish-days without boxes are detected and classified, ones that already have boxes are re-classified (`corrected` dish-days are left alone). Detection picks the frame with the most detections as the reference frame; the run shows `Batch i/n` and the cancel button drops the queue |
| 3 (*stage 2, manual*) | set the initial count, curate the boxes | initial count on tab 2 (see below); tools: Select / Add box; `Del` deletes, `Ctrl+Z` undoes. Every edit re-runs the classifier automatically after a 450 ms pause, so colours and counts follow the boxes (green = live, red = dead, grey = unresolved) |
| 4 | **Re-classify now** | optional: force the classifier to run again on the current boxes without touching them |
| 5 | **2 Summary and export** | export when finished; if work is pending the tool warns that only completed tasks are exported |

*Auto-analyse everything in the range* is a queue over `project.tasks`: every dish-day inside the
analysis scope that is not already curated is processed — `pending` ones are detected and then
classified, `reviewing` / `analyzed` ones are only classified again (cheap, 5–10 ms per animal) — saved
to `review_project.json`, and then the next one starts. So one click covers the whole range and a
second click refreshes the verdicts without re-detecting anything. Hand-curated (`corrected`) dish-days
are never overwritten. While it runs, the tree selection, the canvas and the box list follow the
dish-day being processed (its base frame appears when it is selected, the detected boxes when
detection ends, the verdict colours when classification ends), so the review area never shows a stale
plate; prev/next are disabled for the duration. The queue lives in memory only — closing the window mid-run keeps the dish-days
already finished and leaves the rest untouched, so another run picks them up. Results are written per
dish-day, so a crash costs at most the current one. One failing dish-day is logged and skipped instead
of aborting the run; *Cancel job* stops the current dish-day and drops the rest of the queue.

### Task list first

The left column stacks three groups: dataset and output, model and classification, tasks. The
*Tasks (dish × date)* title carries a small ▾. Once the parameters are set, double-click that title
and the two groups above collapse, the task list takes the whole column and the arrow flips to ▴;
double-click again to restore the default three-group layout. The state is not saved, so every start
begins with all three visible.

![Task list only](screenshot_tasks_only_zh.png)

### Console ticker and full log

The bottom strip is a single line: the newest message, with the last fifteen also in its tooltip.
Everything the window writes is kept in memory (the last 200 lines); double-clicking the strip opens
「Console — full log」, a read-only monospace view of the whole run with a **Copy all** button, so a
batch that scrolled past can be read back after the fact.

### Parallel dish-days

The batch is not a strictly serial queue: it keeps up to *Parallel dish-days* dish-days in flight.
Two is the default on purpose: each dish-day decodes a dozen JPEGs from the same disk, so raising
the number past 2 buys I/O contention rather than throughput (measured: 2 workers, 502 dish-days,
19.8 min; 8 workers, 3.7 s per dish-day). OpenCV is also capped to `cores / parallel` threads per
worker for the duration of the batch, and released when the run ends
(1–8, default 2), each in its own `AnalysisWorker` thread with its own ONNX Runtime
session, so one slow dish-day never blocks the others. A dish-day enters the slot, gets detected, and
hands over to its own classify worker as soon as the boxes are back; the next queued dish-day fills the
slot straight away. Every worker writes its own dish-day, so results do not interleave. Cost is memory —
about 40 MB per worker — which is why the default stops at four on big machines. On a 16-core machine,
eight dish-days of ten frames each took 12.5 s serial and 4.8 s with four workers; the gain grows with
batch size and shrinks with single-worker memory pressure. Set the value to 1 for the old serial
behaviour; the parameter is saved with the rest of the defaults and is ignored by single-dish runs.

Memory is returned, not hoarded: each batch worker owns one ONNX session and the session object is
dropped (`Engine.close()`) the moment that dish-day reports back, so a finished dish-day costs nothing.
When the queue drains — or the run is stopped — the window calls `release_memory()`, which runs
`gc.collect()` and hands the freed pages back to the OS (`EmptyWorkingSet` on Windows), then logs how
many MB came back. A 16-core machine that peaked around 30 GB across eight workers returns to a few
hundred MB while the window stays open.

### Analysis scope (Dataset and output · tab 2)

`Date from` / `Date to` / `Dishes` restrict which dish-days the **automatic analysis**,
the summary table, the header statistics (progress, pooled live/dead, viability) and **all**
exports cover. The controls live in the *Dataset and output* group of the console (before the first
run, so a batch can be aimed at one period) and mirror onto tab 2, where `Reset scope` sits.

Every column of the summary table can be dragged wider or narrower from its header, and a click
on a column header sorts the 504 dish-days by that column (a second click flips the direction).
Sorting is numeric on `Frames` / `Total` / `Live` / `Live corr.` / `Dead` / `Initial count` even
though those cells also show text such as `28 (+2)`, and rows without a value (`-`) come first.
The chosen column, direction and widths survive a refresh of the table.

Dishes are picked in one of three ways in the same dialog: **all dishes**; **by column**, where
`A1, B1, C1, D1, E1, F1` all belong to column 1 because the number after the plate letter is the
column; or an explicit checklist. Both date bounds are inclusive, an empty selection means "no
restriction", and picking a start date after the end date pushes the end forward instead of producing
an empty table. The selection is stored in `review_project.json`, survives a re-scan of the same folder
and the language switch, and `Reset scope` restores the full project. `Auto-analyse all` queues only
the dish-days inside the scope, and exports write only those tasks (`export_*` accept an optional
`tasks=` list), so a window such as 2026-02-02 … 2026-02-11 produces CSVs and a database that already
match the period under analysis.

### Survival correction (tab 2)

The correction needs one number per plate — its initial count. It runs in two stages, dish by dish
and in date order:

- **calibration**: the detector under-counts, so every day is scaled by `N0 / (live count of the
  first analysed day)`;
- **non-increasing rule, measured data first**: a cohort cannot gain animals, so a day may never
  read higher than the corrected day before it. Every day that respects this rule keeps its measured
  value; **only the day that would break it (a rise) is held at the previous value**. Nothing is
  averaged and nothing is lifted, so the curve follows the measurement wherever the measurement
  already declines: 25, 20, 24, 18 reads as 25, 20, 20, 18.
- **three reference dates (tab 2 chart)**: the chart row above the plot has three selectors —
  *robust phase ends*, *middle date*, *late phase starts*, drawn as thin vertical guides and saved
  with the project. The three are ordered along the curve, and each drop-down only lists the dates
  that keep that order (`plateau end < middle < late start`); narrowing one selector never leaves a
  conflicting earlier pick behind — such a date is cleared and the console says which. They split
  the curve into the three segments of a nematode survival curve
  (low-mortality plateau, Gompertz increase, late-life plateau) and each segment is repaired with
  the *smallest admissible change* under two assumptions: detection can only miss an animal
  (one-sided error), and a survival function cannot increase. This is shape-constrained estimation,
  not smoothing — the full derivation and references are in
  `../docs/methodology_survival_correction.md`.
  Up to the **robust-phase end** the phase is the least non-increasing **majorant** of the
  measurements, capped at the dish's initial count, so a dip is filled with the later, larger value
  (`robust`); in the **middle phase** every day keeps its measured (reviewed) live count as it
  stands, and when a later day reads higher than an earlier one the trough is bridged by the
  monotone straight line from the peak before the dip to the day the rise appears, held at that
  peak so the filled valley never rises (`valley`); from **late-phase start** the phase is the least
  non-increasing **minorant** — a day that reads higher than the corrected day before it is held
  (`clip`).
  With no dates set the whole series simply never rises. `Not set` on the robust end removes the
  flat phase. On a fresh project the three dates are pre-filled from the pooled curve (stable
  phase = last day ≥ 95 %, middle = day closest to the halfway rate, late phase = first day ≤ 20 %).

The stages are reported per row in `CorrectionReason` (`scale`, `robust`, `valley`, `clip`, or a `+`
join) and mirrored in `CorrectionMethod`. Because a corrected row no longer matches the number of
detected boxes,
the total moves with the live count: the **Total** cell turns orange and shows the corrected total,
with the measured box count in its tooltip, and `review_summary.csv` gains `TotalCorrected` — a row
always reads live ≤ total and live ≤ `Initial`.


### Initial count per dish (tab 2)

The `Initial count` column holds the number of animals seeded in that plate. **By default it is the
live count of the first analysed day of that plate** (animals already dead on day one were never
seeded, so day one reads 100 %), and it can be edited: editing one row
sets the value for every date of the same dish (the plate, not the dish-day, owns the number), shown
in orange, and it is stored in `review_project.json` under `initial` as `bn|pn`. Clearing the cell
falls back to the first day again. The header viability is `corrected alive / initial count`, so the
rate is comparable before and after correction.

The table gains a **Live corr.** column (`22 (+2)` in orange, tooltip naming what moved the value); the
header reports the corrected viability with the raw value in brackets, and `review_summary.csv` gains
`AliveCorrected`, `Correction` and `CorrectionReason` while `Alive` keeps the measured value. Only the
live count is corrected: dead counts and the per-box rows stay exactly as they were measured.

### Chart (tab 2)

To the right of the summary table, inside a draggable splitter (table 3 : chart 2 by default), a
`SurvivalChart` draws the **daily total of the whole selection** — one curve per chart, aggregated
over every dish-day in scope (`py_reviewer/chart.py`, plain `QPainter`, no extra dependency):

- metric switch `Survival rate (%)` / `Live count (animals)`. The rate view is the pooled rate
  `Σ corrected live / Σ initial counts` over the dishes measured that day (0–100 % axis); the count
  view plots `Σ corrected live` on a friendly axis;
- `Show measured values` overlays the same totals from the raw counts as a thin dashed line, so a
  correction is judged against the data it changed;
- grouping switch `All dishes pooled` (default) / `Total by dish column`; the column mode sums each
  dish column separately (A1, B1, C1 … share column 1) and draws one coloured curve per column with
  a legend under the plot and `Total by dish column · n dish(es), m dish-day(s)` in the header;
- the header of the chart reports `Daily total · n dish(es), m dish-day(s)`, i.e. exactly what went
  into the sums;
- the x axis lists the dates in scope, subsampled to about eight labels and rotated 45°, so 21
  measurement days stay readable;
- hovering shows a dotted guide at the nearest date plus a tooltip with the daily corrected total,
  the measured total, and `live / initial` for that day;
- the chart always shows the same `scope` and the same corrected series as the table, so editing a
  date range, an initial count or a verdict repaints both at once; an empty scope says
  "No analysed dish-days in the current scope".

Playback bar: `▶ Play sequence` / `⏸ Pause`, `◀ ▶` single-frame stepping, frame rate (1–30 fps, default 8),
draggable slider, a **Boxes** toggle and **Base frame**. Frames are downscaled to 1280 px and kept in a
24-frame LRU cache (≈90 MB), so a frame switch costs 25–40 ms and 8 fps playback is smooth.
Choosing *Add box* leaves playback automatically and restores the
full-resolution reference frame.

Mouse and keyboard: wheel to zoom; middle-drag or left-drag on empty space to pan; canvas and box table
selections stay in sync. `Ctrl+Left` / `Ctrl+Right` (or **◀ Prev dish / Next dish ▶**) walk the
dish-days inside the current analysis scope, and the title shows the position (`3/28`), so a manual
session does not depend on hunting for the next row in the tree; **Re-classify now** advances to the
next dish-day when *Jump to next dish after classification* is ticked (an edit-triggered automatic
re-run never moves you away). Once a dish-day is classified, **double-click an animal on the image** (or its
**Live/Dead** cell in the list) to flip live/dead — the flip is flagged as manual and written to the audit
trail; `Ctrl+Z` also restores a flipped verdict. **Right-click an animal** on the image for
*Mark live / Mark dead / Delete*, so reviewing never requires
leaving the image.

If one box still holds two touching animals, delete it and draw one box around each animal with
**Add box**: the two new boxes count as manual annotations and are classified like any other.

## Output (`<dataset>/ReviewOutput/` by default)

| File | Content |
| --- | --- |
| `review_project.json` | project state; reloaded automatically, so work can be resumed |
| `review_edits.csv` | audit trail of every manual action: delete / add / flip / classify, box rectangle, verdict before/after, animal count before/after and the operator time credited to that dish-day |
| `review_summary.csv` | one row per dish-day: frames, total, live, dead, manual changes, `ReviewSeconds` |
| `review_per_worm.csv` | one row per animal: box, score, `Alive` (final) and `AutoAlive` (rule's verdict before any flip), source, stage, minimum template score |
| `Elegans-<batch>.db` (one per batch) | `ElegansMainTable` (BN/PN/Date primary key, AliveBoxes/DeadBoxes as `x y w h|x y w h` strings; PromotedBoxes holds the animals the operator added) |
| `labels/<BN>/<date>/*.txt` | `x y w h alive` label text, one box per line |
| `annotated/<BN>/<date>/*.jpg` | reference frame with the live/dead colour coding |

## Parameters

- **Confidence threshold / NMS IoU** — detection-stage filtering.
- **Box expand (%)** — 8 % by default; every detected box is grown outward around its own centre by
  this share of its size (never shrunk, clamped to the frame), so the head and tail of a faint animal
  stay inside the box. 0 gives the raw detector box.
- **Crop padding (px)** — pixels added around each animal when cropping for classification.
- **Max frames / dish-day** — uniform sampling that always keeps the first and last frame; more frames are
  steadier but slower.
- **Noise threshold T** — per-pixel grey difference zeroed before the heat map accumulates.
- **Sensitivity (1–10)** — binary cut applied to the accumulated heat map, `255 × (1 − level/10)`;
  6 is the default and reproduces the reference desktop tool, higher levels let fainter motion count
  as activity.
- **Bubble / oversized-box rejection** — always on, fixed in the detector (not a parameter): round
  bright-centred false positives and boxes far larger than a nematode are dropped after detection.
- **Preprocessing** — fixed in the detector too: the frame is scaled by `min(640/w, 640/h)`, centred on
  a black 640 × 640 canvas (padded with RGB 0, not grey), as in the reference desktop tool, so a box
  maps back to the plate with one gain and a removal of the centring offset.
- **Jump to next dish after classification** — advance automatically once a dish-day is classified
  manually; the automatic re-run triggered by a box edit and the *Auto-analyse all* queue never jump.

All of the above are remembered between launches (stored next to the language choice in
`QSettings`, keys `params/*`), so a reopened window starts with the configuration used last time.
The **dataset root and output folder** are remembered the same way (`paths/root`, `paths/output`):
the next launch opens with the folders used last time (a folder that no longer exists is ignored,
and a dataset folder passed on the command line still wins). When the remembered dataset exists,
startup **scans it automatically** (`Scan dataset` runs once, in the background of the launch), so the
task list and every previously analysed / curated result are there without an extra click — the
`review_project.json` in the output folder supplies the results, and a folder that was never used is
scanned without creating a project file.

- **Save parameters…** — writes `{"app": "NematodeCheck Review", "params": {...}}` to a JSON file
  (`nematode_params.json` by default) for a fixed protocol or for another machine.
- **Load parameters…** — reads such a file, keeps only the known keys (unknown keys are ignored,
  values are coerced to the expected type), pushes them into the panel and remembers them; a model
  path that does not exist on this machine only triggers a warning, it does not refuse the import.

Presets are independent of the project: the project's `review_project.json` keeps its own
`params` block, and opening a project restores that block while keeping the preset file as
a reusable template.

## Performance

Weights default to `Assets/Weights/best11.onnx`: the model combo lists it first, a project that is
unreadable still falls back to it, and projects or presets written before it existed (which name the
legacy `best.onnx`) are redirected to it on load. Picking another file through «…» is respected.

Detection takes about 50 ms per frame on CPU with `best11.onnx` (12 frames ≈ 1 s per dish-day);
classification takes 5–10 ms per animal. During classification every frame is decoded to grayscale once and
the animals are cropped in memory, so hundreds of full-size images are never resident at the same time.

## Demo dataset, tests and evaluation

`demo_data/` holds two dish-days (A1, B1) of the bundled recording, ten frames each, in the
same folder layout and file naming as production data. It is small enough to ship with the
repository and complete enough to verify an installation end to end:

```bat
python -m py_reviewer demo_data
python -m pytest -q                               :: 135 tests, ~3 s
python tools\evaluate.py detect --data demo_data  :: P / R / F1 table
```

The regression test `tests/test_demo_pipeline.py` runs detection and classification on the
demo and compares the animal counts with `tests/expected/demo_expected.json` (±2 animals);
regenerate that baseline with `python tools\make_expected.py` after a deliberate algorithm
change. Tests do not open a window, so they run on a headless machine.

`tools/evaluate.py` provides the four measurements used in the manuscript — detection
precision/recall/F1, verdict confusion matrix with Cohen's kappa, review gain (diff of two
project snapshots) and the sampled-frames ablation. Input formats and the exact protocol
are documented in `docs/evaluation_guide.md`. The reference boxes shipped inside
`demo_data` come from the same detector family and only serve as a pipeline check; they are
not human annotations.

Repository layout:

```
py_reviewer/        application package (this folder)
py_ablation/        detection + viability analysis library
tools/              evaluate.py, make_demo.py, make_expected.py
tests/              pytest suite and expected demo output
demo_data/          two dish-days for installation checks
docs/               evaluation guide, SoftwareX metadata, release checklist
Assets/Weights/     ONNX weights
```

## Implementation

- `state.py` — project/task/box data model, CSV, SQLite and label export;
- `engine.py` — folder scan, detection, cropping and classification (reuses `py_ablation.activity.classify_full`);
- `canvas.py` — `QGraphicsView` canvas with box drawing, selection and zoom;
- `player.py` — frame listing, thumbnail decoding and the LRU frame cache;
- `worker.py` — `QThread` background job with progress reporting and cancellation;
- `i18n.py` — English/Chinese message catalogue, runtime switching and `QSettings` persistence;
- `main_window.py` — user interface and workflow orchestration.

The decision rule is the template-matching chain of the analysis package (template matching → three heat maps →
2×2 quadrant difference). Only the stage labels are finer grained:
`template`, `heatmap_half`, `heatmap_bigger`, `heatmap_smaller`, `dead_default`, `insufficient_frames`.
