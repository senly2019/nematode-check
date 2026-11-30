# Evaluation guide

This guide describes how to produce the quantitative results reported in the SoftwareX
manuscript. Everything runs headless; no GUI is needed.

The scripts are in `tools/` and share the same code path as the application
(`py_reviewer.engine` + `py_ablation`), so the numbers describe the shipped tool, not a
separate re-implementation.

| Measurement | Script | Manuscript table |
|---|---|---|
| Automatic vs interactive vs manual verdicts | `tools/evaluate.py arms` | Table 1 (agreement, kappa) |
| Frame-level detection quality | `tools/evaluate.py detect` | legacy 27-frame benchmark |
| Viability agreement with reference verdicts | `tools/evaluate.py viability` | Table 2 (confusion matrix, kappa) |
| Effect of the manual review step | `tools/evaluate.py edits` (audit trail) | Table 3 (review gain, operator time) |
| Same, from two project snapshots | `tools/evaluate.py gain` | Table 3 alternative (diff-based) |
| Verdict stability vs sampled frames | `tools/evaluate.py sampling` | Table 4 (ablation) |
| Run time | printed by every command | Table 5 (throughput) |

All commands write a CSV with the per-item detail and print a Markdown table that can be
pasted into the manuscript. Use `--out <dir>` to choose the output folder
(default `eval_results/`).

## 0. Three-arm verdict study (current headline measurement)

One experiment yields the same per-animal verdict three ways, so the arms are comparable
animal by animal: `auto` (tool untouched), `interactive` (tool after the operator curated
boxes and flipped verdicts), `manual` (everything done by hand). Manual is the gold
standard; the other two are scored against it.

Each arm is one CSV with the columns `BN,PN,Date,Frame,X,Y,W,H,Alive` (one row per animal,
`Alive` = 1/0, empty when the arm did not judge that animal). Templates and the full
description live in `reference_data/experiment/`.

The two software arms need no separate hand-kept tables: a reviewed
`ReviewOutput/review_per_worm.csv` already holds both, because `AutoAlive` freezes the
rule's verdict at classification while `Alive` carries what the operator finally
accepted. Point the command at that export and only the manual sheet has to be typed in:

```bash
python tools/evaluate.py arms --review <run>/ReviewOutput/review_per_worm.csv \
    --manual reference_data/experiment/manual.csv --out eval_results/arms_summary.csv
```

Standalone arm tables also work, if an arm was scored outside the tool:

```bash
python tools/evaluate.py arms \
    --auto reference_data/experiment/auto.csv \
    --interactive reference_data/experiment/interactive.csv \
    --manual reference_data/experiment/manual.csv \
    --out eval_results/arms_summary.csv
```

Animals are matched across arms per frame by box centre within `--radius` (default 25 px).
Verdict errors are counted on matched animals only; an animal present in one arm but not
the other is reported as `Only in arm` / `Only in manual`, so missed detections never
masquerade as verdict agreement. Output: one Markdown row per arm (matched, TP/FN/FP/TN,
accuracy with a 95 % Wilson interval, sensitivity, specificity, precision, kappa, unmatched
counts), plus `arms_summary.csv` and `arms_per_animal.csv`.

## 1. Reference data you have to prepare

The tool can be measured only against human references. Two small annotation files are
required; both are plain CSV / text and can be produced in any spreadsheet or labelling
tool. Both live in `reference_data/` — see `reference_data/README.md` for the folder layout
and `reference_data/annotation_protocol.md` for the labelling rules.

**(a) Frame-level boxes** — one `.txt` per frame, named like the frame it belongs to, one row
per animal:

```
x y w h [score]
```

`x y` is the top-left corner in pixels, `w h` the box size in pixels. This is the same
convention the tool exports (`ReviewOutput/labels/<BN>/<date>/*.txt`), so reviewed
label files can be used directly as references. The evaluator reads them from
`--gt-dir reference_data/boxes` (by basename), so the reference boxes stay separated from the
recordings, which are not redistributed.

**(b) Verdict table** — one row per animal, keyed by the frame the verdict refers to:

```csv
image,cx,cy,alive
20260709_A1_0001_20260709_171857.jpg,1252,1013,1
20260709_A1_0001_20260709_171857.jpg,1322,1349,0
```

`image` is the base frame file name (`BaseFrame` column of `review_per_worm.csv`),
`cx cy` the box centre in pixels, `alive` 1/0 (`true`/`false` also accepted). The evaluator
matches a predicted animal to the nearest reference centre within `--radius`
(default 25 px) and reports unmatched rows separately, so missing reference animals do
not silently inflate the score.

## 2. Detection quality

```bash
python tools/evaluate.py detect --data <dataset root> --gt-dir reference_data/boxes --out eval_results
```

Only frames that have a matching `.txt` reference are scored; the rest are skipped. Optional
flags: `--weights`, `--conf`, `--iou`, `--match-iou` (default 0.5), `--max-frames`,
`--limit N` (first N dish-days). Without `--gt-dir` the evaluator looks for the label file
beside the image, which is handy when reviewed label exports are used as references.

Demo run (bundled `demo_data`, 2 dish-days, 20 frames, labels inside the demo folder), first row
with the default 10.6 MB weights, second row with `--weights Assets\Weights\best.onnx`:

```
| Weights     | Frames | TP | FP | FN | Precision | Recall | F1 | ms/frame |
| best11.onnx | 20     | 472| 14 | 97 | 0.971     | 0.830  | 0.895 | 66.6  |
| best.onnx   | 20     | 537| 26 | 32 | 0.954     | 0.944  | 0.949 | 92.6  |
```

> The `.txt` files shipped inside `demo_data` came from the same detector family and exist
> to verify that an installation reproduces the pipeline. They are **not** human
> annotations, so the numbers above must not be reported as detection accuracy. For Table 1,
> put expert boxes into `reference_data/boxes/` and rerun the command above.

## 3. Viability agreement

```bash
python tools/evaluate.py viability \
    --pred <run>/review_per_worm.csv \
    --gt reference_verdicts.csv --out eval_results
```

Reports TP/FN/FP/TN with alive as the positive class, accuracy with a 95 % Wilson interval,
sensitivity, specificity, precision, Cohen's kappa, and the number of predicted animals
without a reference match (and vice versa).

Demo check (verdicts copied from a demo run with 4 animals deliberately flipped, used
only to exercise the script):

```
| Matched | TP | FN | FP | TN | Accuracy (95% CI) | Sens. | Spec. | Prec. | kappa |
| 58      | 49 | 1  | 3  | 5  | 0.931 (0.836-0.973)| 0.980 | 0.625 | 0.942 | 0.676 |
```

For the manuscript, run the tool on the expert dish-days, export `review_per_worm.csv`
before any manual correction, and build the reference table by inspecting the same
frames. Add a second annotator on a subset to report inter-annotator kappa as the ceiling
for the automatic method.

## 4. Review gain

The manual review step deletes false boxes, adds missed animals and flips wrong verdicts. The
tool records every one of those actions in `ReviewOutput/review_edits.csv`, so the gain and the
operator time can be read directly instead of reconstructed afterwards:

```bash
python tools/evaluate.py edits --data <dataset root> --out eval_results
```

Columns: `BN, PN, Date, Time, Action (delete|add|split|flip|classify), BoxId, X, Y, W, H,
AliveBefore, AliveAfter, CountBefore, CountAfter, Seconds`. `Seconds` is the operator time
credited to that dish-day, with pauses longer than 120 s treated as idle. The printed table gives
deletions, additions, splits, verdict flips, the share of animals touched, total review minutes
and the median per dish-day; `review_summary.csv` carries the same per dish-day total in
`ReviewSeconds`.

This is the evidence for the "Impact" section: how often the automatic result had to be corrected,
and how long a curated dish-day takes.

The snapshot-based variant remains available for runs where the audit trail is incomplete (for
example if the log was deleted): classify all dish-days, copy `review_project.json` to `auto.json`
**before** reviewing, then copy the saved project to `reviewed.json`, and run

```bash
python tools/evaluate.py gain --auto auto.json --review reviewed.json --out eval_results
```

Boxes are matched between the two snapshots by IoU ≥ 0.5, so retained / removed / added
boxes and verdict switches are counted per dish-day. The printed table gives the share of
animals the reviewer touched, i.e. the fraction of the automatic result a curator had
to correct.

Demo check (synthetic edits: 2 boxes removed, 2 added, 2 verdicts flipped per dish-day):

```
| Tasks changed | Retained | Removed FP | Added FN | Verdict switched | Share touched |
| 2             | 56       | 2          | 4        | 2                | 12.5%         |
```

## 5. Sampling ablation

```bash
python tools/evaluate.py sampling --data <dataset root> --frames-a 12 --frames-b 50
```

Both runs use the same reference frame and the same animals; only the number of sampled
frames changes, so the table isolates how much the verdict depends on temporal sampling.
Verdict agreement between the two settings and the CPU time of each setting are printed.

Demo run (`--frames-a 4 --frames-b 10`, 60 animals): 100 % agreement, 0.1 s vs 0.3 s.

For the manuscript use `12` vs `50` on the real dish-days: it answers the reviewer
question "how many frames are enough?".

## 6. Reproducibility checklist for the results section

1. Record the machine (CPU model, RAM) and the interpreter (CPython 3.12.2);
2. install from `requirements-lock.txt`, not the loose ranges, so onnxruntime does not
   drift between runs;
3. keep `eval_results/` next to the manuscript sources — the CSV files are the raw evidence
   for every table;
4. state the reference-box provenance explicitly (human annotation vs tool output);
5. fix the demo/test seed: the pipeline is deterministic, so a rerun on the same machine
   must reproduce `tests/expected/demo_expected.json` within ±2 animals
   (`pytest tests/test_demo_pipeline.py -q`).

## 7. Numbers currently in the repository

These are measured on real recordings and can be quoted as throughput, not accuracy:

* detection: ≈ 0.10 s per 1.6–2 MP frame on CPU (single session, 2 intra-op threads);
* viability: ≈ 0.2 s for 34 animals over 12–50 frames;
* interactive playback: 38–40 ms per frame at 1280 px preview;
* full demo regression test: 2.6 s for 2 dish-days (60 animals).

