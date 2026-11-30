# Three-arm verdict study (replaces the old reference data)

The manuscript's agreement table now comes from one experiment that produces the
**same per-animal verdicts three ways**, so the three arms are directly comparable
animal by animal:

| Arm | What produced the verdict | File |
| --- | --- | --- |
| `auto` | the tool, untouched: detected boxes, automatic viability rule | `auto.csv` |
| `interactive` | the tool after the operator curated boxes and flipped verdicts | `interactive.csv` |
| `manual` | boxes drawn and verdicts called entirely by hand (gold standard) | `manual.csv` |

Manual is the gold standard: `auto` and `interactive` are both scored against it.

## One row per animal

Same columns in all three files, UTF-8, comma separated:

| Column | Meaning |
| --- | --- |
| `BN` | batch (the folder name the frames came from) |
| `PN` | dish id, as in `260116_B1_0000_...jpg` → `B1` |
| `Date` | `YYYY-MM-DD`; use `undated` for pooled recordings without a day |
| `Frame` | base frame file name the animal was judged on, e.g. `260116_B1_0000_20260202_143317.jpg` |
| `X`, `Y`, `W`, `H` | box in original image pixels, top-left corner + size |
| `Alive` | `1` alive, `0` dead, empty when the arm did not judge that animal |

Animals are matched **across arms**, frame by frame, by box centre within
`--radius` px (default 25). A box that exists in one arm only is reported as
`OnlyInArm` / `OnlyInManual` rather than silently dropped, because the two arms
may legitimately disagree about whether an animal is there at all.

## Score it

```bash
# both software arms straight from one reviewed export
python tools/evaluate.py arms --review <run>/ReviewOutput/review_per_worm.csv \
    --manual reference_data/experiment/manual.csv --out eval_results/arms_summary.csv

# or from standalone arm tables
python tools/evaluate.py arms \
    --auto  reference_data/experiment/auto.csv \
    --interactive reference_data/experiment/interactive.csv \
    --manual reference_data/experiment/manual.csv \
    --out eval_results/arms_summary.csv
```

`review_per_worm.csv` gained an `AutoAlive` column for exactly this: `Alive` is the
verdict the operator accepted, `AutoAlive` the one the rule produced before any flip,
so a single export splits into the automatic and interactive arms with no second pass.
Boxes the operator added have no `AutoAlive` value and therefore appear only in the
interactive arm; boxes they deleted are gone from both, which is why the interactive
row is the corrected set of animals rather than the automatic one.

Prints one Markdown row per arm (matched animals, TP/FN/FP/TN, accuracy with a
95 % Wilson interval, sensitivity, specificity, precision, Cohen's kappa, and the
animals found only in that arm) and writes `arms_summary.csv` plus
`arms_per_animal.csv`.

## Templates

`auto_template.csv`, `manual_template.csv`, `interactive_template.csv` carry the
header only, so the numbers in this folder are never mistaken for real
measurements. Fill them from the three scoring sheets, then keep the files under
these names so the command above works unchanged.

## What the old files were

`reference_data/boxes/`, `verdicts.csv` and `pred_A|B|C.csv` came from the earlier
27-frame detection benchmark; they stay in place only while the new sheets are
assembled and will be removed once `auto.csv`, `interactive.csv` and `manual.csv`
are complete.
